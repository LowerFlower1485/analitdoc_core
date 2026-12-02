import unittest

from core import ExtractionError, FieldExtractor, LLMUnavailableError
from tests.support import ALLOWED_VIN, FakeLLM


class ExtractorTest(unittest.TestCase):
    def test_epts_is_parsed_without_llm(self):
        grouped = [f"Идентификационный номер | {ALLOWED_VIN}", "Номер выписки | 123456",
                   "Рабочий объём двигателя | 1596"]
        fields = FieldExtractor(llm=None).extract_fields([], grouped, document_type="ЭПТС")
        self.assertEqual(fields["statement_number"], "123456")
        self.assertEqual(fields["vin"], ALLOWED_VIN)
        self.assertEqual(fields["engine_volume_cm3"], 1596)

    def test_sts_without_llm_is_explicit_error(self):
        with self.assertRaises(ExtractionError) as ctx:
            FieldExtractor(llm=None).extract_fields([], ["VIN | " + ALLOWED_VIN], document_type="СТС")
        self.assertIn("не настроена языковая модель", str(ctx.exception))

    def test_llm_failure_is_wrapped_with_cause(self):
        llm = FakeLLM(embed_error=None)

        def boom(**kwargs):
            raise LLMUnavailableError("Ollama недоступна")

        llm.chat_json = boom
        with self.assertRaises(ExtractionError) as ctx:
            FieldExtractor(llm=llm).extract_fields([], ["VIN"], document_type="СТС")
        self.assertIsInstance(ctx.exception.__cause__, LLMUnavailableError)

    def test_llm_null_strings_and_schema_violations(self):
        llm = FakeLLM({"vin": ALLOWED_VIN, "color": "null", "manufacture_year": "не число"})
        with self.assertRaises(ExtractionError) as ctx:
            FieldExtractor(llm=llm).extract_fields([], ["x"], document_type="СТС")
        self.assertIn("не соответствует схеме СТС", str(ctx.exception))

        llm = FakeLLM({"vin": ALLOWED_VIN, "color": "не указано", "manufacture_year": "2021"})
        fields = FieldExtractor(llm=llm).extract_fields([], ["Год выпуска ТС | 2021"], document_type="СТС")
        self.assertIsNone(fields["color"])  # «не указано» — это null
        self.assertEqual(fields["manufacture_year"], 2021)

    def test_numbers_absent_from_ocr_text_are_dropped(self):
        llm = FakeLLM({"vin": ALLOWED_VIN, "manufacture_year": 1995, "engine_volume_cm3": 1900})
        fields = FieldExtractor(llm=llm).extract_fields(
            [], ["Год выпуска ТС | 1995", "Рабочий объем двигателя | 3197"], document_type="СТС")
        self.assertEqual(fields["manufacture_year"], 1995)
        self.assertIsNone(fields["engine_volume_cm3"])  # 1900 модель выдумала

    def test_llm_schema_requires_all_fields_and_limits_string_length(self):
        from core import STSSchema
        from core.extractor import MAX_TEXT_LEN, build_llm_schema
        schema = build_llm_schema(STSSchema)
        self.assertEqual(set(schema["required"]), set(STSSchema.model_fields))
        self.assertEqual(schema["properties"]["vin"]["anyOf"][0]["maxLength"], MAX_TEXT_LEN)

    def test_plate_normalization_and_series_number_is_not_a_plate(self):
        from core import normalize_plate
        self.assertEqual(normalize_plate("P758AE47"), "Р758АЕ47")   # латиница -> кириллица
        self.assertEqual(normalize_plate("а 123 вс 777"), "А123ВС777")
        self.assertIsNone(normalize_plate("47 0A 245663"))          # серия и номер СТС
        llm = FakeLLM({"vin": ALLOWED_VIN, "plate_number": "47 0A 245663"})
        fields = FieldExtractor(llm=llm).extract_fields([], ["x"], document_type="СТС")
        self.assertIsNone(fields["plate_number"])

    def test_epts_statement_number_from_header(self):
        fields = FieldExtractor(llm=None).extract_fields(
            [], ["ВЫПИСКА", "N 164301000121588", "статус -незавершенный"], document_type="ЭПТС")
        self.assertEqual(fields["statement_number"], "164301000121588")


if __name__ == "__main__":
    unittest.main()
