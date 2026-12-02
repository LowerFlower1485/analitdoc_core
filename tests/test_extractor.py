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

        llm = FakeLLM({"vin": ALLOWED_VIN, "color": "null", "manufacture_year": "2021"})
        fields = FieldExtractor(llm=llm).extract_fields([], ["x"], document_type="СТС")
        self.assertIsNone(fields["color"])
        self.assertEqual(fields["manufacture_year"], 2021)


if __name__ == "__main__":
    unittest.main()
