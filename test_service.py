import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from fastapi.testclient import TestClient

import service
from core.extractor import FieldExtractor
from core.ocr_engine import OCREngine

SAMPLE = Path(__file__).parent / "test_data" / "sample.jpg"
ALLOWED_VIN = "XTA217030G0123456"
DENIED_VIN = "Z8T4C1FS0N1234567"


class ServiceTest(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(service.app)
        self.addCleanup(self.client.close)

    def scan(self, document_type, content):
        return self.client.post(
            "/api/documents/recognize",
            data={"document_type": document_type},
            files={"scan": ("scan.jpg", content, "image/jpeg")},
        )

    def confirm(self, document_type, fields):
        return self.client.post(
            "/api/documents/confirm", json={"document_type": document_type, "fields": fields}
        )

    def test_selected_type_selects_schema_and_edited_vin_controls_admission(self):
        ocr_lines = [{
            "text": f"СТС Свидетельство о регистрации ТС | VIN: {DENIED_VIN}",
            "confidence": 0.98,
            "bounding_box": [0, 0, 200, 20],
        }]
        ocr = SimpleNamespace(extract_lines=lambda path: ocr_lines, group_lines=OCREngine.group_lines)
        ollama = SimpleNamespace(chat=lambda **kwargs: SimpleNamespace(message=SimpleNamespace(content="{}")))
        with patch.object(service, "recognition_engines", return_value=(ocr, FieldExtractor(allow_fallback=False))):
            with patch("core.extractor.ollama", ollama), patch("trip_mock.check_admission") as check_admission:
                draft = self.scan("ПТС", SAMPLE.read_bytes()).json()
                check_admission.assert_not_called()

        self.assertEqual(draft["document_type"], "ПТС")
        self.assertIn("owners_history", draft["field_schema"])
        self.assertNotIn("plate_number", draft["field_schema"])
        self.assertEqual(draft["fields"]["vin"], DENIED_VIN)

        draft["fields"].update(vin=ALLOWED_VIN.lower(), owners_history=["Иванов И. И."])
        result = self.confirm("ПТС", draft["fields"]).json()
        self.assertEqual(result["document"]["fields"]["vin"], ALLOWED_VIN)
        self.assertEqual(result["document"]["fields"]["owners_history"], ["Иванов И. И."])
        self.assertTrue(result["admission"]["allowed"])

        waybill = result["waybill"]
        path = f"/api/trips/{waybill['trip_id']}/positions"
        offset = 0
        points = []
        for _ in range(10):
            position = self.client.get(path, params={"offset": offset}).json()
            self.assertIsNotNone(position["position"])
            points.append(position["position"])
            offset = position["next_offset"]
            if position["complete"]:
                break

        self.assertTrue(position["complete"])
        self.assertGreater(len(points), 2)
        for coordinate in ("latitude", "longitude"):
            self.assertEqual(points[0][coordinate], waybill["start"][coordinate])
            self.assertEqual(points[-1][coordinate], waybill["destination"][coordinate])
        self.assertIsNone(self.client.get(path, params={"offset": offset}).json()["position"])

    def test_rejected_vehicle_still_gets_document_json(self):
        for vin in (DENIED_VIN, "XTA217030G0000000", None):
            with self.subTest(vin=vin):
                result = self.confirm("СТС", {"vin": vin}).json()
                self.assertEqual(result["document"]["fields"]["vin"], vin)
                self.assertFalse(result["admission"]["allowed"])
                self.assertIsNone(result["waybill"])

    def test_epts_extracts_fields_without_ollama(self):
        lines = [
            {"text": f"Идентификационный номер | {ALLOWED_VIN}", "bounding_box": [0, 0, 200, 20]},
            {"text": "Номер выписки | 123456", "bounding_box": [0, 30, 200, 50]},
            {"text": "Рабочий объём двигателя | 1596", "bounding_box": [0, 60, 200, 80]},
        ]
        ocr = SimpleNamespace(extract_lines=lambda path: lines, group_lines=OCREngine.group_lines)
        with patch.object(service, "recognition_engines", return_value=(ocr, FieldExtractor(allow_fallback=False))):
            with patch("core.extractor.ollama", None):
                response = self.scan("ЭПТС", SAMPLE.read_bytes())

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["fields"]["statement_number"], "123456")
        self.assertEqual(response.json()["fields"]["vin"], ALLOWED_VIN)
        self.assertEqual(response.json()["fields"]["engine_volume_cm3"], 1596)

    def test_invalid_inputs_are_reported(self):
        self.assertEqual(self.scan("ЭПТС", b"invalid image").status_code, 415)
        self.assertEqual(self.confirm("СТС", {"vin": "bad VIN"}).status_code, 422)
        self.assertEqual(self.confirm("ЭПТС", {"plate_number": "A123BC777"}).status_code, 422)
        self.assertEqual(self.client.get("/api/trips/unknown/positions").status_code, 404)

    def test_missing_ocr_does_not_return_sample_fields(self):
        service.recognition_engines.cache_clear()
        with patch("core.ocr_engine.PaddleOCR", None):
            self.assertEqual(self.scan("СТС", SAMPLE.read_bytes()).status_code, 503)


if __name__ == "__main__":
    unittest.main()
