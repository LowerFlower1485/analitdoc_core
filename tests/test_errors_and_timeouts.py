import time
import unittest

from core import LLMUnavailableError
from tests.support import ALLOWED_VIN, DENIED_VIN, STS_FIELDS, FakeLLM, FakeOCR, STS_LINES, make_client, scan_bytes, tmp_dir


class ErrorsTest(unittest.TestCase):
    def make(self, **kwargs):
        client, services, clock = make_client(tmp_dir(), **kwargs)
        self.addCleanup(services.close)
        return client, services, clock

    def recognize(self, client, data=None, document_type="СТС"):
        return client.post("/api/documents/recognize", data={"document_type": document_type},
                           files=[("scans", ("s.jpg", data if data is not None else scan_bytes(), "image/jpeg"))])

    def test_unsupported_format_and_too_large(self):
        client, _, _ = self.make()
        r = self.recognize(client, data=b"GIF89a....")
        self.assertEqual((r.status_code, r.json()["error"]["code"]), (415, "unsupported_format"))
        client, _, _ = self.make(max_upload_bytes=100)
        r = self.recognize(client)
        self.assertEqual((r.status_code, r.json()["error"]["code"]), (413, "payload_too_large"))

    def test_unreadable_scan_without_text(self):
        client, _, _ = self.make(ocr=FakeOCR([]))
        r = self.recognize(client)
        self.assertEqual((r.status_code, r.json()["error"]["code"]), (422, "unreadable_scan"))

    def test_confirm_validation_errors(self):
        client, _, _ = self.make()
        bad_vin = client.post("/api/documents/confirm", json={"document_type": "СТС", "fields": {"vin": "bad VIN"}})
        self.assertEqual(bad_vin.status_code, 422)
        no_vin = client.post("/api/documents/confirm", json={"document_type": "СТС", "fields": {"plate_number": "A1"}})
        self.assertEqual(no_vin.json()["error"]["code"], "validation_failed")
        extra = client.post("/api/documents/confirm", json={"document_type": "ЭПТС", "fields": {"plate_number": "A1"}})
        self.assertIn("Лишние поля", extra.json()["error"]["message"])

    def test_semantic_search_is_explicit_when_ollama_is_down(self):
        llm = FakeLLM(STS_FIELDS)
        client, _, _ = self.make(llm=llm)
        client.post("/api/documents/confirm", json={"document_type": "СТС", "fields": STS_FIELDS})
        llm.embed_error = LLMUnavailableError("down")  # Ollama упала уже после сохранения документа
        r = client.get("/api/vehicles/search", params={"q": "белая Lada"})
        self.assertEqual(r.status_code, 503)
        self.assertEqual(r.json()["error"]["code"], "dependency_unavailable")
        # Без q семантика не нужна — поиск по VIN работает
        self.assertEqual(client.get("/api/vehicles/search", params={"vin": ALLOWED_VIN}).status_code, 200)

    def test_save_without_embedding_is_reported(self):
        client, _, _ = self.make(llm=FakeLLM(STS_FIELDS, embed_error=LLMUnavailableError("down")))
        r = client.post("/api/documents/confirm", json={"document_type": "СТС", "fields": STS_FIELDS})
        self.assertEqual(r.status_code, 201)
        self.assertTrue(r.json()["indexing"]["semantic"].startswith("skipped"))
        self.assertFalse(r.json()["document"]["semantic_indexed"])

    def test_empty_strings_are_saved_as_null_and_values_are_trimmed(self):
        client, _, _ = self.make()
        r = client.post("/api/documents/confirm", json={"document_type": "СТС", "fields": {
            "vin": f"  {ALLOWED_VIN} ", "color": "   ", "owner_name": "  Иванов  "}})
        self.assertEqual(r.status_code, 201, r.text)
        fields = r.json()["document"]["fields"]
        self.assertEqual((fields["vin"], fields["color"], fields["owner_name"]), (ALLOWED_VIN, None, "Иванов"))

    def test_search_requires_a_parameter(self):
        client, _, _ = self.make()
        self.assertEqual(client.get("/api/vehicles/search").status_code, 422)

    def test_unknown_vehicle_and_route(self):
        client, _, _ = self.make()
        self.assertEqual(client.get(f"/api/vehicles/{ALLOWED_VIN}").status_code, 404)
        self.assertEqual(client.get(f"/api/vehicles/{ALLOWED_VIN}/documents").status_code, 404)
        self.assertEqual(client.get("/api/vehicles/UNKNOWN0000000000/status").status_code, 404)
        routes = client.get("/api/vehicles/UNKNOWN0000000000/routes").json()
        self.assertFalse(routes["eligibility"]["allowed"])
        client.post("/api/documents/confirm", json={"document_type": "СТС", "fields": STS_FIELDS})
        r = client.post(f"/api/vehicles/{ALLOWED_VIN}/dispatches", json={"route_id": "R-999"})
        self.assertEqual(r.status_code, 404)

    def test_vehicle_not_allowed_to_dispatch(self):
        client, _, _ = self.make()
        client.post("/api/documents/confirm", json={"document_type": "СТС", "fields": {**STS_FIELDS, "vin": DENIED_VIN}})
        r = client.post(f"/api/vehicles/{DENIED_VIN}/dispatches", json={"route_id": "R-001"})
        self.assertEqual(r.status_code, 422)
        self.assertEqual(r.json()["error"]["code"], "not_eligible")
        self.assertIn("Предрейсовая проверка", " ".join(r.json()["error"]["details"]["reasons"]))

    def test_recognition_timeout_then_busy_then_recovers(self):
        slow = FakeOCR(STS_LINES, delay_sec=1.0)
        client, services, _ = self.make(ocr=slow, recognition_timeout_sec=0.2)
        r = self.recognize(client)
        self.assertEqual(r.status_code, 504)
        self.assertEqual(r.json()["error"]["code"], "timeout")

        busy = self.recognize(client)  # задача ещё выполняется: новые запросы не копятся
        self.assertEqual(busy.status_code, 503)
        self.assertEqual(busy.json()["error"]["code"], "busy")

        time.sleep(1.2)
        services.recognition.timeout_sec = 5
        self.assertEqual(self.recognize(client).status_code, 200)

    def test_llm_timeout_is_mapped_to_504(self):
        from core import LLMTimeoutError

        class TimeoutLLM(FakeLLM):
            def chat_json(self, **kwargs):
                raise LLMTimeoutError("Ollama не ответила за 300 с")

        client, _, _ = self.make(llm=TimeoutLLM(), ocr=FakeOCR(STS_LINES))
        r = self.recognize(client)
        self.assertEqual(r.status_code, 504)
        self.assertIn("не ответила", r.json()["error"]["message"])

    def test_health_reports_missing_embedding_model_as_degraded(self):
        client, _, _ = self.make(llm=FakeLLM(models=["qwen2.5:3b"]))
        health = client.get("/api/health").json()
        self.assertEqual(health["status"], "degraded")
        self.assertFalse(health["components"]["llm"]["embedding_model"]["available"])

    def test_health_reports_unreachable_ollama(self):
        class Down(FakeLLM):
            def list_models(self):
                raise LLMUnavailableError("Ollama недоступна по адресу http://x")

        client, _, _ = self.make(llm=Down())
        health = client.get("/api/health").json()
        self.assertEqual(health["components"]["llm"]["status"], "error")
        self.assertFalse(health["components"]["llm"]["reachable"])


if __name__ == "__main__":
    unittest.main()
