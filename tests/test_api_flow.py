import unittest

from tests.support import ALLOWED_VIN, DELAYED_VIN, STS_FIELDS, FakeLLM, FakeOCR, STS_LINES, make_client, scan_bytes, tmp_dir


class ApiFlowTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tmp_dir()
        self.client, self.services, self.clock = make_client(self.tmp)
        self.addCleanup(self.services.close)

    def recognize(self, document_type="СТС", data=None):
        return self.client.post(
            "/api/documents/recognize",
            data={"document_type": document_type},
            files=[("scans", ("scan.jpg", data or scan_bytes(), "image/jpeg"))],
        )

    def confirm(self, document_type, fields, scan_sha256=None):
        return self.client.post("/api/documents/confirm", json={
            "document_type": document_type, "fields": fields, "scan_sha256": scan_sha256,
            "confidence_score": 0.9,
        })

    def test_scan_confirm_search_and_documents(self):
        draft = self.recognize("СТС").json()
        self.assertEqual(draft["fields"]["vin"], ALLOWED_VIN)
        pts_draft = self.client.post(
            "/api/documents/recognize", data={"document_type": "ПТС"},
            files=[("scans", ("s.jpg", scan_bytes(), "image/jpeg"))]).json()
        self.assertIn("owners_history", pts_draft["field_schema"])  # схема ПТС отличается от СТС
        self.assertNotIn("plate_number", pts_draft["field_schema"])

        sts = self.confirm("СТС", STS_FIELDS, draft["scan_sha256"])
        self.assertEqual(sts.status_code, 201, sts.text)
        sts_id = sts.json()["document"]["id"]
        self.assertEqual(sts.json()["indexing"]["semantic"], "ok")  # FakeLLM отдаёт эмбеддинги

        pts_fields = {"vin": ALLOWED_VIN, "vehicle_model": "LADA PRIORA", "owners_history": ["Иванов И. И."]}
        pts = self.confirm("ПТС", pts_fields)
        self.assertEqual(pts.status_code, 201, pts.text)

        # Документы разных типов одного ТС не перетираются
        docs = self.client.get(f"/api/vehicles/{ALLOWED_VIN}/documents").json()
        self.assertEqual([d["document_type"] for d in docs], ["СТС", "ПТС"])
        self.assertEqual(self.client.get(f"/api/documents/{sts_id}").json()["fields"]["plate_number"], "А123ВС777")

        by_vin = self.client.get("/api/vehicles/search", params={"vin": ALLOWED_VIN}).json()
        self.assertEqual(by_vin["count"], 1)
        self.assertEqual(by_vin["vehicles"][0]["documents_count"], 2)
        self.assertEqual(by_vin["vehicles"][0]["document_types"], ["СТС", "ПТС"])

        by_plate = self.client.get("/api/vehicles/search", params={"plate_number": "а 123 вс 777"}).json()
        self.assertEqual(by_plate["count"], 1)

        by_owner = self.client.get("/api/vehicles/search", params={"q": "Иванов"}).json()
        self.assertEqual(by_owner["vehicles"][0]["vin"], ALLOWED_VIN)
        self.assertEqual(by_owner["semantic"]["status"], "ok")
        self.assertEqual(by_owner["vehicles"][0]["matches"][0]["match_type"], "partial")

    def test_warns_when_selected_type_differs_from_scan(self):
        wrong = self.recognize("ПТС").json()  # текст скана — свидетельство о регистрации (СТС)
        self.assertEqual(wrong["detected_document_type"], "СТС")
        self.assertIn("похож на СТС", wrong["warnings"][0])
        self.assertEqual(self.recognize("ПТС").json()["warnings"][1:], [])  # одно предупреждение — про тип
        self.assertEqual(self.recognize("ЭПТС").json()["detected_document_type"], "СТС")

    def test_duplicate_scan_is_rejected(self):
        draft = self.recognize("СТС").json()
        self.assertEqual(self.confirm("СТС", STS_FIELDS, draft["scan_sha256"]).status_code, 201)
        again = self.confirm("СТС", STS_FIELDS, draft["scan_sha256"])
        self.assertEqual(again.status_code, 409)
        self.assertEqual(again.json()["error"]["code"], "conflict")
        self.assertIn("existing_document_id", again.json()["error"]["details"])

    def test_vehicle_status_and_routes_and_dispatch(self):
        self.confirm("СТС", STS_FIELDS)
        routes = self.client.get(f"/api/vehicles/{ALLOWED_VIN}/routes").json()
        self.assertTrue(routes["eligibility"]["allowed"])
        self.assertEqual([r["id"] for r in routes["routes"]], ["R-001", "R-002"])
        self.assertFalse(routes["routes"][0]["already_sent"])

        sent = self.client.post(f"/api/vehicles/{ALLOWED_VIN}/dispatches", json={"route_id": "R-001"})
        self.assertEqual(sent.status_code, 201, sent.text)
        self.assertEqual(sent.json()["status"], "sent")

        again = self.client.post(f"/api/vehicles/{ALLOWED_VIN}/dispatches", json={"route_id": "R-001"})
        self.assertEqual(again.status_code, 409)

        routes_after = self.client.get(f"/api/vehicles/{ALLOWED_VIN}/routes").json()
        self.assertTrue(routes_after["routes"][0]["already_sent"])
        self.assertEqual(routes_after["eligibility"]["allowed"], False)  # теперь ТС в рейсе

        status = self.client.get(f"/api/vehicles/{ALLOWED_VIN}/status").json()
        self.assertEqual(status["status"], "on_time")
        self.assertEqual(status["route_id"], "R-001")
        self.assertIsNotNone(status["location"])
        self.assertEqual(status["vehicle"]["name"], "LADA PRIORA")
        self.assertEqual(status["vehicle"]["vehicle_type"], "Легковой")

        self.clock.advance(3)  # 3 реальные секунды = 30 минут рейса: ТС в пути и сместилось
        later = self.client.get(f"/api/vehicles/{ALLOWED_VIN}/status").json()
        self.assertEqual(later["status"], "on_time")
        self.assertNotEqual(later["location"], status["location"])

        self.clock.advance(60)  # рейс завершён: ТС свободно, местоположение — пункт назначения
        done = self.client.get(f"/api/vehicles/{ALLOWED_VIN}/status").json()
        self.assertEqual(done["status"], "not_on_route")
        self.assertIsNone(done["route_id"])
        self.assertAlmostEqual(done["location"]["latitude"], 55.1028)

        log = self.client.get(f"/api/vehicles/{ALLOWED_VIN}/dispatches").json()
        self.assertEqual([d["status"] for d in log], ["sent"])

        mock = self.client.get("/api/mock/dispatches").json()
        self.assertEqual(len(mock), 1)

    def test_status_of_vehicle_without_documents_and_delayed_vehicle(self):
        status = self.client.get(f"/api/vehicles/{DELAYED_VIN}/status").json()
        self.assertIsNone(status["vehicle"])
        self.assertEqual(status["status"], "not_on_route")
        self.assertIsNone(status["location"])

        self.client.post(f"/api/vehicles/{DELAYED_VIN}/dispatches", json={"route_id": "R-002"})
        self.assertEqual(self.client.get(f"/api/vehicles/{DELAYED_VIN}/status").json()["status"], "delayed")

    def test_health_and_mock_views(self):
        health = self.client.get("/api/health").json()
        self.assertEqual(health["status"], "ok")  # OCR not_loaded не считается проблемой
        self.assertEqual(health["components"]["ocr"]["state"], "not_loaded")
        self.assertEqual(health["components"]["database"]["status"], "ok")
        self.assertEqual(health["components"]["llm"]["embedding_model"]["available"], True)
        self.assertEqual(health["components"]["external_system"]["status"], "ok")
        self.assertEqual(self.client.get("/api/mock/vehicles").status_code, 200)
        self.assertEqual(len(self.client.get("/api/mock/routes").json()), 2)

    def test_openapi_lists_api_routes(self):
        paths = self.client.get("/openapi.json").json()["paths"]
        for path in ("/api/documents/recognize", "/api/documents/confirm", "/api/vehicles/search",
                     "/api/vehicles/{vin}/status", "/api/vehicles/{vin}/routes",
                     "/api/vehicles/{vin}/dispatches", "/api/health"):
            self.assertIn(path, paths)


if __name__ == "__main__":
    unittest.main()


class DefaultClockTest(unittest.TestCase):
    def test_real_clock_is_used_when_not_injected(self):
        from app.config import Settings
        from app.main import create_app
        from fastapi.testclient import TestClient

        app = create_app(Settings(storage_dir=tmp_dir() / "s"), llm=FakeLLM(), ocr_factory=lambda: FakeOCR(STS_LINES))
        self.addCleanup(app.state.services.close)
        with TestClient(app) as client:
            client.post("/api/documents/confirm", json={"document_type": "СТС", "fields": {"vin": ALLOWED_VIN}})
            routes = client.get(f"/api/vehicles/{ALLOWED_VIN}/routes")
            self.assertEqual(routes.status_code, 200)
            status = client.get(f"/api/vehicles/{ALLOWED_VIN}/status")
            self.assertEqual(status.status_code, 200)
            self.assertEqual(status.json()["status"], "not_on_route")
            self.assertTrue(status.json()["checked_at"].startswith("20"))

