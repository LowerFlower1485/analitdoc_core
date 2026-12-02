import hashlib
import unittest

from app.config import Settings
from app.services.container import build_services
from app.services.documents import scans_hash
from core import VisionOCREngine, compute_confidence_score, detect_page_side
from tests.support import (ALLOWED_VIN, STS_BACK_LINES, STS_FIELDS, STS_LINES, FakeLLM, FakeOCR, make_client,
                           scan_bytes, second_scan_bytes, tmp_dir)


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class TwoFileRecognitionTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tmp_dir()
        self.ocr = FakeOCR(files_lines=[STS_LINES, STS_BACK_LINES])
        self.client, self.services, _ = make_client(self.tmp, ocr=self.ocr)
        self.addCleanup(self.services.close)

    def post(self, document_type, *datas):
        return self.client.post(
            "/api/documents/recognize", data={"document_type": document_type},
            files=[("scans", (f"scan{i}.jpg", data, "image/jpeg")) for i, data in enumerate(datas)])

    def test_sts_accepts_front_and_back(self):
        a, b = scan_bytes(), second_scan_bytes()
        r = self.post("СТС", a, b)
        self.assertEqual(r.status_code, 200, r.text)
        body = r.json()
        self.assertEqual([f["side"] for f in body["files"]], ["front", "back"])
        self.assertEqual([f["filename"] for f in body["files"]], ["scan0.jpg", "scan1.jpg"])
        self.assertEqual([f["lines"] for f in body["files"]], [3, 3])
        self.assertEqual(body["warnings"], [])
        self.assertEqual(body["scan_sha256"], scans_hash([sha(a), sha(b)]))
        self.assertEqual(self.ocr.calls, 2)

    def test_hash_does_not_depend_on_upload_order(self):
        a, b = scan_bytes(), second_scan_bytes()
        self.assertEqual(scans_hash([sha(a), sha(b)]), scans_hash([sha(b), sha(a)]))
        self.assertEqual(scans_hash([sha(a)]), sha(a))  # один файл — прежний формат хеша

    def test_single_sts_file_warns_about_missing_side(self):
        body = self.post("СТС", scan_bytes()).json()
        self.assertEqual(len(body["files"]), 1)
        self.assertIn("один файл СТС", body["warnings"][0])

    def test_same_side_twice_is_reported(self):
        client, services, _ = make_client(tmp_dir(), ocr=FakeOCR(files_lines=[STS_LINES, STS_LINES]))
        self.addCleanup(services.close)
        r = client.post("/api/documents/recognize", data={"document_type": "СТС"},
                        files=[("scans", ("a.jpg", scan_bytes(), "image/jpeg")),
                               ("scans", ("b.jpg", second_scan_bytes(), "image/jpeg"))])
        self.assertIn("одну и ту же сторону", r.json()["warnings"][0])

    def test_too_many_files_for_type(self):
        for document_type, datas in (("СТС", 3), ("ПТС", 2), ("ЭПТС", 2)):
            files = [("scans", (f"{i}.jpg", scan_bytes() + bytes([i]), "image/jpeg")) for i in range(datas)]
            r = self.client.post("/api/documents/recognize", data={"document_type": document_type}, files=files)
            self.assertEqual((r.status_code, r.json()["error"]["code"]), (422, "validation_failed"), document_type)
            self.assertEqual(r.json()["error"]["details"]["received"], datas)
        self.assertEqual(self.ocr.calls, 0)  # отказ до распознавания

    def test_identical_files_are_rejected(self):
        r = self.post("СТС", scan_bytes(), scan_bytes())
        self.assertEqual((r.status_code, r.json()["error"]["code"]), (422, "validation_failed"))

    def test_second_file_with_bad_format_is_rejected_before_ocr(self):
        r = self.post("СТС", scan_bytes(), b"GIF89a...")
        self.assertEqual((r.status_code, r.json()["error"]["code"]), (415, "unsupported_format"))
        self.assertEqual(self.ocr.calls, 0)

    def test_unreadable_second_file_is_named(self):
        client, services, _ = make_client(tmp_dir(), ocr=FakeOCR(files_lines=[STS_LINES, []]))
        self.addCleanup(services.close)
        r = client.post("/api/documents/recognize", data={"document_type": "СТС"},
                        files=[("scans", ("a.jpg", scan_bytes(), "image/jpeg")),
                               ("scans", ("b.jpg", second_scan_bytes(), "image/jpeg"))])
        self.assertEqual((r.status_code, r.json()["error"]["code"]), (422, "unreadable_scan"))
        self.assertIn("файле 2", r.json()["error"]["message"])

    def test_missing_files_field_is_validation_error(self):
        r = self.client.post("/api/documents/recognize", data={"document_type": "СТС"})
        self.assertEqual(r.status_code, 422)

    def test_duplicate_detection_uses_the_set_of_files(self):
        a, b = scan_bytes(), second_scan_bytes()
        draft = self.post("СТС", a, b).json()
        saved = self.client.post("/api/documents/confirm", json={
            "document_type": "СТС", "fields": STS_FIELDS, "scan_sha256": draft["scan_sha256"]})
        self.assertEqual(saved.status_code, 201)
        again = self.client.post("/api/documents/confirm", json={
            "document_type": "СТС", "fields": STS_FIELDS, "scan_sha256": scans_hash([sha(b), sha(a)])})
        self.assertEqual(again.status_code, 409)

    def test_llm_receives_both_sides_with_markers(self):
        seen = []

        class SpyLLM(FakeLLM):
            def chat_json(self, *, system, user, schema):
                seen.append(user)
                return super().chat_json(system=system, user=user, schema=schema)

        client, services, _ = make_client(tmp_dir(), llm=SpyLLM(STS_FIELDS),
                                          ocr=FakeOCR(files_lines=[STS_LINES, STS_BACK_LINES]))
        self.addCleanup(services.close)
        client.post("/api/documents/recognize", data={"document_type": "СТС"},
                    files=[("scans", ("a.jpg", scan_bytes(), "image/jpeg")),
                           ("scans", ("b.jpg", second_scan_bytes(), "image/jpeg"))])
        self.assertIn("--- Файл 1 (front) ---", seen[0])
        self.assertIn("--- Файл 2 (back) ---", seen[0])
        self.assertLess(seen[0].index("--- Файл 1"), seen[0].index("Собственник"))


class PageSideTest(unittest.TestCase):
    def test_sides(self):
        self.assertEqual(detect_page_side(["СВИДЕТЕЛЬСТВО О РЕГИСТРАЦИИ ТС", "VIN"]), "front")
        self.assertEqual(detect_page_side(["Собственник (владелец)", "Иванов"]), "back")
        self.assertEqual(detect_page_side(["что-то"]), "unknown")


class FakeVisionLLM:
    chat_model = "glm-ocr"

    def __init__(self, answer="", models=None):
        self.answer = answer
        self.prompts = []
        self.image_sizes = []
        self.models = models if models is not None else ["glm-ocr:latest"]

    def chat_text(self, *, prompt, images=None):
        self.prompts.append(prompt)
        self.image_sizes.append([len(i) for i in images or []])
        return self.answer

    def list_models(self):
        return list(self.models)


ANSWER = """```markdown
# СВИДЕТЕЛЬСТВО О РЕГИСТРАЦИИ ТС

| Идентификационный номер (VIN) | XTA217030G0123456 |
|---|---|
| Марка, модель | LADA PRIORA |

<|ref|>Государственный номер<|/ref|><|det|>[[1, 2, 3, 4]]<|/det|>
А123ВС777
```
"""


class VisionEngineTest(unittest.TestCase):
    def test_answer_is_converted_to_lines(self):
        self.assertEqual(VisionOCREngine.parse_answer(ANSWER), [
            "СВИДЕТЕЛЬСТВО О РЕГИСТРАЦИИ ТС",
            "Идентификационный номер (VIN) | XTA217030G0123456",
            "Марка, модель | LADA PRIORA",
            "Государственный номер",
            "А123ВС777",
        ])

    def test_same_interface_as_paddle_engine(self):
        llm = FakeVisionLLM(ANSWER)
        engine = VisionOCREngine(llm, "Text Recognition:")
        path = self._sample()
        lines = engine.extract_lines(path)
        self.assertEqual(llm.prompts, ["Text Recognition:"])
        self.assertEqual(len(llm.image_sizes[0]), 1)
        self.assertTrue(all(l["confidence"] is None and l["page"] == 0 for l in lines))
        self.assertEqual(engine.group_lines(lines)[1], "Идентификационный номер (VIN) | XTA217030G0123456")

    def test_empty_answer_means_no_text(self):
        engine = VisionOCREngine(FakeVisionLLM("  \n"), "p")
        self.assertEqual(engine.extract_lines(self._sample()), [])

    def test_unreadable_image_raises_ocr_error(self):
        from core import OCRError
        bad = self.tmp_file(b"not an image")
        with self.assertRaises(OCRError):
            VisionOCREngine(FakeVisionLLM("x"), "p").extract_lines(bad)

    def test_confidence_without_ocr_scores_uses_only_field_fill(self):
        lines = [{"text": "x", "confidence": None, "bounding_box": [0, 0, 0, 0], "page": 0}]
        score = compute_confidence_score(lines, {"vin": ALLOWED_VIN, "vehicle_model": "A", "color": None})
        self.assertAlmostEqual(score, (1.0 + 2 / 3) / 2, places=3)
        self.assertEqual(compute_confidence_score([], {"vin": ALLOWED_VIN}), 0.0)

    @staticmethod
    def tmp_file(data):
        path = tmp_dir() / "f.jpg"
        path.write_bytes(data)
        return str(path)

    def _sample(self):
        return self.tmp_file(scan_bytes())


class EngineSelectionTest(unittest.TestCase):
    def test_default_engine_is_paddle(self):
        self.assertEqual(Settings().ocr_engine, "paddle")

    def test_unknown_engine_is_an_explicit_error(self):
        with self.assertRaises(ValueError) as ctx:
            Settings(ocr_engine="tesseract")
        self.assertIn("ANALITDOC_OCR_ENGINE", str(ctx.exception))

    def test_env_switches_to_vision(self):
        import os
        from unittest import mock
        env = {"ANALITDOC_OCR_ENGINE": " Vision ", "ANALITDOC_VISION_OCR_MODEL": "deepseek-ocr",
               "ANALITDOC_VISION_OCR_PROMPT": "Free OCR.", "ANALITDOC_VISION_OCR_MAX_TOKENS": "4096"}
        with mock.patch.dict(os.environ, env):
            settings = Settings.from_env()
        self.assertEqual((settings.ocr_engine, settings.vision_ocr_model, settings.vision_ocr_prompt,
                          settings.vision_ocr_max_output_tokens), ("vision", "deepseek-ocr", "Free OCR.", 4096))

    def test_vision_engine_is_built_and_reported_in_health(self):
        settings = Settings(storage_dir=tmp_dir() / "s", ocr_engine="vision", vision_ocr_model="glm-ocr",
                            ollama_host="http://127.0.0.1:1")
        services = build_services(settings, llm=FakeLLM())
        self.addCleanup(services.close)
        self.assertEqual(services.vision_llm.chat_model, "glm-ocr")
        self.assertEqual(services.vision_llm.max_output_tokens, settings.vision_ocr_max_output_tokens)
        engine = services.recognition._ocr_factory()
        self.assertIsInstance(engine, VisionOCREngine)
        self.assertEqual(engine.prompt, settings.vision_ocr_prompt)

        # Ollama в тестах недоступна, поэтому проверка модели vision сообщает явную ошибку
        ocr = services.health.report()["components"]["ocr"]
        self.assertEqual((ocr["engine"], ocr["status"]), ("vision", "error"))

        services.health.vision_llm = FakeVisionLLM(models=["glm-ocr:latest"])
        ocr = services.health.report()["components"]["ocr"]
        self.assertEqual((ocr["status"], ocr["model"]["available"]), ("ok", True))

        services.health.vision_llm = FakeVisionLLM(models=["other"])
        ocr = services.health.report()["components"]["ocr"]
        self.assertEqual((ocr["status"], ocr["model"]["hint"]), ("error", "ollama pull glm-ocr"))

    def test_unreachable_ollama_is_llm_unavailable_error(self):
        from core import LLMUnavailableError, OllamaLLM
        llm = OllamaLLM("http://127.0.0.1:1", "m", "e", timeout_sec=2)
        for call in (llm.list_models, lambda: llm.chat_text(prompt="x"), lambda: llm.embed("x")):
            with self.assertRaises(LLMUnavailableError):
                call()

    def test_paddle_engine_has_no_vision_model_in_health(self):
        client, services, _ = make_client(tmp_dir())
        self.addCleanup(services.close)
        ocr = client.get("/api/health").json()["components"]["ocr"]
        self.assertEqual(ocr["engine"], "paddle")
        self.assertNotIn("model", ocr)


if __name__ == "__main__":
    unittest.main()
