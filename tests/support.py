"""Общие заглушки для тестов: OCR, LLM и часы. Реальные Paddle и Ollama в тестах не нужны."""
import hashlib
import tempfile
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app
from core import OCREngine

ROOT = Path(__file__).resolve().parent.parent
SAMPLE_JPG = ROOT / "test_data" / "sample.jpg"
ALLOWED_VIN = "XTA217030G0123456"
ON_TIME_VIN = "XTA217030G0123457"
DELAYED_VIN = "X96C41R13LEH00006"
DENIED_VIN = "Z8T4C1FS0N1234567"
UNKNOWN_VIN = "XTA217030G0000000"


class FakeClock:
    def __init__(self, start=None):
        self.now = start or datetime(2026, 12, 2, 9, 0, tzinfo=timezone.utc)

    def __call__(self):
        return self.now

    def advance(self, seconds: float):
        self.now = self.now + timedelta(seconds=seconds)


class FakeOCR:
    """files_lines — строки для 1-го, 2-го… вызова extract_lines (по файлам); иначе всегда lines."""

    def __init__(self, lines=None, delay_sec: float = 0.0, files_lines=None):
        self.lines = lines if lines is not None else []
        self.files_lines = files_lines
        self.delay_sec = delay_sec
        self.calls = 0
        self.group_lines = OCREngine.group_lines

    def extract_lines(self, path):
        if self.delay_sec:
            time.sleep(self.delay_sec)
        self.calls += 1
        if self.files_lines is not None:
            return list(self.files_lines[self.calls - 1])
        return list(self.lines)


class FakeLLM:
    chat_model = "qwen2.5:3b"
    embedding_model = "bge-m3"
    host = "http://fake-ollama"

    def __init__(self, chat_result=None, embed_error=None, models=None):
        self.chat_result = chat_result or {}
        self.embed_error = embed_error
        self.models = models if models is not None else ["qwen2.5:3b", "bge-m3:latest"]
        self.chat_calls = 0

    def chat_json(self, *, system, user, schema):
        self.chat_calls += 1
        return dict(self.chat_result)

    def embed(self, text):
        if self.embed_error is not None:
            raise self.embed_error
        vec = np.zeros(64, dtype=np.float32)
        for token in text.casefold().replace(":", " ").replace(".", " ").split():
            vec[int(hashlib.md5(token.encode()).hexdigest()[:8], 16) % 64] += 1.0
        return vec.tolist()

    def list_models(self):
        return list(self.models)


STS_LINES = [
    {"text": "СТС Свидетельство о регистрации ТС", "confidence": 0.98, "bounding_box": [0, 0, 300, 20]},
    {"text": "VIN", "confidence": 0.97, "bounding_box": [0, 30, 60, 50]},
    {"text": ALLOWED_VIN, "confidence": 0.97, "bounding_box": [100, 30, 300, 50]},
]

STS_FIELDS = {
    "vin": ALLOWED_VIN,
    "vehicle_model": "LADA PRIORA",
    "vehicle_type": "Легковой",
    "plate_number": "А123ВС777",
    "owner_name": "Иванов Иван Иванович",
}


def make_client(tmp: Path, *, llm=None, ocr=None, clock=None, **settings_overrides):
    """Создаёт TestClient с временным хранилищем. Возвращает (client, services, clock)."""
    clock = clock or FakeClock()
    settings = Settings(storage_dir=tmp / "storage", **settings_overrides)
    app = create_app(
        settings,
        llm=llm or FakeLLM(STS_FIELDS),
        ocr_factory=lambda: ocr or FakeOCR(STS_LINES),
        clock=clock,
    )
    client = TestClient(app)
    services = app.state.services
    return client, services, clock


def tmp_dir():
    return Path(tempfile.mkdtemp(prefix="analitdoc-test-"))


def scan_bytes() -> bytes:
    return SAMPLE_JPG.read_bytes()


def second_scan_bytes() -> bytes:
    """Другое изображение (отражённый sample.jpg): для тестов с двумя файлами."""
    import cv2
    ok, encoded = cv2.imencode(".jpg", cv2.flip(cv2.imread(str(SAMPLE_JPG)), 1))
    assert ok
    return encoded.tobytes()


STS_BACK_LINES = [
    {"text": "Собственник (владелец)", "confidence": 0.95, "bounding_box": [0, 0, 300, 20]},
    {"text": "Иванов Иван Иванович", "confidence": 0.95, "bounding_box": [0, 30, 300, 50]},
    {"text": "Особые отметки", "confidence": 0.95, "bounding_box": [0, 60, 300, 80]},
]
