"""Распознавание скана (OCR + извлечение полей) с таймаутом и явным отказом при занятости.

PaddleOCR и LLM на машине без GPU работают долго. Задача выполняется в отдельном потоке.
Если она не уложилась в таймаут, клиент получает 504, а сама задача продолжает работать.
Пока она не завершится, новые распознавания отклоняются с 503 (очередь не копится).
"""
import logging
import tempfile
import threading
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeout
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Optional

from app.errors import AppError, Busy, DependencyTimeout, UnreadableScan, from_core_error
from core import OCRUnavailableError, compute_confidence_score, detect_document_type
from core.extractor import FieldExtractor

logger = logging.getLogger("RecognitionService")


@dataclass(frozen=True)
class RecognitionResult:
    fields: Dict[str, Any]
    confidence: float
    lines_count: int
    detected_document_type: str  # тип по тексту скана: СТС | ПТС | ЭПТС | Неизвестно
    pages: int = 1               # 2, если на фото два документа рядом и они распознаны по отдельности


class RecognitionService:
    def __init__(self, extractor: FieldExtractor, ocr_factory: Callable[[], Any], timeout_sec: float):
        self.extractor = extractor
        self.timeout_sec = timeout_sec
        self._ocr_factory = ocr_factory
        self._ocr: Optional[Any] = None
        self._ocr_error: Optional[str] = None
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="recognition")
        self._in_flight = 0
        self._state_lock = threading.Lock()

    def ocr_status(self) -> Dict[str, str]:
        if self._ocr is not None:
            return {"status": "ready"}
        if self._ocr_error is not None:
            return {"status": "unavailable", "detail": self._ocr_error}
        return {"status": "not_loaded", "detail": "PaddleOCR загрузится при первом распознавании."}

    def _get_ocr(self):
        if self._ocr is None:
            try:
                self._ocr = self._ocr_factory()
            except OCRUnavailableError as e:
                self._ocr_error = str(e)
                raise
        return self._ocr

    def _run(self, image_bytes: bytes, suffix: str, document_type: str) -> RecognitionResult:
        ocr = self._get_ocr()
        with tempfile.TemporaryDirectory(prefix="analitdoc-") as directory:
            path = Path(directory) / f"scan{suffix}"
            path.write_bytes(image_bytes)
            lines = ocr.extract_lines(str(path))
        grouped = ocr.group_lines(lines)
        if not grouped:
            raise UnreadableScan("На скане не удалось прочитать текст. Проверьте качество изображения.")
        fields = self.extractor.extract_fields(lines, grouped, document_type=document_type)
        confidence = compute_confidence_score(lines, fields)
        fields.pop("document_type", None)
        return RecognitionResult(fields=fields, confidence=confidence, lines_count=len(lines),
                                 detected_document_type=detect_document_type(grouped),
                                 pages=1 + max((l.get("page", 0) for l in lines), default=0))

    def _release(self, _future) -> None:
        with self._state_lock:
            self._in_flight -= 1

    def recognize(self, image_bytes: bytes, suffix: str, document_type: str) -> RecognitionResult:
        with self._state_lock:
            if self._in_flight:
                raise Busy("Сервер ещё обрабатывает предыдущий скан. Повторите запрос позже.")
            self._in_flight += 1
        try:
            future = self._executor.submit(self._run, image_bytes, suffix, document_type)
        except BaseException:
            self._release(None)
            raise
        future.add_done_callback(self._release)

        try:
            return future.result(timeout=self.timeout_sec)
        except FutureTimeout as e:
            raise DependencyTimeout(
                f"Распознавание не завершилось за {self.timeout_sec:.0f} с. "
                "Задача ещё выполняется; новые скан-запросы будут отклоняться до её окончания."
            ) from e
        except AppError:
            raise
        except Exception as e:
            logger.error(f"Ошибка распознавания: {e}")
            raise from_core_error(e) from e
