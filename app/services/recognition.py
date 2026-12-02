"""Распознавание скана (OCR + извлечение полей) с таймаутом и явным отказом при занятости.

OCR и LLM на машине без GPU работают долго. Задача выполняется в отдельном потоке.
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
from typing import Any, Callable, Dict, List, Optional

from app.errors import AppError, Busy, DependencyTimeout, UnreadableScan, from_core_error
from core import OCRUnavailableError, compute_confidence_score, detect_document_type, detect_page_side
from core.extractor import FieldExtractor

logger = logging.getLogger("RecognitionService")


@dataclass(frozen=True)
class ScanInput:
    data: bytes
    suffix: str


@dataclass(frozen=True)
class ScanInfo:
    """Сведения об одном загруженном файле."""
    pages: int            # 2, если на фото два документа рядом и они распознаны по отдельности (только PaddleOCR)
    lines: int            # число распознанных строк
    side: Optional[str]   # СТС: front | back | unknown; для других типов None


@dataclass(frozen=True)
class RecognitionResult:
    fields: Dict[str, Any]
    confidence: float
    detected_document_type: str  # тип по тексту скана: СТС | ПТС | ЭПТС | Неизвестно
    scans: List[ScanInfo]        # по одному элементу на файл, в порядке загрузки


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
        return {"status": "not_loaded", "detail": "OCR-движок загрузится при первом распознавании."}

    def _get_ocr(self):
        if self._ocr is None:
            try:
                self._ocr = self._ocr_factory()
            except OCRUnavailableError as e:
                self._ocr_error = str(e)
                raise
        return self._ocr

    def _run(self, scans: List[ScanInput], document_type: str) -> RecognitionResult:
        ocr = self._get_ocr()
        all_lines: List[Dict[str, Any]] = []
        grouped: List[str] = []
        infos: List[ScanInfo] = []
        with tempfile.TemporaryDirectory(prefix="analitdoc-") as directory:
            for number, scan in enumerate(scans, start=1):
                path = Path(directory) / f"scan{number}{scan.suffix}"
                path.write_bytes(scan.data)
                lines = ocr.extract_lines(str(path))
                rows = ocr.group_lines(lines)
                if not rows:
                    which = f"файле {number}" if len(scans) > 1 else "скане"
                    raise UnreadableScan(f"В {which} не удалось прочитать текст. Проверьте качество изображения.")
                side = detect_page_side(rows) if document_type == "СТС" else None
                infos.append(ScanInfo(pages=1 + max((l.get("page", 0) for l in lines), default=0),
                                      lines=len(lines), side=side))
                if len(scans) > 1:  # границы файлов важны: значения одной стороны не должны смешиваться с другой
                    grouped.append(f"--- Файл {number}" + (f" ({side})" if side not in (None, "unknown") else "") + " ---")
                grouped.extend(rows)
                all_lines.extend(lines)
        fields = self.extractor.extract_fields(all_lines, grouped, document_type=document_type)
        confidence = compute_confidence_score(all_lines, fields)
        fields.pop("document_type", None)
        return RecognitionResult(fields=fields, confidence=confidence,
                                 detected_document_type=detect_document_type(grouped), scans=infos)

    def _release(self, _future) -> None:
        with self._state_lock:
            self._in_flight -= 1

    def recognize(self, scans: List[ScanInput], document_type: str) -> RecognitionResult:
        with self._state_lock:
            if self._in_flight:
                raise Busy("Сервер ещё обрабатывает предыдущий скан. Повторите запрос позже.")
            self._in_flight += 1
        try:
            future = self._executor.submit(self._run, scans, document_type)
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
