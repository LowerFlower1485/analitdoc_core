"""Сценарии работы с документами: распознавание черновика, подтверждение и сохранение, получение."""
import hashlib
import logging
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from pydantic import ValidationError

from app.errors import (
    Conflict, DependencyUnavailable, NotFound, PayloadTooLarge, UnsupportedFormat, ValidationFailed, from_core_error,
)
from app.services.recognition import RecognitionService, ScanInput
from app.services.vehicle_info import public_document
from app.storage.documents import DocumentRepository, DuplicateScanError, StoredDocument
from core import DOCUMENT_SCHEMAS, LLMError, OllamaLLM, is_valid_vin

logger = logging.getLogger("DocumentService")


def detect_suffix(data: bytes) -> str:
    if data.startswith(b"\xff\xd8\xff"):
        return ".jpg"
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return ".png"
    raise UnsupportedFormat("Загрузите изображение в формате JPG или PNG.")


# Сколько файлов принимает recognize для каждого типа (по умолчанию — один). СТС: лицевая сторона и оборот.
MAX_SCANS = {"СТС": 2}


def scans_hash(hashes: List[str]) -> str:
    """Хеш набора файлов для дедупликации. Один файл — его собственный sha256; несколько — не зависит от порядка."""
    if len(hashes) == 1:
        return hashes[0]
    return hashlib.sha256("\n".join(sorted(hashes)).encode()).hexdigest()


def build_search_text(doc_id: str, document_type: str, fields: Dict[str, Any]) -> str:
    parts = [f"Документ {document_type} {doc_id}"]
    for key, value in fields.items():
        if value not in (None, "", []):
            parts.append(f"{key}: {value}")
    return ". ".join(parts)


class DocumentService:
    def __init__(self, repo: DocumentRepository, recognition: RecognitionService,
                 embedder: Optional[OllamaLLM], *, max_upload_bytes: int, clock=None):
        self.repo = repo
        self.recognition = recognition
        self.embedder = embedder
        self.max_upload_bytes = max_upload_bytes
        self.clock = clock or (lambda: datetime.now(timezone.utc))

    @staticmethod
    def check_files_count(document_type: str, count: int) -> None:
        limit = MAX_SCANS.get(document_type, 1)
        if count < 1:
            raise ValidationFailed("Загрузите файл скана.")
        if count > limit:
            raise ValidationFailed(
                f"Для типа {document_type} можно загрузить не больше {limit} файл(ов), получено {count}.",
                details={"max_files": limit, "received": count})

    def recognize(self, files: List[Tuple[str, bytes]], document_type: str) -> Dict[str, Any]:
        """files — список (имя файла, содержимое) в порядке загрузки."""
        self.check_files_count(document_type, len(files))
        hashes = [hashlib.sha256(data).hexdigest() for _, data in files]
        if len(set(hashes)) != len(hashes):
            raise ValidationFailed("Загружен один и тот же файл несколько раз. Загрузите разные стороны документа.")
        scans = []
        for name, data in files:
            if len(data) > self.max_upload_bytes:
                raise PayloadTooLarge(
                    f"Размер файла {name} должен быть не больше {self.max_upload_bytes // (1024 * 1024)} МБ.")
            scans.append(ScanInput(data, detect_suffix(data)))
        result = self.recognition.recognize(scans, document_type)
        warnings = []
        if result.detected_document_type not in ("Неизвестно", document_type):
            warnings.append(f"Скан похож на {result.detected_document_type}, а выбран тип {document_type}. "
                            "Поля могут быть заполнены неверно.")
        sides = [info.side for info in result.scans]
        if len(sides) == 2 and sides[0] == sides[1] and sides[0] in ("front", "back"):
            warnings.append("Оба файла похожи на одну и ту же сторону документа: "
                            "проверьте, что загружены лицевая сторона и оборот.")
        if document_type == "СТС" and len(files) == 1 and result.scans[0].pages == 1:
            warnings.append("Загружен один файл СТС: поля с другой стороны документа останутся пустыми.")
        return {
            "document_type": document_type,
            "detected_document_type": result.detected_document_type,
            "files": [{"index": i, "filename": name, "side": info.side, "pages": info.pages, "lines": info.lines}
                      for i, ((name, _), info) in enumerate(zip(files, result.scans))],
            "warnings": warnings,
            "fields": result.fields,
            "field_schema": DOCUMENT_SCHEMAS[document_type].model_json_schema()["properties"],
            "confidence_score": result.confidence,
            "scan_sha256": scans_hash(hashes),
        }

    @staticmethod
    def _clean_strings(raw_fields: Dict[str, Any]) -> Dict[str, Any]:
        """Обрезает пробелы по краям; пустая строка становится null."""
        cleaned = {}
        for key, value in raw_fields.items():
            if isinstance(value, str):
                value = value.strip() or None
            cleaned[key] = value
        return cleaned

    def _validate(self, document_type: str, raw_fields: Dict[str, Any]):
        schema = DOCUMENT_SCHEMAS[document_type]
        raw_fields = self._clean_strings(raw_fields)
        extra = raw_fields.keys() - schema.model_fields.keys()
        if extra:
            raise ValidationFailed("Лишние поля для выбранного документа: " + ", ".join(sorted(extra)),
                                   details={"unknown_fields": sorted(extra)})
        try:
            model = schema.model_validate(raw_fields, strict=True)
        except ValidationError as e:
            names = sorted({str(err["loc"][0]) for err in e.errors() if err["loc"]})
            labels = [schema.model_fields[n].description for n in names if n in schema.model_fields]
            raise ValidationFailed("Проверьте значения полей: " + ", ".join(labels),
                                   details={"fields": names}) from e
        if not model.vin:
            raise ValidationFailed("VIN обязателен: по нему ТС находится в системе.", details={"fields": ["vin"]})
        if not is_valid_vin(model.vin):
            raise ValidationFailed(
                "Проверьте VIN: 17 латинских букв и цифр, без I, O и Q.", details={"fields": ["vin"]})
        return model

    def _embed(self, text: str, *, required: bool = False) -> Tuple[Optional[np.ndarray], Optional[str], str]:
        """Возвращает (вектор, модель, статус). При обязательной индексации ошибка прерывает сохранение."""
        if self.embedder is None:
            if required:
                raise DependencyUnavailable("Модель эмбеддингов не настроена.")
            return None, None, "disabled"
        try:
            vector = self.embedder.embed(text)
        except LLMError as e:
            if required:
                raise from_core_error(e) from e
            logger.warning(f"Документ сохранён без эмбеддинга: {e}")
            return None, None, f"skipped: {e}"
        return np.asarray(vector, dtype=np.float32), self.embedder.embedding_model, "ok"

    def confirm(self, document_type: str, raw_fields: Dict[str, Any],
                scan_sha256: Optional[str], confidence_score: Optional[float], *,
                require_embedding: bool = False) -> Dict[str, Any]:
        model = self._validate(document_type, raw_fields)
        fields = model.model_dump(mode="json")
        doc_id = f"doc_{uuid.uuid4().hex[:10]}"
        search_text = build_search_text(doc_id, document_type, fields)
        embedding, embedding_model, semantic_status = self._embed(search_text, required=require_embedding)
        doc = StoredDocument(
            id=doc_id,
            document_type=document_type,
            vin=model.vin,
            plate_number=fields.get("plate_number"),
            owner_name=fields.get("owner_name"),
            vehicle_model=fields.get("vehicle_model"),
            fields=fields,
            scan_sha256=scan_sha256,
            confidence_score=confidence_score,
            search_text=search_text,
            created_at=self.clock().isoformat(),
            embedding=embedding,
            embedding_model=embedding_model,
        )
        try:
            self.repo.insert(doc)
        except DuplicateScanError as e:
            raise Conflict(f"Этот скан уже сохранён (документ {e.existing_id}).",
                           details={"existing_document_id": e.existing_id}) from e
        logger.info(f"Сохранён документ {doc_id} ({document_type}, VIN {doc.vin}).")
        return {"document": public_document(doc), "indexing": {"semantic": semantic_status}}

    def get(self, doc_id: str) -> Dict[str, Any]:
        doc = self.repo.get(doc_id)
        if doc is None:
            raise NotFound(f"Документ {doc_id} не найден.")
        return public_document(doc)
