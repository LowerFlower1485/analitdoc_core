"""Сценарии работы с документами: распознавание черновика, подтверждение и сохранение, получение."""
import hashlib
import logging
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, Optional, Tuple

import numpy as np
from pydantic import ValidationError

from app.errors import Conflict, NotFound, PayloadTooLarge, UnsupportedFormat, ValidationFailed
from app.services.recognition import RecognitionService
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

    def recognize(self, data: bytes, document_type: str) -> Dict[str, Any]:
        if len(data) > self.max_upload_bytes:
            raise PayloadTooLarge(f"Размер скана должен быть не больше {self.max_upload_bytes // (1024 * 1024)} МБ.")
        suffix = detect_suffix(data)
        result = self.recognition.recognize(data, suffix, document_type)
        warnings = []
        if result.detected_document_type not in ("Неизвестно", document_type):
            warnings.append(f"Скан похож на {result.detected_document_type}, а выбран тип {document_type}. "
                            "Поля могут быть заполнены неверно.")
        return {
            "document_type": document_type,
            "detected_document_type": result.detected_document_type,
            "pages": result.pages,
            "warnings": warnings,
            "fields": result.fields,
            "field_schema": DOCUMENT_SCHEMAS[document_type].model_json_schema()["properties"],
            "confidence_score": result.confidence,
            "scan_sha256": hashlib.sha256(data).hexdigest(),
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

    def _embed(self, text: str) -> Tuple[Optional[np.ndarray], Optional[str], str]:
        """Возвращает (вектор, модель, статус). Недоступность эмбеддингов не блокирует сохранение, но явно сообщается."""
        if self.embedder is None:
            return None, None, "disabled"
        try:
            vector = self.embedder.embed(text)
        except LLMError as e:
            logger.warning(f"Документ сохранён без эмбеддинга: {e}")
            return None, None, f"skipped: {e}"
        return np.asarray(vector, dtype=np.float32), self.embedder.embedding_model, "ok"

    def confirm(self, document_type: str, raw_fields: Dict[str, Any],
                scan_sha256: Optional[str], confidence_score: Optional[float]) -> Dict[str, Any]:
        model = self._validate(document_type, raw_fields)
        fields = model.model_dump(mode="json")
        doc_id = f"doc_{uuid.uuid4().hex[:10]}"
        search_text = build_search_text(doc_id, document_type, fields)
        embedding, embedding_model, semantic_status = self._embed(search_text)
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
