"""Репозиторий документов. Одна строка — один документ (ПТС, СТС или ЭПТС), документы одного ТС не перетираются."""
import json
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import numpy as np

from .database import Database


class DuplicateScanError(Exception):
    def __init__(self, existing_id: str):
        super().__init__(existing_id)
        self.existing_id = existing_id


@dataclass
class StoredDocument:
    id: str
    document_type: str
    vin: Optional[str]
    plate_number: Optional[str]
    owner_name: Optional[str]
    vehicle_model: Optional[str]
    fields: Dict[str, Any]
    scan_sha256: Optional[str]
    confidence_score: Optional[float]
    search_text: str
    created_at: str
    embedding: Optional[np.ndarray] = None
    embedding_model: Optional[str] = None


class DocumentRepository:
    def __init__(self, db: Database):
        self.db = db

    def insert(self, doc: StoredDocument) -> None:
        embedding_blob = (
            np.asarray(doc.embedding, dtype=np.float32).tobytes() if doc.embedding is not None else None
        )
        try:
            with self.db.transaction() as conn:
                conn.execute(
                    """
                    INSERT INTO documents (id, document_type, vin, plate_number, owner_name, vehicle_model,
                        fields_json, scan_sha256, confidence_score, search_text, embedding,
                        embedding_model, created_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (doc.id, doc.document_type, doc.vin, doc.plate_number, doc.owner_name,
                     doc.vehicle_model, json.dumps(doc.fields, ensure_ascii=False), doc.scan_sha256,
                     doc.confidence_score, doc.search_text, embedding_blob, doc.embedding_model,
                     doc.created_at),
                )
        except Exception as e:
            if "documents.scan_sha256" in str(e):  # SQLite пишет имя колонки, а не индекса
                existing = self.find_id_by_scan(doc.scan_sha256)
                raise DuplicateScanError(existing or "") from e
            raise

    def find_id_by_scan(self, scan_sha256: Optional[str]) -> Optional[str]:
        if not scan_sha256:
            return None
        rows = self.db.query("SELECT id FROM documents WHERE scan_sha256 = ?", (scan_sha256,))
        return rows[0]["id"] if rows else None

    def get(self, doc_id: str) -> Optional[StoredDocument]:
        rows = self.db.query("SELECT * FROM documents WHERE id = ?", (doc_id,))
        return self._to_doc(rows[0]) if rows else None

    def list_all(self) -> List[StoredDocument]:
        """Все документы. Для объёмов прототипа фильтрация выполняется в Python (см. services/search.py)."""
        return [self._to_doc(r) for r in self.db.query("SELECT * FROM documents ORDER BY created_at, id")]

    @staticmethod
    def _to_doc(row) -> StoredDocument:
        embedding = None
        if row["embedding"] is not None:
            embedding = np.frombuffer(row["embedding"], dtype=np.float32)
        return StoredDocument(
            id=row["id"],
            document_type=row["document_type"],
            vin=row["vin"],
            plate_number=row["plate_number"],
            owner_name=row["owner_name"],
            vehicle_model=row["vehicle_model"],
            fields=json.loads(row["fields_json"]),
            scan_sha256=row["scan_sha256"],
            confidence_score=row["confidence_score"],
            search_text=row["search_text"],
            created_at=row["created_at"],
            embedding=embedding,
            embedding_model=row["embedding_model"],
        )
