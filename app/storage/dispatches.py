"""Журнал отправок ТС на маршруты. Сам рейс живёт во внешней системе; здесь хранится только факт отправки."""
import sqlite3
import uuid
from dataclasses import dataclass
from datetime import datetime
from typing import List, Optional

from .database import Database


class DispatchConflictError(Exception):
    """Отправка на этот маршрут уже выполнена или выполняется."""


@dataclass(frozen=True)
class DispatchRecord:
    id: str
    vin: str
    route_id: str
    status: str  # pending | sent | failed
    external_dispatch_id: Optional[str]
    error: Optional[str]
    created_at: str
    updated_at: str


class DispatchRepository:
    def __init__(self, db: Database):
        self.db = db

    def reserve(self, vin: str, route_id: str, now: datetime) -> str:
        """Резервирует отправку (статус pending). Уникальный индекс не даёт отправить повторно."""
        dispatch_id = f"disp_{uuid.uuid4().hex[:12]}"
        stamp = now.isoformat()
        try:
            with self.db.transaction() as conn:
                conn.execute(
                    "INSERT INTO dispatches (id, vin, route_id, status, created_at, updated_at) "
                    "VALUES (?, ?, ?, 'pending', ?, ?)",
                    (dispatch_id, vin, route_id, stamp, stamp),
                )
        except sqlite3.IntegrityError as e:
            raise DispatchConflictError(f"ТС {vin} уже отправлено на маршрут {route_id}.") from e
        return dispatch_id

    def mark_sent(self, dispatch_id: str, external_id: str, now: datetime) -> None:
        with self.db.transaction() as conn:
            conn.execute(
                "UPDATE dispatches SET status = 'sent', external_dispatch_id = ?, updated_at = ? WHERE id = ?",
                (external_id, now.isoformat(), dispatch_id),
            )

    def mark_failed(self, dispatch_id: str, error: str, now: datetime) -> None:
        with self.db.transaction() as conn:
            conn.execute(
                "UPDATE dispatches SET status = 'failed', error = ?, updated_at = ? WHERE id = ?",
                (error, now.isoformat(), dispatch_id),
            )

    def list_for_vin(self, vin: str) -> List[DispatchRecord]:
        rows = self.db.query("SELECT * FROM dispatches WHERE vin = ? ORDER BY created_at", (vin,))
        return [self._to_record(r) for r in rows]

    def active_route_ids(self, vin: str) -> set:
        rows = self.db.query(
            "SELECT route_id FROM dispatches WHERE vin = ? AND status IN ('pending', 'sent')", (vin,)
        )
        return {r["route_id"] for r in rows}

    @staticmethod
    def _to_record(row) -> DispatchRecord:
        return DispatchRecord(
            id=row["id"], vin=row["vin"], route_id=row["route_id"], status=row["status"],
            external_dispatch_id=row["external_dispatch_id"], error=row["error"],
            created_at=row["created_at"], updated_at=row["updated_at"],
        )
