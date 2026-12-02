"""Подключение к SQLite и миграции по PRAGMA user_version."""
import logging
import sqlite3
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

logger = logging.getLogger("Database")

MIGRATIONS = {
    1: [
        """
        CREATE TABLE documents (
            id TEXT PRIMARY KEY,
            document_type TEXT NOT NULL CHECK (document_type IN ('ПТС', 'СТС', 'ЭПТС')),
            vin TEXT,
            plate_number TEXT,
            owner_name TEXT,
            vehicle_model TEXT,
            fields_json TEXT NOT NULL,
            scan_sha256 TEXT,
            confidence_score REAL,
            search_text TEXT NOT NULL,
            embedding BLOB,
            embedding_model TEXT,
            created_at TEXT NOT NULL
        )
        """,
        "CREATE INDEX idx_documents_vin ON documents(vin)",
        # Один и тот же файл скана нельзя сохранить дважды. Разные типы документов одного ТС — можно.
        "CREATE UNIQUE INDEX ux_documents_scan ON documents(scan_sha256) WHERE scan_sha256 IS NOT NULL",
        """
        CREATE TABLE dispatches (
            id TEXT PRIMARY KEY,
            vin TEXT NOT NULL,
            route_id TEXT NOT NULL,
            status TEXT NOT NULL CHECK (status IN ('pending', 'sent', 'failed')),
            external_dispatch_id TEXT,
            error TEXT,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        )
        """,
        # Пока отправка pending или sent, повторная отправка на тот же маршрут запрещена.
        "CREATE UNIQUE INDEX ux_dispatch_active ON dispatches(vin, route_id) "
        "WHERE status IN ('pending', 'sent')",
    ],
}


class Database:
    def __init__(self, path: Path, *, migrate: bool = True):
        self.path = path
        if migrate:
            path.parent.mkdir(parents=True, exist_ok=True)
            self._conn = sqlite3.connect(path, check_same_thread=False, timeout=10)
        else:
            self._conn = sqlite3.connect(f"{path.resolve().as_uri()}?mode=rw", uri=True,
                                         check_same_thread=False, timeout=10)
        self._conn.row_factory = sqlite3.Row
        self._lock = threading.RLock()
        try:
            self._conn.execute("PRAGMA foreign_keys = ON")
            if migrate:
                self._migrate()
            else:
                current = self._conn.execute("PRAGMA user_version").fetchone()[0]
                expected = max(MIGRATIONS)
                if current != expected:
                    raise sqlite3.DatabaseError(f"Версия схемы БД {current}, ожидается {expected}.")
        except Exception:
            self._conn.close()
            raise

    def _migrate(self) -> None:
        with self._lock:
            current = self._conn.execute("PRAGMA user_version").fetchone()[0]
            for version in sorted(MIGRATIONS):
                if version <= current:
                    continue
                logger.info(f"Миграция БД до версии {version}")
                self._conn.execute("BEGIN")
                try:
                    for statement in MIGRATIONS[version]:
                        self._conn.execute(statement)
                    self._conn.execute(f"PRAGMA user_version = {version}")
                    self._conn.execute("COMMIT")
                except Exception:
                    self._conn.execute("ROLLBACK")
                    raise

    @contextmanager
    def transaction(self) -> Iterator[sqlite3.Connection]:
        with self._lock:
            try:
                self._conn.execute("BEGIN")
                yield self._conn
                self._conn.execute("COMMIT")
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    def query(self, sql: str, params: tuple = ()) -> list[sqlite3.Row]:
        with self._lock:
            return self._conn.execute(sql, params).fetchall()

    def ping(self) -> None:
        self.query("SELECT 1")

    def close(self) -> None:
        with self._lock:
            self._conn.close()
