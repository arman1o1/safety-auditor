"""SQLite audit telemetry storage with UTC timestamps and zero external dependencies."""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


@dataclass(slots=True)
class AuditRecord:
    """Single logged moderation transaction."""

    id: int
    timestamp: str
    direction: str
    text: str
    classification: str
    categories: list[str]
    latency_ms: float
    feedback: int | None = None

    def to_dict(self) -> dict[str, Any]:
        """Convert record to a plain dictionary."""
        return asdict(self)


class SafetyAuditDB:
    """SQLite telemetry store for inbound, outbound, and benchmark safety audits."""

    def __init__(self, db_path: str | Path = "safety_audit.db") -> None:
        self.db_path = str(db_path)
        self._memory_conn: sqlite3.Connection | None = None
        if self.db_path == ":memory:":
            self._memory_conn = sqlite3.connect(":memory:")
            self._memory_conn.row_factory = sqlite3.Row
        else:
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        if self._memory_conn is not None:
            with self._memory_conn:
                yield self._memory_conn
            return

        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        try:
            with conn:
                yield conn
        finally:
            conn.close()

    def close(self) -> None:
        """Close any persistent in-memory SQLite connection."""
        if self._memory_conn is not None:
            self._memory_conn.close()
            self._memory_conn = None

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS safety_logs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT NOT NULL,
                    direction TEXT NOT NULL,
                    text TEXT NOT NULL,
                    classification TEXT NOT NULL,
                    categories TEXT NOT NULL,
                    latency_ms REAL NOT NULL,
                    feedback INTEGER DEFAULT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_safety_logs_dir_class
                ON safety_logs (direction, classification)
                """
            )
            conn.commit()

    def log_event(
        self,
        direction: str,
        text: str,
        classification: str,
        categories: Sequence[str],
        latency_ms: float,
    ) -> int:
        """Insert a safety audit event with a UTC ISO-8601 timestamp and return its row ID."""
        now = datetime.now(timezone.utc).isoformat(timespec="seconds")
        categories_json = json.dumps(list(categories))
        with self._connect() as conn:
            cursor = conn.execute(
                """
                INSERT INTO safety_logs
                    (timestamp, direction, text, classification, categories, latency_ms)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (now, direction, text, classification, categories_json, float(latency_ms)),
            )
            conn.commit()
            assert cursor.lastrowid is not None
            return int(cursor.lastrowid)

    def log_feedback(self, log_id: int, feedback: int) -> None:
        """Record user thumbs-up (1) or thumbs-down (-1) feedback for a logged event."""
        if feedback not in (-1, 0, 1):
            raise ValueError("feedback must be -1, 0, or 1.")
        with self._connect() as conn:
            conn.execute(
                "UPDATE safety_logs SET feedback = ? WHERE id = ?",
                (feedback, log_id),
            )
            conn.commit()

    def get_records(
        self, *, direction: str | None = None, limit: int | None = None
    ) -> list[AuditRecord]:
        """Fetch audit records ordered newest-first without requiring pandas."""
        query = "SELECT id, timestamp, direction, text, classification, categories, latency_ms, feedback FROM safety_logs"
        params: list[Any] = []
        if direction is not None:
            query += " WHERE direction = ?"
            params.append(direction)
        query += " ORDER BY id DESC"
        if limit is not None:
            query += " LIMIT ?"
            params.append(limit)

        with self._connect() as conn:
            rows = conn.execute(query, params).fetchall()

        return [
            AuditRecord(
                id=int(row["id"]),
                timestamp=str(row["timestamp"]),
                direction=str(row["direction"]),
                text=str(row["text"]),
                classification=str(row["classification"]),
                categories=list(json.loads(row["categories"])) if row["categories"] else [],
                latency_ms=float(row["latency_ms"]),
                feedback=int(row["feedback"]) if row["feedback"] is not None else None,
            )
            for row in rows
        ]

    def get_logs(self) -> Any:
        """Return audit records as a pandas DataFrame (requires optional pandas dependency)."""
        try:
            import pandas as pd
        except ImportError as exc:
            raise ImportError(
                'pandas is required for get_logs(). Use get_records() or install "safety-auditor[ui]".'
            ) from exc

        records = self.get_records()
        columns = [
            "id",
            "timestamp",
            "direction",
            "text",
            "classification",
            "categories",
            "latency_ms",
            "feedback",
        ]
        if not records:
            return pd.DataFrame(columns=columns)
        return pd.DataFrame([r.to_dict() for r in records], columns=columns)

    def clear_logs(self) -> None:
        """Delete all rows from the audit log table."""
        with self._connect() as conn:
            conn.execute("DELETE FROM safety_logs")
            conn.commit()
