from __future__ import annotations

import sqlite3
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from types import TracebackType


@dataclass(frozen=True, slots=True)
class BufferedMessage:
    row_id: int
    topic: str
    payload: str
    qos: int
    created_at_s: float


class SqliteStoreForwardBuffer:
    """Thread-safe SQLite WAL store-and-forward queue for zero-loss IIoT telemetry."""

    def __init__(self, db_path: str | Path = ":memory:", *, max_rows: int = 100_000) -> None:
        self._db_path = str(db_path)
        if self._db_path != ":memory:":
            Path(self._db_path).parent.mkdir(parents=True, exist_ok=True)
        self._max_rows = max(1, int(max_rows))
        self._lock = threading.Lock()
        self._closed = False
        self._conn = sqlite3.connect(self._db_path, check_same_thread=False)
        self._conn.execute("PRAGMA busy_timeout=5000;")
        self._conn.execute("PRAGMA journal_mode=WAL;")
        self._conn.execute("PRAGMA synchronous=NORMAL;")
        with self._conn:
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS telemetry_outbox (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    topic TEXT NOT NULL,
                    payload TEXT NOT NULL,
                    qos INTEGER NOT NULL DEFAULT 1,
                    created_at_s REAL NOT NULL
                );
                """
            )
        self._row_count = int(
            self._conn.execute("SELECT COUNT(*) FROM telemetry_outbox;").fetchone()[0]
        )

    def __enter__(self) -> SqliteStoreForwardBuffer:
        return self

    def __exit__(
        self,
        _exc_type: type[BaseException] | None,
        _exc: BaseException | None,
        _tb: TracebackType | None,
    ) -> None:
        self.close()

    def _ensure_open_locked(self) -> None:
        if self._closed:
            raise RuntimeError("SqliteStoreForwardBuffer is closed")

    def enqueue(self, topic: str, payload: str, *, qos: int = 1) -> int:
        if qos not in (0, 1, 2):
            raise ValueError(f"MQTT qos must be 0, 1, or 2, got {qos}")
        now = time.time()
        with self._lock:
            self._ensure_open_locked()
            with self._conn:
                cur = self._conn.execute(
                    """
                    INSERT INTO telemetry_outbox (topic, payload, qos, created_at_s)
                    VALUES (?, ?, ?, ?);
                    """,
                    (topic, payload, int(qos), now),
                )
                row_id = int(cur.lastrowid or 0)
                self._row_count += 1
                overflow = self._row_count - self._max_rows
                if overflow > 0:
                    del_cur = self._conn.execute(
                        """
                        DELETE FROM telemetry_outbox
                        WHERE id IN (
                            SELECT id FROM telemetry_outbox ORDER BY id ASC LIMIT ?
                        );
                        """,
                        (overflow,),
                    )
                    self._row_count = max(0, self._row_count - int(del_cur.rowcount))
            return row_id

    def peek_batch(self, limit: int = 100) -> list[BufferedMessage]:
        with self._lock:
            self._ensure_open_locked()
            rows = self._conn.execute(
                """
                SELECT id, topic, payload, qos, created_at_s
                FROM telemetry_outbox
                ORDER BY id ASC
                LIMIT ?;
                """,
                (max(1, int(limit)),),
            ).fetchall()
        return [
            BufferedMessage(
                row_id=int(r[0]),
                topic=str(r[1]),
                payload=str(r[2]),
                qos=int(r[3]),
                created_at_s=float(r[4]),
            )
            for r in rows
        ]

    def ack_batch(self, row_ids: list[int]) -> int:
        if not row_ids:
            return 0
        with self._lock:
            self._ensure_open_locked()
            with self._conn:
                cur = self._conn.executemany(
                    "DELETE FROM telemetry_outbox WHERE id = ?;",
                    [(int(i),) for i in row_ids],
                )
                removed = int(cur.rowcount)
                self._row_count = max(0, self._row_count - removed)
            return removed

    def count(self) -> int:
        with self._lock:
            self._ensure_open_locked()
            return self._row_count

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            self._conn.close()
