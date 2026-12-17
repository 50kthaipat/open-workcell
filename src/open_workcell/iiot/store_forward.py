from __future__ import annotations

import sqlite3
import threading
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import paho.mqtt.client as mqtt

from open_workcell.core.models import LineTelemetry


@dataclass(frozen=True)
class BufferedTelemetry:
    id: int
    topic: str
    telemetry: LineTelemetry


@dataclass(frozen=True)
class PublishResult:
    published: bool
    buffered: bool
    flushed_count: int = 0


class TelemetryTransport(Protocol):
    """Transport boundary for publishing serialized IIoT telemetry payloads."""

    def connect(self) -> None: ...

    def disconnect(self) -> None: ...

    def publish(self, topic: str, payload: str, qos: int = 1) -> None: ...


class PahoMqttTransport:
    """MQTT v2 transport adapter backed by paho-mqtt."""

    def __init__(
        self,
        host: str = "localhost",
        port: int = 1883,
        client_id: str = "",
        keepalive: int = 60,
        publish_timeout_s: float = 5.0,
    ) -> None:
        self._host = host
        self._port = port
        self._keepalive = keepalive
        self._publish_timeout_s = publish_timeout_s
        self._client = mqtt.Client(
            callback_api_version=mqtt.CallbackAPIVersion.VERSION2,
            client_id=client_id,
        )

    def connect(self) -> None:
        self._client.connect(self._host, self._port, keepalive=self._keepalive)
        self._client.loop_start()

    def disconnect(self) -> None:
        self._client.loop_stop()
        self._client.disconnect()

    def publish(self, topic: str, payload: str, qos: int = 1) -> None:
        if not self._client.is_connected():
            raise ConnectionError("MQTT client is not connected")

        try:
            info = self._client.publish(topic, payload, qos=qos)
            if info.rc != mqtt.MQTT_ERR_SUCCESS:
                raise ConnectionError(f"MQTT publish failed with code {info.rc}")
            info.wait_for_publish(timeout=self._publish_timeout_s)
        except (RuntimeError, ValueError) as exc:
            raise ConnectionError("MQTT publish failed") from exc

        if not info.is_published():
            raise ConnectionError("MQTT publish timed out before acknowledgment")


class SqliteTelemetryBuffer:
    """Persistent FIFO SQLite buffer for telemetry records during broker outages."""

    def __init__(self, db_path: str | Path) -> None:
        self._db_path = str(db_path)
        self._lock = threading.RLock()
        if self._db_path != ":memory:" and not self._db_path.startswith("file:"):
            Path(self._db_path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self._db_path, check_same_thread=False)
        with self._lock:
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS telemetry_buffer (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    topic TEXT NOT NULL,
                    payload TEXT NOT NULL
                )
                """
            )
            self._conn.commit()

    def enqueue(self, telemetry: LineTelemetry, topic: str = "open_workcell/telemetry") -> int:
        payload = telemetry.model_dump_json()
        with self._lock:
            cursor = self._conn.execute(
                "INSERT INTO telemetry_buffer (topic, payload) VALUES (?, ?)",
                (topic, payload),
            )
            self._conn.commit()
            return int(cursor.lastrowid)

    def peek_batch(self, limit: int = 50) -> list[BufferedTelemetry]:
        if limit < 0:
            raise ValueError("limit must be non-negative")
        if limit == 0:
            return []
        with self._lock:
            rows = self._conn.execute(
                "SELECT id, topic, payload FROM telemetry_buffer ORDER BY id ASC LIMIT ?",
                (limit,),
            ).fetchall()
        return [
            BufferedTelemetry(
                id=row_id,
                topic=topic,
                telemetry=LineTelemetry.model_validate_json(payload),
            )
            for row_id, topic, payload in rows
        ]

    def ack_batch(self, record_ids: Sequence[int]) -> int:
        if not record_ids:
            return 0
        placeholders = ",".join("?" for _ in record_ids)
        with self._lock:
            cursor = self._conn.execute(
                f"DELETE FROM telemetry_buffer WHERE id IN ({placeholders})",
                tuple(record_ids),
            )
            self._conn.commit()
            return cursor.rowcount

    def pending_count(self) -> int:
        with self._lock:
            row = self._conn.execute("SELECT COUNT(*) FROM telemetry_buffer").fetchone()
            return int(row[0]) if row is not None else 0

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def __enter__(self) -> SqliteTelemetryBuffer:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


class EdgeGateway:
    """Publishes telemetry live or spools to SQLite for FIFO replay on reconnect."""

    def __init__(
        self,
        transport: TelemetryTransport,
        buffer: SqliteTelemetryBuffer,
        topic: str = "open_workcell/telemetry",
        qos: int = 1,
        batch_size: int = 50,
    ) -> None:
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        self._transport = transport
        self._buffer = buffer
        self._topic = topic
        self._qos = qos
        self._batch_size = batch_size

    def connect(self) -> int:
        self._transport.connect()
        return self.flush()

    def disconnect(self) -> None:
        self._transport.disconnect()

    def flush(self) -> int:
        flushed = 0
        while True:
            batch = self._buffer.peek_batch(self._batch_size)
            if not batch:
                return flushed

            acked_ids: list[int] = []
            try:
                for record in batch:
                    self._transport.publish(
                        record.topic,
                        record.telemetry.model_dump_json(),
                        qos=self._qos,
                    )
                    acked_ids.append(record.id)
            except (ConnectionError, OSError):
                if acked_ids:
                    self._buffer.ack_batch(acked_ids)
                    flushed += len(acked_ids)
                return flushed

            self._buffer.ack_batch(acked_ids)
            flushed += len(acked_ids)

    def publish(self, telemetry: LineTelemetry, topic: str | None = None) -> PublishResult:
        target_topic = topic or self._topic
        # Drain older buffered records before sending new telemetry to preserve FIFO order.
        flushed = self.flush() if self._buffer.pending_count() > 0 else 0
        if self._buffer.pending_count() > 0:
            self._buffer.enqueue(telemetry, topic=target_topic)
            return PublishResult(published=False, buffered=True, flushed_count=flushed)

        try:
            self._transport.publish(
                target_topic,
                telemetry.model_dump_json(),
                qos=self._qos,
            )
        except (ConnectionError, OSError):
            self._buffer.enqueue(telemetry, topic=target_topic)
            return PublishResult(published=False, buffered=True, flushed_count=flushed)

        return PublishResult(published=True, buffered=False, flushed_count=flushed)
