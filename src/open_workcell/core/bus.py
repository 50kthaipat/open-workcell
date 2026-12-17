from __future__ import annotations

import queue
import threading
from collections.abc import Callable
from datetime import UTC, datetime

from open_workcell.core.models import (
    ActuatorCommandFrame,
    ControlCommand,
    FaultCode,
    LineState,
    PlantSensorFrame,
    SafetyInterlockStatus,
    WorkcellSnapshot,
)

SnapshotListener = Callable[[WorkcellSnapshot], None]


class WorkcellBus:
    """Single-writer physics bus separating OT/HMI intent queues from atomic snapshots."""

    def __init__(self, max_command_queue: int = 256) -> None:
        self._cmd_queue: queue.Queue[ControlCommand] = queue.Queue(maxsize=max_command_queue)
        self._lock = threading.RLock()
        self._seq = 0
        self._latest_sensors = PlantSensorFrame(sim_time_s=0.0)
        self._latest_actuators = ActuatorCommandFrame()
        self._latest_snapshot = WorkcellSnapshot(
            seq=0,
            timestamp=datetime.now(UTC),
            state=LineState.INIT,
            fault=FaultCode.NONE,
            safety=SafetyInterlockStatus(),
            sensors=self._latest_sensors,
            actuators=self._latest_actuators,
        )
        self._listeners: list[SnapshotListener] = []

    def submit_command(self, cmd: ControlCommand) -> None:
        self._cmd_queue.put_nowait(cmd)

    def drain_commands(self, max_items: int = 64) -> list[ControlCommand]:
        drained: list[ControlCommand] = []
        for _ in range(max_items):
            try:
                drained.append(self._cmd_queue.get_nowait())
            except queue.Empty:
                break
        return drained

    def publish_sensors(self, sensors: PlantSensorFrame) -> None:
        with self._lock:
            self._latest_sensors = sensors

    def latest_sensors(self) -> PlantSensorFrame:
        with self._lock:
            return self._latest_sensors

    def publish_actuators(self, actuators: ActuatorCommandFrame) -> None:
        with self._lock:
            self._latest_actuators = actuators

    def latest_actuators(self) -> ActuatorCommandFrame:
        with self._lock:
            return self._latest_actuators

    def publish_snapshot(
        self,
        *,
        state: LineState,
        fault: FaultCode,
        safety: SafetyInterlockStatus,
        sensors: PlantSensorFrame,
        actuators: ActuatorCommandFrame,
        total_parts: int = 0,
        good_parts: int = 0,
        rejected_parts: int = 0,
        oee: float = 0.0,
        anomaly_score: float = 0.0,
        is_anomaly: bool = False,
    ) -> WorkcellSnapshot:
        with self._lock:
            self._seq += 1
            snap = WorkcellSnapshot(
                seq=self._seq,
                timestamp=datetime.now(UTC),
                state=state,
                fault=fault,
                safety=safety,
                sensors=sensors,
                actuators=actuators,
                total_parts=total_parts,
                good_parts=good_parts,
                rejected_parts=rejected_parts,
                oee=oee,
                anomaly_score=anomaly_score,
                is_anomaly=is_anomaly,
            )
            self._latest_sensors = sensors
            self._latest_actuators = actuators
            self._latest_snapshot = snap
            listeners = tuple(self._listeners)

        for listener in listeners:
            listener(snap)
        return snap

    def latest_snapshot(self) -> WorkcellSnapshot:
        with self._lock:
            return self._latest_snapshot

    def subscribe(self, listener: SnapshotListener) -> Callable[[], None]:
        with self._lock:
            self._listeners.append(listener)

        def unsubscribe() -> None:
            with self._lock:
                if listener in self._listeners:
                    self._listeners.remove(listener)

        return unsubscribe
