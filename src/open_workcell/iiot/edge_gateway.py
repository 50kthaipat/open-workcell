from __future__ import annotations

import contextlib
import json
import logging
import math
import queue
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import paho.mqtt.client as mqtt
from paho.mqtt.enums import CallbackAPIVersion

from open_workcell.core.models import (
    ControlCommand,
    FaultCode,
    LineState,
    OeeSnapshot,
    StationCommand,
    WorkcellSnapshot,
)
from open_workcell.iiot.anomaly import MotorAnomalyConfig, MotorAnomalyDetector, MotorAnomalyResult
from open_workcell.iiot.oee import OeeCalculator, OeeConfig
from open_workcell.iiot.store_forward import SqliteStoreForwardBuffer
from open_workcell.plc.runtime import PlcRuntime

_LOGGER = logging.getLogger(__name__)

_ALLOWED_MQTT_COMMANDS = frozenset(
    {
        StationCommand.INITIALIZE,
        StationCommand.HOME,
        StationCommand.START,
        StationCommand.PAUSE,
        StationCommand.RESUME,
        StationCommand.STOP,
        StationCommand.ENTER_MANUAL_JOG,
        StationCommand.RESET,
        StationCommand.E_STOP,
    }
)


@dataclass(frozen=True, slots=True)
class EdgeGatewayConfig:
    broker_host: str = "127.0.0.1"
    broker_port: int = 1883
    group_id: str = "OpenWorkcell"
    edge_node_id: str = "EdgeNode01"
    device_id: str = "Workcell01"
    db_path: str | Path = ":memory:"
    max_buffered_rows: int = 100_000
    enable_mqtt: bool = False


class EdgeGateway:
    """IIoT Edge Gateway combining Sparkplug-B/JSON MQTT, SQLite WAL S&F, OEE, and PdM."""

    def __init__(
        self,
        plc: PlcRuntime,
        config: EdgeGatewayConfig | None = None,
        *,
        oee_config: OeeConfig | None = None,
        anomaly_config: MotorAnomalyConfig | None = None,
    ) -> None:
        self._plc = plc
        self._cfg = config or EdgeGatewayConfig()
        self._buffer = SqliteStoreForwardBuffer(
            self._cfg.db_path, max_rows=self._cfg.max_buffered_rows
        )
        self._oee = OeeCalculator(oee_config)
        self._pdm = MotorAnomalyDetector(anomaly_config)
        self._io_lock = threading.RLock()
        self._stopped = False

        self._last_sim_time_s: float | None = None
        self._last_oee = self._oee.snapshot()
        self._last_pdm = MotorAnomalyResult(
            ready=False,
            score=0.0,
            is_anomalous_window=False,
            predictive_warning=False,
            consecutive_anomalies=0,
        )
        self._link_online = False
        self._forced_offline = False
        self._published_count = 0
        self._client: mqtt.Client | None = None
        self._bd_seq = 0

    @property
    def buffer(self) -> SqliteStoreForwardBuffer:
        return self._buffer

    @property
    def oee_calculator(self) -> OeeCalculator:
        return self._oee

    @property
    def anomaly_detector(self) -> MotorAnomalyDetector:
        return self._pdm

    @property
    def last_oee(self) -> OeeSnapshot:
        return self._last_oee

    @property
    def last_pdm(self) -> MotorAnomalyResult:
        return self._last_pdm

    @property
    def mqtt_connected(self) -> bool:
        with self._io_lock:
            return self._link_online and not self._forced_offline and not self._stopped

    @property
    def published_count(self) -> int:
        with self._io_lock:
            return self._published_count

    def sparkplug_topic(self, msg_type: str) -> str:
        base = f"spBv1.0/{self._cfg.group_id}/{msg_type}/{self._cfg.edge_node_id}"
        if msg_type in ("NBIRTH", "NDEATH", "NCMD"):
            return base
        return f"{base}/{self._cfg.device_id}"

    def start(self) -> None:
        with self._io_lock:
            if not self._cfg.enable_mqtt or self._client is not None or self._stopped:
                return
            self._bd_seq += 1
            client = mqtt.Client(
                callback_api_version=CallbackAPIVersion.VERSION2,
                client_id=f"{self._cfg.edge_node_id}-{self._cfg.device_id}",
            )
            client.will_set(
                self.sparkplug_topic("NDEATH"),
                payload=json.dumps({"bdSeq": self._bd_seq, "online": False}),
                qos=1,
                retain=False,
            )
            client.on_connect = self._on_connect
            client.on_disconnect = self._on_disconnect
            client.on_message = self._on_message
            try:
                client.connect_async(self._cfg.broker_host, self._cfg.broker_port, keepalive=30)
                client.loop_start()
                self._client = client
            except OSError:
                _LOGGER.warning(
                    "MQTT broker %s:%s unavailable; buffering in SQLite WAL",
                    self._cfg.broker_host,
                    self._cfg.broker_port,
                )

    def stop(self) -> None:
        with self._io_lock:
            self._stopped = True
            self._link_online = False
            client = self._client
            self._client = None
        if client is not None:
            with contextlib.suppress(Exception):
                client.disconnect()
            with contextlib.suppress(Exception):
                client.loop_stop()
        with self._io_lock:
            self._buffer.close()

    def set_link_cut(self, cut: bool) -> None:
        """Simulate WAN/broker disconnect for fault injection and Store-and-Forward testing."""
        with self._io_lock:
            self._forced_offline = bool(cut)
            should_flush = not self._forced_offline and self._link_online and not self._stopped
        if should_flush:
            self.flush_buffer()

    def _on_connect(
        self,
        client: mqtt.Client,
        _userdata: Any = None,
        _flags: Any = None,
        reason_code: Any = 0,
        _properties: Any = None,
    ) -> None:
        if getattr(reason_code, "is_failure", False) or (
            isinstance(reason_code, int) and reason_code != 0
        ):
            _LOGGER.warning("MQTT connection rejected with reason_code=%s", reason_code)
            return
        with self._io_lock:
            if self._stopped:
                return
            self._link_online = True
            client.subscribe("open_workcell/v2/cmd", qos=1)
            client.subscribe(self.sparkplug_topic("DCMD"), qos=1)
            if not self._forced_offline:
                self._publish_direct_locked(
                    self.sparkplug_topic("NBIRTH"),
                    {"bdSeq": self._bd_seq, "node": self._cfg.edge_node_id, "online": True},
                )
                self._publish_direct_locked(
                    self.sparkplug_topic("DBIRTH"),
                    {"device": self._cfg.device_id, "protocol": "open-workcell-v2"},
                )
                self._flush_buffer_locked()

    def _on_disconnect(self, *_args: Any) -> None:
        with self._io_lock:
            self._link_online = False

    def _on_message(self, _client: mqtt.Client, _userdata: Any, msg: mqtt.MQTTMessage) -> None:
        try:
            payload = json.loads(msg.payload.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            return
        if not isinstance(payload, dict):
            return
        self.handle_command_payload(payload)

    def handle_command_payload(self, payload: dict[str, Any]) -> bool:
        """Validate and route an inbound JSON/DCMD command into PlcRuntime.bus."""
        raw_cmd = str(payload.get("command", "")).strip()
        try:
            cmd = StationCommand(raw_cmd)
        except ValueError:
            return False
        if cmd not in _ALLOWED_MQTT_COMMANDS:
            return False

        parsed_sp: float | None = None
        if "belt_speed_sp_mps" in payload and payload["belt_speed_sp_mps"] is not None:
            belt_sp = payload["belt_speed_sp_mps"]
            if isinstance(belt_sp, bool) or not isinstance(belt_sp, (int, float)):
                return False
            sp_f = float(belt_sp)
            if not math.isfinite(sp_f):
                return False
            parsed_sp = sp_f

        try:
            self._plc.bus.submit_command(
                ControlCommand(command=cmd, source="mqtt", belt_speed_sp_mps=parsed_sp)
            )
        except queue.Full:
            return False
        return True

    def _publish_direct_locked(self, topic: str, data: dict[str, Any], *, qos: int = 1) -> bool:
        if self._client is None or not (self._link_online and not self._forced_offline):
            return False
        serialized = json.dumps(data, separators=(",", ":"))
        info = self._client.publish(topic, serialized, qos=qos)
        if info.rc == mqtt.MQTT_ERR_SUCCESS:
            self._published_count += 1
            return True
        return False

    def _publish_or_buffer(self, topic: str, data: dict[str, Any], *, qos: int = 1) -> bool:
        serialized = json.dumps(data, separators=(",", ":"))
        with self._io_lock:
            if self._stopped:
                return False
            online = self._link_online and not self._forced_offline and self._client is not None
            # Drain backlog first so live messages never overtake buffered FIFO rows.
            if online and self._buffer.count() > 0:
                self._flush_buffer_locked()
            if online and self._buffer.count() == 0 and self._client is not None:
                info = self._client.publish(topic, serialized, qos=qos)
                if info.rc == mqtt.MQTT_ERR_SUCCESS:
                    self._published_count += 1
                    return True
            self._buffer.enqueue(topic, serialized, qos=qos)
            return False

    def _flush_one_batch_locked(self, batch_size: int) -> tuple[int, bool]:
        if (
            self._stopped
            or self._client is None
            or not (self._link_online and not self._forced_offline)
        ):
            return 0, False
        batch = self._buffer.peek_batch(batch_size)
        if not batch:
            return 0, False
        acked: list[int] = []
        for item in batch:
            if not (self._link_online and not self._forced_offline):
                break
            info = self._client.publish(item.topic, item.payload, qos=item.qos)
            if info.rc != mqtt.MQTT_ERR_SUCCESS:
                break
            acked.append(item.row_id)
            self._published_count += 1
        removed = self._buffer.ack_batch(acked) if acked else 0
        return removed, len(acked) == len(batch)

    def _flush_buffer_locked(self, *, batch_size: int = 200) -> int:
        drained = 0
        while True:
            removed, keep_going = self._flush_one_batch_locked(batch_size)
            drained += removed
            if not keep_going:
                break
        return drained

    def flush_buffer(self, *, batch_size: int = 200) -> int:
        """Drain buffered SQLite WAL messages strictly in FIFO order when broker is online."""
        with self._io_lock:
            return self._flush_buffer_locked(batch_size=batch_size)

    def process_snapshot(self, snap: WorkcellSnapshot) -> tuple[OeeSnapshot, MotorAnomalyResult]:
        """Update OEE, IsolationForest PdM, PLC analytics, and emit Sparkplug-B/JSON telemetry."""
        dt_s = 0.0
        sim_t = float(snap.sensors.sim_time_s)
        if math.isfinite(sim_t):
            if self._last_sim_time_s is not None:
                dt_s = max(0.0, sim_t - self._last_sim_time_s)
            self._last_sim_time_s = sim_t

        oee_snap = self._oee.update(
            state=snap.state,
            dt_s=dt_s,
            total_parts=snap.total_parts,
            good_parts=snap.good_parts,
            rejected_parts=snap.rejected_parts,
        )

        belt_commanded = (
            snap.state == LineState.AUTO_RUN
            and snap.actuators.torque_enable
            and snap.actuators.conveyor_omega_rads > 0.5
        )
        if belt_commanded:
            cmd_speed = snap.actuators.conveyor_omega_rads * self._plc.plant.cfg.roller_radius
            collect_ok = (
                snap.fault == FaultCode.NONE
                and snap.sensors.belt_speed_mps >= 0.75 * cmd_speed
                and snap.sensors.motor_current_a < 5.8
            )
            pdm_res = self._pdm.observe(snap.sensors, collect_baseline=collect_ok)
        else:
            pdm_res = self._pdm.reset_hysteresis()

        self._last_oee = oee_snap
        self._last_pdm = pdm_res
        self._plc.update_analytics(
            oee=oee_snap.oee,
            anomaly_score=pdm_res.score,
            is_anomaly=pdm_res.predictive_warning,
        )

        telemetry_payload = {
            "seq": snap.seq,
            "sim_time_s": round(sim_t, 4) if math.isfinite(sim_t) else 0.0,
            "state": snap.state.value,
            "fault": snap.fault.value,
            "belt_speed_mps": round(snap.sensors.belt_speed_mps, 4),
            "motor_torque_nm": round(snap.sensors.motor_torque_nm, 4),
            "motor_current_a": round(snap.sensors.motor_current_a, 4),
            "motor_temp_c": round(snap.sensors.motor_temp_c, 2),
            "motor_vibration_mms": round(snap.sensors.motor_vibration_mms, 3),
            "oee": oee_snap.model_dump(),
            "pdm": {
                "ready": pdm_res.ready,
                "score": pdm_res.score,
                "predictive_warning": pdm_res.predictive_warning,
            },
        }
        self._publish_or_buffer("open_workcell/v2/telemetry", telemetry_payload)
        self._publish_or_buffer(
            self.sparkplug_topic("DDATA"),
            {
                "seq": snap.seq,
                "metrics": [
                    {"name": "Conveyor/SpeedMps", "value": round(snap.sensors.belt_speed_mps, 4)},
                    {"name": "Conveyor/CurrentA", "value": round(snap.sensors.motor_current_a, 4)},
                    {"name": "Conveyor/TempC", "value": round(snap.sensors.motor_temp_c, 2)},
                    {
                        "name": "Conveyor/VibMms",
                        "value": round(snap.sensors.motor_vibration_mms, 3),
                    },
                    {"name": "OEE/Score", "value": oee_snap.oee},
                    {"name": "PdM/AnomalyScore", "value": pdm_res.score},
                ],
            },
        )
        if pdm_res.predictive_warning:
            self._publish_or_buffer(
                "open_workcell/v2/events/alarm",
                {
                    "code": "PREDICTIVE_WARNING",
                    "score": pdm_res.score,
                    "consecutive": pdm_res.consecutive_anomalies,
                    "motor_current_a": round(snap.sensors.motor_current_a, 3),
                    "motor_vibration_mms": round(snap.sensors.motor_vibration_mms, 3),
                },
            )
        return oee_snap, pdm_res
