from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import paho.mqtt.client as mqtt
import pytest

from open_workcell.core.models import ControlCommand, LineState, PlantSensorFrame, StationCommand
from open_workcell.iiot import (
    EdgeGateway,
    EdgeGatewayConfig,
    MotorAnomalyConfig,
    MotorAnomalyDetector,
    OeeCalculator,
    OeeConfig,
    SqliteStoreForwardBuffer,
)
from open_workcell.plc import PlcConfig, PlcRuntime
from open_workcell.robotics.spec import WorkcellConfig
from open_workcell.runtime import PhysicsPlant


def test_sqlite_wal_store_and_forward_persists_evicts_drains_and_guards_closed(
    tmp_path: Path,
) -> None:
    db_file = tmp_path / "nested" / "edge_outbox.db"
    with SqliteStoreForwardBuffer(db_file, max_rows=3) as buf:
        buf.enqueue("t/1", '{"seq":1}')
        buf.enqueue("t/2", '{"seq":2}')
        buf.enqueue("t/3", '{"seq":3}')
        buf.enqueue("t/4", '{"seq":4}')
        assert buf.count() == 3
        with pytest.raises(ValueError, match="qos"):
            buf.enqueue("t/bad", "{}", qos=5)

    with pytest.raises(RuntimeError, match="closed"):
        buf.count()

    # Reopen from disk to prove WAL durability across process restart.
    with SqliteStoreForwardBuffer(db_file, max_rows=3) as buf2:
        batch = buf2.peek_batch(10)
        assert [m.topic for m in batch] == ["t/2", "t/3", "t/4"]
        assert buf2.ack_batch([batch[0].row_id, batch[1].row_id]) == 2
        assert buf2.count() == 1
        assert buf2.peek_batch(10)[0].topic == "t/4"


def test_oee_calculator_metrics_thb_costs_and_nonfinite_guards() -> None:
    with pytest.raises(ValueError, match="ideal_cycle_time_s"):
        OeeConfig(ideal_cycle_time_s=0.0)
    with pytest.raises(ValueError, match="scrap_cost"):
        OeeConfig(scrap_cost_per_part_thb=-5.0)

    calc = OeeCalculator(
        OeeConfig(
            ideal_cycle_time_s=4.0,
            scrap_cost_per_part_thb=185.0,
            downtime_cost_per_min_thb=420.0,
        )
    )
    calc.update(state=LineState.AUTO_RUN, dt_s=48.0, total_parts=10, good_parts=8, rejected_parts=2)
    # Non-finite and negative dt_s must be ignored cleanly.
    calc.update(
        state=LineState.AUTO_RUN, dt_s=float("inf"), total_parts=10, good_parts=8, rejected_parts=2
    )
    calc.update(
        state=LineState.FAULT, dt_s=float("nan"), total_parts=10, good_parts=8, rejected_parts=2
    )
    calc.update(state=LineState.FAULT, dt_s=-10.0, total_parts=10, good_parts=8, rejected_parts=2)
    snap = calc.update(
        state=LineState.FAULT, dt_s=12.0, total_parts=10, good_parts=8, rejected_parts=2
    )
    assert snap.availability == pytest.approx(0.80, abs=1e-3)
    assert snap.performance == pytest.approx(40.0 / 48.0, abs=1e-3)
    assert snap.quality == pytest.approx(0.80, abs=1e-3)
    assert snap.oee == pytest.approx(0.80 * (40.0 / 48.0) * 0.80, abs=1e-3)
    assert snap.scrap_cost_thb == pytest.approx(370.0)
    assert snap.downtime_cost_thb == pytest.approx(84.0)


def test_motor_anomaly_detector_triggers_on_real_mujoco_jam_and_ignores_nan() -> None:
    plant = PhysicsPlant(config=WorkcellConfig())
    plc = PlcRuntime(plant, PlcConfig(jam_stall_duration_s=5.0), initial_state=LineState.IDLE)
    detector = MotorAnomalyDetector(
        MotorAnomalyConfig(min_baseline_samples=30, consecutive_trigger=5, contamination=0.01)
    )

    plant.bus.submit_command(ControlCommand(command=StationCommand.START, source="test"))
    for _ in range(25):
        plc.scan_once(step_plant=True)

    baseline_frames = []
    for _ in range(35):
        snap = plc.scan_once(step_plant=True)
        baseline_frames.append(snap.sensors)
    baseline_frames.append(PlantSensorFrame(sim_time_s=9.9, motor_temp_c=float("nan")))
    detector.fit_baseline(baseline_frames)
    assert detector.ready is True

    # Non-finite sample must not corrupt score or alarm.
    nan_res = detector.observe(
        PlantSensorFrame(sim_time_s=10.0, motor_current_a=float("inf")), collect_baseline=False
    )
    assert nan_res.predictive_warning is False

    # Nominal ticks must not trigger false PdM warnings as motor warms (200 ticks = 4s).
    for _ in range(200):
        snap = plc.scan_once(step_plant=True)
        res = detector.observe(snap.sensors, collect_baseline=False)
        assert res.predictive_warning is False

    # Engage real physical jam shoe -> torque, current, and torque/speed jump -> warning fires.
    plc.inject_physical_jam(True)
    warned = False
    for _ in range(35):
        snap = plc.scan_once(step_plant=True)
        res = detector.observe(snap.sensors, collect_baseline=False)
        if res.predictive_warning:
            warned = True
            assert res.score > 0.0
            assert res.consecutive_anomalies >= 5
            break
    assert warned is True


@dataclass
class _FakePublishInfo:
    rc: int = mqtt.MQTT_ERR_SUCCESS


class _FakeMqttClient:
    def __init__(self) -> None:
        self.published: list[tuple[str, str, int]] = []
        self.subscriptions: list[str] = []

    def subscribe(self, topic: str, qos: int = 0) -> None:
        self.subscriptions.append(topic)

    def publish(self, topic: str, payload: str, qos: int = 0) -> _FakePublishInfo:
        self.published.append((topic, payload, qos))
        return _FakePublishInfo(mqtt.MQTT_ERR_SUCCESS)

    def disconnect(self) -> None:
        pass

    def loop_stop(self) -> None:
        pass


def test_edge_gateway_fifo_validation_stop_pdm_and_connect_rejection(tmp_path: Path) -> None:
    plant = PhysicsPlant(config=WorkcellConfig())
    plc = PlcRuntime(plant, PlcConfig(), initial_state=LineState.IDLE)
    gw = EdgeGateway(
        plc,
        EdgeGatewayConfig(db_path=tmp_path / "gw.db", enable_mqtt=False),
        anomaly_config=MotorAnomalyConfig(min_baseline_samples=15, consecutive_trigger=4),
    )

    try:
        # Inbound MQTT command validation: reject internal commands, bool speeds, and NaN.
        assert gw.handle_command_payload({"command": "HOME_COMPLETE"}) is False
        assert gw.handle_command_payload({"command": "START", "belt_speed_sp_mps": True}) is False
        assert (
            gw.handle_command_payload({"command": "START", "belt_speed_sp_mps": float("nan")})
            is False
        )
        assert gw.handle_command_payload({"command": "START", "belt_speed_sp_mps": 0.42}) is True

        # Non-dict JSON payload in _on_message must not crash.
        fake_msg = type("Msg", (), {"payload": b"[1, 2, 3]"})()
        gw._on_message(None, None, fake_msg)  # type: ignore[arg-type]

        # Run long enough to ramp up and collect >= 15 steady-state baseline samples while offline.
        for _ in range(45):
            snap = plc.scan_once(step_plant=True)
            gw.process_snapshot(snap)
        assert gw.anomaly_detector.ready is True
        buffered_before = gw.buffer.count()
        assert buffered_before >= 60

        # Stopping the line into IDLE must NOT trigger false PdM warnings!
        plc.bus.submit_command(ControlCommand(command=StationCommand.STOP, source="test"))
        for _ in range(10):
            snap = plc.scan_once(step_plant=True)
            _, pdm = gw.process_snapshot(snap)
            assert pdm.predictive_warning is False

        # Rejected broker connection (reason_code != 0) must keep mqtt_connected False.
        fake_client = _FakeMqttClient()
        gw._client = fake_client  # type: ignore[assignment]
        gw._on_connect(fake_client, None, None, 5, None)  # type: ignore[arg-type]
        assert gw.mqtt_connected is False

        # Successful broker connect drains SQLite WAL strictly in FIFO order.
        gw._on_connect(fake_client, None, None, 0, None)  # type: ignore[arg-type]
        assert gw.mqtt_connected is True
        assert gw.buffer.count() == 0
        assert gw.published_count >= buffered_before + 2
        topics = [t for t, _, _ in fake_client.published]
        assert topics[0] == gw.sparkplug_topic("NBIRTH")
        assert topics[1] == gw.sparkplug_topic("DBIRTH")
        assert "open_workcell/v2/telemetry" in topics
        assert gw.sparkplug_topic("DDATA") in topics

        # Simulate operator cutting MQTT link -> subsequent snapshots buffer again.
        gw.set_link_cut(True)
        assert gw.mqtt_connected is False
        snap = plc.scan_once(step_plant=True)
        gw.process_snapshot(snap)
        assert gw.buffer.count() >= 2

        # Restore link -> automatic FIFO drain clears outbox.
        gw.set_link_cut(False)
        assert gw.buffer.count() == 0
    finally:
        gw.stop()
