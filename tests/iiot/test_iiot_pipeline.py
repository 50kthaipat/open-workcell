from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import paho.mqtt.client as mqtt
import pytest

from open_workcell.core.models import ControlCommand, LineState, StationCommand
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


def test_sqlite_wal_store_and_forward_persists_evicts_and_drains_fifo(tmp_path: Path) -> None:
    db_file = tmp_path / "edge_outbox.db"
    buf = SqliteStoreForwardBuffer(db_file, max_rows=3)
    buf.enqueue("t/1", '{"seq":1}')
    buf.enqueue("t/2", '{"seq":2}')
    buf.enqueue("t/3", '{"seq":3}')
    buf.enqueue("t/4", '{"seq":4}')
    assert buf.count() == 3
    buf.close()

    # Reopen from disk to prove WAL durability across process restart.
    buf2 = SqliteStoreForwardBuffer(db_file, max_rows=3)
    try:
        batch = buf2.peek_batch(10)
        assert [m.topic for m in batch] == ["t/2", "t/3", "t/4"]
        assert buf2.ack_batch([batch[0].row_id, batch[1].row_id]) == 2
        assert buf2.count() == 1
        assert buf2.peek_batch(10)[0].topic == "t/4"
    finally:
        buf2.close()


def test_oee_calculator_metrics_and_thb_costs() -> None:
    calc = OeeCalculator(
        OeeConfig(
            ideal_cycle_time_s=4.0,
            scrap_cost_per_part_thb=185.0,
            downtime_cost_per_min_thb=420.0,
        )
    )
    calc.update(state=LineState.AUTO_RUN, dt_s=48.0, total_parts=10, good_parts=8, rejected_parts=2)
    snap = calc.update(
        state=LineState.FAULT, dt_s=12.0, total_parts=10, good_parts=8, rejected_parts=2
    )
    # Availability = 48 / 60 = 0.80, Performance = (10*4)/48 = 0.8333, Quality = 8/10 = 0.80
    assert snap.availability == pytest.approx(0.80, abs=1e-3)
    assert snap.performance == pytest.approx(40.0 / 48.0, abs=1e-3)
    assert snap.quality == pytest.approx(0.80, abs=1e-3)
    assert snap.oee == pytest.approx(0.80 * (40.0 / 48.0) * 0.80, abs=1e-3)
    assert snap.scrap_cost_thb == pytest.approx(370.0)
    assert snap.downtime_cost_thb == pytest.approx(84.0)


def test_motor_anomaly_detector_triggers_on_real_mujoco_physical_jam() -> None:
    plant = PhysicsPlant(config=WorkcellConfig())
    plc = PlcRuntime(plant, PlcConfig(jam_stall_duration_s=5.0), initial_state=LineState.IDLE)
    detector = MotorAnomalyDetector(
        MotorAnomalyConfig(min_baseline_samples=30, consecutive_trigger=5, contamination=0.01)
    )

    plant.bus.submit_command(ControlCommand(command=StationCommand.START, source="test"))
    # Warm up conveyor to steady-state speed before collecting healthy baseline.
    for _ in range(25):
        plc.scan_once(step_plant=True)

    baseline_frames = []
    for _ in range(35):
        snap = plc.scan_once(step_plant=True)
        baseline_frames.append(snap.sensors)
    detector.fit_baseline(baseline_frames)
    assert detector.ready is True

    # Nominal ticks must not trigger predictive warning.
    for _ in range(10):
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


def test_edge_gateway_buffers_offline_replays_fifo_and_routes_commands(tmp_path: Path) -> None:
    plant = PhysicsPlant(config=WorkcellConfig())
    plc = PlcRuntime(plant, PlcConfig(), initial_state=LineState.IDLE)
    gw = EdgeGateway(
        plc,
        EdgeGatewayConfig(db_path=tmp_path / "gw.db", enable_mqtt=False),
        anomaly_config=MotorAnomalyConfig(min_baseline_samples=15, consecutive_trigger=4),
    )

    try:
        # Inbound MQTT command validation: allow START, reject internal HOME_COMPLETE.
        assert gw.handle_command_payload({"command": "HOME_COMPLETE"}) is False
        assert gw.handle_command_payload({"command": "START", "belt_speed_sp_mps": 0.42}) is True

        # While link is offline, all telemetry and Sparkplug DDATA messages buffer in SQLite WAL.
        for _ in range(6):
            snap = plc.scan_once(step_plant=True)
            gw.process_snapshot(snap)
        buffered_before = gw.buffer.count()
        assert buffered_before >= 12
        assert plc.state == LineState.AUTO_RUN

        # Simulate broker reconnect and verify zero-loss FIFO flush.
        fake_client = _FakeMqttClient()
        gw._client = fake_client  # type: ignore[assignment]
        gw._on_connect(fake_client)  # type: ignore[arg-type]
        assert gw.mqtt_connected is True
        assert gw.buffer.count() == 0
        assert gw.published_count >= buffered_before + 2
        topics = [t for t, _, _ in fake_client.published]
        assert gw.sparkplug_topic("NBIRTH") in topics
        assert gw.sparkplug_topic("DBIRTH") in topics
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
