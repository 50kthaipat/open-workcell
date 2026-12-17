from __future__ import annotations

from pathlib import Path

import pytest

from open_workcell.core.models import FaultCode, LineState, LineTelemetry
from open_workcell.iiot import (
    EdgeGateway,
    MotorAnomalyDetector,
    OeeCalculator,
    SqliteTelemetryBuffer,
)


class FlakyTransport:
    """In-memory TelemetryTransport that can simulate outages and inspect published payloads."""

    def __init__(self) -> None:
        self.online = True
        self.connected = False
        self.published: list[tuple[str, LineTelemetry, int]] = []

    def connect(self) -> None:
        if not self.online:
            raise ConnectionError("broker unreachable")
        self.connected = True

    def disconnect(self) -> None:
        self.connected = False

    def publish(self, topic: str, payload: str, qos: int = 1) -> None:
        if not self.online:
            raise ConnectionError("broker disconnected")
        self.published.append((topic, LineTelemetry.model_validate_json(payload), qos))


def _sample_telemetry(
    total_parts: int,
    *,
    temp: float = 44.0,
    vibration: float = 0.75,
    current: float = 2.2,
) -> LineTelemetry:
    return LineTelemetry(
        state=LineState.AUTO_RUN,
        fault=FaultCode.NONE,
        conveyor_speed_mps=0.45,
        motor_temp_c=temp,
        motor_vibration_rms=vibration,
        motor_current_a=current,
        total_parts=total_parts,
        good_parts=total_parts,
        rejected_parts=0,
    )


def test_store_and_forward_recovers_all_buffered_messages_in_fifo_order(tmp_path: Path) -> None:
    db_path = tmp_path / "edge_buffer.db"
    transport = FlakyTransport()

    with SqliteTelemetryBuffer(db_path) as buf:
        gateway = EdgeGateway(transport, buf, batch_size=2)
        gateway.connect()

        r1 = gateway.publish(_sample_telemetry(1))
        assert r1.published and not r1.buffered

        transport.online = False
        for count in (2, 3, 4):
            res = gateway.publish(_sample_telemetry(count))
            assert not res.published and res.buffered
        assert buf.pending_count() == 3

        transport.online = True
        r5 = gateway.publish(_sample_telemetry(5))
        assert r5.published and not r5.buffered
        assert r5.flushed_count == 3
        assert buf.pending_count() == 0

    assert [item[1].total_parts for item in transport.published] == [1, 2, 3, 4, 5]


def test_store_and_forward_persists_across_buffer_reopen(tmp_path: Path) -> None:
    db_path = tmp_path / "crash_safe.db"
    transport = FlakyTransport()
    transport.online = False

    with SqliteTelemetryBuffer(db_path) as buf:
        gw = EdgeGateway(transport, buf)
        gw.publish(_sample_telemetry(10))
        gw.publish(_sample_telemetry(11))
        assert buf.pending_count() == 2

    transport.online = True
    with SqliteTelemetryBuffer(db_path) as buf:
        gw_restarted = EdgeGateway(transport, buf)
        flushed = gw_restarted.connect()
        assert flushed == 2
        assert buf.pending_count() == 0

    assert [item[1].total_parts for item in transport.published] == [10, 11]


def test_oee_calculator_exact_metrics_and_edge_cases() -> None:
    calc = OeeCalculator(scrap_cost_per_part_thb=35.0, downtime_cost_per_hour_thb=1200.0)

    snap = calc.calculate(
        planned_production_time_s=3600.0,
        downtime_s=360.0,
        ideal_cycle_time_s=5.0,
        good_parts=500,
        rejected_parts=40,
    )
    # operating = 3240s -> availability = 0.90
    # performance = (5 * 540) / 3240 = 2700 / 3240 = 5/6
    # quality = 500 / 540 = 25/27
    assert snap.availability == pytest.approx(0.9)
    assert snap.performance == pytest.approx(2700.0 / 3240.0)
    assert snap.quality == pytest.approx(500.0 / 540.0)
    assert snap.oee == pytest.approx(0.9 * (2700.0 / 3240.0) * (500.0 / 540.0))
    assert snap.scrap_cost_thb == pytest.approx(40 * 35.0)
    assert snap.downtime_cost_thb == pytest.approx(120.0)

    zero_snap = calc.calculate(
        planned_production_time_s=0.0,
        downtime_s=0.0,
        ideal_cycle_time_s=5.0,
        good_parts=0,
        rejected_parts=0,
    )
    assert zero_snap.oee == 0.0
    assert zero_snap.availability == 0.0
    assert zero_snap.quality == 0.0


def test_motor_anomaly_detector_flags_vibration_and_overheat_spikes() -> None:
    import numpy as np

    rng = np.random.default_rng(42)
    nominal_samples = [
        _sample_telemetry(
            i,
            temp=float(43.5 + rng.normal(0.0, 0.8)),
            vibration=float(0.75 + rng.normal(0.0, 0.08)),
            current=float(2.15 + rng.normal(0.0, 0.12)),
        )
        for i in range(1, 121)
    ]
    detector = MotorAnomalyDetector(contamination=0.05, random_state=42).fit(nominal_samples)

    healthy = detector.predict(_sample_telemetry(121, temp=43.5, vibration=0.74, current=2.15))
    faulty = detector.predict(_sample_telemetry(122, temp=92.0, vibration=5.8, current=6.4))

    assert not healthy.is_anomaly
    assert faulty.is_anomaly
    assert faulty.score < healthy.score
