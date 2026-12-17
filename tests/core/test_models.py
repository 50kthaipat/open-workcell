import pytest
from pydantic import ValidationError

from open_workcell.core import (
    FaultCode,
    InspectionVerdict,
    LineState,
    LineTelemetry,
    OeeSnapshot,
    Workpiece,
)


def test_telemetry_rejects_inconsistent_part_counts() -> None:
    with pytest.raises(ValidationError):
        LineTelemetry(
            state=LineState.AUTO_RUN,
            fault=FaultCode.NONE,
            conveyor_speed_mps=0.4,
            motor_temp_c=45.0,
            motor_vibration_rms=0.8,
            motor_current_a=2.1,
            total_parts=5,
            good_parts=4,
            rejected_parts=2,
        )


def test_workpiece_and_oee_accept_valid_industrial_values() -> None:
    part = Workpiece(
        workpiece_id="wp-001",
        position_x=0.25,
        position_y=-0.05,
        yaw_rad=0.15,
        verdict=InspectionVerdict.PASS,
        confidence=0.98,
        cycle_time_s=3.4,
    )
    oee = OeeSnapshot(
        availability=0.95,
        performance=0.90,
        quality=0.96,
        oee=0.8208,
        scrap_cost_thb=120.0,
        downtime_cost_thb=450.0,
    )
    assert part.verdict == InspectionVerdict.PASS
    assert oee.oee == pytest.approx(0.8208)
