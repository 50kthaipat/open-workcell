from __future__ import annotations

import time

import pytest

from open_workcell.core import (
    ActuatorCommandFrame,
    ControlCommand,
    FaultCode,
    InvalidTransitionError,
    LineState,
    PlantSensorFrame,
    SafetyInterlockStatus,
    StationCommand,
    WorkcellBus,
    WorkcellSnapshot,
    WorkcellStateMachine,
)


def test_state_machine_enforces_8_state_safety_interlocks() -> None:
    sm = WorkcellStateMachine()
    assert sm.state == LineState.INIT
    assert not sm.homed

    open_guard = SafetyInterlockStatus(guard_closed=False)
    with pytest.raises(InvalidTransitionError, match="safety interlock"):
        sm.apply(StationCommand.INITIALIZE, safety=open_guard)

    sm.apply(StationCommand.INITIALIZE)
    assert sm.state == LineState.HOMING
    sm.apply(StationCommand.HOME_COMPLETE)
    assert sm.state == LineState.IDLE
    assert sm.homed

    sm.apply(StationCommand.ENTER_MANUAL_JOG)
    assert sm.state == LineState.MANUAL_JOG
    sm.apply(StationCommand.EXIT_MANUAL_JOG)
    assert sm.state == LineState.IDLE

    sm.apply(StationCommand.START)
    assert sm.state == LineState.AUTO_RUN

    sm.apply(StationCommand.TRIGGER_FAULT, fault=FaultCode.CONVEYOR_JAM)
    assert sm.state == LineState.FAULT
    assert sm.fault == FaultCode.CONVEYOR_JAM
    assert not sm.homed

    with pytest.raises(InvalidTransitionError, match="physical fault is active"):
        sm.apply(StationCommand.RESET, physical_fault_cleared=False)

    sm.apply(StationCommand.RESET, physical_fault_cleared=True)
    assert sm.state == LineState.HOMING
    assert sm.fault == FaultCode.NONE


def test_estop_cannot_be_downgraded_and_requires_unlatch_and_homing() -> None:
    sm = WorkcellStateMachine(LineState.AUTO_RUN)
    sm.apply(StationCommand.E_STOP)
    assert sm.state == LineState.E_STOP
    assert sm.fault == FaultCode.E_STOP_ACTIVE
    assert not sm.homed

    with pytest.raises(InvalidTransitionError, match="Cannot downgrade"):
        sm.apply(StationCommand.TRIGGER_FAULT, fault=FaultCode.MOTOR_OVERHEAT)

    pressed = SafetyInterlockStatus(estop_button_pressed=True)
    with pytest.raises(InvalidTransitionError, match="safety interlock"):
        sm.apply(StationCommand.RESET, safety=pressed)

    sm.apply(StationCommand.RESET, safety=SafetyInterlockStatus())
    assert sm.state == LineState.HOMING

    sm.apply(StationCommand.STOP)
    assert sm.state == LineState.IDLE
    with pytest.raises(InvalidTransitionError, match="HOMING"):
        sm.apply(StationCommand.START)

    sm.apply(StationCommand.HOME)
    sm.apply(StationCommand.HOME_COMPLETE)
    sm.apply(StationCommand.START)
    assert sm.state == LineState.AUTO_RUN


def test_workcell_bus_fifo_commands_atomic_snapshots_and_latency() -> None:
    bus = WorkcellBus()
    received: list[WorkcellSnapshot] = []
    unsub = bus.subscribe(received.append)

    bus.submit_command(ControlCommand(command=StationCommand.START, source="modbus"))
    bus.submit_command(ControlCommand(command=StationCommand.PAUSE, source="opcua"))
    drained = bus.drain_commands()
    assert [c.command for c in drained] == [StationCommand.START, StationCommand.PAUSE]
    assert bus.drain_commands() == []

    sensors = PlantSensorFrame(sim_time_s=1.0, belt_speed_mps=0.45, pe_aoi=True)
    actuators = ActuatorCommandFrame(torque_enable=True, engage_brakes=False)
    t0 = time.perf_counter()
    for i in range(500):
        bus.publish_snapshot(
            state=LineState.AUTO_RUN,
            fault=FaultCode.NONE,
            safety=SafetyInterlockStatus(),
            sensors=sensors,
            actuators=actuators,
            total_parts=i,
        )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    unsub()

    assert bus.latest_snapshot().seq == 500
    assert len(received) == 500
    # 500 snapshots must complete well under 100 ms (<0.2 ms average per snapshot).
    assert elapsed_ms < 100.0
