from __future__ import annotations

import queue
import threading

import pytest
from pydantic import ValidationError

from open_workcell.core import (
    ActuatorCommandFrame,
    ControlCommand,
    FaultCode,
    InspectionVerdict,
    InvalidTransitionError,
    LineState,
    OeeSnapshot,
    PlantSensorFrame,
    SafetyInterlockStatus,
    StationCommand,
    WorkcellBus,
    WorkcellSnapshot,
    WorkcellStateMachine,
    Workpiece,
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
    with pytest.raises(InvalidTransitionError, match="safety interlock"):
        sm.apply(StationCommand.HOME_COMPLETE, safety=open_guard)
    assert not sm.homed

    sm.apply(StationCommand.HOME_COMPLETE)
    assert sm.state == LineState.IDLE
    assert sm.homed

    sm.apply(StationCommand.ENTER_MANUAL_JOG)
    assert sm.state == LineState.MANUAL_JOG
    sm.apply(StationCommand.EXIT_MANUAL_JOG)
    assert sm.state == LineState.IDLE

    sm.apply(StationCommand.START)
    assert sm.state == LineState.AUTO_RUN

    sm.apply(StationCommand.PAUSE)
    assert sm.state == LineState.PAUSE
    sm.apply(StationCommand.RESUME)
    assert sm.state == LineState.AUTO_RUN

    sm.apply(StationCommand.TRIGGER_FAULT, fault=FaultCode.CONVEYOR_JAM)
    assert sm.state == LineState.FAULT
    assert sm.fault == FaultCode.CONVEYOR_JAM
    assert not sm.homed

    with pytest.raises(InvalidTransitionError, match="physical fault"):
        sm.apply(StationCommand.RESET, physical_fault_cleared=False)

    sm.apply(StationCommand.RESET, physical_fault_cleared=True)
    assert sm.state == LineState.HOMING
    assert sm.fault == FaultCode.NONE


def test_estop_cannot_be_downgraded_and_requires_unlatch_clear_and_homing() -> None:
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

    with pytest.raises(InvalidTransitionError, match="physical fault"):
        sm.apply(StationCommand.RESET, physical_fault_cleared=False)

    sm.apply(StationCommand.RESET, safety=SafetyInterlockStatus(), physical_fault_cleared=True)
    assert sm.state == LineState.HOMING

    sm.apply(StationCommand.STOP)
    assert sm.state == LineState.IDLE
    with pytest.raises(InvalidTransitionError, match="HOMING"):
        sm.apply(StationCommand.START)

    sm.apply(StationCommand.HOME)
    sm.apply(StationCommand.HOME_COMPLETE)
    sm.apply(StationCommand.START)
    assert sm.state == LineState.AUTO_RUN


def test_state_machine_rejects_illegal_fault_codes_and_unhomed_resume() -> None:
    sm = WorkcellStateMachine(LineState.AUTO_RUN)
    with pytest.raises(InvalidTransitionError, match="non-NONE"):
        sm.apply(StationCommand.TRIGGER_FAULT, fault=FaultCode.NONE)
    with pytest.raises(InvalidTransitionError, match="non-E_STOP_ACTIVE"):
        sm.apply(StationCommand.TRIGGER_FAULT, fault=FaultCode.E_STOP_ACTIVE)

    unhomed_pause = WorkcellStateMachine(LineState.PAUSE, homed=False)
    with pytest.raises(InvalidTransitionError, match="HOMING"):
        unhomed_pause.apply(StationCommand.RESUME)

    faulted = WorkcellStateMachine(LineState.FAULT)
    assert faulted.fault == FaultCode.SAFETY_INTERLOCK
    explicit_fault = WorkcellStateMachine(LineState.FAULT, initial_fault=FaultCode.MOTOR_OVERHEAT)
    assert explicit_fault.fault == FaultCode.MOTOR_OVERHEAT


def test_workcell_bus_priority_estop_isolation_and_thread_safety() -> None:
    bus = WorkcellBus(max_command_queue=2)
    bus.submit_command(ControlCommand(command=StationCommand.PAUSE, source="hmi"))
    bus.submit_command(ControlCommand(command=StationCommand.RESUME, source="hmi"))
    with pytest.raises(queue.Full):
        bus.submit_command(ControlCommand(command=StationCommand.START, source="hmi"))

    # E_STOP bypasses the full bounded queue and drains ahead of normal commands.
    bus.submit_command(ControlCommand(command=StationCommand.E_STOP, source="safety"))
    first_two = bus.drain_commands(max_items=2)
    assert [c.command for c in first_two] == [StationCommand.E_STOP, StationCommand.PAUSE]
    assert [c.command for c in bus.drain_commands()] == [StationCommand.RESUME]

    received_a: list[int] = []
    received_b: list[int] = []

    def broken_listener(_: WorkcellSnapshot) -> None:
        raise RuntimeError("subscriber crashed")

    def listener(snap: WorkcellSnapshot) -> None:
        received_a.append(snap.seq)

    unsub_broken = bus.subscribe(broken_listener)
    unsub_1 = bus.subscribe(listener)
    unsub_2 = bus.subscribe(listener)
    bus.subscribe(lambda s: received_b.append(s.seq))

    sensors = PlantSensorFrame(sim_time_s=0.5, belt_speed_mps=0.45)
    actuators = ActuatorCommandFrame(torque_enable=True, engage_brakes=False)
    bus.publish_sensors(sensors)
    bus.publish_actuators(actuators)
    assert bus.latest_sensors().belt_speed_mps == pytest.approx(0.45)
    assert bus.latest_actuators().torque_enable is True

    bus.publish_snapshot(
        state=LineState.AUTO_RUN,
        fault=FaultCode.NONE,
        safety=SafetyInterlockStatus(),
        sensors=sensors,
        actuators=actuators,
    )
    assert received_a == [1, 1]
    assert received_b == [1]

    # Calling unsub_1 twice must not remove unsub_2.
    unsub_1()
    unsub_1()
    unsub_broken()

    bus.publish_snapshot(
        state=LineState.IDLE,
        fault=FaultCode.NONE,
        safety=SafetyInterlockStatus(),
        sensors=sensors,
        actuators=actuators,
    )
    assert received_a == [1, 1, 2]
    assert received_b == [1, 2]
    unsub_2()

    # Concurrent producer/consumer publishing stays monotonic and race-free.
    def publish_many() -> None:
        for _ in range(50):
            bus.publish_snapshot(
                state=LineState.AUTO_RUN,
                fault=FaultCode.NONE,
                safety=SafetyInterlockStatus(),
                sensors=sensors,
                actuators=actuators,
            )

    threads = [threading.Thread(target=publish_many) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert bus.latest_snapshot().seq == 202


def test_pydantic_workpiece_and_oee_validation() -> None:
    part = Workpiece(
        workpiece_id="wp-01",
        position_x=0.45,
        position_y=0.0,
        verdict=InspectionVerdict.PASS,
        confidence=0.97,
    )
    assert part.verdict == InspectionVerdict.PASS

    with pytest.raises(ValidationError):
        Workpiece(workpiece_id="", position_x=0.0, position_y=0.0)

    oee = OeeSnapshot(
        availability=0.9,
        performance=0.95,
        quality=0.98,
        oee=0.8379,
        total_parts=100,
        good_parts=98,
        rejected_parts=2,
        scrap_cost_thb=90.0,
        downtime_cost_thb=150.0,
    )
    assert oee.good_parts == 98
    with pytest.raises(ValidationError):
        OeeSnapshot(
            availability=1.5,
            performance=0.5,
            quality=0.5,
            oee=0.5,
            scrap_cost_thb=0.0,
            downtime_cost_thb=0.0,
        )
