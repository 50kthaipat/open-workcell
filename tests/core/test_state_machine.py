import pytest

from open_workcell.core import (
    FaultCode,
    InvalidTransitionError,
    LineState,
    StationCommand,
    WorkcellStateMachine,
)


def test_nominal_startup_run_and_stop_cycle() -> None:
    sm = WorkcellStateMachine()
    assert sm.state == LineState.INIT

    sm.apply(StationCommand.HOME)
    assert sm.state == LineState.HOMING

    sm.apply(StationCommand.HOME)
    assert sm.state == LineState.IDLE

    sm.apply(StationCommand.START)
    assert sm.state == LineState.AUTO_RUN

    sm.apply(StationCommand.PAUSE)
    assert sm.state == LineState.PAUSE

    sm.apply(StationCommand.RESUME)
    assert sm.state == LineState.AUTO_RUN

    sm.apply(StationCommand.STOP)
    assert sm.state == LineState.IDLE


def test_estop_requires_reset_and_homing_before_start() -> None:
    sm = WorkcellStateMachine(LineState.AUTO_RUN)

    res = sm.apply(StationCommand.E_STOP)
    assert res.current_state == LineState.E_STOP
    assert res.fault == FaultCode.E_STOP_ACTIVE

    with pytest.raises(InvalidTransitionError):
        sm.apply(StationCommand.START)

    with pytest.raises(InvalidTransitionError):
        sm.apply(StationCommand.TRIGGER_FAULT, FaultCode.CONVEYOR_JAM)

    sm.apply(StationCommand.RESET)
    assert sm.state == LineState.HOMING
    assert sm.fault == FaultCode.NONE

    sm.apply(StationCommand.HOME)
    assert sm.state == LineState.IDLE

    sm.apply(StationCommand.START)
    assert sm.state == LineState.AUTO_RUN


def test_fault_requires_explicit_code_and_reset() -> None:
    sm = WorkcellStateMachine(LineState.AUTO_RUN)

    with pytest.raises(InvalidTransitionError):
        sm.apply(StationCommand.TRIGGER_FAULT, FaultCode.NONE)

    sm.apply(StationCommand.TRIGGER_FAULT, FaultCode.CONVEYOR_JAM)
    assert sm.state == LineState.FAULT
    assert sm.fault == FaultCode.CONVEYOR_JAM

    with pytest.raises(InvalidTransitionError):
        sm.apply(StationCommand.START)

    sm.apply(StationCommand.RESET)
    assert sm.state == LineState.HOMING
    assert sm.fault == FaultCode.NONE
