from __future__ import annotations

import asyncio
import contextlib
import socket

from pymodbus.server import ModbusTcpServer
from pymodbus.simulator import DataType, SimData, SimDevice

from open_workcell.core.models import (
    FaultCode,
    InspectionVerdict,
    LineState,
    StationCommand,
)
from open_workcell.core.state_machine import InvalidTransitionError
from open_workcell.plc.line_sim import ConveyorLineSimulator

# Holding register addresses (0-based)
REG_STATE = 0
REG_FAULT = 1
REG_SPEED_MMPS = 2
REG_TEMP_X10 = 3
REG_VIB_X100 = 4
REG_CURRENT_X100 = 5
REG_TOTAL_PARTS = 6
REG_GOOD_PARTS = 7
REG_REJECTED_PARTS = 8
REG_COMMAND = 9

# Coil addresses (0-based)
COIL_DIVERTER = 0
COIL_REJECT_TRIGGER = 1
COIL_ESTOP = 2

_FC_COIL = 1
_FC_HOLDING_REG = 3
_DEFAULT_DEVICE_ID = 1

STATE_TO_CODE: dict[LineState, int] = {state: idx for idx, state in enumerate(LineState)}
FAULT_TO_CODE: dict[FaultCode, int] = {fault: idx for idx, fault in enumerate(FaultCode)}
CODE_TO_COMMAND: dict[int, StationCommand] = {
    idx + 1: cmd for idx, cmd in enumerate(StationCommand)
}
COMMAND_TO_CODE: dict[StationCommand, int] = {
    cmd: code for code, cmd in CODE_TO_COMMAND.items()
}


def _find_free_port(host: str) -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind((host, 0))
        return int(sock.getsockname()[1])


class ModbusPlcServer:
    """Async Modbus TCP server synchronizing holding registers and coils with the PLC sim."""

    def __init__(
        self,
        simulator: ConveyorLineSimulator,
        host: str = "127.0.0.1",
        port: int = 0,
        poll_interval_s: float = 0.02,
    ) -> None:
        self._sim = simulator
        self._host = host
        self._requested_port = port
        self._bound_port: int | None = None
        self._poll_interval_s = poll_interval_s

        self._device = SimDevice(
            id=0,
            simdata=(
                [SimData(0, count=8, values=False, datatype=DataType.BITS)],
                [SimData(0, count=1, values=False, datatype=DataType.BITS)],
                [SimData(0, count=16, values=0, datatype=DataType.REGISTERS)],
                [SimData(0, count=1, values=0, datatype=DataType.REGISTERS)],
            ),
        )
        self._server: ModbusTcpServer | None = None
        self._serve_task: asyncio.Task[None] | None = None
        self._sync_task: asyncio.Task[None] | None = None

    @property
    def port(self) -> int:
        if self._bound_port is None:
            raise RuntimeError("ModbusPlcServer has not been started")
        return self._bound_port

    async def start(self) -> int:
        if self._server is not None:
            return self.port

        bind_port = self._requested_port or _find_free_port(self._host)
        self._bound_port = bind_port

        self._server = ModbusTcpServer(self._device, address=(self._host, bind_port))
        await self._sync_registers_from_sim()
        self._serve_task = asyncio.create_task(self._server.serve_forever())
        await asyncio.sleep(0.05)
        self._sync_task = asyncio.create_task(self._sync_loop())
        return bind_port

    async def stop(self) -> None:
        if self._sync_task is not None:
            self._sync_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._sync_task
            self._sync_task = None

        if self._server is not None:
            await self._server.shutdown()
            self._server = None

        if self._serve_task is not None:
            self._serve_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._serve_task
            self._serve_task = None

        self._bound_port = None

    async def _sync_loop(self) -> None:
        while True:
            await self._process_client_writes()
            self._sim.step(self._poll_interval_s)
            await self._sync_registers_from_sim()
            await asyncio.sleep(self._poll_interval_s)

    async def _process_client_writes(self) -> None:
        assert self._server is not None
        ctx = self._server.context

        cmd_vals = await ctx.async_getValues(_DEFAULT_DEVICE_ID, _FC_HOLDING_REG, REG_COMMAND, 1)
        if isinstance(cmd_vals, list) and cmd_vals and int(cmd_vals[0]) != 0:
            cmd_code = int(cmd_vals[0])
            await ctx.async_setValues(_DEFAULT_DEVICE_ID, _FC_HOLDING_REG, REG_COMMAND, [0])
            cmd = CODE_TO_COMMAND.get(cmd_code)
            if cmd is not None:
                fault = (
                    FaultCode.CONVEYOR_JAM
                    if cmd == StationCommand.TRIGGER_FAULT
                    else FaultCode.NONE
                )
                with contextlib.suppress(InvalidTransitionError):
                    self._sim.apply_command(cmd, fault=fault)

        coils = await ctx.async_getValues(_DEFAULT_DEVICE_ID, _FC_COIL, 0, 3)
        if isinstance(coils, list) and len(coils) >= 3:
            reject_trigger = bool(coils[COIL_REJECT_TRIGGER])
            estop_coil = bool(coils[COIL_ESTOP])

            if estop_coil and self._sim.state != LineState.E_STOP:
                self._sim.apply_command(StationCommand.E_STOP)

            if reject_trigger:
                await ctx.async_setValues(
                    _DEFAULT_DEVICE_ID, _FC_COIL, COIL_REJECT_TRIGGER, [False]
                )
                self._sim.record_inspection(InspectionVerdict.REJECT_SCRATCH)

    async def _sync_registers_from_sim(self) -> None:
        assert self._server is not None
        ctx = self._server.context
        snap = self._sim.snapshot()
        await ctx.async_setValues(
            _DEFAULT_DEVICE_ID,
            _FC_HOLDING_REG,
            REG_STATE,
            [
                STATE_TO_CODE[snap.state],
                FAULT_TO_CODE[snap.fault],
                int(round(snap.conveyor_speed_mps * 1000.0)),
                int(round(snap.motor_temp_c * 10.0)),
                int(round(snap.motor_vibration_rms * 100.0)),
                int(round(snap.motor_current_a * 100.0)),
                snap.total_parts,
                snap.good_parts,
                snap.rejected_parts,
            ],
        )
        await ctx.async_setValues(
            _DEFAULT_DEVICE_ID, _FC_COIL, COIL_DIVERTER, [snap.diverter_active]
        )
        await ctx.async_setValues(
            _DEFAULT_DEVICE_ID, _FC_COIL, COIL_ESTOP, [snap.state == LineState.E_STOP]
        )
