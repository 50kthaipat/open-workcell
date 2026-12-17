from __future__ import annotations

import asyncio

import pytest
from asyncua import Client, ua
from pymodbus.client import AsyncModbusTcpClient

from open_workcell.core.models import (
    FaultCode,
    InspectionVerdict,
    LineState,
    StationCommand,
)
from open_workcell.plc import (
    COIL_DIVERTER,
    COIL_ESTOP,
    COIL_REJECT_TRIGGER,
    COMMAND_TO_CODE,
    REG_COMMAND,
    REG_FAULT,
    REG_GOOD_PARTS,
    REG_REJECTED_PARTS,
    REG_SPEED_MMPS,
    REG_STATE,
    REG_TEMP_X10,
    REG_TOTAL_PARTS,
    ConveyorLineSimulator,
    ModbusPlcServer,
    OpcUaPlcServer,
)
from open_workcell.plc.modbus_server import FAULT_TO_CODE, STATE_TO_CODE


def test_conveyor_simulator_fault_injection_and_estop_recovery() -> None:
    sim = ConveyorLineSimulator()
    assert sim.state == LineState.INIT

    sim.apply_command(StationCommand.HOME)
    sim.apply_command(StationCommand.HOME)
    sim.apply_command(StationCommand.START)
    for _ in range(25):
        snap = sim.step(0.1)

    assert snap.state == LineState.AUTO_RUN
    assert snap.conveyor_speed_mps == pytest.approx(0.45, abs=0.02)
    assert snap.motor_temp_c == pytest.approx(44.0, abs=1.0)

    sim.record_inspection(InspectionVerdict.PASS)
    snap = sim.record_inspection(InspectionVerdict.REJECT_MISALIGNED)
    assert snap.total_parts == 2
    assert snap.good_parts == 1
    assert snap.rejected_parts == 1
    assert snap.diverter_active

    sim.inject_fault(FaultCode.MOTOR_OVERHEAT)
    for _ in range(30):
        snap = sim.step(0.1)
    assert snap.state == LineState.FAULT
    assert snap.fault == FaultCode.MOTOR_OVERHEAT
    assert snap.conveyor_speed_mps == 0.0
    assert snap.motor_temp_c > 85.0

    sim.inject_fault(FaultCode.E_STOP_ACTIVE)
    snap = sim.snapshot()
    assert snap.state == LineState.E_STOP
    assert snap.fault == FaultCode.E_STOP_ACTIVE

    sim.apply_command(StationCommand.RESET)
    sim.apply_command(StationCommand.HOME)
    sim.apply_command(StationCommand.START)
    assert sim.state == LineState.AUTO_RUN
    assert sim.fault == FaultCode.NONE


def test_modbus_tcp_server_live_read_write_and_reject_trigger() -> None:
    async def scenario() -> None:
        sim = ConveyorLineSimulator(initial_state=LineState.IDLE)
        server = ModbusPlcServer(sim, poll_interval_s=0.01)
        port = await server.start()
        try:
            client = AsyncModbusTcpClient("127.0.0.1", port=port)
            assert await client.connect()
            try:
                await client.write_register(REG_COMMAND, COMMAND_TO_CODE[StationCommand.START])
                for _ in range(40):
                    regs = await client.read_holding_registers(REG_STATE, count=9)
                    if (
                        not regs.isError()
                        and regs.registers[REG_STATE] == STATE_TO_CODE[LineState.AUTO_RUN]
                        and regs.registers[REG_SPEED_MMPS] > 150
                    ):
                        break
                    await asyncio.sleep(0.025)

                regs = await client.read_holding_registers(REG_STATE, count=9)
                assert not regs.isError()
                assert regs.registers[REG_STATE] == STATE_TO_CODE[LineState.AUTO_RUN]
                assert regs.registers[REG_SPEED_MMPS] > 150
                assert regs.registers[REG_TEMP_X10] > 200

                await client.write_coil(COIL_REJECT_TRIGGER, True)
                for _ in range(30):
                    regs = await client.read_holding_registers(REG_STATE, count=9)
                    if regs.registers[REG_REJECTED_PARTS] == 1:
                        break
                    await asyncio.sleep(0.02)

                regs = await client.read_holding_registers(REG_STATE, count=9)
                coils = await client.read_coils(COIL_DIVERTER, count=3)
                assert regs.registers[REG_TOTAL_PARTS] == 1
                assert regs.registers[REG_GOOD_PARTS] == 0
                assert regs.registers[REG_REJECTED_PARTS] == 1
                assert coils.bits[COIL_DIVERTER] is True

                await client.write_coil(COIL_ESTOP, True)
                for _ in range(30):
                    regs = await client.read_holding_registers(REG_STATE, count=9)
                    if regs.registers[REG_STATE] == STATE_TO_CODE[LineState.E_STOP]:
                        break
                    await asyncio.sleep(0.02)

                regs = await client.read_holding_registers(REG_STATE, count=9)
                assert regs.registers[REG_STATE] == STATE_TO_CODE[LineState.E_STOP]
                assert regs.registers[REG_FAULT] == FAULT_TO_CODE[FaultCode.E_STOP_ACTIVE]
                assert regs.registers[REG_SPEED_MMPS] == 0
            finally:
                client.close()
        finally:
            await server.stop()

    asyncio.run(scenario())


def test_opcua_server_live_nodes_and_reject_trigger() -> None:
    async def scenario() -> None:
        sim = ConveyorLineSimulator(initial_state=LineState.AUTO_RUN)
        server = OpcUaPlcServer(sim, poll_interval_s=0.01)
        endpoint = await server.start()
        try:
            async with Client(url=endpoint) as client:
                ns = await client.get_namespace_index(OpcUaPlcServer.NAMESPACE_URI)
                objects = client.nodes.objects
                workcell = await objects.get_child([f"{ns}:Workcell"])

                state_node = await workcell.get_child([f"{ns}:State"])
                speed_node = await workcell.get_child([f"{ns}:ConveyorSpeed"])
                rejected_node = await workcell.get_child([f"{ns}:RejectedParts"])
                diverter_node = await workcell.get_child([f"{ns}:DiverterActive"])
                reject_trigger = await workcell.get_child([f"{ns}:RejectTrigger"])
                cmd_node = await workcell.get_child([f"{ns}:Command"])

                await asyncio.sleep(0.08)
                assert await state_node.read_value() == LineState.AUTO_RUN.value
                assert float(await speed_node.read_value()) > 0.2

                await reject_trigger.write_value(True, ua.VariantType.Boolean)
                await asyncio.sleep(0.08)
                assert int(await rejected_node.read_value()) == 1
                assert bool(await diverter_node.read_value()) is True

                await cmd_node.write_value(StationCommand.E_STOP.value, ua.VariantType.String)
                await asyncio.sleep(0.08)
                assert await state_node.read_value() == LineState.E_STOP.value
        finally:
            await server.stop()

    asyncio.run(scenario())
