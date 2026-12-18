from __future__ import annotations

import asyncio

import pytest
from asyncua import ua
from asyncua.client.client import Client
from pymodbus.client import AsyncModbusTcpClient

from open_workcell.core.models import (
    ControlCommand,
    FaultCode,
    LineState,
    StationCommand,
)
from open_workcell.ot import (
    COIL_ESTOP_CMD,
    COIL_FAULT_RESET_PULSE,
    COIL_PUSHER_CMD,
    COMMAND_TO_CODE,
    DI_PE_AOI,
    DI_PUSHER_EXTENDED,
    DI_TORQUE_ENABLED,
    FAULT_TO_CODE,
    HR_BELT_SPEED_SP_MMPS,
    HR_INJECT_PHYSICAL_FAULT,
    HR_STATION_CMD,
    IR_BELT_SPEED_MMPS,
    IR_FAULT_CODE,
    IR_MOTOR_CURRENT_MA,
    IR_PUSHER_POS_MM,
    IR_STATE_CODE,
    STATE_TO_CODE,
    ModbusOtServer,
    OpcUaOtServer,
)
from open_workcell.plc import PlcConfig, PlcRuntime
from open_workcell.robotics.spec import WorkcellConfig, workpiece_body_name
from open_workcell.runtime import PhysicsPlant


def test_plc_runtime_coupled_physical_jam_trips_fault_and_recovers() -> None:
    plant = PhysicsPlant(config=WorkcellConfig())
    plc = PlcRuntime(plant, PlcConfig(jam_stall_duration_s=0.16), initial_state=LineState.INIT)

    plant.bus.submit_command(ControlCommand(command=StationCommand.INITIALIZE, source="test"))
    for _ in range(10):
        plc.scan_once(step_plant=True)
    assert plc.state == LineState.IDLE

    plant.bus.submit_command(ControlCommand(command=StationCommand.START, source="test"))
    snap = plc.scan_once(step_plant=True)
    for _ in range(30):
        snap = plc.scan_once(step_plant=True)
    assert snap.state == LineState.AUTO_RUN
    assert snap.sensors.belt_speed_mps > 0.30

    # Engage physical jam shoe -> real MuJoCo actuator torque spikes -> PLC latches CONVEYOR_JAM.
    plc.inject_physical_jam(True)
    for _ in range(30):
        snap = plc.scan_once(step_plant=True)
        if snap.state == LineState.FAULT:
            break
    assert snap.state == LineState.FAULT
    assert snap.fault == FaultCode.CONVEYOR_JAM
    assert snap.actuators.torque_enable is False

    # RESET blocked while physical jam is still engaged; succeeds once jam is cleared.
    plant.bus.submit_command(ControlCommand(command=StationCommand.RESET, source="test"))
    snap = plc.scan_once(step_plant=True)
    assert snap.state == LineState.FAULT

    plc.inject_physical_jam(False)
    plant.bus.submit_command(ControlCommand(command=StationCommand.RESET, source="test"))
    for _ in range(15):
        snap = plc.scan_once(step_plant=True)
    assert snap.state == LineState.IDLE


async def test_modbus_tcp_wire_controls_real_mujoco_belt_pusher_jam_and_estop() -> None:
    plant = PhysicsPlant(config=WorkcellConfig())
    plc = PlcRuntime(plant, PlcConfig(jam_stall_duration_s=0.16), initial_state=LineState.IDLE)
    server = ModbusOtServer(plc, sync_interval_s=0.015, drive_plc_scan=True)
    port = await server.start()
    y0 = float(plant.data.body(workpiece_body_name(0)).xpos[1])

    try:
        client = AsyncModbusTcpClient("127.0.0.1", port=port)
        assert await client.connect()
        try:
            # Start line and set belt speed to 420 mm/s over real Modbus TCP.
            await client.write_register(HR_BELT_SPEED_SP_MMPS, 420)
            await client.write_register(HR_STATION_CMD, COMMAND_TO_CODE[StationCommand.START])

            for _ in range(60):
                ir = await client.read_input_registers(0, count=12)
                di = await client.read_discrete_inputs(0, count=9)
                if (
                    not ir.isError()
                    and ir.registers[IR_STATE_CODE] == STATE_TO_CODE[LineState.AUTO_RUN]
                    and ir.registers[IR_BELT_SPEED_MMPS] > 300
                    and float(plant.data.body(workpiece_body_name(0)).xpos[1]) > y0 + 0.05
                ):
                    break
                await asyncio.sleep(0.025)

            ir = await client.read_input_registers(0, count=12)
            di = await client.read_discrete_inputs(0, count=9)
            assert ir.registers[IR_STATE_CODE] == STATE_TO_CODE[LineState.AUTO_RUN]
            assert ir.registers[IR_BELT_SPEED_MMPS] > 300
            assert ir.registers[IR_MOTOR_CURRENT_MA] > 1000
            assert di.bits[DI_TORQUE_ENABLED] is True
            assert float(plant.data.body(workpiece_body_name(0)).xpos[1]) > y0 + 0.05

            # Actuate pneumatic pusher via Modbus coil and confirm real physical MuJoCo slide.
            await client.write_coil(COIL_PUSHER_CMD, True)
            for _ in range(50):
                di = await client.read_discrete_inputs(0, count=9)
                if di.bits[DI_PUSHER_EXTENDED]:
                    break
                await asyncio.sleep(0.025)
            ir = await client.read_input_registers(0, count=12)
            assert ir.registers[IR_PUSHER_POS_MM] >= 165
            await client.write_coil(COIL_PUSHER_CMD, False)

            # Inject physical jam over Modbus HR -> real torque spike trips CONVEYOR_JAM.
            await client.write_register(HR_INJECT_PHYSICAL_FAULT, 1)
            for _ in range(60):
                ir = await client.read_input_registers(0, count=12)
                if ir.registers[IR_STATE_CODE] == STATE_TO_CODE[LineState.FAULT]:
                    break
                await asyncio.sleep(0.025)
            ir = await client.read_input_registers(0, count=12)
            assert ir.registers[IR_STATE_CODE] == STATE_TO_CODE[LineState.FAULT]
            assert ir.registers[IR_FAULT_CODE] == FAULT_TO_CODE[FaultCode.CONVEYOR_JAM]

            # Clear jam, fire E-STOP coil, then RESET coil back to IDLE.
            await client.write_register(HR_INJECT_PHYSICAL_FAULT, 2)
            await client.write_coil(COIL_ESTOP_CMD, True)
            for _ in range(50):
                ir = await client.read_input_registers(0, count=12)
                if (
                    ir.registers[IR_STATE_CODE] == STATE_TO_CODE[LineState.E_STOP]
                    and ir.registers[IR_BELT_SPEED_MMPS] < 20
                ):
                    break
                await asyncio.sleep(0.025)
            ir = await client.read_input_registers(0, count=12)
            assert ir.registers[IR_STATE_CODE] == STATE_TO_CODE[LineState.E_STOP]
            assert ir.registers[IR_BELT_SPEED_MMPS] < 20

            await client.write_coil(COIL_FAULT_RESET_PULSE, True)
            for _ in range(50):
                ir = await client.read_input_registers(0, count=12)
                if ir.registers[IR_STATE_CODE] == STATE_TO_CODE[LineState.IDLE]:
                    break
                await asyncio.sleep(0.025)
            ir = await client.read_input_registers(0, count=12)
            assert ir.registers[IR_STATE_CODE] == STATE_TO_CODE[LineState.IDLE]
            # Confirm DI_PE_AOI index is readable boolean.
            di = await client.read_discrete_inputs(0, count=9)
            assert isinstance(di.bits[DI_PE_AOI], bool)
        finally:
            client.close()
    finally:
        await server.stop()


async def test_opcua_wire_methods_and_nodes_drive_real_mujoco_plant() -> None:
    plant = PhysicsPlant(config=WorkcellConfig())
    plc = PlcRuntime(plant, PlcConfig(), initial_state=LineState.IDLE)
    server = OpcUaOtServer(plc, sync_interval_s=0.02, drive_plc_scan=True)
    endpoint = await server.start()

    try:
        async with Client(url=endpoint) as client:
            ns = await client.get_namespace_index(OpcUaOtServer.NAMESPACE_URI)
            workcell = await client.nodes.objects.get_child([f"{ns}:Workcell"])
            conv = await workcell.get_child([f"{ns}:Conveyor"])
            safety = await workcell.get_child([f"{ns}:Safety"])

            sp_node = await conv.get_child([f"{ns}:SpeedSetpointMps"])
            actual_speed = await conv.get_child([f"{ns}:ActualSpeedMps"])
            state_node = await safety.get_child([f"{ns}:State"])
            torque_en = await safety.get_child([f"{ns}:TorqueEnabled"])
            send_cmd = await safety.get_child([f"{ns}:SendCommand"])
            trigger_estop = await safety.get_child([f"{ns}:TriggerEstop"])

            await sp_node.write_value(0.45, ua.VariantType.Double)
            ok = await safety.call_method(send_cmd, ua.Variant("START", ua.VariantType.String))
            assert ok is True

            for _ in range(50):
                spd = float(await actual_speed.read_value())
                if spd > 0.30:
                    break
                await asyncio.sleep(0.03)

            assert await state_node.read_value() == LineState.AUTO_RUN.value
            assert float(await actual_speed.read_value()) > 0.30
            assert bool(await torque_en.read_value()) is True

            await safety.call_method(trigger_estop)
            for _ in range(60):
                st = await state_node.read_value()
                spd = float(await actual_speed.read_value())
                if st == LineState.E_STOP.value and spd < 0.04:
                    break
                await asyncio.sleep(0.03)

            assert await state_node.read_value() == LineState.E_STOP.value
            assert bool(await torque_en.read_value()) is False
            assert float(await actual_speed.read_value()) == pytest.approx(0.0, abs=0.05)
    finally:
        await server.stop()


async def test_concurrent_modbus_and_opcua_stay_synchronized_without_clobbering() -> None:
    from open_workcell.cli.fault import (
        clear_fault_modbus,
        clear_fault_opcua,
        inject_fault_modbus,
        inject_fault_opcua,
        read_status_modbus,
        read_status_opcua,
    )

    plant = PhysicsPlant(config=WorkcellConfig())
    plc = PlcRuntime(plant, PlcConfig(jam_stall_duration_s=0.16), initial_state=LineState.IDLE)
    modbus = ModbusOtServer(plc, sync_interval_s=0.015, drive_plc_scan=True)
    opcua = OpcUaOtServer(plc, sync_interval_s=0.025, drive_plc_scan=False)

    mb_port = await modbus.start()
    ua_endpoint = await opcua.start()
    ua_port = int(ua_endpoint.split(":")[2].split("/")[0])

    try:
        # Start via Modbus and set speed via OPC-UA; Modbus must mirror rather than clobber it.
        mb = AsyncModbusTcpClient("127.0.0.1", port=mb_port)
        assert await mb.connect()
        try:
            await mb.write_register(HR_STATION_CMD, COMMAND_TO_CODE[StationCommand.START])
            async with Client(url=ua_endpoint) as ua_client:
                ns = await ua_client.get_namespace_index(OpcUaOtServer.NAMESPACE_URI)
                workcell = await ua_client.nodes.objects.get_child([f"{ns}:Workcell"])
                conv = await workcell.get_child([f"{ns}:Conveyor"])
                sp_node = await conv.get_child([f"{ns}:SpeedSetpointMps"])
                await sp_node.write_value(0.52, ua.VariantType.Double)

            for _ in range(50):
                hr = await mb.read_holding_registers(HR_BELT_SPEED_SP_MMPS, count=1)
                if not hr.isError() and hr.registers[0] == 520:
                    break
                await asyncio.sleep(0.025)
            hr = await mb.read_holding_registers(HR_BELT_SPEED_SP_MMPS, count=1)
            assert hr.registers[0] == 520
        finally:
            mb.close()

        # Inject physical jam via Modbus helper; OPC-UA must NOT overwrite it back to False.
        await inject_fault_modbus("127.0.0.1", mb_port, "jam")
        for _ in range(60):
            st = await read_status_opcua("127.0.0.1", ua_port)
            if st["state"] == LineState.FAULT.value:
                break
            await asyncio.sleep(0.025)
        st_ua = await read_status_opcua("127.0.0.1", ua_port)
        assert st_ua["state"] == LineState.FAULT.value
        assert st_ua["fault"] == FaultCode.CONVEYOR_JAM.value

        # Clear jam & reset via OPC-UA helper; confirm recovery over Modbus status helper.
        await clear_fault_opcua("127.0.0.1", ua_port, "all")
        for _ in range(50):
            st_mb = await read_status_modbus("127.0.0.1", mb_port)
            if st_mb["state"] == LineState.IDLE.value:
                break
            await asyncio.sleep(0.025)
        st_mb = await read_status_modbus("127.0.0.1", mb_port)
        assert st_mb["state"] == LineState.IDLE.value

        # Inject E-STOP via OPC-UA helper and clear via Modbus helper.
        await inject_fault_opcua("127.0.0.1", ua_port, "estop")
        for _ in range(40):
            st_mb = await read_status_modbus("127.0.0.1", mb_port)
            if st_mb["state"] == LineState.E_STOP.value:
                break
            await asyncio.sleep(0.02)
        assert (await read_status_modbus("127.0.0.1", mb_port))["state"] == LineState.E_STOP.value

        await clear_fault_modbus("127.0.0.1", mb_port, "reset")
        for _ in range(50):
            st_ua = await read_status_opcua("127.0.0.1", ua_port)
            if st_ua["state"] == LineState.IDLE.value:
                break
            await asyncio.sleep(0.025)
        assert (await read_status_opcua("127.0.0.1", ua_port))["state"] == LineState.IDLE.value
    finally:
        await opcua.stop()
        await modbus.stop()


def test_plc_runtime_interlocks_jog_pause_analytics_and_clamping() -> None:
    from open_workcell.core.models import SafetyInterlockStatus
    from open_workcell.plc.runtime import rad_to_mrad_i16

    assert rad_to_mrad_i16(float("nan")) == 0
    assert rad_to_mrad_i16(1.5) == 1500

    plant = PhysicsPlant(config=WorkcellConfig())
    plc = PlcRuntime(plant, PlcConfig(), initial_state=LineState.IDLE)

    # MANUAL_JOG caps belt speed at max_jog_belt_speed_mps (0.25 m/s) even if setpoint is higher.
    plc.set_belt_speed_setpoint(0.55)
    plc.set_jog_targets(arm_rad=(0.1, -0.9, 1.0, -1.2, -1.4, 0.0), gripper_m=0.015)
    plant.bus.submit_command(ControlCommand(command=StationCommand.ENTER_MANUAL_JOG, source="test"))
    snap = plc.scan_once(step_plant=True)
    assert snap.state == LineState.MANUAL_JOG
    assert snap.actuators.conveyor_omega_rads <= (0.25 / plant.cfg.roller_radius) + 1e-6

    # Return to IDLE, enter AUTO_RUN with custom auto arm targets, PAUSE, and RESUME.
    plant.bus.submit_command(ControlCommand(command=StationCommand.STOP, source="test"))
    plc.scan_once(step_plant=True)
    assert plc.state == LineState.IDLE

    plc.set_auto_targets(arm_rad=plant.cfg.home_qpos, gripper_m=(0.02, 0.02))
    plc.update_analytics(oee=0.87, anomaly_score=0.12, is_anomaly=False)
    plant.bus.submit_command(ControlCommand(command=StationCommand.START, source="test"))
    snap = plc.scan_once(step_plant=True)
    assert snap.state == LineState.AUTO_RUN
    assert snap.oee == pytest.approx(0.87)
    assert snap.anomaly_score == pytest.approx(0.12)

    plant.bus.submit_command(ControlCommand(command=StationCommand.PAUSE, source="test"))
    snap = plc.scan_once(step_plant=True)
    assert snap.state == LineState.PAUSE

    plant.bus.submit_command(ControlCommand(command=StationCommand.RESUME, source="test"))
    snap = plc.scan_once(step_plant=True)
    assert snap.state == LineState.AUTO_RUN

    # Opening guard interlock immediately forces E_STOP and disables torque.
    plc.set_safety_interlocks(SafetyInterlockStatus(guard_closed=False))
    snap = plc.scan_once(step_plant=True)
    assert snap.state == LineState.E_STOP
    assert snap.actuators.torque_enable is False

    # Close guard -> RESET -> HOMING -> IDLE.
    plc.set_safety_interlocks(SafetyInterlockStatus(guard_closed=True))
    plant.bus.submit_command(ControlCommand(command=StationCommand.RESET, source="test"))
    for _ in range(25):
        snap = plc.scan_once(step_plant=True)
    assert snap.state == LineState.IDLE


def test_fault_cli_commands_and_validation(monkeypatch: pytest.MonkeyPatch) -> None:
    import json

    from typer.testing import CliRunner

    import open_workcell.cli.fault as fault_mod
    from open_workcell.cli.main import app

    runner = CliRunner()
    calls: list[tuple[str, str, int, str]] = []

    async def fake_inject(host: str, port: int, kind: str) -> None:
        calls.append(("inject", host, port, kind))

    async def fake_clear(host: str, port: int, kind: str) -> None:
        calls.append(("clear", host, port, kind))

    async def fake_status(host: str, port: int) -> dict[str, object]:
        calls.append(("status", host, port, "ok"))
        return {
            "via": "modbus",
            "state": "AUTO_RUN",
            "fault": "NONE",
            "belt_speed_mps": 0.4,
            "motor_current_a": 1.8,
            "motor_temp_c": 34.5,
        }

    monkeypatch.setattr(fault_mod, "inject_fault_modbus", fake_inject)
    monkeypatch.setattr(fault_mod, "clear_fault_modbus", fake_clear)
    monkeypatch.setattr(fault_mod, "read_status_modbus", fake_status)

    res = runner.invoke(app, ["fault", "inject", "jam", "--via", "modbus"])
    assert res.exit_code == 0
    assert ("inject", "127.0.0.1", 5020, "jam") in calls

    res = runner.invoke(app, ["fault", "clear", "all", "--via", "modbus", "--port", "5021"])
    assert res.exit_code == 0
    assert ("clear", "127.0.0.1", 5021, "all") in calls

    res = runner.invoke(app, ["fault", "status", "--via", "modbus", "--json"])
    assert res.exit_code == 0
    parsed = json.loads(res.stdout)
    assert parsed["state"] == "AUTO_RUN"

    res = runner.invoke(app, ["fault", "status", "--via", "modbus"])
    assert res.exit_code == 0
    assert "state=AUTO_RUN" in res.stdout

    assert runner.invoke(app, ["fault", "inject", "bad"]).exit_code == 2
    assert runner.invoke(app, ["fault", "inject", "jam", "--via", "bad"]).exit_code == 2
    assert runner.invoke(app, ["fault", "clear", "bad"]).exit_code == 2
    assert runner.invoke(app, ["fault", "status", "--via", "bad"]).exit_code == 2


def test_plc_safety_regressions_priority_estop_stop_home_complete_and_nan() -> None:
    from open_workcell.core.models import PlantSensorFrame
    from open_workcell.plc.runtime import clamp_i16, clamp_u16

    assert clamp_i16(float("nan")) == 0
    assert clamp_i16(float("inf")) == 0
    assert clamp_u16(float("nan")) == 0

    plant = PhysicsPlant(config=WorkcellConfig())
    plc = PlcRuntime(plant, PlcConfig(), initial_state=LineState.IDLE)

    # 1. Stale RESET queued before E_STOP in the same scan must NOT undo STO.
    plant.bus.submit_command(ControlCommand(command=StationCommand.START, source="test"))
    plc.scan_once(step_plant=True)
    assert plc.state == LineState.AUTO_RUN

    plant.bus.submit_command(ControlCommand(command=StationCommand.RESET, source="stale"))
    plant.bus.submit_command(ControlCommand(command=StationCommand.E_STOP, source="safety"))
    snap = plc.scan_once(step_plant=True)
    assert snap.state == LineState.E_STOP
    assert snap.actuators.torque_enable is False

    # 2. External HOME_COMPLETE cannot bypass physical homing tolerance.
    plant.bus.submit_command(ControlCommand(command=StationCommand.RESET, source="test"))
    plc.scan_once(step_plant=False)
    assert plc.state == LineState.HOMING
    plant.bus.submit_command(ControlCommand(command=StationCommand.HOME_COMPLETE, source="spoof"))
    # Feed a sensor frame with large arm error; homing must NOT complete.
    bad_arm_frame = PlantSensorFrame(sim_time_s=0.1, arm_qpos_rad=(1.5, 0.0, 0.0, 0.0, 0.0, 0.0))
    plant.bus.publish_sensors(bad_arm_frame)
    snap = plc.scan_once(step_plant=False)
    assert snap.state == LineState.HOMING

    # 3. Stale START queued alongside STOP in the same scan must NOT start motion.
    plc2 = PlcRuntime(
        PhysicsPlant(config=WorkcellConfig()), PlcConfig(), initial_state=LineState.IDLE
    )
    plc2.bus.submit_command(ControlCommand(command=StationCommand.START, source="stale"))
    plc2.bus.submit_command(ControlCommand(command=StationCommand.STOP, source="safety"))
    snap2 = plc2.scan_once(step_plant=True)
    assert snap2.state == LineState.IDLE

    # 4. Non-finite inputs must be ignored (never setting max speed or infinite thermal load).
    plc2.set_belt_speed_setpoint(0.35)
    plc2.set_belt_speed_setpoint(float("nan"))
    plc2.set_belt_speed_setpoint(float("inf"))
    assert plc2.belt_speed_setpoint_mps == pytest.approx(0.35)
    plc2.set_thermal_load(float("inf"))
    assert plc2.thermal_load_multiplier == pytest.approx(1.0)

    # 5. Overheat, robot collision, and rising-edge bin-touch counters.
    plc2.bus.publish_sensors(
        PlantSensorFrame(
            sim_time_s=0.2, touch_good_bin_n=1.2, touch_reject_bin_n=0.9, motor_temp_c=40.0
        )
    )
    snap_cnt = plc2.scan_once(step_plant=False)
    assert snap_cnt.good_parts == 1
    assert snap_cnt.rejected_parts == 1
    assert snap_cnt.total_parts == 2
    # Sustained touch must NOT double-count.
    snap_cnt2 = plc2.scan_once(step_plant=False)
    assert snap_cnt2.total_parts == 2

    plc2.bus.publish_sensors(PlantSensorFrame(sim_time_s=0.3, motor_temp_c=90.0))
    snap_oh = plc2.scan_once(step_plant=False)
    assert snap_oh.state == LineState.FAULT
    assert snap_oh.fault == FaultCode.MOTOR_OVERHEAT


async def test_cross_protocol_modbus_estop_opcua_reset_clear_all_and_jog_regs() -> None:
    from open_workcell.cli.fault import (
        clear_fault_modbus,
        clear_fault_opcua,
        inject_fault_modbus,
        read_status_modbus,
        read_status_opcua,
    )
    from open_workcell.ot import COIL_GRIPPER_CLOSE, HR_JOG_JPOS_START

    plant = PhysicsPlant(config=WorkcellConfig())
    plc = PlcRuntime(plant, PlcConfig(jam_stall_duration_s=0.16), initial_state=LineState.IDLE)
    modbus = ModbusOtServer(plc, sync_interval_s=0.015, drive_plc_scan=True)
    opcua = OpcUaOtServer(plc, sync_interval_s=0.025, drive_plc_scan=False)

    mb_port = await modbus.start()
    ua_endpoint = await opcua.start()
    ua_port = int(ua_endpoint.split(":")[2].split("/")[0])

    try:
        # 1. OPC-UA SendCommand must reject internal-only HOME_COMPLETE and TRIGGER_FAULT.
        async with Client(url=ua_endpoint) as ua_client:
            ns = await ua_client.get_namespace_index(OpcUaOtServer.NAMESPACE_URI)
            workcell = await ua_client.nodes.objects.get_child([f"{ns}:Workcell"])
            safety = await workcell.get_child([f"{ns}:Safety"])
            send_cmd = await safety.get_child([f"{ns}:SendCommand"])
            assert (
                await safety.call_method(
                    send_cmd, ua.Variant("HOME_COMPLETE", ua.VariantType.String)
                )
                is False
            )
            assert (
                await safety.call_method(
                    send_cmd, ua.Variant("TRIGGER_FAULT", ua.VariantType.String)
                )
                is False
            )

        # 2. Modbus E-STOP coil -> OPC-UA ResetSafety must cleanly reach IDLE (no infinite loop).
        await inject_fault_modbus("127.0.0.1", mb_port, "estop")
        for _ in range(40):
            if (await read_status_opcua("127.0.0.1", ua_port))["state"] == LineState.E_STOP.value:
                break
            await asyncio.sleep(0.02)
        assert (await read_status_opcua("127.0.0.1", ua_port))["state"] == LineState.E_STOP.value

        await clear_fault_opcua("127.0.0.1", ua_port, "reset")
        for _ in range(60):
            if (await read_status_modbus("127.0.0.1", mb_port))["state"] == LineState.IDLE.value:
                break
            await asyncio.sleep(0.025)
        assert (await read_status_modbus("127.0.0.1", mb_port))["state"] == LineState.IDLE.value

        # 3. Inject jam via Modbus -> clear_fault_modbus("all") must clear jam AND reset.
        mb = AsyncModbusTcpClient("127.0.0.1", port=mb_port)
        assert await mb.connect()
        try:
            await mb.write_register(HR_STATION_CMD, COMMAND_TO_CODE[StationCommand.START])
            for _ in range(40):
                if (await read_status_modbus("127.0.0.1", mb_port))[
                    "state"
                ] == LineState.AUTO_RUN.value:
                    break
                await asyncio.sleep(0.02)
            await inject_fault_modbus("127.0.0.1", mb_port, "jam")
            for _ in range(60):
                if (await read_status_modbus("127.0.0.1", mb_port))[
                    "state"
                ] == LineState.FAULT.value:
                    break
                await asyncio.sleep(0.025)
            assert (await read_status_modbus("127.0.0.1", mb_port))[
                "fault"
            ] == FaultCode.CONVEYOR_JAM.value

            await clear_fault_modbus("127.0.0.1", mb_port, "all")
            for _ in range(60):
                if (await read_status_modbus("127.0.0.1", mb_port))[
                    "state"
                ] == LineState.IDLE.value:
                    break
                await asyncio.sleep(0.025)
            assert (await read_status_modbus("127.0.0.1", mb_port))["state"] == LineState.IDLE.value
            assert plc.jam_injected is False

            # 4. Modbus jog to all-zeros + independent COIL_GRIPPER_CLOSE without clobbering.
            await mb.write_register(
                HR_STATION_CMD, COMMAND_TO_CODE[StationCommand.ENTER_MANUAL_JOG]
            )
            await mb.write_coil(COIL_GRIPPER_CLOSE, True)
            await mb.write_registers(HR_JOG_JPOS_START, [0, 0, 0, 0, 0, 0])
            for _ in range(40):
                snap = plc.bus.latest_snapshot()
                if (
                    snap.state == LineState.MANUAL_JOG
                    and snap.actuators.arm_target_rad == (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
                    and snap.actuators.gripper_target_m[0] == pytest.approx(0.005)
                ):
                    break
                await asyncio.sleep(0.02)
            snap = plc.bus.latest_snapshot()
            assert snap.state == LineState.MANUAL_JOG
            assert snap.actuators.arm_target_rad == (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
            assert snap.actuators.gripper_target_m[0] == pytest.approx(0.005)
        finally:
            mb.close()
    finally:
        await opcua.stop()
        await modbus.stop()
