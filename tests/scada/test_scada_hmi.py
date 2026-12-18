from __future__ import annotations

import time
from typing import Any

from fastapi.testclient import TestClient

from open_workcell.scada import StackConfig, WorkcellStack, create_scada_app


def _poll_snapshot(
    client: TestClient,
    predicate: Any,
    *,
    attempts: int = 50,
    delay_s: float = 0.03,
) -> dict[str, Any]:
    snap: dict[str, Any] = {}
    for _ in range(attempts):
        snap = client.get("/api/v1/snapshot").json()
        if predicate(snap):
            return snap
        time.sleep(delay_s)
    return snap


def test_scada_hmi_rest_websocket_cameras_faults_and_deadman_safety() -> None:
    app = create_scada_app(
        config=StackConfig(
            enable_ot_servers=False,
            enable_mqtt=False,
            db_path=":memory:",
            scan_interval_s=0.015,
        ),
        ws_interval_s=0.03,
    )

    with TestClient(app) as client:
        # 1. Static ISA-101 HMI page & health endpoint.
        idx = client.get("/")
        assert idx.status_code == 200
        assert "ISA-101" in idx.text
        assert "SIMULATION FAULT INJECTION BENCH" in idx.text
        assert client.get("/health").json()["status"] == "ok"

        # 2. Live START + setpoint update drives real MuJoCo conveyor speed.
        assert client.post("/api/v1/setpoint", json={"belt_speed_sp_mps": 0.44}).status_code == 200
        assert client.post("/api/v1/command", json={"command": "START"}).status_code == 200
        # Internal-only commands must be rejected with 400.
        assert client.post("/api/v1/command", json={"command": "HOME_COMPLETE"}).status_code == 400
        assert client.post("/api/v1/command", json={"command": "TRIGGER_FAULT"}).status_code == 400

        snap = _poll_snapshot(
            client, lambda s: s["state"] == "AUTO_RUN" and s["conveyor"]["belt_speed_mmps"] > 300.0
        )
        assert snap["state"] == "AUTO_RUN"
        assert snap["conveyor"]["belt_speed_mmps"] > 300.0
        assert snap["safety"]["torque_enabled"] is True

        # Invalid ENTER_MANUAL_JOG while in AUTO_RUN must NOT halt the belt.
        assert (
            client.post("/api/v1/command", json={"command": "ENTER_MANUAL_JOG"}).status_code == 200
        )
        time.sleep(0.06)
        snap_still_running = client.get("/api/v1/snapshot").json()
        assert snap_still_running["state"] == "AUTO_RUN"
        assert snap_still_running["conveyor"]["enabled"] is True

        # PAUSE -> RESUME round-trip.
        assert client.post("/api/v1/command", json={"command": "PAUSE"}).status_code == 200
        snap = _poll_snapshot(client, lambda s: s["state"] == "PAUSE")
        assert snap["state"] == "PAUSE"
        assert client.post("/api/v1/command", json={"command": "RESUME"}).status_code == 200
        snap = _poll_snapshot(client, lambda s: s["state"] == "AUTO_RUN")
        assert snap["state"] == "AUTO_RUN"

        # 3. Live rendered PNG cameras + spawn_defect -> REJECT_SCRATCH in AOI snapshot.
        assert (
            client.post("/api/v1/fault/inject", json={"action": "spawn_defect"}).status_code == 200
        )
        aoi_png = client.get("/api/v1/camera/aoi.png")
        assert aoi_png.status_code == 200
        assert aoi_png.content[:8] == b"\x89PNG\r\n\x1a\n"
        assert client.get("/api/v1/snapshot").json()["aoi"]["verdict"] == "REJECT_SCRATCH"

        ov_png = client.get("/api/v1/camera/overview.png")
        assert ov_png.status_code == 200
        assert ov_png.content[:8] == b"\x89PNG\r\n\x1a\n"

        # 4. Physical fault bench: engage jam -> real CONVEYOR_JAM + ACK + clear + RESET.
        assert client.post("/api/v1/fault/inject", json={"action": "jam"}).status_code == 200
        snap = _poll_snapshot(client, lambda s: s["state"] == "FAULT", attempts=60)
        assert snap["state"] == "FAULT"
        assert snap["fault"] == "CONVEYOR_JAM"
        assert client.post("/api/v1/alarms/ack").status_code == 200
        assert client.get("/api/v1/snapshot").json()["alarms"][0]["acked"] is True

        # Thermal & MQTT cut fault bench endpoints.
        assert (
            client.post("/api/v1/fault/inject", json={"action": "thermal_spike"}).status_code == 200
        )
        assert (
            client.post("/api/v1/fault/inject", json={"action": "thermal_normal"}).status_code
            == 200
        )
        assert client.post("/api/v1/fault/inject", json={"action": "mqtt_cut"}).status_code == 200
        assert (
            client.post("/api/v1/fault/inject", json={"action": "mqtt_restore"}).status_code == 200
        )
        assert client.post("/api/v1/fault/inject", json={"action": "clear_all"}).status_code == 200
        assert client.post("/api/v1/command", json={"command": "RESET"}).status_code == 200
        snap = _poll_snapshot(client, lambda s: s["state"] == "IDLE")
        assert snap["state"] == "IDLE"

        # 5. E-STOP -> physical STO -> RESET -> IDLE.
        assert client.post("/api/v1/command", json={"command": "E_STOP"}).status_code == 200
        snap = _poll_snapshot(client, lambda s: s["state"] == "E_STOP")
        assert snap["state"] == "E_STOP"
        assert snap["safety"]["torque_enabled"] is False
        assert snap["safety"]["brakes_engaged"] is True
        assert snap["alarms"][0]["code"] == "E_STOP_ACTIVE"
        assert snap["alarms"][0]["acked"] is False

        assert client.post("/api/v1/command", json={"command": "RESET"}).status_code == 200
        snap = _poll_snapshot(client, lambda s: s["state"] == "IDLE")
        assert snap["state"] == "IDLE"

        # 6. Manual jog safety: blocked outside MANUAL_JOG, START cannot bypass dead-man,
        #    auto-stops after 150 ms watchdog, and restores AUTO_RUN setpoint on exit.
        assert (
            client.post(
                "/api/v1/jog/heartbeat", json={"active": True, "belt_speed_mps": 0.2}
            ).status_code
            == 409
        )
        # Reject out-of-range joint angle on arm_rad (422).
        assert (
            client.post(
                "/api/v1/jog/heartbeat",
                json={"active": True, "arm_rad": [10.0, 0.0, 0.0, 0.0, 0.0, 0.0]},
            ).status_code
            == 422
        )

        assert (
            client.post("/api/v1/command", json={"command": "ENTER_MANUAL_JOG"}).status_code == 200
        )
        snap = _poll_snapshot(client, lambda s: s["state"] == "MANUAL_JOG")
        assert snap["state"] == "MANUAL_JOG"

        # Posting START in MANUAL_JOG must NOT bypass dead-man hold!
        assert client.post("/api/v1/command", json={"command": "START"}).status_code == 200
        time.sleep(0.06)
        snap = client.get("/api/v1/snapshot").json()
        assert snap["state"] == "MANUAL_JOG"
        assert snap["conveyor"]["enabled"] is False

        # Valid dead-man heartbeat enables jog, then auto-disengages after >150 ms timeout.
        assert (
            client.post(
                "/api/v1/jog/heartbeat", json={"active": True, "belt_speed_mps": 0.2}
            ).status_code
            == 200
        )
        assert client.get("/api/v1/snapshot").json()["robot"]["jog_deadman_active"] is True
        snap_expired = _poll_snapshot(
            client,
            lambda s: (not s["robot"]["jog_deadman_active"]) and (not s["conveyor"]["enabled"]),
            attempts=30,
            delay_s=0.02,
        )
        assert snap_expired["robot"]["jog_deadman_active"] is False
        assert snap_expired["conveyor"]["enabled"] is False

        # Exit MANUAL_JOG -> restores prior AUTO_RUN speed setpoint (440 mm/s).
        assert client.post("/api/v1/command", json={"command": "STOP"}).status_code == 200
        snap = _poll_snapshot(client, lambda s: s["state"] == "IDLE")
        assert snap["state"] == "IDLE"
        assert snap["conveyor"]["speed_setpoint_mmps"] == 440.0

        # 7. WebSocket /ws/telemetry & /api/v1/history.
        with client.websocket_connect("/ws/telemetry") as ws:
            msg = ws.receive_json()
            assert "state" in msg
            assert "conveyor" in msg
            assert "oee" in msg

        hist = client.get("/api/v1/history").json()
        assert len(hist["points"]) >= 5


async def test_workcell_stack_with_live_ot_servers_and_idempotent_stop() -> None:
    stack = WorkcellStack(
        StackConfig(
            modbus_port=0,
            opcua_port=0,
            enable_ot_servers=True,
            enable_mqtt=False,
            db_path=":memory:",
        )
    )
    await stack.start()
    try:
        snap = stack.snapshot_dict()
        assert snap["ot"]["modbus_port"] is not None
        assert snap["ot"]["opcua_endpoint"] is not None
    finally:
        await stack.stop()
        # Calling stop() twice must be safely idempotent.
        await stack.stop()
