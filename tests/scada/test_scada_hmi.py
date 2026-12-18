from __future__ import annotations

import time

from fastapi.testclient import TestClient

from open_workcell.scada import StackConfig, create_scada_app


def test_scada_hmi_rest_websocket_cameras_faults_and_deadman_jog() -> None:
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

        health = client.get("/health")
        assert health.status_code == 200
        assert health.json()["status"] == "ok"

        # 2. Live START command + setpoint update drives real MuJoCo conveyor speed.
        assert client.post("/api/v1/setpoint", json={"belt_speed_sp_mps": 0.44}).status_code == 200
        assert client.post("/api/v1/command", json={"command": "START"}).status_code == 200
        # Internal-only commands must be rejected with 400.
        assert client.post("/api/v1/command", json={"command": "HOME_COMPLETE"}).status_code == 400

        snap = {}
        for _ in range(40):
            snap = client.get("/api/v1/snapshot").json()
            if snap["state"] == "AUTO_RUN" and snap["conveyor"]["belt_speed_mmps"] > 300.0:
                break
            time.sleep(0.03)
        assert snap["state"] == "AUTO_RUN"
        assert snap["conveyor"]["belt_speed_mmps"] > 300.0
        assert snap["safety"]["torque_enabled"] is True

        # 3. Live rendered PNG cameras from MuJoCo (overhead AOI + 3D overview).
        aoi_png = client.get("/api/v1/camera/aoi.png")
        assert aoi_png.status_code == 200
        assert aoi_png.headers["content-type"] == "image/png"
        assert aoi_png.content[:8] == b"\x89PNG\r\n\x1a\n"

        ov_png = client.get("/api/v1/camera/overview.png")
        assert ov_png.status_code == 200
        assert ov_png.headers["content-type"] == "image/png"
        assert ov_png.content[:8] == b"\x89PNG\r\n\x1a\n"

        # 4. Physical fault injection bench: engage jam shoe -> real CONVEYOR_JAM fault + alarm ACK.
        assert client.post("/api/v1/fault/inject", json={"action": "jam"}).status_code == 200
        for _ in range(50):
            snap = client.get("/api/v1/snapshot").json()
            if snap["state"] == "FAULT":
                break
            time.sleep(0.03)
        assert snap["state"] == "FAULT"
        assert snap["fault"] == "CONVEYOR_JAM"
        assert len(snap["alarms"]) >= 1
        assert client.post("/api/v1/alarms/ack").status_code == 200
        assert client.get("/api/v1/snapshot").json()["alarms"][0]["acked"] is True

        # Clear all faults + RESET recovers cleanly to IDLE.
        assert client.post("/api/v1/fault/inject", json={"action": "clear_all"}).status_code == 200
        assert client.post("/api/v1/command", json={"command": "RESET"}).status_code == 200
        for _ in range(40):
            snap = client.get("/api/v1/snapshot").json()
            if snap["state"] == "IDLE":
                break
            time.sleep(0.03)
        assert snap["state"] == "IDLE"

        # 5. Manual jog heartbeat blocked outside MANUAL_JOG, auto-stops after 150ms watchdog.
        assert (
            client.post(
                "/api/v1/jog/heartbeat", json={"active": True, "belt_speed_mps": 0.2}
            ).status_code
            == 409
        )
        assert (
            client.post("/api/v1/command", json={"command": "ENTER_MANUAL_JOG"}).status_code == 200
        )
        for _ in range(30):
            if client.get("/api/v1/snapshot").json()["state"] == "MANUAL_JOG":
                break
            time.sleep(0.02)
        assert (
            client.post(
                "/api/v1/jog/heartbeat", json={"active": True, "belt_speed_mps": 0.2}
            ).status_code
            == 200
        )
        assert client.get("/api/v1/snapshot").json()["robot"]["jog_deadman_active"] is True
        # Wait > 150 ms without heartbeat -> server watchdog automatically disengages dead-man jog.
        time.sleep(0.22)
        assert client.get("/api/v1/snapshot").json()["robot"]["jog_deadman_active"] is False

        # 6. WebSocket /ws/telemetry streams live snapshots & /api/v1/history has recorded points.
        with client.websocket_connect("/ws/telemetry") as ws:
            msg = ws.receive_json()
            assert "state" in msg
            assert "conveyor" in msg
            assert "oee" in msg

        hist = client.get("/api/v1/history").json()
        assert len(hist["points"]) >= 5
