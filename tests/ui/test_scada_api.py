from __future__ import annotations

import os
from pathlib import Path

from fastapi.testclient import TestClient

from open_workcell.core.models import FaultCode, InspectionVerdict, LineState, StationCommand
from open_workcell.ui import WorkcellRuntime, create_app


def test_scada_dashboard_and_lifecycle_api(tmp_path: Path) -> None:
    os.environ.setdefault("MUJOCO_GL", "osmesa")
    rt = WorkcellRuntime(db_path=tmp_path / "edge.db")
    app = create_app(rt)
    client = TestClient(app)

    try:
        home_resp = client.get("/")
        assert home_resp.status_code == 200
        assert "OPEN-WORKCELL" in home_resp.text

        status = client.get("/api/status").json()
        assert status["telemetry"]["state"] == LineState.AUTO_RUN.value
        assert status["anomaly"]["is_anomaly"] is False

        # Offline network buffering -> online flush
        off = client.post("/api/network", json={"online": False}).json()
        assert off["edge"]["online"] is False
        assert off["edge"]["pending_buffer_count"] >= 1

        on = client.post("/api/network", json={"online": True}).json()
        assert on["edge"]["online"] is True
        assert on["edge"]["pending_buffer_count"] == 0

        # Closed-loop nominal PASS cycle
        pass_res = client.post("/api/cycle", json={"defect": None}).json()
        assert pass_res["cycle"]["workpiece"]["verdict"] == InspectionVerdict.PASS.value
        assert pass_res["telemetry"]["good_parts"] == 1

        # Closed-loop REJECT cycle
        rej_res = client.post("/api/cycle", json={"defect": "REJECT_SCRATCH"}).json()
        assert rej_res["cycle"]["workpiece"]["verdict"] == InspectionVerdict.REJECT_SCRATCH.value
        assert rej_res["telemetry"]["rejected_parts"] == 1

        # Camera snapshot returns valid PNG bytes
        cam_resp = client.get("/api/camera/latest.png")
        assert cam_resp.status_code == 200
        assert cam_resp.headers["content-type"] == "image/png"
        assert cam_resp.content[:8] == b"\x89PNG\r\n\x1a\n"

        # Fault injection & anomaly trigger -> reset -> home -> start recovery
        fault_res = client.post("/api/fault", json={"fault": FaultCode.MOTOR_OVERHEAT.value}).json()
        assert fault_res["telemetry"]["state"] == LineState.FAULT.value
        assert fault_res["anomaly"]["is_anomaly"] is True

        blocked_cycle = client.post("/api/cycle", json={"defect": None})
        assert blocked_cycle.status_code == 409

        client.post("/api/command", json={"command": StationCommand.RESET.value})
        client.post("/api/command", json={"command": StationCommand.HOME.value})
        recovered = client.post("/api/command", json={"command": StationCommand.START.value}).json()
        assert recovered["telemetry"]["state"] == LineState.AUTO_RUN.value
    finally:
        rt.close()
