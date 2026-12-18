from __future__ import annotations

import asyncio
import contextlib
import math
from collections.abc import AsyncGenerator
from pathlib import Path
from typing import Annotated, Any, Literal

from fastapi import FastAPI, HTTPException, Response, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from open_workcell.core.models import StationCommand
from open_workcell.scada.runtime import StackConfig, WorkcellStack

_STATIC_DIR = Path(__file__).parent / "static"

JointAngleRad = Annotated[float, Field(ge=-math.pi, le=math.pi, allow_inf_nan=False)]


class CommandRequest(BaseModel):
    command: StationCommand
    belt_speed_sp_mps: float | None = Field(default=None, ge=0.0, le=0.60, allow_inf_nan=False)


class SetpointRequest(BaseModel):
    belt_speed_sp_mps: float = Field(ge=0.0, le=0.60, allow_inf_nan=False)


class JogHeartbeatRequest(BaseModel):
    active: bool = False
    belt_speed_mps: float | None = Field(default=None, ge=0.0, le=0.25, allow_inf_nan=False)
    pusher_extend: bool | None = None
    arm_rad: list[JointAngleRad] | None = Field(default=None, min_length=6, max_length=6)
    gripper_m: float | None = Field(default=None, ge=0.005, le=0.038, allow_inf_nan=False)


class FaultInjectRequest(BaseModel):
    action: Literal[
        "jam",
        "clear_jam",
        "thermal_spike",
        "thermal_normal",
        "mqtt_cut",
        "mqtt_restore",
        "spawn_defect",
        "clear_all",
    ]


def _register_api_routes(app: FastAPI, runtime: WorkcellStack) -> None:
    @app.get("/", include_in_schema=False)
    async def index() -> FileResponse:
        return FileResponse(_STATIC_DIR / "index.html")

    @app.get("/health")
    async def health() -> dict[str, Any]:
        snap = runtime.plc.bus.latest_snapshot()
        return {
            "status": "ok",
            "state": snap.state.value,
            "fault": snap.fault.value,
            "sim_time_s": round(snap.sensors.sim_time_s, 3),
        }

    @app.get("/api/v1/snapshot")
    async def get_snapshot() -> dict[str, Any]:
        return runtime.snapshot_dict()

    @app.get("/api/v1/history")
    async def get_history() -> dict[str, Any]:
        return {"points": runtime.history_list()}

    @app.post(
        "/api/v1/command",
        responses={400: {"description": "Operator command rejected"}},
    )
    async def post_command(req: CommandRequest) -> dict[str, Any]:
        ok = runtime.submit_operator_command(
            req.command,
            belt_speed_sp_mps=req.belt_speed_sp_mps,
        )
        if not ok:
            raise HTTPException(status_code=400, detail=f"Command rejected: {req.command.value}")
        return {"accepted": True, "command": req.command.value}

    @app.post("/api/v1/setpoint")
    async def post_setpoint(req: SetpointRequest) -> dict[str, Any]:
        runtime.plc.set_belt_speed_setpoint(req.belt_speed_sp_mps)
        return {
            "accepted": True,
            "belt_speed_sp_mps": runtime.plc.belt_speed_setpoint_mps,
        }

    @app.post(
        "/api/v1/jog/heartbeat",
        responses={409: {"description": "Not in MANUAL_JOG state"}},
    )
    async def post_jog_heartbeat(req: JogHeartbeatRequest) -> dict[str, Any]:
        ok = runtime.apply_jog_heartbeat(
            active=req.active,
            belt_speed_mps=req.belt_speed_mps,
            pusher_extend=req.pusher_extend,
            arm_rad=req.arm_rad,
            gripper_m=req.gripper_m,
        )
        if not ok:
            raise HTTPException(
                status_code=409,
                detail="Manual jog heartbeat only permitted in MANUAL_JOG state",
            )
        return {"accepted": True, "active": req.active}

    @app.post("/api/v1/alarms/ack")
    async def post_alarm_ack() -> dict[str, Any]:
        runtime.ack_alarms()
        return {"acknowledged": True}

    @app.post(
        "/api/v1/fault/inject",
        responses={400: {"description": "Unsupported fault action"}},
    )
    async def post_fault_inject(req: FaultInjectRequest) -> dict[str, Any]:
        ok = runtime.inject_fault(req.action)
        if not ok:
            raise HTTPException(status_code=400, detail=f"Unsupported action: {req.action}")
        return {"accepted": True, "action": req.action}


def _register_media_and_ws_routes(
    app: FastAPI,
    runtime: WorkcellStack,
    ws_interval_s: float,
) -> None:
    @app.get(
        "/api/v1/camera/aoi.png",
        responses={503: {"description": "Camera renderer unavailable"}},
    )
    async def get_camera_aoi() -> Response:
        png = await runtime.render_aoi_png_async()
        if not png:
            raise HTTPException(status_code=503, detail="AOI camera frame unavailable")
        return Response(
            content=png,
            media_type="image/png",
            headers={"Cache-Control": "no-store"},
        )

    @app.get(
        "/api/v1/camera/overview.png",
        responses={503: {"description": "Camera renderer unavailable"}},
    )
    async def get_camera_overview() -> Response:
        png = await runtime.render_overview_png_async()
        if not png:
            raise HTTPException(status_code=503, detail="Overview camera frame unavailable")
        return Response(
            content=png,
            media_type="image/png",
            headers={"Cache-Control": "no-store"},
        )

    @app.websocket("/ws/telemetry")
    async def ws_telemetry(ws: WebSocket) -> None:
        await ws.accept()
        try:
            while runtime.is_running:
                await asyncio.wait_for(ws.send_json(runtime.snapshot_dict()), timeout=2.0)
                await asyncio.sleep(ws_interval_s)
        except (WebSocketDisconnect, asyncio.CancelledError, TimeoutError, RuntimeError, OSError):
            return


def create_scada_app(
    stack: WorkcellStack | None = None,
    config: StackConfig | None = None,
    *,
    ws_interval_s: float = 0.10,
) -> FastAPI:
    """Create the FastAPI SCADA REST/WebSocket/Camera backend and ISA-101 Web HMI."""
    runtime = stack or WorkcellStack(config)
    owns_runtime = stack is None

    @contextlib.asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncGenerator[None, None]:
        if owns_runtime:
            await runtime.start()
        try:
            yield
        finally:
            if owns_runtime:
                await runtime.stop()

    app = FastAPI(
        title="open-workcell v2 SCADA & OT Console",
        version="2.0.0",
        lifespan=lifespan,
    )
    app.state.workcell_stack = runtime

    if _STATIC_DIR.exists():
        app.mount("/static", StaticFiles(directory=str(_STATIC_DIR)), name="static")

    _register_api_routes(app, runtime)
    _register_media_and_ws_routes(app, runtime, ws_interval_s)
    return app
