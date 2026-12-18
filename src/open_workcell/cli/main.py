from __future__ import annotations

import importlib
import json
import platform
import socket
import sys
from typing import Any

import typer

from open_workcell.cli.fault import fault_app

app = typer.Typer(
    name="workcell",
    help="open-workcell v2 CLI for coupled MuJoCo physics and OT/IIoT automation.",
    no_args_is_help=True,
)
app.add_typer(fault_app, name="fault")

_REQUIRED_MODULES: tuple[str, ...] = (
    "mujoco",
    "mujoco.studio",
    "numpy",
    "cv2",
    "pymodbus",
    "asyncua",
    "paho.mqtt.client",
    "fastapi",
    "sklearn",
    "mcap",
)


def _check_port_free(port: int, host: str = "127.0.0.1") -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        try:
            sock.bind((host, port))
        except OSError:
            return False
        return True


def run_doctor_checks() -> dict[str, Any]:
    modules: dict[str, bool] = {}
    for mod in _REQUIRED_MODULES:
        try:
            importlib.import_module(mod)
            modules[mod] = True
        except (ImportError, OSError):
            modules[mod] = False

    ports = {
        "modbus_5020": _check_port_free(5020),
        "opcua_4840": _check_port_free(4840),
        "mqtt_1883": _check_port_free(1883),
        "scada_8000": _check_port_free(8000),
        "studio_8080": _check_port_free(8080),
    }

    py_ok = sys.version_info >= (3, 11)
    ok = py_ok and all(modules.values())
    return {
        "ok": ok,
        "python": platform.python_version(),
        "modules": modules,
        "ports_available": ports,
    }


@app.callback()
def _root_callback() -> None:
    """Manage open-workcell v2 simulation, audit, OT faults, and gauntlet commands."""


@app.command()
def doctor(
    json_output: bool = typer.Option(False, "--json", help="Emit machine-readable JSON output."),
) -> None:
    """Verify runtime dependencies, MuJoCo Studio availability, and default OT/HMI ports."""
    report = run_doctor_checks()
    if json_output:
        typer.echo(json.dumps(report, indent=2))
    else:
        status = "OK" if report["ok"] else "DEGRADED"
        typer.echo(f"open-workcell doctor: {status} (Python {report['python']})")
        for name, present in report["modules"].items():
            mark = "OK" if present else "MISSING"
            typer.echo(f"  module {name}: {mark}")
        for port_name, free in report["ports_available"].items():
            state = "FREE" if free else "IN_USE"
            typer.echo(f"  port {port_name}: {state}")
    if not report["ok"]:
        raise typer.Exit(code=1)


@app.command()
def audit(
    static_only: bool = typer.Option(
        False, "--static-only", help="Run only static MJCF/MjSpec hygiene checks."
    ),
    json_output: bool = typer.Option(False, "--json", help="Emit machine-readable JSON output."),
) -> None:
    """Audit the procedural MuJoCo workcell asset for static hygiene and live physics stability."""
    from open_workcell.audit import run_physics_audit, run_static_audit

    report = run_static_audit() if static_only else run_physics_audit()
    if json_output:
        typer.echo(json.dumps(report.to_dict(), indent=2))
    else:
        status = "PASS" if report.passed else "FAIL"
        typer.echo(f"open-workcell audit: {status}")
        for chk in report.checks:
            mark = "PASS" if chk.passed else "FAIL"
            typer.echo(f"  [{mark}] {chk.name}: {chk.detail}")
    if not report.passed:
        raise typer.Exit(code=1)


@app.command()
def sim(
    host: str = typer.Option("127.0.0.1", "--host", help="Bind host for SCADA & OT servers."),
    http_port: int = typer.Option(8000, "--http-port", help="SCADA HTTP/WebSocket HMI port."),
    modbus_port: int = typer.Option(5020, "--modbus-port", help="Modbus TCP server port."),
    opcua_port: int = typer.Option(4840, "--opcua-port", help="OPC-UA server port."),
    mqtt_host: str = typer.Option("127.0.0.1", "--mqtt-host", help="MQTT broker host."),
    mqtt_port: int = typer.Option(1883, "--mqtt-port", help="MQTT broker port."),
    studio_port: int = typer.Option(8080, "--studio-port", help="MuJoCo Studio WebViewer port."),
    enable_mqtt: bool = typer.Option(False, "--enable-mqtt", help="Connect to live MQTT broker."),
    no_ot: bool = typer.Option(False, "--no-ot", help="Disable Modbus TCP and OPC-UA servers."),
    db_path: str = typer.Option(
        "workcell_edge.db", "--db-path", help="SQLite WAL store-and-forward database path."
    ),
) -> None:
    """Launch the coupled 500 Hz MuJoCo workcell, PLC, OT servers, and ISA-101 SCADA Web HMI."""
    import uvicorn

    from open_workcell.scada import StackConfig, create_scada_app

    cfg = StackConfig(
        host=host,
        modbus_port=modbus_port,
        opcua_port=opcua_port,
        mqtt_host=mqtt_host,
        mqtt_port=mqtt_port,
        studio_port=studio_port,
        enable_ot_servers=not no_ot,
        enable_mqtt=enable_mqtt,
        db_path=db_path,
    )
    scada_app = create_scada_app(config=cfg)
    uvicorn.run(scada_app, host=host, port=http_port, log_level="info")


@app.command()
def studio(
    port: int = typer.Option(8080, "--port", help="MuJoCo Studio WebViewer port."),
    native: bool = typer.Option(False, "--native", help="Launch native desktop viewer."),
) -> None:
    """Launch MuJoCo Studio 3D viewport with WorkcellSimPlugin and WorkcellViewerPlugin."""
    import mujoco.studio as mj_studio

    from open_workcell.robotics.spec import WorkcellConfig, build_workcell_spec
    from open_workcell.studio import WorkcellSimPlugin, WorkcellViewerPlugin

    wcfg = WorkcellConfig()
    spec = build_workcell_spec(wcfg)
    sim_plugin = WorkcellSimPlugin(config=wcfg)
    viewer_plugin = WorkcellViewerPlugin()

    if native:
        mj_studio.launch_native(spec, sim_plugins=[sim_plugin], viewer_plugins=[viewer_plugin])
    else:
        mj_studio.launch_web(
            spec,
            port=port,
            sim_plugins=[sim_plugin],
            viewer_plugins=[viewer_plugin],
        )


@app.command()
def gauntlet(
    tiers: str = typer.Option(
        "T0,T1,T2,T3,T4", "--tiers", help="Comma-separated gauntlet tiers (T0..T4)."
    ),
    episodes: int = typer.Option(1, "--episodes", min=1, help="Episodes per tier."),
    mcap_dir: str | None = typer.Option(
        None, "--mcap-dir", help="Optional directory to persist .mcap episode recordings."
    ),
    json_output: bool = typer.Option(False, "--json", help="Emit machine-readable JSON output."),
) -> None:
    """Execute the coupled v2 T0-T4 physics, vision, PdM, and safety verification gauntlet."""
    from open_workcell.gauntlet.runner import ALL_TIERS, run_gauntlet

    tier_list = tuple(t.strip().upper() for t in tiers.split(",") if t.strip())
    if not tier_list or any(t not in ALL_TIERS for t in tier_list):
        typer.echo(
            f"Invalid --tiers value '{tiers}'. Valid tiers: {', '.join(ALL_TIERS)}",
            err=True,
        )
        raise typer.Exit(code=2)
    report = run_gauntlet(tiers=tier_list, episodes_per_tier=episodes, mcap_dir=mcap_dir)
    if json_output:
        typer.echo(json.dumps(report.to_dict(), indent=2))
    else:
        overall = "PASS" if report.passed else "FAIL"
        typer.echo(f"open-workcell gauntlet ({report.suite_key}): {overall}")
        for tier_rep in report.tiers:
            mark = "PASS" if tier_rep.passed else "FAIL"
            typer.echo(f"  [{mark}] {tier_rep.tier} ({tier_rep.pass_rate * 100:.0f}%)")
            for ep in tier_rep.episodes:
                ep_mark = "OK" if ep.passed else "FAIL"
                typer.echo(f"    - ep{ep.episode_idx} [{ep_mark}] {ep.detail}")
    if not report.passed:
        raise typer.Exit(code=1)


if __name__ == "__main__":
    app()
