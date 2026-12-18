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


if __name__ == "__main__":
    app()
