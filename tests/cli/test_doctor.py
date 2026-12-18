from __future__ import annotations

import json
import socket

import pytest
from typer.testing import CliRunner

from open_workcell.cli import main as cli_main
from open_workcell.cli.main import _REQUIRED_MODULES, _check_port_free, app


def test_workcell_doctor_json_reports_all_required_modules() -> None:
    runner = CliRunner()
    result = runner.invoke(app, ["doctor", "--json"])
    assert result.exit_code == 0, result.output
    payload = json.loads(result.output)
    assert payload["ok"] is True
    for mod in _REQUIRED_MODULES:
        assert payload["modules"][mod] is True
    assert set(payload["ports_available"].keys()) == {
        "modbus_5020",
        "opcua_4840",
        "mqtt_1883",
        "scada_8000",
        "studio_8080",
    }


def test_workcell_doctor_human_output_and_degraded_exit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runner = CliRunner()
    human = runner.invoke(app, ["doctor"])
    assert human.exit_code == 0
    assert "open-workcell doctor: OK" in human.output
    assert "port modbus_5020:" in human.output

    def fake_import(name: str) -> object:
        if name == "mujoco":
            raise OSError("missing libOSMesa")
        return object()

    monkeypatch.setattr(cli_main.importlib, "import_module", fake_import)
    degraded = runner.invoke(app, ["doctor"])
    assert degraded.exit_code == 1
    assert "open-workcell doctor: DEGRADED" in degraded.output
    assert "module mujoco: MISSING" in degraded.output


def test_check_port_free_detects_bound_socket() -> None:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as bound:
        bound.bind(("127.0.0.1", 0))
        bound.listen(1)
        port = int(bound.getsockname()[1])
        assert _check_port_free(port) is False
