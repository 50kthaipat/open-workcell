from __future__ import annotations

import json

from typer.testing import CliRunner

from open_workcell.cli.main import app


def test_workcell_doctor_json_reports_healthy_environment() -> None:
    runner = CliRunner()
    result = runner.invoke(app, ["doctor", "--json"])
    assert result.exit_code == 0, result.output
    payload = json.loads(result.output)
    assert payload["ok"] is True
    assert payload["modules"]["mujoco"] is True
    assert payload["modules"]["mujoco.studio"] is True
    assert payload["modules"]["pymodbus"] is True
    assert payload["modules"]["asyncua"] is True
