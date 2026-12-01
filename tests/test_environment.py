import json

from typer.testing import CliRunner

from michupl_code_lab import cli, environment


def test_parse_heterogeneous_devices_and_unavailable_measurement():
    devices = environment.parse_gpus(
        "0, NVIDIA GeForce RTX 3090, 621.24, 8.6, 24576, 21000, 44.0, 40.7\n"
        "1, NVIDIA GeForce RTX 5060 Ti, 621.24, 12.0, 16311, 12520, 30, [N/A]\n"
        "malformed"
    )
    assert [gpu["compute_capability"] for gpu in devices] == ["8.6", "12.0"]
    assert [gpu["memory_total_mib"] for gpu in devices] == [24576, 16311]
    assert devices[1]["power_w"] is None


def test_cache_inventory_reports_only_allowlisted_models(monkeypatch, tmp_path):
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path))
    snapshot = tmp_path / "models--XHToken--Spark-X2.6-4B" / "snapshots" / "local-revision"
    snapshot.mkdir(parents=True)
    (snapshot / "model.safetensors").touch()
    (tmp_path / "models--secret--private-project").mkdir()
    result = environment.cache_inventory()
    assert result["models"]["XHToken/Spark-X2.6-4B"]["safetensors_files"] == 1
    assert "private-project" not in json.dumps(result)
    assert "local-revision" not in json.dumps(result)


def test_doctor_writes_both_reports(monkeypatch, tmp_path):
    inventory = {
        "observed_at_utc": "2026-12-01T00:00:00+00:00",
        "gpus": [],
        "project_drive_free_gib": 56,
    }
    monkeypatch.setattr(environment, "collect", lambda check_hf_auth: inventory)
    result = CliRunner().invoke(cli.app, ["doctor", "--output", str(tmp_path)])
    assert result.exit_code == 0, result.output
    assert json.loads((tmp_path / "environment-report.json").read_text()) == inventory
    assert "No GPU telemetry" in (tmp_path / "hardware-report.md").read_text()
