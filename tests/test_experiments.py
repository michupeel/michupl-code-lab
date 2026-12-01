import hashlib
import json
from pathlib import Path

import pytest

from michupl_code_lab import experiments

CONFIG_ROOT = Path(__file__).resolve().parents[1] / "configs"


def _write_json(path, data):
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


@pytest.fixture
def runs(tmp_path, monkeypatch):
    monkeypatch.setattr(experiments, "_git_revision", lambda: "a" * 40)
    return tmp_path / "runs"


def test_create_run_snapshots_config_and_generates_unique_ids(runs):
    spec = CONFIG_ROOT / "experiments" / "exp-001.json"
    first = experiments.create_run(runs, spec)
    second = experiments.create_run(runs, spec)

    assert first["run_id"] != second["run_id"]
    assert first["git_commit"] == "a" * 40
    assert first["status"] == "PLANNED"
    assert first["spec_artifact"]["sha256"] == hashlib.sha256(spec.read_bytes()).hexdigest()
    assert first == experiments.read_run(runs, first["run_id"])
    assert {run["run_id"] for run in experiments.list_runs(runs)} == {
        first["run_id"],
        second["run_id"],
    }


def test_empty_list_and_path_traversal(runs):
    assert experiments.list_runs(runs) == []
    with pytest.raises(ValueError, match="Invalid run ID"):
        experiments.read_run(runs, "../manifest")


def test_running_requires_dataset_provenance(runs, tmp_path):
    spec = CONFIG_ROOT / "experiments" / "exp-001.json"
    run = experiments.create_run(runs, spec)
    record = _write_json(tmp_path / "start.json", {"status": "RUNNING"})

    with pytest.raises(ValueError, match="pinned dataset provenance"):
        experiments.update_run(runs, run["run_id"], record)
    assert experiments.read_run(runs, run["run_id"]) == run
    assert not (runs / run["run_id"] / "manifest.lock").exists()


def test_completed_run_keeps_history_and_hashes_checkpoint(runs, tmp_path):
    training = (CONFIG_ROOT / "training" / "exp-001.json").resolve()
    dataset_manifest = _write_json(tmp_path / "dataset.json", {"records": 16})
    spec = _write_json(
        tmp_path / "spec.json",
        {
            "training_config": str(training),
            "dataset": {"revision": "test-v1", "fingerprint": "c" * 64, "manifest": "dataset.json"},
            "hardware": {"training_gpu": "RTX 3090"},
            "software_versions": {"backend": "test-v1"},
        },
    )
    checkpoint = tmp_path / "adapter.safetensors"
    checkpoint.write_bytes(b"sha256 fixture")
    start = _write_json(tmp_path / "start.json", {"status": "RUNNING"})
    finish = _write_json(
        tmp_path / "finish.json",
        {
            "status": "COMPLETED",
            "metrics": {
                "loss_history": [0.5, 0.4],
                "trained_tokens": 100,
                "checkpoints": [checkpoint.name],
            },
        },
    )

    run = experiments.create_run(runs, spec)
    assert (
        run["dataset"]["manifest"]["sha256"]
        == hashlib.sha256(dataset_manifest.read_bytes()).hexdigest()
    )
    experiments.update_run(runs, run["run_id"], start)
    finished = experiments.update_run(runs, run["run_id"], finish)

    assert finished["status"] == "COMPLETED"
    assert finished["started_at"] and finished["ended_at"]
    assert [event["status"] for event in finished["history"]] == ["PLANNED", "RUNNING"]
    assert (
        finished["metrics"]["checkpoints"][0]["sha256"]
        == hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    )
    assert list((runs / run["run_id"]).iterdir()) == [runs / run["run_id"] / "manifest.json"]
    with pytest.raises(ValueError, match="Invalid transition"):
        experiments.update_run(runs, run["run_id"], start)


def test_atomic_write_keeps_last_valid_manifest_on_encoding_failure(runs):
    runs.mkdir()
    destination = _write_json(runs / "manifest.json", {"status": "PLANNED"})

    with pytest.raises(ValueError):
        experiments._write_manifest(destination, {"number": float("nan")})

    assert json.loads(destination.read_text(encoding="utf-8")) == {"status": "PLANNED"}
    assert list(runs.iterdir()) == [destination]
