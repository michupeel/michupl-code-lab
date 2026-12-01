"""Local experiment tracking with atomic JSON manifests."""

import hashlib
import json
import math
import os
import re
import subprocess
import tempfile
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

from michupl_code_lab.training import validate_training_settings

STATUS_TRANSITIONS = {
    "PLANNED": {"RUNNING", "ABORTED", "INVALIDATED"},
    "RUNNING": {"COMPLETED", "FAILED", "ABORTED", "INVALIDATED"},
    "COMPLETED": {"INVALIDATED"},
    "FAILED": {"INVALIDATED"},
    "ABORTED": {"INVALIDATED"},
    "INVALIDATED": set(),
}
RUN_ID = re.compile(r"EXP-[0-9]{3,}-[a-f0-9]{32}")
SHA256 = re.compile(r"[a-f0-9]{64}")
METRICS = {
    "trainable_parameters",
    "trained_tokens",
    "loss_history",
    "gradient_norm",
    "peak_vram_mib",
    "peak_ram_mib",
    "checkpoints",
    "evaluation_results",
    "error_log",
}


def _utc_now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def _json_object(content: bytes, filename: str) -> dict:
    value = json.loads(content.decode("utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"{filename} must contain a JSON object")
    return value


def _read_json(path: Path) -> dict:
    return _json_object(path.read_bytes(), path.name)


def _write_manifest(path: Path, manifest: dict) -> None:
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", newline="\n", dir=path.parent, delete=False
        ) as stream:
            temporary = Path(stream.name)
            json.dump(manifest, stream, indent=2, sort_keys=True, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _artifact(path: Path) -> dict:
    with path.open("rb") as stream:
        return {"file": path.name, "sha256": hashlib.file_digest(stream, "sha256").hexdigest()}


def _git_revision() -> str:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "--verify", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
            timeout=10,
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError) as exc:
        raise ValueError("A committed Git HEAD is required to create a run") from exc
    if not re.fullmatch(r"[a-f0-9]{40}|[a-f0-9]{64}", result):
        raise ValueError("Unexpected Git object ID")
    return result


def _dataset_spec(path: Path, dataset: object) -> dict | None:
    if dataset is None:
        return None
    if not isinstance(dataset, dict) or dataset.keys() != {"revision", "fingerprint", "manifest"}:
        raise ValueError("dataset requires revision, fingerprint and manifest")
    if not all(isinstance(value, str) and value.strip() for value in dataset.values()):
        raise ValueError("Dataset fields must be non-empty strings")
    if not SHA256.fullmatch(dataset["fingerprint"]):
        raise ValueError("Dataset fingerprint must be a full SHA-256")
    return {**dataset, "manifest": _artifact(path.parent / dataset["manifest"])}


def create_run(root: Path, config: Path) -> dict:
    """Create a uniquely identified planned run from the current Git revision."""
    spec_content = config.read_bytes()
    spec = _json_object(spec_content, config.name)
    if spec.keys() != {"training_config", "dataset", "hardware", "software_versions"}:
        raise ValueError(
            "Run spec requires training_config, dataset, hardware and software_versions"
        )
    if not isinstance(spec["training_config"], str) or not all(
        isinstance(spec[field], dict) for field in ("hardware", "software_versions")
    ):
        raise ValueError("Expected a training config path and hardware/software objects")
    training_path = config.parent / spec["training_config"]
    training_content = training_path.read_bytes()
    training = validate_training_settings(_json_object(training_content, training_path.name))
    dataset = _dataset_spec(config, spec["dataset"])
    run_id = f"{training['experiment_id']}-{uuid4().hex}"
    manifest = {
        "schema_version": 1,
        "run_id": run_id,
        "experiment_id": training["experiment_id"],
        "git_commit": _git_revision(),
        "model": {"id": training["model"], "revision": training["model_revision"]},
        "dataset": dataset,
        "training_config": training,
        "training_artifact": {
            "file": training_path.name,
            "sha256": hashlib.sha256(training_content).hexdigest(),
        },
        "spec_artifact": {"file": config.name, "sha256": hashlib.sha256(spec_content).hexdigest()},
        "seed": training["seed"],
        "hardware": spec["hardware"],
        "software_versions": spec["software_versions"],
        "created_at": _utc_now(),
        "started_at": None,
        "ended_at": None,
        "metrics": {key: None for key in METRICS},
        "status": "PLANNED",
        "history": [],
    }
    folder = root / run_id
    folder.mkdir(parents=True)
    try:
        _write_manifest(folder / "manifest.json", manifest)
    except (OSError, ValueError, TypeError):
        folder.rmdir()
        raise
    return manifest


def _run_path(root: Path, run_id: str) -> Path:
    if not RUN_ID.fullmatch(run_id):
        raise ValueError("Invalid run ID")
    return root / run_id / "manifest.json"


def read_run(root: Path, run_id: str) -> dict:
    """Load a created manifest by run ID."""
    return _read_json(_run_path(root, run_id))


def list_runs(root: Path) -> list[dict]:
    """List manifests from atomic writes in run ID order."""
    if not root.exists():
        return []
    return [
        read_run(root, path.name)
        for path in sorted(root.iterdir())
        if RUN_ID.fullmatch(path.name) and (path / "manifest.json").is_file()
    ]


def _metric_number(value: object) -> bool:
    return (type(value) is int and value >= 0) or (
        type(value) is float and value >= 0 and math.isfinite(value)
    )


def _record_metrics(metrics: object, base: Path) -> dict:
    if not isinstance(metrics, dict) or metrics.keys() - METRICS:
        raise ValueError("Invalid run metrics mapping")
    result = dict(metrics)
    for field in ("trainable_parameters", "trained_tokens"):
        if field in result and (type(result[field]) is not int or result[field] < 1):
            raise ValueError(f"{field} must be a positive integer")
    for field in ("gradient_norm", "peak_vram_mib", "peak_ram_mib"):
        if field in result and not _metric_number(result[field]):
            raise ValueError(f"{field} must be non-negative and finite")
    if "loss_history" in result and (
        not isinstance(result["loss_history"], list)
        or not result["loss_history"]
        or not all(_metric_number(value) for value in result["loss_history"])
    ):
        raise ValueError("loss_history must contain finite non-negative numbers")
    for field in ("checkpoints", "evaluation_results"):
        if field not in result:
            continue
        values = result[field]
        if (
            not isinstance(values, list)
            or not values
            or not all(isinstance(value, str) and value for value in values)
        ):
            raise ValueError(f"{field} must contain artifact paths")
        result[field] = [_artifact(base / value) for value in values]
    if "error_log" in result:
        if not isinstance(result["error_log"], str) or not result["error_log"]:
            raise ValueError("error_log must be an artifact path")
        result["error_log"] = _artifact(base / result["error_log"])
    return result


def update_run(root: Path, run_id: str, record_path: Path) -> dict:
    """Record a lifecycle transition and any locally measured artifacts."""
    path = _run_path(root, run_id)
    record = _read_json(record_path)
    status = record.get("status")
    if record.keys() - {"status", "metrics"} or not isinstance(status, str):
        raise ValueError("Record requires a status and optional metrics")
    metrics = _record_metrics(record.get("metrics", {}), record_path.parent)
    lock = path.with_suffix(".lock")
    with lock.open("x", encoding="utf-8"):
        pass
    try:
        manifest = _read_json(path)
        previous = manifest["status"]
        if status not in STATUS_TRANSITIONS[previous]:
            raise ValueError(f"Invalid transition {previous} to {status}")
        now = _utc_now()
        if status == "RUNNING":
            if not manifest["dataset"]:
                raise ValueError("Starting a run requires pinned dataset provenance")
            manifest["started_at"] = now
        elif previous in {"RUNNING", "PLANNED"}:
            manifest["ended_at"] = now
        manifest["history"].append({"status": previous, "until": now})
        manifest["status"] = status
        manifest["metrics"].update(metrics)
        _write_manifest(path, manifest)
    finally:
        lock.unlink()
    return manifest
