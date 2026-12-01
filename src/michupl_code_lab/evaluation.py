"""Catalog official harnesses and compare externally graded task rows."""

import hashlib
import json
import math
import re
from collections import Counter
from pathlib import Path
from statistics import mean, median

OUTCOMES = ("passed", "failed", "timeout", "error")
CONTROL_FIELDS = {
    "benchmark",
    "scope",
    "track",
    "harness_revision",
    "dataset_revision",
    "environment",
    "tools",
    "file_access",
    "token_budget",
    "timeout_seconds",
    "attempts",
    "sampling",
}
MODEL_FIELDS = {
    "id",
    "revision",
    "engine",
    "quantization",
    "reasoning_mode",
    "chat_template_sha256",
}


def _decode(path: Path) -> object:
    def reject_constant(value: str) -> None:
        raise ValueError(f"Non-finite JSON number: {value}")

    return json.loads(path.read_text(encoding="utf-8"), parse_constant=reject_constant)


def _is_text(value: object) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _is_nonnegative_number(value: object) -> bool:
    return (type(value) is int and 0 <= value < 10**15) or (
        type(value) is float and math.isfinite(value) and 0 <= value < 10**15
    )


def list_benchmarks(path: Path) -> list[dict]:
    """Read harness metadata from the benchmark catalog."""
    entries = _decode(path)
    if not isinstance(entries, list) or not entries:
        raise ValueError("Benchmark catalog must be a non-empty array")
    identifiers = set()
    for entry in entries:
        if not isinstance(entry, dict) or not all(
            _is_text(entry.get(field)) for field in ("id", "name", "status", "release", "phase")
        ):
            raise ValueError("Benchmark catalog entry is missing required metadata")
        if entry["id"] in identifiers:
            raise ValueError("Duplicate benchmark ID")
        identifiers.add(entry["id"])
    return entries


def _read_results(path: Path) -> tuple[dict, dict[str, dict]]:
    document = _decode(path)
    if not isinstance(document, dict) or document.keys() != {"metadata", "tasks"}:
        raise ValueError("Results require metadata and tasks")
    metadata, rows = document["metadata"], document["tasks"]

    if not isinstance(metadata, dict) or metadata.keys() != CONTROL_FIELDS | {"model"}:
        raise ValueError("Results metadata fields do not match the comparison schema")
    if metadata["scope"] not in ("full", "subset", "diagnostic"):
        raise ValueError("Invalid evaluation scope")
    if metadata["track"] not in ("quality-first", "deployment-first"):
        raise ValueError("Invalid comparison track")
    non_text_fields = {"token_budget", "timeout_seconds", "attempts", "sampling"}
    if not all(_is_text(metadata[field]) for field in CONTROL_FIELDS - non_text_fields):
        raise ValueError("Comparison metadata text fields must be non-empty")
    if type(metadata["attempts"]) is not int or metadata["attempts"] != 1:
        raise ValueError("The results schema requires exactly one attempt per task")
    if type(metadata["token_budget"]) is not int or metadata["token_budget"] < 1:
        raise ValueError("token_budget must be a positive integer")
    timeout = metadata["timeout_seconds"]
    if not _is_nonnegative_number(timeout) or timeout == 0:
        raise ValueError("timeout_seconds must be positive and finite")
    sampling = metadata["sampling"]
    if not isinstance(sampling, dict) or not sampling:
        raise ValueError("Set sampling to the actual non-empty parameter mapping")
    try:
        json.dumps(sampling, allow_nan=False)
    except ValueError as exc:
        raise ValueError("Sampling parameters contain non-finite values") from exc
    model = metadata["model"]
    if (
        not isinstance(model, dict)
        or model.keys() != MODEL_FIELDS
        or not all(_is_text(value) for value in model.values())
    ):
        raise ValueError("Model metadata fields do not match the comparison schema")
    if not re.fullmatch(r"[a-f0-9]{64}", model["chat_template_sha256"]):
        raise ValueError("chat_template_sha256 must be a SHA-256 hex digest")

    if not isinstance(rows, list) or not rows:
        raise ValueError("Results must include at least one task")
    tasks = {}
    for row in rows:
        if not isinstance(row, dict) or row.keys() != {"task_id", "outcome", "seconds"}:
            raise ValueError("Task rows require task_id, outcome and seconds")
        if not _is_text(row["task_id"]) or row["task_id"] in tasks:
            raise ValueError("Task IDs must be non-empty and unique")
        if row["outcome"] not in OUTCOMES or not _is_nonnegative_number(row["seconds"]):
            raise ValueError("Each task needs a valid outcome and finite non-negative duration")
        tasks[row["task_id"]] = row
    return metadata, tasks


def _wilson_95(successes: int, total: int) -> list[float]:
    z = 1.959963984540054
    rate = successes / total
    adjustment = z**2 / total
    center = (rate + adjustment / 2) / (1 + adjustment)
    half_width = z * math.sqrt((rate * (1 - rate) + adjustment / 4) / total) / (1 + adjustment)
    return [max(0.0, center - half_width), min(1.0, center + half_width)]


def _summary(metadata: dict, tasks: dict[str, dict]) -> dict:
    counts = Counter(task["outcome"] for task in tasks.values())
    durations = [task["seconds"] for task in tasks.values()]
    total = len(tasks)
    task_ids = json.dumps(sorted(tasks), ensure_ascii=True, separators=(",", ":"))
    return {
        "metadata": metadata,
        "tasks": total,
        "task_ids_sha256": hashlib.sha256(task_ids.encode("utf-8")).hexdigest(),
        "outcomes": {value: counts[value] for value in OUTCOMES},
        "success_rate": counts["passed"] / total,
        "success_rate_wilson_95": _wilson_95(counts["passed"], total),
        "median_task_seconds": median(durations),
        "total_task_seconds": sum(durations),
    }


def summarize_results(path: Path) -> dict:
    """Summarize a single run, retaining every task in rate and time metrics."""
    return _summary(*_read_results(path))


def compare_results(baseline: Path, candidate: Path) -> dict:
    """Compare exactly the same tasks and control settings in a paired analysis."""
    base_metadata, base_tasks = _read_results(baseline)
    test_metadata, test_tasks = _read_results(candidate)
    # Canonical JSON preserves the distinction between booleans and numbers.
    different_fields = sorted(
        field
        for field in CONTROL_FIELDS
        if json.dumps(base_metadata[field], sort_keys=True)
        != json.dumps(test_metadata[field], sort_keys=True)
    )
    if different_fields or base_tasks.keys() != test_tasks.keys():
        if base_tasks.keys() != test_tasks.keys():
            different_fields.append("task IDs")
        raise ValueError(f"Evaluation controls differ: {', '.join(different_fields)}")
    if base_metadata["track"] == "quality-first" and (
        base_metadata["model"]["quantization"] != test_metadata["model"]["quantization"]
    ):
        raise ValueError("Quality-first comparison requires matched quantization labels")
    base = _summary(base_metadata, base_tasks)
    test = _summary(test_metadata, test_tasks)
    base_seconds, test_seconds = base["total_task_seconds"], test["total_task_seconds"]
    shared_successes = [
        task_id
        for task_id in base_tasks
        if base_tasks[task_id]["outcome"] == test_tasks[task_id]["outcome"] == "passed"
    ]
    return {
        "baseline": base,
        "candidate": test,
        "success_rate_delta": test["success_rate"] - base["success_rate"],
        "candidate_successes_only": sum(
            test_tasks[task]["outcome"] == "passed" and base_tasks[task]["outcome"] != "passed"
            for task in base_tasks
        ),
        "baseline_successes_only": sum(
            base_tasks[task]["outcome"] == "passed" and test_tasks[task]["outcome"] != "passed"
            for task in base_tasks
        ),
        "all_task_speedup": base_seconds / test_seconds if test_seconds else None,
        "shared_success_count": len(shared_successes),
        "mean_shared_success_seconds_delta": mean(
            test_tasks[task]["seconds"] - base_tasks[task]["seconds"] for task in shared_successes
        )
        if shared_successes
        else None,
    }
