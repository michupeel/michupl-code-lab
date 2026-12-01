import hashlib
import json
from pathlib import Path

import pytest

from michupl_code_lab.datasets import (
    contamination_check,
    load_registry,
    prepare_dataset,
    validate_dataset,
)

ROOT = Path(__file__).resolve().parents[1]
REGISTRY = ROOT / "configs/datasets/registry.json"
FIXTURES = ROOT / "datasets/fixtures"
TRAJECTORIES = FIXTURES / "trajectories.jsonl"
REFERENCE = FIXTURES / "reference.jsonl"


def write_rows(path, rows):
    path.write_text("".join(f"{json.dumps(row)}\n" for row in rows), encoding="utf-8")
    return path


def fixture_rows():
    return [json.loads(line) for line in TRAJECTORIES.read_text(encoding="utf-8").splitlines()]


def test_registry_and_fixture_validation():
    report = validate_dataset(TRAJECTORIES, load_registry(REGISTRY))
    assert report == {
        "rows": 5,
        "input_sha256": hashlib.sha256(TRAJECTORIES.read_bytes()).hexdigest(),
        "execution_status": {"passed": 4, "failed": 1},
    }


def test_preparation_preserves_tool_trajectory_and_yields_stable_splits(tmp_path):
    registry = load_registry(REGISTRY)
    prepared = prepare_dataset(TRAJECTORIES, registry)
    shuffled = write_rows(tmp_path / "reversed.jsonl", reversed(fixture_rows()))
    regenerated = prepare_dataset(shuffled, registry)
    assert regenerated["splits"] == prepared["splits"]
    assert regenerated["manifest"]["splits"] == prepared["manifest"]["splits"]
    assert prepared["manifest"]["exclusions"] == {"execution_status": 1}
    assert [row["id"] for row in prepared["splits"]["holdout"]] == ["fixture-7"]
    assert [row["id"] for row in prepared["splits"]["dev"]] == ["fixture-5"]
    rows = {row["id"]: row for row in prepared["splits"]["train"]}
    assert set(rows) == {"fixture-0", "fixture-1"}
    messages = rows["fixture-1"]["messages"]
    assert [msg["role"] for msg in messages] == ["user", "assistant", "tool", "assistant"]
    assert messages[1]["tool_calls"][0]["function"]["arguments"] == {"path": "example.txt"}
    assert messages[1]["reasoning_content"] == "Read the fixture contract."
    assert messages[2]["tool_call_id"] == "example-call"


def test_reference_detects_overlap_and_prepared_data_excludes_it():
    registry = load_registry(REGISTRY)
    report = contamination_check(TRAJECTORIES, REFERENCE, registry)
    assert report["overlapping_rows"] == 1
    assert report["rows_on_or_after_reference_start"] == 1
    assert report["overlap_by_signal"] == dict.fromkeys(
        [
            "repository",
            "commit",
            "exact_problem",
            "exact_tests",
            "exact_solution",
            "exact_trajectory",
        ],
        1,
    )
    prepared = prepare_dataset(TRAJECTORIES, registry, reference=REFERENCE)
    assert prepared["splits"]["holdout"] == []
    assert prepared["manifest"]["exclusions"]["reference_overlap"] == 1
    assert prepared["manifest"]["reference_sha256"] == report["reference_sha256"]


def test_near_duplicate_detection_catches_a_modified_statement(tmp_path):
    candidate = fixture_rows()[0]
    reference = fixture_rows()[1]
    statement = (
        "When the application saves its state from the settings screen, it should preserve "
        "the user selected output directory across two consecutive restarts of the desktop "
        "application even if the preferences file is edited externally between runs."
    )
    reference["problem"] = statement
    candidate["problem"] = statement.replace("edited", "modified")
    result = contamination_check(
        write_rows(tmp_path / "candidate.jsonl", [candidate]),
        write_rows(tmp_path / "reference.jsonl", [reference]),
        load_registry(REGISTRY),
    )
    assert result["overlap_by_signal"] == {"near_problem": 1}


def test_holdout_cutoff_excludes_earlier_records_from_the_same_repository(tmp_path):
    low, middle, high = fixture_rows()[0], fixture_rows()[3], fixture_rows()[4]
    low["provenance"]["repository"] = "EXAMPLE/repo7.git"
    prepared = prepare_dataset(
        write_rows(tmp_path / "mixed.jsonl", [low, middle, high]),
        load_registry(REGISTRY),
        cutoff="2026-11-01",
    )
    assert prepared["manifest"]["exclusions"] == {"pre_cutoff_in_holdout_repository": 1}
    assert [row["id"] for row in prepared["splits"]["holdout"]] == ["fixture-7"]
    assert [row["id"] for row in prepared["splits"]["dev"]] == ["fixture-5"]


def test_dedup_prefers_held_out_copy_over_train(tmp_path):
    train, held_out = fixture_rows()[0], fixture_rows()[4]
    for key in ("problem", "tests", "solution", "messages"):
        train[key] = held_out[key]
    input_path = write_rows(tmp_path / "duplicates.jsonl", [train, held_out])
    prepared = prepare_dataset(input_path, load_registry(REGISTRY))
    assert prepared["splits"]["train"] == []
    assert [row["id"] for row in prepared["splits"]["holdout"]] == ["fixture-7"]
    assert prepared["manifest"]["exclusions"] == {"cross_split_overlap": 1}


def test_duplicates_within_split_are_removed(tmp_path):
    first, second = fixture_rows()[:2]
    for key in ("problem", "tests", "solution", "messages"):
        second[key] = first[key]
    second.pop("tools")
    input_path = write_rows(tmp_path / "duplicates.jsonl", [first, second])
    prepared = prepare_dataset(input_path, load_registry(REGISTRY))
    assert [row["id"] for row in prepared["splits"]["train"]] == ["fixture-0"]
    assert prepared["manifest"]["exclusions"] == {"duplicate": 1}


def test_training_source_requires_independent_reference():
    registry = load_registry(REGISTRY)
    registry["sources"]["local-fixtures-v1"]["purpose"] = "training"
    with pytest.raises(ValueError, match="independently supplied reference"):
        prepare_dataset(TRAJECTORIES, registry)
    with pytest.raises(ValueError, match="protected reference"):
        prepare_dataset(TRAJECTORIES, registry, reference=REFERENCE)


@pytest.mark.parametrize(
    ("field", "bad_value", "error"),
    [
        ("revision", "main", "revision does not match"),
        ("dataset_license", "AGPL-3.0-only", "license does not match"),
        ("code_license", "unknown", "outside the allowlist"),
        ("commit", "1234567", "full lowercase SHA"),
        ("published", "2026-02-30", "valid ISO date"),
        ("repository", "https://github.com/Owner/Repo", "canonical GitHub owner/name"),
    ],
)
def test_bad_provenance_fails_without_echoing_value(tmp_path, field, bad_value, error):
    row = fixture_rows()[0]
    row["provenance"][field] = bad_value
    input_path = write_rows(tmp_path / "invalid.jsonl", [row])
    with pytest.raises(ValueError, match=error) as exc:
        validate_dataset(input_path, load_registry(REGISTRY))
    assert bad_value not in str(exc.value)


def test_orphan_tool_response_is_rejected(tmp_path):
    row = fixture_rows()[1]
    row["messages"][2]["tool_call_id"] = "unknown-call"
    input_path = write_rows(tmp_path / "invalid.jsonl", [row])
    with pytest.raises(ValueError, match="response has no pending call"):
        validate_dataset(input_path, load_registry(REGISTRY))


def test_rejects_possible_secrets_in_nested_arguments(tmp_path):
    row = fixture_rows()[1]
    fake_credential = "hf_" + "X" * 32
    row["messages"][1]["tool_calls"][0]["function"]["arguments"] = json.dumps(
        {"path": fake_credential}
    )
    input_path = write_rows(tmp_path / "invalid.jsonl", [row])
    with pytest.raises(ValueError, match="possible credential") as exc:
        validate_dataset(input_path, load_registry(REGISTRY))
    assert fake_credential not in str(exc.value)


def test_duplicate_json_object_keys_are_rejected(tmp_path):
    path = tmp_path / "bad.jsonl"
    path.write_text('{"id":"before","id":"after"}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="line 1: invalid or non-canonicalizable JSON"):
        validate_dataset(path, load_registry(REGISTRY))
