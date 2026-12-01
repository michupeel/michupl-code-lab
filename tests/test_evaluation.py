import json
from pathlib import Path

import pytest

from michupl_code_lab.evaluation import compare_results, list_benchmarks, summarize_results

FIXTURES = Path(__file__).resolve().parents[1] / "configs" / "benchmarks"
BASE = FIXTURES / "synthetic-baseline.json"
CANDIDATE = FIXTURES / "synthetic-candidate.json"


def _changed_result(tmp_path, callback):
    document = json.loads(CANDIDATE.read_text(encoding="utf-8"))
    callback(document)
    path = tmp_path / "changed.json"
    path.write_text(json.dumps(document), encoding="utf-8")
    return path


def test_catalog_contains_initial_evalplus_suites():
    entries = list_benchmarks(FIXTURES / "catalog.json")
    initial_ids = {entry["id"] for entry in entries if entry["phase"] == "initial"}
    assert {"humaneval-plus", "mbpp-plus", "tool-call-diagnostic"} <= initial_ids


def test_result_summary_retains_failures_and_timeouts():
    summary = summarize_results(BASE)
    assert summary["metadata"]["scope"] == "diagnostic"
    assert summary["tasks"] == 3
    assert summary["outcomes"] == {"passed": 1, "failed": 1, "timeout": 1, "error": 0}
    assert summary["success_rate"] == pytest.approx(1 / 3)
    assert summary["total_task_seconds"] == 17


def test_comparison_retains_paired_success_and_all_task_duration():
    comparison = compare_results(BASE, CANDIDATE)
    assert comparison["success_rate_delta"] == pytest.approx(1 / 3)
    assert comparison["candidate_successes_only"] == 1
    assert comparison["all_task_speedup"] == pytest.approx(17 / 14)
    assert comparison["shared_success_count"] == 1
    assert comparison["mean_shared_success_seconds_delta"] == -1


def test_comparison_rejects_missing_tasks_and_mismatched_budget(tmp_path):
    def change(document):
        document["tasks"].pop()
        document["metadata"]["token_budget"] *= 2

    path = _changed_result(tmp_path, change)
    with pytest.raises(ValueError, match="token_budget, task IDs"):
        compare_results(BASE, path)


def test_result_summary_rejects_duplicate_tasks(tmp_path):
    path = _changed_result(
        tmp_path, lambda document: document["tasks"].append(document["tasks"][1])
    )

    with pytest.raises(ValueError, match="unique"):
        summarize_results(path)
