"""Generate predictions for the frozen 12-record EXP-002 holdout."""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
from http.client import HTTPConnection, HTTPException
from pathlib import Path
from time import monotonic

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/benchmarks/exp-002-finetuned-deployment.json"
PILOT = ROOT / "artifacts/local/dataset-pilot/michupl-code-lab-pilot-139.jsonl"
RAW = ROOT / "artifacts/local/dataset-pilot/rmems-repair-val-heldout-36.jsonl"


def request_json(port: int, timeout: int, body: dict) -> dict:
    connection = HTTPConnection("127.0.0.1", port, timeout=timeout)
    try:
        connection.request(
            "POST",
            "/v1/chat/completions",
            body=json.dumps(body),
            headers={"Content-Type": "application/json"},
        )
        with connection.getresponse() as response:
            data = response.read(4 * 1024 * 1024 + 1)
            if response.status != 200:
                raise ValueError(f"llama-server returned HTTP {response.status}")
    finally:
        connection.close()
    if len(data) > 4 * 1024 * 1024:
        raise ValueError("llama-server response exceeded the size limit")
    return json.loads(data)


def run(alias: str, output_name: str, port: int) -> dict:
    config = json.loads(CONFIG.read_text(encoding="utf-8"))
    inference = config["inference_engine"]
    timeout = inference["timeout_seconds"]
    pilot_rows = [
        json.loads(line) for line in PILOT.read_text(encoding="utf-8").splitlines() if line
    ]
    selected = [row for row in pilot_rows if row["split"] == "held_out"]
    raw_rows = [
        json.loads(line) for line in RAW.read_text(encoding="utf-8-sig").splitlines() if line
    ]
    raw_by_id = {row["record_id"]: row for row in raw_rows}
    if len(selected) != 12 or set(row["id"] for row in selected) - raw_by_id.keys():
        raise ValueError("The frozen 12-record holdout does not match its original source records")
    output = ROOT / "artifacts/local/exp-002" / output_name
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite holdout predictions: {output}")
    output.mkdir(parents=True)
    path = output / "predictions.jsonl"
    request = {
        **inference["request"],
        "model": alias,
    }
    summaries = []
    with path.open("x", encoding="utf-8") as stream:
        for row in selected:
            original = raw_by_id[row["id"]]
            examples = original["scenario"]["public_tests"].get("examples", [])
            messages = row["messages"]
            if len(messages) != 2 or messages[0]["role"] != "user":
                raise ValueError(f"Unexpected frozen holdout prompt format: {row['id']}")
            body = {
                **request,
                "messages": [{"role": "user", "content": messages[0]["content"]}],
            }
            start = monotonic()
            result = {
                "id": row["id"],
                "repo": "TheAlgorithms/Python",
                "source_path": row["provenance"]["upstream_repository"],
                "test_count": len(examples),
                "tests": examples,
                "code": "",
                "status": "completed",
            }
            try:
                response = request_json(port, timeout, body)
                if monotonic() - start > timeout:
                    raise TimeoutError("Generation exceeded the wall-time budget")
                if response["model"] != alias or len(response["choices"]) != 1:
                    raise ValueError("Unexpected served model or completion count")
                choice = response["choices"][0]
                content = choice["message"]["content"]
                if not isinstance(content, str) or not content.strip():
                    raise ValueError("Empty completion")
                if choice["message"].get("reasoning_content"):
                    raise ValueError("Unexpected exposed reasoning trace")
                result["code"] = content
                result["finish_reason"] = choice.get("finish_reason")
                result["usage"] = response.get("usage")
                try:
                    ast.parse(content)
                    result["syntax_valid"] = True
                except SyntaxError:
                    result["syntax_valid"] = False
            except TimeoutError:
                result["status"] = "timeout"
            except (HTTPException, OSError, ValueError, KeyError, IndexError, TypeError) as error:
                result["status"] = "error"
                result["error_type"] = type(error).__name__
            result["seconds"] = monotonic() - start
            stream.write(json.dumps(result, ensure_ascii=False) + "\n")
            stream.flush()
            summaries.append(result)
            print(
                json.dumps(
                    {
                        "model": alias,
                        "task": row["id"],
                        "status": result["status"],
                        "syntax_valid": result.get("syntax_valid"),
                        "seconds": result["seconds"],
                    },
                    ensure_ascii=False,
                ),
                flush=True,
            )
    summary = {
        "model_alias": alias,
        "count": len(summaries),
        "status_counts": {
            status: sum(row["status"] == status for row in summaries)
            for status in sorted({row["status"] for row in summaries})
        },
        "syntax_valid": sum(row.get("syntax_valid") is True for row in summaries),
        "timeouts": sum(row["status"] == "timeout" for row in summaries),
        "completion_tokens": sum(
            row.get("usage", {}).get("completion_tokens", 0) for row in summaries
        ),
        "generation_seconds": sum(row["seconds"] for row in summaries),
        "prediction_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "repository_scope": "within TheAlgorithms/Python; function and module isolated",
        "hidden_tests_claimed": False,
    }
    summary_path = output / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False), flush=True)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model_alias")
    parser.add_argument("output_name")
    parser.add_argument("--port", type=int, default=8081)
    arguments = parser.parse_args()
    if not 1 <= arguments.port <= 65535:
        parser.error("port must be between 1 and 65535")
    run(arguments.model_alias, arguments.output_name, arguments.port)
