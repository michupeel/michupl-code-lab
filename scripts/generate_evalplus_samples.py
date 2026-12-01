"""Collect EvalPlus chat completions from an already running local llama-server."""

import argparse
import gzip
import hashlib
import json
from http.client import HTTPConnection, HTTPException
from pathlib import Path
from time import monotonic

CONFIG = Path(__file__).resolve().parents[1] / "configs/benchmarks/exp-001-deployment.json"
SYSTEM = "You are a helpful assistant good at coding."
INSTRUCTION = (
    "Please provide a self-contained Python script that solves the following problem "
    "in a markdown code block:"
)


def load_tasks(path: Path, spec: dict) -> list[dict]:
    compressed = path.read_bytes()
    if hashlib.sha256(compressed).hexdigest() != spec["gzip_sha256"]:
        raise ValueError("Dataset gzip SHA-256 does not match the pinned asset")
    raw = gzip.decompress(compressed)
    if hashlib.sha256(raw).hexdigest() != spec["jsonl_sha256"]:
        raise ValueError("Dataset JSONL SHA-256 does not match the pinned asset")
    tasks = []
    seen = set()
    for line in raw.splitlines():
        row = json.loads(line)
        task_id, prompt = row["task_id"], row["prompt"]
        if task_id in seen:
            raise ValueError(f"Duplicate task ID: {task_id}")
        seen.add(task_id)
        tasks.append({"task_id": task_id, "prompt": prompt})
    if len(tasks) != spec["tasks"]:
        raise ValueError("Dataset task count does not match the pinned asset")
    return tasks


def request_json(port: int, timeout: int, path: str, body: dict | None = None) -> dict:
    connection = HTTPConnection("127.0.0.1", port, timeout=timeout)
    try:
        if body is None:
            connection.request("GET", path)
        else:
            connection.request(
                "POST", path, body=json.dumps(body), headers={"Content-Type": "application/json"}
            )
        with connection.getresponse() as response:
            if response.status != 200:
                raise ValueError(f"llama-server returned HTTP {response.status}")
            limit = 4 * 1024 * 1024
            data = response.read(limit + 1)
    finally:
        connection.close()
    if len(data) > limit:
        raise ValueError("llama-server response exceeded the size limit")
    return json.loads(data)


def generate(tasks: list[dict], output: Path, model: str, port: int, inference: dict) -> None:
    timeout = inference["timeout_seconds"]
    aliases = request_json(port, min(timeout, 10), "/v1/models")["data"]
    if [item["id"] for item in aliases] != [model]:
        raise ValueError(f"Expected exactly one served model with alias {model!r}")

    output.mkdir()
    with (
        (output / "samples.jsonl").open("x", encoding="utf-8") as samples,
        (output / "generation.jsonl").open("x", encoding="utf-8") as generation,
    ):
        for task in tasks:
            body = {
                **inference["request"],
                "model": model,
                "messages": [
                    {"role": "system", "content": SYSTEM},
                    {
                        "role": "user",
                        "content": f"{INSTRUCTION}\n```python\n{task['prompt'].strip()}\n```",
                    },
                ],
            }
            start = monotonic()
            solution = ""
            info = {"task_id": task["task_id"], "status": "completed"}
            try:
                result = request_json(port, timeout, "/v1/chat/completions", body)
                if monotonic() - start > timeout:
                    raise TimeoutError("Response exceeded the wall-time budget")
                choice = result["choices"][0]
                content = choice["message"]["content"]
                if result["model"] != model or len(result["choices"]) != 1:
                    raise ValueError("Unexpected served model or completion count")
                if not isinstance(content, str) or not content.strip():
                    raise ValueError("Empty completion")
                if choice["message"].get("reasoning_content"):
                    raise ValueError("The completion includes a reasoning trace")
                solution = content
                info["finish_reason"] = choice.get("finish_reason")
                info["usage"] = result.get("usage")
            except TimeoutError:
                info["status"] = "timeout"
            except (HTTPException, OSError, ValueError, KeyError, IndexError, TypeError) as error:
                info["status"] = "error"
                info["error_type"] = type(error).__name__

            info["seconds"] = monotonic() - start
            samples.write(json.dumps({"task_id": task["task_id"], "solution": solution}) + "\n")
            generation.write(json.dumps(info) + "\n")
            samples.flush()
            generation.flush()


def main() -> None:
    config = json.loads(CONFIG.read_text(encoding="utf-8"))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=config["datasets"])
    parser.add_argument("asset", type=Path, help="Pinned EvalPlus gzip release asset")
    parser.add_argument("model", choices=config["models"], help="Configured llama-server alias")
    parser.add_argument("output", type=Path, help="New directory for samples and timing records")
    parser.add_argument("--port", type=int, default=8081)
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error("port must be between 1 and 65535")
    tasks = load_tasks(args.asset, config["datasets"][args.dataset])
    generate(tasks, args.output, args.model, args.port, config["inference"])


if __name__ == "__main__":
    main()
