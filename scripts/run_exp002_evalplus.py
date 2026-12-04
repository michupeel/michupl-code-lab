"""Generate pinned full EvalPlus samples from the frozen EXP-002-E2 Q4 model."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import generate_evalplus_samples as generator

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/benchmarks/exp-002-finetuned-deployment.json"
OUTPUT = ROOT / "artifacts/evalplus/full/exp002-e2"
MODEL_ALIAS = "spark-exp002-e2"
PORT = 8081


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def run() -> None:
    config = json.loads(CONFIG.read_text(encoding="utf-8"))
    model = config["models"]["trained_spark"]
    model_path = ROOT / model["file"]
    if not model_path.is_file():
        raise FileNotFoundError(f"Trained Q4 GGUF is missing: {model['file']}")
    if sha256_file(model_path) != model["sha256"]:
        raise ValueError("Trained Q4 GGUF checksum differs from the pinned benchmark config")
    if OUTPUT.exists():
        raise FileExistsError(f"Refusing to overwrite benchmark outputs: {OUTPUT}")
    OUTPUT.mkdir(parents=True)
    summaries = []
    for name, spec in config["datasets"].items():
        asset = ROOT / "artifacts/evalplus" / spec["url"].rsplit("/", 1)[1]
        tasks = generator.load_tasks(asset, spec)
        output = OUTPUT / name
        generator.generate(
            tasks,
            output,
            MODEL_ALIAS,
            PORT,
            {
                "request": config["inference_engine"]["request"],
                "timeout_seconds": config["inference_engine"]["timeout_seconds"],
            },
        )
        records = [
            json.loads(line)
            for line in (output / "generation.jsonl").read_text(encoding="utf-8").splitlines()
        ]
        completed = [row for row in records if row.get("usage")]
        summary = {
            "suite": name,
            "tasks": len(records),
            "status_counts": {
                status: sum(row["status"] == status for row in records)
                for status in sorted({row["status"] for row in records})
            },
            "wall_seconds": sum(row["seconds"] for row in records),
            "completion_tokens": sum(row["usage"]["completion_tokens"] for row in completed),
            "prompt_tokens": sum(row["usage"]["prompt_tokens"] for row in completed),
            "generation_seconds": sum(row["seconds"] for row in completed),
        }
        summaries.append(summary)
        print(json.dumps(summary, ensure_ascii=False), flush=True)
    path = OUTPUT / "generation-summary.json"
    path.write_text(json.dumps(summaries, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    run()
