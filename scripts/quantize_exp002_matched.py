"""Quantize EXP-002-E2 using the original Spark Q4_K_M tensor layout."""

from __future__ import annotations

import collections
import hashlib
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "artifacts/evalplus/models/spark/Spark-X2.6-4B-Q4_K_M.gguf"
INPUT = ROOT / "artifacts/local/exp-002/Spark-X2.6-4B-EXP-002-E2-f16-matched.gguf"
OUTPUT = ROOT / "artifacts/local/exp-002/Spark-X2.6-4B-EXP-002-E2-Q4_K_M-matched.gguf"
TYPE_MAP = ROOT / "artifacts/local/exp-002/spark-baseline-tensor-types.txt"
MANIFEST = ROOT / "artifacts/local/exp-002/matched-quantization.json"
QUANTIZER = ROOT / "artifacts/evalplus/llama.cpp/bundle/llama-quantize.exe"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def inspect(path: Path):
    from gguf import GGUFReader

    reader = GGUFReader(str(path), "r")
    tensors = {tensor.name: tensor for tensor in reader.tensors}
    if len(tensors) != len(reader.tensors):
        raise ValueError(f"Duplicate GGUF tensor names in {path}")
    return reader, tensors


def type_counts(reader) -> dict[str, int]:
    from gguf import GGMLQuantizationType

    return dict(
        sorted(
            collections.Counter(
                GGMLQuantizationType(tensor.tensor_type).name for tensor in reader.tensors
            ).items()
        )
    )


def run() -> dict:
    if not BASE.is_file() or not INPUT.is_file() or not QUANTIZER.is_file():
        raise FileNotFoundError("A pinned input, baseline GGUF or quantizer is missing")
    if OUTPUT.exists():
        raise FileExistsError(f"Refusing to overwrite existing GGUF: {OUTPUT}")
    from gguf import GGMLQuantizationType

    baseline, base_tensors = inspect(BASE)
    candidate_f16, f16_tensors = inspect(INPUT)
    if base_tensors.keys() != f16_tensors.keys():
        raise ValueError("The BF16 merge and original Spark GGUF have different tensor names")
    for name in base_tensors:
        if tuple(base_tensors[name].shape) != tuple(f16_tensors[name].shape):
            raise ValueError(f"Tensor shape differs from original baseline: {name}")
    type_lines = [
        f"{name}={GGMLQuantizationType(base_tensors[name].tensor_type).name}"
        for name in sorted(base_tensors)
    ]
    TYPE_MAP.write_text("\n".join(type_lines) + "\n", encoding="utf-8")
    subprocess.run(
        [
            str(QUANTIZER),
            "--tensor-type-file",
            str(TYPE_MAP),
            str(INPUT),
            str(OUTPUT),
            "Q4_K_M",
            "4",
        ],
        check=True,
    )
    candidate_q4, q4_tensors = inspect(OUTPUT)
    if type_counts(baseline) != type_counts(candidate_q4):
        raise ValueError("The quantized candidate does not match the baseline tensor type layout")
    if base_tensors.keys() != q4_tensors.keys():
        raise ValueError("Quantized candidate tensor names differ from the baseline")
    for name in base_tensors:
        if tuple(base_tensors[name].shape) != tuple(q4_tensors[name].shape):
            raise ValueError(f"Quantized tensor shape differs from baseline: {name}")
    manifest = {
        "baseline": str(BASE.relative_to(ROOT)),
        "baseline_sha256": sha256(BASE),
        "candidate_f16": str(INPUT.relative_to(ROOT)),
        "candidate_f16_sha256": sha256(INPUT),
        "tensor_map_sha256": sha256(TYPE_MAP),
        "tensor_count": len(base_tensors),
        "tensor_types": type_counts(baseline),
        "same_tensor_names_and_shapes": True,
        "same_tensor_quantization_layout": True,
        "quantizer": "llama.cpp build 12777 / caea914e9d05153aa32b96a846dca543e7cb16be",
        "candidate_q4": str(OUTPUT.relative_to(ROOT)),
        "candidate_q4_sha256": sha256(OUTPUT),
        "candidate_q4_bytes": OUTPUT.stat().st_size,
    }
    temporary = MANIFEST.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    temporary.replace(MANIFEST)
    print(json.dumps(manifest, ensure_ascii=False), flush=True)
    return manifest


if __name__ == "__main__":
    run()
