"""Merge the frozen EXP-002-E2 LoRA adapter into the pinned BF16 Spark base."""

# ruff: noqa: E402, I001

from __future__ import annotations

import hashlib
import json
import os
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
managed_site = os.environ.get("MCL_UNSLOTH_SITE_PACKAGES")
if not managed_site:
    raise SystemExit("Set MCL_UNSLOTH_SITE_PACKAGES to the Unsloth Desktop site-packages")
sys.path.append(managed_site)

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

import run_spark_gpu_smoke as verified

ADAPTER = ROOT / "artifacts/local/exp-002/checkpoints/EXP-002-E2"
OUTPUT = ROOT / "artifacts/local/exp-002/merged-bf16"
MANIFEST = ROOT / "artifacts/local/exp-002/merged-bf16-manifest.json"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def run() -> dict:
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("Only the RTX 3090 must be visible for the merge")
    if torch.cuda.get_device_name(0) != "NVIDIA GeForce RTX 3090":
        raise RuntimeError("CUDA device 0 is not RTX 3090")
    if OUTPUT.exists() and any(OUTPUT.iterdir()):
        raise FileExistsError(f"Refusing to overwrite existing merge directory: {OUTPUT}")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    for name, digest in verified.REMOTE_CODE_HASHES.items():
        if sha256(verified.SOURCE_SNAPSHOT / name) != digest:
            raise ValueError(f"Pinned remote-code checksum mismatch: {name}")

    tokenizer = AutoTokenizer.from_pretrained(
        verified.SOURCE_SNAPSHOT,
        trust_remote_code=False,
        local_files_only=True,
    )
    tokenizer.save_pretrained(OUTPUT)
    for name in verified.REMOTE_CODE_HASHES:
        shutil.copy2(verified.SOURCE_SNAPSHOT / name, OUTPUT / name)
    for name in ("chat_template.jinja", "LICENSE"):
        source = verified.SOURCE_SNAPSHOT / name
        if source.is_file():
            shutil.copy2(source, OUTPUT / name)

    base = AutoModelForCausalLM.from_pretrained(
        verified.SOURCE_SNAPSHOT,
        trust_remote_code=True,
        local_files_only=True,
        dtype=torch.bfloat16,
        device_map={"": "cuda:0"},
        attn_implementation="eager",
        low_cpu_mem_usage=True,
    )
    if {parameter.device for parameter in base.parameters()} != {torch.device("cuda:0")}:
        raise RuntimeError("BF16 base weights are not exclusively on CUDA")
    adapted = PeftModel.from_pretrained(base, ADAPTER, is_trainable=False)
    merged = adapted.merge_and_unload(safe_merge=True)
    if any("lora_" in name for name, _ in merged.named_parameters()):
        raise RuntimeError("LoRA parameters remain after merge")
    nonfinite = [
        name for name, parameter in merged.named_parameters() if not torch.isfinite(parameter).all()
    ]
    if nonfinite:
        raise FloatingPointError(f"Merged model has nonfinite tensors: {nonfinite[:5]}")
    merged.save_pretrained(
        OUTPUT,
        safe_serialization=True,
        max_shard_size="4GB",
    )
    weight_files = sorted(OUTPUT.glob("model*.safetensors"))
    if not weight_files:
        raise FileNotFoundError("Merged BF16 model weights were not saved")
    manifest = {
        "model": "XHToken/Spark-X2.6-4B",
        "base_revision": "dd52a1a7b18996b0cece79bdbd41a4404e12d00f",
        "adapter": "EXP-002-E2",
        "adapter_sha256": sha256(ADAPTER / "adapter_model.safetensors"),
        "merge_dtype": "bfloat16",
        "quantized_base": False,
        "trust_remote_code": True,
        "remote_code_sha256": {
            name: sha256(verified.SOURCE_SNAPSHOT / name) for name in verified.REMOTE_CODE_HASHES
        },
        "merged_weights": {path.name: sha256(path) for path in weight_files},
        "all_finite": True,
        "device": torch.cuda.get_device_name(0),
        "peak_allocated_gib": torch.cuda.max_memory_allocated(0) / 2**30,
        "peak_reserved_gib": torch.cuda.max_memory_reserved(0) / 2**30,
    }
    temporary = MANIFEST.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    temporary.replace(MANIFEST)
    print(json.dumps(manifest, ensure_ascii=False), flush=True)
    return manifest


if __name__ == "__main__":
    run()
