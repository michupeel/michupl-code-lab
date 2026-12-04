"""Reload and smoke-test the selected private EXP-002 adapter on RTX 3090."""

# ruff: noqa: E402, I001

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
managed_site = os.environ.get("MCL_UNSLOTH_SITE_PACKAGES")
if not managed_site:
    raise SystemExit("Set MCL_UNSLOTH_SITE_PACKAGES to Unsloth Desktop site-packages")
sys.path.append(managed_site)

import torch
from peft import PeftModel

import run_spark_gpu_smoke as verified
from michupl_code_lab.spark_masking import load_tokenizer

ADAPTER = ROOT / "artifacts/local/exp-002/checkpoints/EXP-002-E2"
OUTPUT = ROOT / "artifacts/local/exp-002/adapter-verification.json"


def atomic_json(path: Path, value: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def run() -> dict:
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("Only the approved RTX 3090 must be visible")
    if torch.cuda.get_device_name(0) != "NVIDIA GeForce RTX 3090":
        raise RuntimeError("CUDA device 0 is not RTX 3090")
    model = verified.load_base()
    _, training_template = verified.load_templates(verified.SNAPSHOT, verified.TEMPLATE_PATCH)
    tokenizer = load_tokenizer(verified.SNAPSHOT)
    tokenizer.chat_template = training_template
    base_code = verified.generate(model, tokenizer)
    base_tool = verified.generate(model, tokenizer, tools=verified.TOOLS)
    adapter = PeftModel.from_pretrained(model, ADAPTER, is_trainable=False)
    adapter.eval()
    if any(parameter.device != torch.device("cuda:0") for parameter in adapter.parameters()):
        raise RuntimeError("Reloaded model or adapter has non-CUDA parameters")
    adapted_code = verified.generate(adapter, tokenizer)
    adapted_tool = verified.generate(adapter, tokenizer, tools=verified.TOOLS)
    expected = "<tool_call>read_note<arg_key>name</arg_key><arg_value>daily</arg_value></tool_call>"
    result = {
        "adapter": str(ADAPTER.relative_to(ROOT)),
        "adapter_manifest": verified.adapter_manifest(ADAPTER),
        "gpu": torch.cuda.get_device_name(0),
        "quantization": "NF4 double quantization",
        "compute_dtype": "bfloat16",
        "base_generation": base_code,
        "adapted_generation": adapted_code,
        "base_tool_call": base_tool,
        "adapted_tool_call": adapted_tool,
        "base_tool_schema_valid": expected in base_tool["text"],
        "adapted_tool_schema_valid": expected in adapted_tool["text"],
        "peak_allocated_gib": torch.cuda.max_memory_allocated(0) / 2**30,
        "peak_reserved_gib": torch.cuda.max_memory_reserved(0) / 2**30,
        "model_reloaded": True,
    }
    atomic_json(OUTPUT, result)
    print(
        json.dumps(
            {
                "model_reloaded": True,
                "adapter_sha256": result["adapter_manifest"]["weight_sha256"],
                "base_tool_call": result["base_tool_schema_valid"],
                "adapter_tool_call": result["adapted_tool_schema_valid"],
                "peak_allocated_gib": result["peak_allocated_gib"],
            },
            ensure_ascii=False,
        ),
        flush=True,
    )
    return result


if __name__ == "__main__":
    run()
