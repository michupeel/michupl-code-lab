"""Reload the saved Spark adapter and smoke-test GPU generation."""

# ruff: noqa: E402, I001

from __future__ import annotations

import json
import os

from run_spark_gpu_smoke import OUTPUT, SNAPSHOT, TOOLS, generate, load_base, sha256

import torch
from peft import PeftModel
from safetensors.torch import load_file
from transformers import AutoTokenizer


def verify() -> dict:
    adapter_dir = OUTPUT / "adapter"
    weights_path = adapter_dir / "adapter_model.safetensors"
    if not weights_path.is_file():
        raise FileNotFoundError("Saved adapter weights are missing")
    tensors = load_file(weights_path, device="cpu")
    if not tensors or any(not torch.isfinite(value).all() for value in tensors.values()):
        raise FloatingPointError("Adapter weights are empty or contain NaN/Inf")
    file_hash = sha256(weights_path)
    if os.environ.get("MCL_EXPECT_ADAPTER_SHA256", file_hash) != file_hash:
        raise ValueError("Adapter checksum differs from the training report")

    tokenizer = AutoTokenizer.from_pretrained(
        SNAPSHOT, trust_remote_code=False, local_files_only=True
    )
    base = load_base()
    with torch.inference_mode():
        base_output = generate(base, tokenizer)

    model = PeftModel.from_pretrained(base, adapter_dir, is_trainable=False)
    model.eval()
    if {str(parameter.device) for parameter in model.parameters()} != {"cuda:0"}:
        raise RuntimeError("Reloaded base model or adapter is not fully on RTX 3090")
    with torch.inference_mode():
        adapted_output = generate(model, tokenizer)
        tool_output = generate(model, tokenizer, tools=TOOLS)
    result = {
        "adapter_sha256": file_hash,
        "tensor_count": len(tensors),
        "tensor_shapes": {name: list(value.shape) for name, value in tensors.items()},
        "all_tensors_finite": True,
        "reload": "PASS",
        "reload_device": "cuda:0",
        "base_generation": base_output,
        "adapter_generation": adapted_output,
        "greedy_tokens_differ": base_output["token_ids"] != adapted_output["token_ids"],
        "tool_call_generation": tool_output,
        "tool_call_schema_valid": tool_output["tool_call_schema_valid"],
        "generated_code_executed": False,
    }
    output_path = OUTPUT / "adapter-reload-verification.json"
    temporary = output_path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    temporary.replace(output_path)
    print(json.dumps(result, separators=(",", ":")), flush=True)
    return result


if __name__ == "__main__":
    verify()
