"""Prepare a local converter view with explicit tied output weights for Q4 parity."""

from __future__ import annotations

import json
import os
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "artifacts/local/exp-002/merged-bf16"
OUTPUT = ROOT / "artifacts/local/exp-002/merged-untied-bf16"
managed_site = os.environ.get("MCL_UNSLOTH_SITE_PACKAGES")
if not managed_site:
    raise SystemExit("Set MCL_UNSLOTH_SITE_PACKAGES to the Unsloth Desktop site-packages")
sys.path.append(managed_site)


def run() -> Path:
    from safetensors import safe_open
    from safetensors.torch import load_file, save_file

    if OUTPUT.exists():
        raise FileExistsError(f"Refusing to overwrite converter view: {OUTPUT}")
    index_path = SOURCE / "model.safetensors.index.json"
    index = json.loads(index_path.read_text(encoding="utf-8"))
    embedding_shard = index["weight_map"]["model.embedding.weight"]
    output_shard = "model-00003-of-00003.safetensors"
    if index["weight_map"].get("lm_head.weight"):
        raise ValueError("Merged model already has an independent language-model head")

    OUTPUT.mkdir(parents=True)
    for source_file in SOURCE.iterdir():
        target = OUTPUT / source_file.name
        if source_file.name.endswith(".safetensors"):
            os.link(source_file, target)
        elif source_file.name != "model.safetensors.index.json":
            shutil.copy2(source_file, target)

    with safe_open(SOURCE / embedding_shard, framework="pt", device="cpu") as stream:
        output_weight = stream.get_tensor("model.embedding.weight").clone()
    tensors = load_file(OUTPUT / output_shard, device="cpu")
    if "lm_head.weight" in tensors:
        raise ValueError("Unexpected lm_head.weight in final merged shard")
    tensors["lm_head.weight"] = output_weight
    with safe_open(OUTPUT / output_shard, framework="pt", device="cpu") as stream:
        metadata = stream.metadata()
    temporary_shard = OUTPUT / "model-00003-of-00003.tmp.safetensors"
    save_file(tensors, temporary_shard, metadata=metadata)
    temporary_shard.replace(OUTPUT / output_shard)

    config_path = OUTPUT / "config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    config["tie_word_embeddings"] = False
    config_path.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")

    index["weight_map"]["lm_head.weight"] = output_shard
    index["metadata"]["total_parameters"] += output_weight.numel()
    index["metadata"]["total_size"] += output_weight.numel() * output_weight.element_size()
    index_path_out = OUTPUT / "model.safetensors.index.json"
    index_path_out.write_text(json.dumps(index, indent=2) + "\n", encoding="utf-8")

    with safe_open(OUTPUT / output_shard, framework="pt", device="cpu") as stream:
        head = stream.get_tensor("lm_head.weight")
    torch_equal = head.shape == output_weight.shape and bool((head == output_weight).all())
    if not torch_equal:
        raise ValueError("Explicit output head is not identical to tied token embeddings")
    print(
        json.dumps(
            {
                "output_directory": str(OUTPUT.relative_to(ROOT)),
                "hardlinked_weight_shards_except_rewritten_final_shard": True,
                "lm_head_shape": list(head.shape),
                "lm_head_equals_token_embedding": torch_equal,
                "tied_head_override": "explicit duplicate for the baseline GGUF Q8 output tensor layout",
            }
        ),
        flush=True,
    )
    return OUTPUT


if __name__ == "__main__":
    run()
