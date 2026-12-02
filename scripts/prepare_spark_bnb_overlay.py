"""Make a local Spark model view with the NF4 activation-dtype correction.

Weight shards are hard-linked, so this does not duplicate or modify the pinned
Hub snapshot. The only changed file is a checksummed local copy of modeling_spark.py.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "artifacts/spark-snapshots/dd52a1a7b18996b0cece79bdbd41a4404e12d00f"
DESTINATION = ROOT / "artifacts/local/spark-bnb-overlay-v2"
REVISION = "dd52a1a7b18996b0cece79bdbd41a4404e12d00f"
SOURCE_MODEL_SHA256 = "9cf0d1ad2b54b9f7088792779ddd8b5cb4d4fe63bfea054da7f2dd16362bcaf4"


def digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def prepare() -> dict:
    if DESTINATION.exists():
        raise FileExistsError(f"Refusing to replace existing model overlay: {DESTINATION}")
    source_code = SOURCE / "modeling_spark.py"
    if digest(source_code) != SOURCE_MODEL_SHA256:
        raise ValueError("Pinned Spark modeling source checksum mismatch")
    shutil.copytree(SOURCE, DESTINATION, ignore=shutil.ignore_patterns(".cache", "*.safetensors"))

    original = source_code.read_text(encoding="utf-8")
    anchor = "hidden_states = hidden_states.to(self.mlp.gate_proj.weight.dtype)"
    replacement = (
        "gate_proj = getattr(self.mlp.gate_proj, 'base_layer', self.mlp.gate_proj)\n"
        "        activation_dtype = getattr(gate_proj, 'compute_dtype', gate_proj.weight.dtype)\n"
        "        hidden_states = hidden_states.to(activation_dtype)"
    )
    if original.count(anchor) != 2:
        raise ValueError("Expected exactly two Spark projection dtype casts")
    patched = original.replace(anchor, replacement)
    (DESTINATION / "modeling_spark.py").write_text(patched, encoding="utf-8", newline="\n")

    shards = sorted(SOURCE.glob("*.safetensors"))
    if len(shards) != 5:
        raise ValueError(f"Expected five pinned Spark weight shards, found {len(shards)}")
    for shard in shards:
        os.link(shard, DESTINATION / shard.name)
        if not os.path.samefile(shard, DESTINATION / shard.name):
            raise RuntimeError(f"Expected a hard link to the pinned shard: {shard.name}")

    manifest = {
        "source_model": "XHToken/Spark-X2.6-4B",
        "source_revision": REVISION,
        "source_modeling_spark_sha256": SOURCE_MODEL_SHA256,
        "overlay_modeling_spark_sha256": digest(DESTINATION / "modeling_spark.py"),
        "patched_casts": 2,
        "patch": "Cast activations to the wrapped quantized linear base layer's compute_dtype, not its uint8 NF4 storage dtype.",
        "weight_shards": {
            path.name: {
                "size_bytes": path.stat().st_size,
                "hard_linked": os.path.samefile(path, DESTINATION / path.name),
            }
            for path in shards
        },
    }
    (DESTINATION / "mcl-overlay-manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    return manifest


if __name__ == "__main__":
    print(json.dumps(prepare(), indent=2))
