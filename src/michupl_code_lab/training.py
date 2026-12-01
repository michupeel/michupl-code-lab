"""Validate project training plans and token-level loss-mask captures."""

import json
import re
from pathlib import Path

POSITIVE_INTEGERS = (
    "max_seq_length",
    "per_device_train_batch_size",
    "gradient_accumulation_steps",
    "lora_r",
    "lora_alpha",
    "epochs",
)
EXPERIMENT_ID = re.compile(r"EXP-[0-9]{3,}")


def _load_object(path: Path) -> dict:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("Expected a JSON object")
    return data


def validate_config(path: Path) -> dict:
    """Validate the QLoRA baseline schema without invoking a training backend."""
    return validate_training_settings(_load_object(path))


def validate_training_settings(config: dict) -> dict:
    """Validate settings that have already been read from JSON."""
    required_values = {
        "method": "qlora",
        "quantization": "nf4",
        "double_quantization": True,
        "compute_dtype": "bfloat16",
        "gradient_checkpointing": True,
        "packing": False,
        "optimizer": "adamw_8bit",
        "scheduler": "cosine",
        "gpu": "RTX 3090",
    }
    fields = (
        set(required_values)
        | set(POSITIVE_INTEGERS)
        | {
            "experiment_id",
            "model",
            "model_revision",
            "lora_target_modules",
            "seed",
            "lora_dropout",
            "learning_rate",
            "warmup_ratio",
        }
    )
    if config.keys() != fields:
        raise ValueError(
            f"Training fields mismatch: missing {sorted(fields - config.keys())}, "
            f"unexpected {sorted(config.keys() - fields)}"
        )
    for field, value in required_values.items():
        if type(config[field]) is not type(value) or config[field] != value:
            raise ValueError(f"{field} must equal {value!r} for this baseline schema")
    for field in POSITIVE_INTEGERS + ("seed",):
        lower_bound = 0 if field == "seed" else 1
        if type(config[field]) is not int or config[field] < lower_bound:
            raise ValueError(f"{field} must be an integer >= {lower_bound}")
    for field in ("lora_dropout", "warmup_ratio", "learning_rate"):
        value = config[field]
        if type(value) not in (int, float) or not 0 <= value <= 1:
            raise ValueError(f"{field} must be in [0, 1]")
        if field == "learning_rate" and value == 0:
            raise ValueError("learning_rate must be positive")
        if field == "lora_dropout" and value == 1:
            raise ValueError("lora_dropout must be below 1")
    patterns = {
        "experiment_id": EXPERIMENT_ID,
        "model": r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+",
        "model_revision": r"[a-f0-9]{40}",
    }
    for field, pattern in patterns.items():
        if not isinstance(config[field], str) or not re.fullmatch(pattern, config[field]):
            raise ValueError(f"Invalid {field}")
    targets = config["lora_target_modules"]
    if not isinstance(targets, list) or any(
        not isinstance(target, str) or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_.]*", target)
        for target in targets
    ):
        raise ValueError("lora_target_modules must contain valid module names")
    if len(set(targets)) != len(targets):
        raise ValueError("lora_target_modules must be unique")
    return config


def validate_mask(path: Path) -> dict:
    """Check pre-shift causal-LM labels against independently reviewed token spans."""
    capture = _load_object(path)
    ids = capture.get("input_ids")
    labels = capture.get("labels")
    spans = capture.get("spans")
    if not isinstance(ids, list) or not ids or any(type(i) is not int or i < 0 for i in ids):
        raise ValueError("input_ids must contain non-negative integer tokens")
    if (
        not isinstance(labels, list)
        or len(ids) != len(labels)
        or any(type(label) is not int for label in labels)
    ):
        raise ValueError("labels must match the shape of input_ids and contain integers")
    if not isinstance(spans, list) or not spans:
        raise ValueError("A non-empty spans array is required")

    total = 0
    cursor = 0
    for span in spans:
        if not isinstance(span, dict) or span.keys() != {"start", "stop", "role", "supervise"}:
            raise ValueError("Each span needs start, stop, role and supervise")
        start, stop, role, supervise = (span[k] for k in ("start", "stop", "role", "supervise"))
        if (
            type(start) is not int
            or type(stop) is not int
            or not cursor == start < stop <= len(ids)
        ):
            raise ValueError("Spans must partition all tokens with no gaps or overlap")
        if role not in ("system", "user", "assistant", "tool", "template", "padding"):
            raise ValueError("Invalid span role")
        if type(supervise) is not bool or (supervise and (role != "assistant" or start == 0)):
            raise ValueError("Only assistant tokens with a preceding token may be supervised")
        for index in range(start, stop):
            expected = ids[index] if supervise else -100
            if labels[index] != expected:
                raise ValueError(f"Unexpected label at index {index} ({role})")
        if supervise:
            total += stop - start
        cursor = stop
    if cursor != len(ids) or not total:
        raise ValueError("Spans must cover all tokens and include supervised assistant tokens")
    return {"tokens": len(ids), "supervised_tokens": total, "masked_tokens": len(ids) - total}
