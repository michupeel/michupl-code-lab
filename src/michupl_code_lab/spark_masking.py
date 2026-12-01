"""Build assistant-only Spark training labels with the pinned template patch."""

import hashlib
import json
from pathlib import Path

TOKENIZER_SHA256 = {
    "tokenizer.json": "710cce15cf3565674c499f9413997c6e8101f2bdd96245cff8f0311fb501248c",
    "tokenizer_config.json": "57b385dcc2ad031aef4a3786e97cd9a832ecb839cb27ed2cd829d627c90e1bfd",
}


def checked_bytes(path: Path, expected: str) -> bytes:
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f"Fingerprint mismatch for {path.name}")
    return data


def load_templates(snapshot: Path, patch_path: Path) -> tuple[str, str]:
    patch = json.loads(patch_path.read_text(encoding="utf-8"))
    upstream = checked_bytes(snapshot / "chat_template.jinja", patch["upstream_sha256"])
    patched = upstream
    for insertion in patch["insertions"]:
        anchor = insertion["before"].encode("utf-8")
        if patched.count(anchor) != 1:
            raise ValueError("Spark patch anchor must occur exactly once")
        patched = patched.replace(anchor, insertion["insert"].encode("utf-8") + anchor)
    if hashlib.sha256(patched).hexdigest() != patch["patched_sha256"]:
        raise ValueError("Patched Spark template fingerprint mismatch")
    return upstream.decode("utf-8"), patched.decode("utf-8")


def load_tokenizer(snapshot: Path):
    """Load only the verified fast tokenizer assets, without model code or weights."""
    from transformers import AddedToken, PreTrainedTokenizerFast

    for name, digest in TOKENIZER_SHA256.items():
        checked_bytes(snapshot / name, digest)
    config = json.loads((snapshot / "tokenizer_config.json").read_text(encoding="utf-8"))
    tokens = {}
    for key in ("bos_token", "eos_token", "pad_token", "unk_token"):
        tokens[key] = AddedToken(**{k: v for k, v in config[key].items() if k != "__type"})
    return PreTrainedTokenizerFast(
        tokenizer_file=str(snapshot / "tokenizer.json"),
        model_max_length=config["model_max_length"],
        **tokens,
    )


def encode_example(
    tokenizer,
    template: str,
    messages: list[dict],
    *,
    max_length: int,
    tools: list[dict] | None = None,
    enable_thinking: bool = False,
    reasoning_effort: str = "low",
) -> dict[str, list[int]]:
    """Reject incomplete targets and oversize turns before any backend truncation."""
    assistants = [message for message in messages if message["role"] == "assistant"]
    if not assistants or any(not _has_response(message) for message in assistants):
        raise ValueError("Every assistant turn needs response content or a tool call")
    encoded = tokenizer.apply_chat_template(
        messages,
        chat_template=template,
        tools=tools,
        enable_thinking=enable_thinking,
        reasoning_effort=reasoning_effort,
        add_generation_prompt=False,
        return_dict=True,
        return_assistant_tokens_mask=True,
        truncation=False,
    )
    tokens = encoded["input_ids"]
    mask = encoded["assistant_masks"]
    if len(tokens) > max_length:
        raise ValueError("Spark example exceeds the token budget; refusing partial targets")
    if len(mask) != len(tokens) or not mask or mask[0] or any(m not in (0, 1) for m in mask):
        raise ValueError("Invalid Spark assistant mask")
    ends = [i for i, owned in enumerate(mask) if owned and (i + 1 == len(mask) or not mask[i + 1])]
    if len(ends) != len(assistants) or any(tokens[i] != tokenizer.eos_token_id for i in ends):
        raise ValueError("Each assistant turn must have a supervised span ending in EOS")
    if any(i == 0 or not mask[i - 1] for i in ends):
        raise ValueError("A supervised span must contain more than its EOS token")
    return {
        "input_ids": tokens,
        "attention_mask": encoded["attention_mask"],
        "labels": [token if owned else -100 for token, owned in zip(tokens, mask, strict=True)],
    }


def _has_response(message: dict) -> bool:
    if message.get("tool_calls"):
        return True
    content = message.get("content")
    if isinstance(content, str):
        return bool(content.strip())
    return isinstance(content, list) and any(
        isinstance(block, dict)
        and block.get("type") == "text"
        and isinstance(block.get("text"), str)
        and block["text"].strip()
        for block in content
    )


def verify_collated_batch(
    batch: dict[str, list[list[int]]],
    expected_rows: list[dict[str, list[int]]],
    *,
    pad_token_id: int,
    required_length: int | None = None,
) -> dict[str, int]:
    """Gate a concrete trainer batch against the exact pretokenized source rows."""
    source = {tuple(row["input_ids"]): tuple(row["labels"]) for row in expected_rows}
    if not batch["input_ids"]:
        raise ValueError("Cannot verify an empty trainer batch")
    totals = {"examples": 0, "input_tokens": 0, "supervised_tokens": 0, "padding_tokens": 0}
    for ids, labels, attention in zip(
        batch["input_ids"], batch["labels"], batch["attention_mask"], strict=True
    ):
        content_ids, content_labels = [], []
        content_ended = False
        for token, label, exists in zip(ids, labels, attention, strict=True):
            if exists == 1:
                if content_ended:
                    raise ValueError("Padding interrupts the trainer sequence")
                content_ids.append(token)
                content_labels.append(label)
            elif exists == 0 and token == pad_token_id and label == -100:
                totals["padding_tokens"] += 1
                content_ended = bool(content_ids)
            else:
                raise ValueError("Incorrect attention mask, pad token or pad label")
        if required_length is not None and len(content_ids) != required_length:
            raise ValueError(f"Expected {required_length} real input tokens")
        if source.get(tuple(content_ids)) != tuple(content_labels):
            raise ValueError("Trainer input IDs or labels differ from the prepared row")
        supervised = sum(label != -100 for label in content_labels)
        if not supervised:
            raise ValueError("Trainer batch contains an unsupervised row")
        totals["examples"] += 1
        totals["input_tokens"] += len(content_ids)
        totals["supervised_tokens"] += supervised
    return totals
