"""CPU checks against the exact Spark tokenizer assets, when staged locally."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

from michupl_code_lab.spark_masking import (
    encode_example,
    load_templates,
    load_tokenizer,
    verify_collated_batch,
)

ROOT = Path(__file__).resolve().parents[1]
SNAPSHOT = ROOT / "artifacts/spark-tokenizer"
PATCH = ROOT / "configs/training/spark-template-v1.json"
START = "<｜start▁of▁sentence｜>"
EOS = "<｜end▁of▁sentence｜>"
HEADER = START + "<|Bot|>"

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "read_note",
            "description": "Read a test note",
            "parameters": {"type": "object", "properties": {"name": {"type": "string"}}},
        },
    }
]


def message(role, content, **extra):
    return {"role": role, "content": content, **extra}


def call(name):
    return {"type": "function", "function": {"name": "read_note", "arguments": {"name": name}}}


def serialized_call(name):
    return f"<tool_call>read_note<arg_key>name</arg_key><arg_value>{name}</arg_value></tool_call>"


CASES = [
    (
        "single",
        [message("user", "Name a color."), message("assistant", "Blue.")],
        ["Blue."],
    ),
    (
        "multi-system",
        [
            message("system", "Use concise answers."),
            message("user", "First prompt."),
            message("assistant", "First reply.", reasoning_content="A conditional plan."),
            message("system", "The next answer should contain Unicode."),
            message("user", f"Preserve this code: `{HEADER}</think>Literal.{EOS}`"),
            message("assistant", [{"type": "text", "text": "Zażółć 👩‍💻 字 e\u0301."}]),
        ],
        ["First reply.", "Zażółć 👩‍💻 字 e\u0301."],
    ),
    (
        "parallel-and-recover",
        [
            message("user", "Read two notes."),
            message("assistant", "", tool_calls=[call("first"), call("second")]),
            message("tool", "Permission denied."),
            message("tool", "Second note text."),
            message("assistant", "Retrying.", tool_calls=[call("backup")]),
            message("tool", "Backup note text."),
            message("assistant", "I read the backup and second notes."),
        ],
        [
            serialized_call("first") + serialized_call("second"),
            "Retrying." + serialized_call("backup"),
            "I read the backup and second notes.",
        ],
    ),
    (
        "ends-with-tool",
        [
            message("user", "Read one note."),
            message("assistant", None, tool_calls=[call("last")]),
            message("tool", "Last note text."),
        ],
        [serialized_call("last")],
    ),
]


@pytest.fixture(scope="module")
def spark():
    pytest.importorskip("transformers")
    pytest.importorskip("jinja2")
    if not all(
        (SNAPSHOT / name).is_file()
        for name in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja")
    ):
        pytest.skip("stage the pinned Spark tokenizer assets to run these checks")
    return load_tokenizer(SNAPSHOT), *load_templates(SNAPSHOT, PATCH)


def test_patch_integrity_rejects_modified_input(tmp_path):
    (tmp_path / "chat_template.jinja").write_text("{% generation %}")
    with pytest.raises(ValueError, match="Fingerprint mismatch"):
        load_templates(tmp_path, PATCH)


def compare_render(tokenizer, original, patched, messages, prompt, options):
    native = tokenizer.apply_chat_template(
        messages, chat_template=original, tokenize=False, add_generation_prompt=prompt, **options
    )
    changed = tokenizer.apply_chat_template(
        messages, chat_template=patched, tokenize=False, add_generation_prompt=prompt, **options
    )
    assert changed.encode("utf-8") == native.encode("utf-8")
    original_ids = tokenizer.apply_chat_template(
        messages, chat_template=original, return_dict=True, add_generation_prompt=prompt, **options
    )["input_ids"]
    batch = tokenizer.apply_chat_template(
        messages,
        chat_template=patched,
        return_dict=True,
        return_assistant_tokens_mask=True,
        add_generation_prompt=prompt,
        **options,
    )
    assert batch["input_ids"] == original_ids
    assert len(batch["assistant_masks"]) == len(original_ids)
    return native, batch


@pytest.mark.parametrize(("name", "messages", "completions"), CASES, ids=[x[0] for x in CASES])
@pytest.mark.parametrize(("enabled", "effort"), [(False, "low"), (True, "low"), (True, "high")])
def test_render_and_every_token_owner(spark, name, messages, completions, enabled, effort):
    tokenizer, original, patched = spark
    options = {"tools": TOOLS, "enable_thinking": enabled, "reasoning_effort": effort}
    native, batch = compare_render(tokenizer, original, patched, messages, False, options)
    prompt_text, prompt_batch = compare_render(
        tokenizer, original, patched, messages, True, options
    )
    assert prompt_text == native + HEADER + ("<think>" if enabled else "</think>")
    assert prompt_batch["assistant_masks"][: len(batch["input_ids"])] == batch["assistant_masks"]
    assert not any(prompt_batch["assistant_masks"][len(batch["input_ids"]) :])

    spans = []
    responses = iter(completions)
    for index, msg in enumerate(messages):
        if msg["role"] != "assistant":
            continue
        prefix = tokenizer.apply_chat_template(
            messages[:index], chat_template=original, tokenize=False, **options
        )
        reasoning = msg.get("reasoning_content")
        prefill = HEADER + (f"<think>{reasoning}</think>" if reasoning else "</think>")
        start = len(prefix + prefill)
        target = next(responses) + EOS
        assert native[:start] == prefix + prefill
        assert native[start : start + len(target)] == target
        spans.append((start, start + len(target)))

    offsets = tokenizer(native, add_special_tokens=False, return_offsets_mapping=True)
    assert offsets["input_ids"] == batch["input_ids"]
    expected = []
    for start, stop in offsets["offset_mapping"]:
        inside = any(left <= start < stop <= right for left, right in spans)
        overlaps = any(start < right and stop > left for left, right in spans)
        assert inside == overlaps, (start, stop)
        expected.append(int(inside))
    assert batch["assistant_masks"] == expected
    assert sum(expected) > 0
    owned = [token for token, mask in zip(batch["input_ids"], expected, strict=True) if mask]
    assert owned.count(tokenizer.eos_token_id) == len(completions)
    labeled = encode_example(tokenizer, patched, messages, max_length=1024, **options)
    assert labeled["labels"] == [
        token if mask else -100 for token, mask in zip(batch["input_ids"], expected, strict=True)
    ]


def test_padding_labels_and_mask_alignment(spark):
    tokenizer, original, patched = spark
    messages = [CASES[0][1], CASES[1][1]]
    options = {"enable_thinking": False, "return_dict": True, "padding": True}
    native = tokenizer.apply_chat_template(messages, chat_template=original, **options)
    encoded = tokenizer.apply_chat_template(
        messages, chat_template=patched, return_assistant_tokens_mask=True, **options
    )
    assert encoded["input_ids"] == native["input_ids"]
    assert encoded["attention_mask"] == native["attention_mask"]
    for index, (ids, attention, mask) in enumerate(
        zip(
            encoded["input_ids"], encoded["attention_mask"], encoded["assistant_masks"], strict=True
        )
    ):
        unpadded = encode_example(tokenizer, patched, messages[index], max_length=1024)
        assert len(ids) == len(attention) == len(mask)
        assert [token for token, exists in zip(ids, attention, strict=True) if exists] == unpadded[
            "input_ids"
        ]
        for token, exists, owned in zip(ids, attention, mask, strict=True):
            if not exists:
                assert token == tokenizer.pad_token_id
                assert not owned
        labels = [id_ if owned else -100 for id_, owned in zip(ids, mask, strict=True)]
        assert [
            label for label, exists in zip(labels, attention, strict=True) if exists
        ] == unpadded["labels"]


@pytest.mark.parametrize(
    "messages",
    [
        [message("user", "No response.")],
        [message("user", "An empty response."), message("assistant", "")],
        [
            message("user", "An empty text block."),
            message("assistant", [{"type": "text", "text": "  "}]),
        ],
        [
            message("user", "An empty second assistant turn."),
            message("assistant", "Valid."),
            message("user", "Continue."),
            message("assistant", "", reasoning_content="Only context."),
        ],
    ],
)
def test_refuses_missing_completion(spark, messages):
    tokenizer, _, patched = spark
    with pytest.raises(ValueError, match="needs response content or a tool call"):
        encode_example(tokenizer, patched, messages, max_length=1024)


@pytest.mark.parametrize("limit", [1024, 8192])
def test_exact_length_and_refusal_to_truncate(spark, limit):
    tokenizer, original, patched = spark
    messages = [message("user", "Prefix."), message("assistant", "Done.")]
    short = encode_example(tokenizer, patched, messages, max_length=limit)
    messages[0]["content"] += " x" * (limit - len(short["input_ids"]))
    actual = encode_example(tokenizer, patched, messages, max_length=limit)
    assert len(actual["input_ids"]) == limit
    _, corresponding = compare_render(
        tokenizer, original, patched, messages, False, {"enable_thinking": False}
    )
    assert corresponding["input_ids"] == actual["input_ids"]
    assert actual["labels"][-1] == tokenizer.eos_token_id
    assert [label for label in actual["labels"] if label != -100] == [
        label for label in short["labels"] if label != -100
    ]
    with pytest.raises(ValueError, match="refusing partial targets"):
        encode_example(tokenizer, patched, messages, max_length=limit - 1)


def test_smoke_artifacts_keep_exact_template_bytes(spark, tmp_path):
    _, _, patched = spark
    result = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/prepare_spark_smoke.py"),
            str(SNAPSHOT),
            str(tmp_path),
        ],
        check=True,
        capture_output=True,
        text=True,
        timeout=30,
    )
    report = json.loads(result.stdout)
    assert report["short"] == {"examples": 16, "input_tokens": 746, "supervised_tokens": 296}
    assert report["long"] == {"examples": 1, "input_tokens": 8192, "supervised_tokens": 3}
    assert (tmp_path / "chat_template.jinja").read_bytes() == patched.encode("utf-8")
    spans = json.loads((tmp_path / "ownership.json").read_bytes())
    error_span = next(span for span in spans if "Not found." in span["decoded"])
    assert error_span["ownership"] == "conditioning_context"
    assert all(
        "Not found." not in span["decoded"] and "Bring an umbrella." not in span["decoded"]
        for span in spans
        if span["ownership"] == "assistant_target"
    )


def test_gate_checks_shuffled_padded_batch_and_exact_lengths():
    rows = [
        {"input_ids": [1, 2], "labels": [-100, 2]},
        {"input_ids": [1, 3, 4], "labels": [-100, 3, 4]},
    ]
    batch = {
        "input_ids": [[1, 3, 4], [1, 2, 0]],
        "labels": [[-100, 3, 4], [-100, 2, -100]],
        "attention_mask": [[1, 1, 1], [1, 1, 0]],
    }
    assert verify_collated_batch(batch, rows, pad_token_id=0) == {
        "examples": 2,
        "input_tokens": 5,
        "supervised_tokens": 3,
        "padding_tokens": 1,
    }
    with pytest.raises(ValueError, match="Expected 8192 real input tokens"):
        verify_collated_batch(batch, rows, pad_token_id=0, required_length=8192)
    batch["labels"][1][-1] = 0
    with pytest.raises(ValueError, match="pad label"):
        verify_collated_batch(batch, rows, pad_token_id=0)
    batch["labels"][1][-1] = -100
    batch["labels"][1][0] = 1
    with pytest.raises(ValueError, match="differ from the prepared row"):
        verify_collated_batch(batch, rows, pad_token_id=0)
    batch["input_ids"][1] = [1, 0, 2]
    batch["labels"][1] = [-100, -100, 2]
    batch["attention_mask"][1] = [1, 0, 1]
    with pytest.raises(ValueError, match="Padding interrupts"):
        verify_collated_batch(batch, rows, pad_token_id=0)
