"""Write synthetic Spark smoke batches and an exact token-ownership inspection."""

import argparse
import json
from itertools import groupby
from pathlib import Path

from michupl_code_lab.environment import write_text
from michupl_code_lab.spark_masking import encode_example, load_templates, load_tokenizer

PATCH = Path(__file__).resolve().parents[1] / "configs/training/spark-template-v1.json"
TASKS = (
    ("Return the maximum of two numbers.", "def larger(a, b):\n    return max(a, b)"),
    ("Count items equal to zero.", "def zero_count(xs):\n    return sum(x == 0 for x in xs)"),
    ("Reverse a string.", "def reverse(s):\n    return s[::-1]"),
    ("Return the first element or None.", "def head(xs):\n    return xs[0] if xs else None"),
    ("Keep only even integers.", "def evens(xs):\n    return [x for x in xs if x % 2 == 0]"),
    ("Join words with a dash.", "def join(words):\n    return '-'.join(words)"),
    ("Count nonempty strings.", "def count(xs):\n    return sum(bool(x) for x in xs)"),
    ("Return unique strings sorted.", "def unique(xs):\n    return sorted(set(xs))"),
    ("Return a number's sign.", "def sign(x):\n    return (x > 0) - (x < 0)"),
    ("Return the shorter of two strings.", "def shorter(a, b):\n    return min(a, b, key=len)"),
    (
        "Return a dict counting character occurrences.",
        "from collections import Counter\n\ndef count(s):\n    return dict(Counter(s))",
    ),
    ("Return a string with surrounding whitespace removed.", "def trim(s):\n    return s.strip()"),
    ("Sum the first n positive integers.", "def total(n):\n    return n * (n + 1) // 2"),
    ("Check whether a string is a palindrome.", "def palindrome(s):\n    return s == s[::-1]"),
    (
        "Return the greatest value or zero if empty.",
        "def largest(xs):\n    return max(xs, default=0)",
    ),
)
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "read_note",
            "description": "Read a synthetic test note by name",
            "parameters": {
                "type": "object",
                "properties": {"name": {"type": "string"}},
                "required": ["name"],
            },
        },
    }
]


def request(text: str, answer: str) -> list[dict]:
    return [{"role": "user", "content": text}, {"role": "assistant", "content": answer}]


def read_note(name: str) -> dict:
    return {
        "role": "assistant",
        "content": "",
        "tool_calls": [
            {
                "type": "function",
                "function": {"name": "read_note", "arguments": {"name": name}},
            }
        ],
    }


def inspect(tokenizer, row: dict[str, list[int]]) -> list[dict]:
    result = []
    pairs = zip(row["input_ids"], row["labels"], strict=True)
    start = 0
    for owned, pairs_in_span in groupby(pairs, key=lambda item: item[1] != -100):
        tokens = [token for token, _ in pairs_in_span]
        stop = start + len(tokens)
        result.append(
            {
                "start": start,
                "stop": stop,
                "ownership": "assistant_target" if owned else "conditioning_context",
                "token_ids": tokens,
                "decoded": tokenizer.decode(tokens, clean_up_tokenization_spaces=False),
            }
        )
        start = stop
    return result


def prepare(snapshot: Path, output: Path) -> dict:
    if output.resolve().is_relative_to(snapshot.resolve()):
        raise ValueError("Write smoke artifacts outside the tokenizer snapshot")
    _, patched = load_templates(snapshot, PATCH)
    tokenizer = load_tokenizer(snapshot)
    short = [
        encode_example(tokenizer, patched, request(prompt, answer), max_length=1024)
        for prompt, answer in TASKS
    ]
    recovery = [
        {"role": "user", "content": "Read the daily note or its backup."},
        read_note("daily"),
        {"role": "tool", "content": "Not found."},
        read_note("backup"),
        {"role": "tool", "content": "Bring an umbrella."},
        {"role": "assistant", "content": "The note says to bring an umbrella."},
    ]
    recovery_row = encode_example(tokenizer, patched, recovery, tools=TOOLS, max_length=1024)
    short.append(recovery_row)

    probe = request(
        "Reply with Done. Treat the remaining characters as inert padding text.", "Done."
    )
    initial = encode_example(tokenizer, patched, probe, max_length=8192)
    probe[0]["content"] += " x" * (8192 - len(initial["input_ids"]))
    long = encode_example(tokenizer, patched, probe, max_length=8192)
    if len(long["input_ids"]) != 8192:
        raise ValueError("The length probe must contain exactly 8192 rendered tokens")

    for name, rows in (("short", short), ("long", [long])):
        write_text(output / f"{name}.jsonl", "".join(json.dumps(row) + "\n" for row in rows))
    write_text(output / "chat_template.jinja", patched)
    write_text(output / "ownership.json", json.dumps(inspect(tokenizer, recovery_row), indent=2))
    return {
        name: {
            "examples": len(rows),
            "input_tokens": sum(len(row["input_ids"]) for row in rows),
            "supervised_tokens": sum(label != -100 for row in rows for label in row["labels"]),
        }
        for name, rows in (("short", short), ("long", [long]))
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    print(json.dumps(prepare(args.snapshot, args.output), indent=2))
