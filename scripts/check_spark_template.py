"""Exercise the reviewed Spark tokenizer and template without loading model code."""

import argparse
import hashlib
import json
from pathlib import Path

REVISION = "dd52a1a7b18996b0cece79bdbd41a4404e12d00f"
FINGERPRINTS = {
    "tokenizer.json": "710cce15cf3565674c499f9413997c6e8101f2bdd96245cff8f0311fb501248c",
    "chat_template.jinja": "480576bd2ef80726a0dba6406d72ca37f4f4f9ca747c7f1c8d159dbdf40f6929",
}


def check(snapshot: Path) -> dict:
    for name, expected in FINGERPRINTS.items():
        with (snapshot / name).open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                raise ValueError(f"Fingerprint mismatch for {name}")

    from transformers import PreTrainedTokenizerFast, __version__

    tokenizer = PreTrainedTokenizerFast(
        tokenizer_file=str(snapshot / "tokenizer.json"),
        chat_template=(snapshot / "chat_template.jinja").read_text(encoding="utf-8"),
    )
    tools = [
        {
            "type": "function",
            "function": {
                "name": "read_note",
                "description": "Read a synthetic note",
                "parameters": {"type": "object", "properties": {"name": {"type": "string"}}},
            },
        }
    ]
    conversation = [
        {"role": "user", "content": "Read the sample note."},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "type": "function",
                    "function": {"name": "read_note", "arguments": {"name": "demo"}},
                }
            ],
        },
        {"role": "tool", "content": "sample text"},
        {"role": "assistant", "content": "The note contains sample text."},
    ]
    modes = []
    for enabled, effort in [(False, "low"), (True, "low"), (True, "high")]:
        options = {"tools": tools, "enable_thinking": enabled, "reasoning_effort": effort}
        rendered = tokenizer.apply_chat_template(conversation, tokenize=False, **options)
        markers = ("<tool_call>read_note", "<arg_key>name</arg_key>", "<tool_response>sample text")
        if not all(marker in rendered for marker in markers):
            raise ValueError("Native template did not retain the expected tool exchange")
        batch = tokenizer.apply_chat_template(
            conversation, return_dict=True, return_assistant_tokens_mask=True, **options
        )
        tokens = batch["input_ids"]
        supervision = batch["assistant_masks"]
        if len(tokens) != len(supervision):
            raise ValueError("Assistant mask and token counts differ")
        modes.append(
            {
                "thinking": enabled,
                "effort": effort if enabled else None,
                "input_tokens": len(tokens),
                "assistant_mask_tokens": sum(supervision),
            }
        )
    return {"model_revision": REVISION, "transformers": __version__, "modes": modes}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "snapshot", type=Path, help="Directory with the two pinned tokenizer assets"
    )
    args = parser.parse_args()
    print(json.dumps(check(args.snapshot), indent=2))
