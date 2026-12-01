import gzip
import hashlib
import importlib.util
import json
from pathlib import Path

import pytest

SPEC = importlib.util.spec_from_file_location(
    "generate_evalplus_samples",
    Path(__file__).resolve().parents[1] / "scripts/generate_evalplus_samples.py",
)
assert SPEC and SPEC.loader
generator = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(generator)


def test_verified_asset_only_exposes_task_id_and_prompt(tmp_path):
    raw = b'{"task_id":"Example/0","prompt":"def f():","canonical_solution":"return 1"}\n'
    compressed = gzip.compress(raw)
    asset = tmp_path / "tasks.jsonl.gz"
    asset.write_bytes(compressed)
    spec = {
        "gzip_sha256": hashlib.sha256(compressed).hexdigest(),
        "jsonl_sha256": hashlib.sha256(raw).hexdigest(),
        "tasks": 1,
    }
    assert generator.load_tasks(asset, spec) == [{"task_id": "Example/0", "prompt": "def f():"}]
    asset.write_bytes(compressed + b"other")
    with pytest.raises(ValueError, match="gzip SHA-256"):
        generator.load_tasks(asset, spec)


def test_generation_uses_loopback_and_keeps_failed_tasks(tmp_path, monkeypatch):
    requests = []
    owner = "spark"
    replies = iter(
        [
            {"data": [{"id": owner}]},
            {
                "model": owner,
                "choices": [{"message": {"content": "def f(): return 1"}, "finish_reason": "stop"}],
                "usage": {"completion_tokens": 6},
            },
            TimeoutError(),
        ]
    )

    class Response:
        status = 200

        def __enter__(self):
            return self

        def __exit__(self, *_):
            return False

        def read(self, size):
            return self.data

    class Connection:
        def __init__(self, host, port, timeout):
            assert (host, port) == ("127.0.0.1", 9001)
            assert timeout == 7

        def request(self, method, path, body=None, headers=None):
            requests.append((method, path, json.loads(body) if body else None))

        def getresponse(self):
            reply = next(replies)
            if isinstance(reply, Exception):
                raise reply
            response = Response()
            response.data = json.dumps(reply).encode()
            return response

        def close(self):
            pass

    monkeypatch.setattr(generator, "HTTPConnection", Connection)
    tasks = [
        {"task_id": "Example/0", "prompt": "def f():"},
        {"task_id": "Example/1", "prompt": "def g():"},
    ]
    output = tmp_path / "output"
    controls = {"timeout_seconds": 7, "request": {"max_tokens": 32, "seed": 11}}
    generator.generate(tasks, output, owner, 9001, controls)
    assert requests[0] == ("GET", "/v1/models", None)
    assert requests[1][0:2] == ("POST", "/v1/chat/completions")
    assert requests[1][2]["seed"] == 11
    assert requests[1][2]["max_tokens"] == 32
    assert requests[1][2]["messages"][1]["content"].endswith("def f():\n```")
    samples = [json.loads(line) for line in (output / "samples.jsonl").read_text().splitlines()]
    assert samples == [
        {"task_id": "Example/0", "solution": "def f(): return 1"},
        {"task_id": "Example/1", "solution": ""},
    ]
    log = [json.loads(line) for line in (output / "generation.jsonl").read_text().splitlines()]
    assert [item["status"] for item in log] == ["completed", "timeout"]


def test_generation_refuses_wrong_served_alias(tmp_path, monkeypatch):
    monkeypatch.setattr(generator, "request_json", lambda *args: {"data": [{"id": "other"}]})
    output = tmp_path / "output"
    with pytest.raises(ValueError, match="spark"):
        generator.generate([], output, "spark", 8081, {"timeout_seconds": 7})
    assert not output.exists()
