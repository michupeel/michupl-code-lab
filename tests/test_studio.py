import io
import json
from urllib.error import URLError

import pytest

from michupl_code_lab import studio


def test_discover_extracts_anonymous_capabilities(monkeypatch):
    seen = []

    class Client:
        def open(self, url, timeout):
            seen.append((url, timeout))
            payload = {"status": "healthy", "installation_id": "private"}
            if url.endswith("/openapi.json"):
                payload = {
                    "info": {"version": "2026.11.13"},
                    "paths": {"/api/train/status": {}},
                }
            return io.BytesIO(json.dumps(payload).encode())

    monkeypatch.setattr(studio, "build_opener", lambda *handlers: Client())
    discovered = studio.discover(1234)
    assert seen == [
        ("http://127.0.0.1:1234/api/health", 5),
        ("http://127.0.0.1:1234/openapi.json", 5),
    ]
    assert discovered["healthy"]
    assert discovered["backend_version"] == "2026.11.13"
    assert discovered["advertised_surfaces"]["training_status"]
    assert not discovered["advertised_surfaces"]["gguf_export"]
    assert "private" not in json.dumps(discovered)


def test_connection_error_does_not_expose_original_response(monkeypatch):
    class Client:
        def open(self, *args, **kwargs):
            raise URLError("internal data")

    monkeypatch.setattr(studio, "build_opener", lambda *handlers: Client())
    with pytest.raises(ValueError, match="Local Studio request failed for /api/health"):
        studio.discover(1234)


@pytest.mark.parametrize("port", [-1, 0, 65536, True])
def test_invalid_port(port):
    with pytest.raises(ValueError, match="between 1 and 65535"):
        studio.discover(port)
