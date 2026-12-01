"""Read-only capability discovery for an already running local Studio."""

import json
from urllib.error import URLError
from urllib.request import HTTPRedirectHandler, ProxyHandler, build_opener

SURFACES = {
    "training_status": "/api/train/status",
    "token_preview": "/api/train/token-preview",
    "training_jobs": "/v1/fine_tuning/jobs",
    "chat_completions": "/v1/chat/completions",
    "adapter_export": "/api/export/export/lora",
    "merged_export": "/api/export/export/merged",
    "gguf_export": "/api/export/export/gguf",
}
MAX_RESPONSE_BYTES = 4 * 1024 * 1024


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def discover(port: int) -> dict:
    if type(port) is not int or not 1 <= port <= 65535:
        raise ValueError("Studio port must be between 1 and 65535")
    client = build_opener(ProxyHandler({}), NoRedirect())

    def object_response(path: str) -> dict:
        try:
            with client.open(f"http://127.0.0.1:{port}{path}", timeout=5) as response:
                payload = response.read(MAX_RESPONSE_BYTES + 1)
        except URLError as error:
            raise ValueError(f"Local Studio request failed for {path}") from error
        if len(payload) > MAX_RESPONSE_BYTES:
            raise ValueError(f"Local Studio response exceeded the size limit for {path}")
        try:
            data = json.loads(payload)
        except ValueError as error:
            raise ValueError(f"Invalid JSON from local Studio for {path}") from error
        if not isinstance(data, dict):
            raise ValueError(f"Expected a JSON object from local Studio for {path}")
        return data

    health = object_response("/api/health")
    schema = object_response("/openapi.json")
    info = schema.get("info")
    paths = schema.get("paths")
    if not isinstance(info, dict) or not isinstance(paths, dict):
        raise ValueError("Local Studio returned an invalid OpenAPI description")
    version = info.get("version")
    if not isinstance(version, str) or not version.strip():
        raise ValueError("Local Studio OpenAPI version is missing")
    return {
        "healthy": health.get("status") == "healthy",
        "backend_version": version,
        "advertised_surfaces": {name: path in paths for name, path in SURFACES.items()},
    }
