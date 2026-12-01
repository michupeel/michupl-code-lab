"""Read-only host inventory with path-free public output."""

import csv
import json
import os
import platform
import re
import shutil
import subprocess
import sys
from datetime import UTC, datetime
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from tempfile import NamedTemporaryFile

GPU_FIELDS = (
    "index",
    "name",
    "driver_version",
    "compute_cap",
    "memory.total",
    "memory.used",
    "temperature.gpu",
    "power.draw",
)
PACKAGES = ("torch", "transformers", "trl", "peft", "bitsandbytes", "unsloth", "flash-attn")
CACHE_IDS = (
    "XHToken/Spark-X2.6-4B",
    "XHToken/Spark-X2.6-4B-GGUF",
    "Qwen/Qwen3.8-27B",
    "unsloth/Qwen3.8-27B-GGUF",
)


def probe(*args: str, timeout: int = 8) -> str | None:
    try:
        result = subprocess.run(args, capture_output=True, timeout=timeout, check=True)
    except (OSError, subprocess.SubprocessError):
        return None
    encoding = "utf-16-le" if b"\x00" in result.stdout[:20] else "utf-8-sig"
    return result.stdout.decode(encoding, errors="replace").strip()


def match_version(
    output: str | None, pattern: str = r"\b(\d+\.\d+\.\d+(?:\.\d+)?(?:-beta)?)"
) -> str | None:
    match = re.search(pattern, output or "")
    return match[1] if match else None


def _number(value: str, convert):
    try:
        return convert(value)
    except ValueError:
        return None


def parse_gpus(output: str | None) -> list[dict]:
    devices = []
    for row in csv.reader((output or "").splitlines(), skipinitialspace=True):
        if len(row) != len(GPU_FIELDS) or not row[0].isdigit():
            continue
        index, name, driver, cap, total, used, temperature, power = row
        devices.append(
            {
                "index": int(index),
                "name": name if re.fullmatch(r"[\w .()+-]+", name) else None,
                "driver_version": match_version(driver, r"^(\d+\.\d+)$"),
                "compute_capability": match_version(cap, r"^(\d+\.\d+)$"),
                "memory_total_mib": _number(total, int),
                "memory_used_mib": _number(used, int),
                "temperature_c": _number(temperature, float),
                "power_w": _number(power, float),
            }
        )
    return devices


def gpu_inventory() -> list[dict]:
    return parse_gpus(
        probe("nvidia-smi", "--query-gpu=" + ",".join(GPU_FIELDS), "--format=csv,noheader,nounits")
    )


def package_versions() -> dict[str, str | None]:
    packages = {}
    for name in PACKAGES:
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            packages[name] = None
    return packages


def cache_inventory() -> dict:
    hf_home = Path(os.getenv("HF_HOME") or Path.home() / ".cache" / "huggingface")
    hub = Path(os.getenv("HF_HUB_CACHE") or os.getenv("HUGGINGFACE_HUB_CACHE") or hf_home / "hub")
    entries = {}
    for model_id in CACHE_IDS:
        snapshots = hub / ("models--" + model_id.replace("/", "--")) / "snapshots"
        revisions = [path for path in snapshots.glob("*") if path.is_dir()]
        entries[model_id] = {
            "snapshots": len(revisions),
            "safetensors_files": sum(
                path.is_file() for revision in revisions for path in revision.glob("*.safetensors")
            ),
        }
    return {"hub_exists": hub.is_dir(), "models": entries}


def collect(check_hf_auth: bool = False) -> dict:
    windows = platform.system() == "Windows"
    shell = shutil.which("powershell") if windows else None
    desktop = (
        probe(
            shell,
            "-NoProfile",
            "-Command",
            "(Get-Process unsloth-studio -ErrorAction SilentlyContinue | "
            "Select-Object -First 1).ProductVersion",
        )
        if shell
        else None
    )
    docker = probe("docker", "version", "--format", "{{.Server.Version}}")
    torch_details = probe(
        sys.executable,
        "-c",
        "import json, torch; print(json.dumps({'cuda_build': torch.version.cuda, "
        "'sdpa_symbol': callable(getattr(torch.nn.functional, "
        "'scaled_dot_product_attention', None)), "
        "'checkpoint_symbol': __import__('importlib.util').util.find_spec("
        "'torch.utils.checkpoint') is not None}))",
        timeout=12,
    )
    try:
        torch_runtime = json.loads(torch_details or "null")
    except ValueError:
        torch_runtime = None
    return {
        "schema_version": 1,
        "observed_at_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "os": platform.system(),
        "versions": {
            "python": platform.python_version(),
            "uv": match_version(probe("uv", "--version")),
            "git": match_version(probe("git", "--version")),
            "gh": match_version(probe("gh", "--version")),
            "nvcc_toolkit": match_version(probe("nvcc", "--version"), r"release (\d+\.\d+)"),
            "cuda_driver_api": match_version(
                probe("nvidia-smi", "--version"), r"CUDA UMD version\s*:\s*(\d+\.\d+)"
            ),
            "docker_client": match_version(probe("docker", "--version")),
            "docker_server": match_version(docker),
            "wsl": match_version(probe("wsl", "--version")) if windows else None,
            "unsloth_desktop_running": match_version(desktop),
            "unsloth_cli": match_version(probe("unsloth", "--version")),
        },
        "gpus": gpu_inventory(),
        "project_drive_free_gib": round(shutil.disk_usage(Path.cwd()).free / 2**30, 1),
        "python_distributions": package_versions(),
        "torch_runtime": torch_runtime,
        "hf_cache": cache_inventory(),
        "hf_authentication": (
            "not_checked"
            if not check_hf_auth
            else "verified"
            if probe("hf", "auth", "whoami") is not None
            else "unverified"
        ),
    }


def write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(
        mode="w", encoding="utf-8", newline="\n", dir=path.parent, delete=False
    ) as file:
        temporary = Path(file.name)
        try:
            file.write(content)
            file.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def write_reports(output: Path, inventory: dict) -> None:
    write_text(output / "environment-report.json", json.dumps(inventory, indent=2) + "\n")
    lines = [
        "# Hardware observation",
        "",
        f"Observed at {inventory['observed_at_utc']}.",
        "",
        "| Index | GPU | Compute capability | Used / total MiB | Temperature °C | Power W |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for gpu in inventory["gpus"]:
        lines.append(
            f"| {gpu['index']} | {gpu['name']} | {gpu['compute_capability']} | "
            f"{gpu['memory_used_mib']} / {gpu['memory_total_mib']} | "
            f"{gpu['temperature_c']} | {gpu['power_w']} |"
        )
    if not inventory["gpus"]:
        lines.extend(["", "No GPU telemetry was available."])
    lines.extend(
        [
            "",
            f"Project drive free space was {inventory['project_drive_free_gib']} GiB.",
            "",
            "GPU memory values are per device and reflect a single observation. The report "
            "does not run CUDA kernels or verify BF16, NF4, attention or checkpointing.",
            "",
        ]
    )
    write_text(output / "hardware-report.md", "\n".join(lines))
