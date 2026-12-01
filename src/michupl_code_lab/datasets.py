"""Build and audit a small, local corpus of coding trajectories."""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from datetime import date
from pathlib import Path
from typing import Any

Record = dict[str, Any]
_SHA = re.compile(r"[0-9a-f]{40}")
_IDENTIFIER = re.compile(r"[\w.:-]{1,160}", re.ASCII)
_REPOSITORY = re.compile(r"[\w.-]+/[\w.-]+", re.ASCII)
_SECRET = re.compile(
    r"-----BEGIN (?:[A-Z0-9 ]+ )?PRIVATE KEY-----"
    r"|\b(?:gh[pousr]_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{30,}"
    r"|hf_[A-Za-z0-9]{30,}|AKIA[A-Z0-9]{16})\b"
)
_FIELDS = ("problem", "tests", "solution")
_SPLITS = ("holdout", "dev", "train")


def _digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _canonical(value: Any) -> bytes:
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False
    ).encode("utf-8")


def _unique_object(pairs: list[tuple[str, Any]]) -> Record:
    result: Record = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON object key")
        result[key] = value
    return result


def _reject_constant(_: str) -> None:
    raise ValueError("non-finite JSON number")


def _parse(raw: str) -> Any:
    try:
        value = json.loads(raw, object_pairs_hook=_unique_object, parse_constant=_reject_constant)
        _canonical(value)
        return value
    except (ValueError, RecursionError):
        raise ValueError("invalid or non-canonicalizable JSON") from None


def _object(value: Any, label: str) -> Record:
    if not isinstance(value, dict):
        raise ValueError(f"{label} must be an object")
    return value


def _string(obj: Record, key: str) -> str:
    value = obj.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{key} must be a nonempty string")
    return value


def _date(value: Any) -> date:
    if isinstance(value, str) and re.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}", value):
        try:
            return date.fromisoformat(value)
        except ValueError:
            pass
    raise ValueError("expected a valid ISO date (YYYY-MM-DD)")


def load_registry(path: Path) -> Record:
    """Load approved source metadata. Research candidates belong in the dataset policy."""
    registry = _object(_parse(path.read_text(encoding="utf-8")), "registry")
    if type(registry.get("schema_version")) is not int or registry["schema_version"] != 1:
        raise ValueError("unsupported registry schema version")
    licenses = registry.get("allowed_code_licenses")
    if (
        not isinstance(licenses, list)
        or not licenses
        or not all(isinstance(item, str) and item.strip() for item in licenses)
    ):
        raise ValueError("allowed_code_licenses must contain license identifiers")
    sources = _object(registry.get("sources"), "sources")
    if not sources:
        raise ValueError("registry must define an approved source")
    for source in sources.values():
        source = _object(source, "source")
        url = _string(source, "url")
        if not url.startswith("https://"):
            raise ValueError("source URL must use HTTPS")
        if not _SHA.fullmatch(_string(source, "revision")):
            raise ValueError("source revision must be a full lowercase commit SHA")
        _string(source, "license")
        _string(source, "attribution")
        if source.get("purpose") not in ("fixture", "training", "evaluation"):
            raise ValueError("source purpose must be fixture, training or evaluation")
    return registry


def _tool_names(record: Record) -> set[str]:
    tools = record.get("tools", [])
    if not isinstance(tools, list):
        raise ValueError("tools must be an array")
    names = set()
    for definition in tools:
        tool = _object(definition, "tool")
        if tool.get("type") != "function":
            raise ValueError("tool type must be function")
        function = _object(tool.get("function"), "tool function")
        name = _string(function, "name")
        if name in names:
            raise ValueError("duplicate tool definition")
        _object(function.get("parameters"), "tool parameters")
        names.add(name)
    return names


def _normalize_calls(message: Record, names: set[str], seen: set[str]) -> set[str]:
    calls = message.get("tool_calls", [])
    pending: set[str] = set()
    if not isinstance(calls, list):
        raise ValueError("tool_calls must be an array")
    for value in calls:
        call = _object(value, "tool call")
        call_id = _string(call, "id")
        if call_id in seen:
            raise ValueError("duplicate tool call id")
        if call.get("type") != "function":
            raise ValueError("tool call type must be function")
        function = _object(call.get("function"), "tool call function")
        if _string(function, "name") not in names:
            raise ValueError("tool call references an undeclared tool")
        arguments = function.get("arguments")
        if isinstance(arguments, str):
            arguments = _parse(arguments)
        function["arguments"] = _object(arguments, "tool call arguments")
        seen.add(call_id)
        pending.add(call_id)
    return pending


def _normalize_messages(record: Record) -> None:
    messages = record.get("messages")
    if not isinstance(messages, list) or not messages:
        raise ValueError("messages must be a nonempty array")
    names = _tool_names(record)
    pending: set[str] = set()
    seen: set[str] = set()
    has_user = False
    for value in messages:
        message = _object(value, "message")
        role = message.get("role")
        content = message.get("content")
        if role not in ("system", "user", "assistant", "tool"):
            raise ValueError("unsupported message role")
        if role == "tool":
            call_id = _string(message, "tool_call_id")
            if call_id not in pending:
                raise ValueError("tool response has no pending call")
            pending.remove(call_id)
        elif pending:
            raise ValueError("a tool call has no response")
        if role == "user":
            has_user = True
        if role == "assistant":
            if not has_user:
                raise ValueError("assistant message precedes the first user message")
            pending = _normalize_calls(message, names, seen)
        elif "tool_calls" in message:
            raise ValueError("tool calls require the assistant role")
        if "reasoning_content" in message and (
            role != "assistant" or not isinstance(message["reasoning_content"], str)
        ):
            raise ValueError("reasoning content requires an assistant string")
        if not isinstance(content, str) and not (
            content is None and role == "assistant" and pending
        ):
            raise ValueError("message content must be text or an assistant tool call")
    if pending or not has_user or messages[-1]["role"] != "assistant":
        raise ValueError("a trajectory requires a user, resolved tool calls and a final assistant")


def _normalize(record: Record, registry: Record) -> Record:
    if not _IDENTIFIER.fullmatch(_string(record, "id")):
        raise ValueError("invalid record id")
    provenance = _object(record.get("provenance"), "provenance")
    source = registry["sources"].get(_string(provenance, "source"))
    if source is None:
        raise ValueError("source is absent from the registry")
    if _string(provenance, "revision") != source["revision"]:
        raise ValueError("provenance revision does not match the registry")
    if _string(provenance, "dataset_license") != source["license"]:
        raise ValueError("provenance dataset license does not match the registry")
    if _string(provenance, "code_license") not in registry["allowed_code_licenses"]:
        raise ValueError("code license is outside the allowlist")
    _string(provenance, "upstream_id")
    repo = _string(provenance, "repository").lower().removesuffix(".git")
    if not _REPOSITORY.fullmatch(repo) or any(part in (".", "..") for part in repo.split("/")):
        raise ValueError("repository must be a canonical GitHub owner/name")
    provenance["repository"] = repo
    if not _SHA.fullmatch(_string(provenance, "commit")):
        raise ValueError("record commit must be a full lowercase SHA")
    _date(provenance.get("published"))
    for field in _FIELDS:
        if field in record:
            _string(record, field)
    _string(record, "problem")
    execution = _object(record.get("execution"), "execution")
    if execution.get("status") not in ("passed", "failed", "unverified"):
        raise ValueError("invalid execution status")
    if execution["status"] == "passed":
        if not re.fullmatch(r"[0-9a-f]{64}", _string(execution, "evidence_sha256")):
            raise ValueError("passed execution requires a SHA-256 evidence digest")
        _string(record, "tests")
        _string(record, "solution")
    _normalize_messages(record)
    # Scan encoded input again after decoding nested tool argument JSON.
    if _SECRET.search(_canonical(record).decode("ascii")):
        raise ValueError("possible credential detected")
    return record


def _read(path: Path, registry: Record) -> tuple[list[Record], str]:
    raw = path.read_bytes()
    records = []
    seen = set()
    try:
        lines = raw.decode("utf-8").split("\n")
    except UnicodeDecodeError:
        raise ValueError("dataset must be UTF-8 JSONL") from None
    for number, line in enumerate(lines, 1):
        if not line.strip():
            continue
        try:
            record = _normalize(_object(_parse(line), "record"), registry)
            if record["id"] in seen:
                raise ValueError("duplicate record id")
        except ValueError as exc:
            raise ValueError(f"line {number}: {exc}") from None
        seen.add(record["id"])
        records.append(record)
    if not records:
        raise ValueError("dataset has no records")
    return sorted(records, key=lambda record: record["id"]), _digest(raw)


def validate_dataset(path: Path, registry: Record) -> Record:
    records, digest = _read(path, registry)
    return {
        "rows": len(records),
        "input_sha256": digest,
        "execution_status": dict(Counter(record["execution"]["status"] for record in records)),
    }


def _text_key(text: str) -> str:
    return " ".join(text.split())


def _shingles(text: str) -> set[tuple[str, ...]]:
    tokens = re.findall(r"\w+|[^\w\s]", text.casefold())
    return set(zip(tokens, tokens[1:], tokens[2:]))


def _trajectory_hash(record: Record) -> str:
    return _digest(_canonical([record["messages"], record.get("tools", [])]))


class _OverlapIndex:
    """Index exact fingerprints and only compare near matches sharing a shingle."""

    def __init__(self) -> None:
        self.repositories: set[str] = set()
        self.commits: set[str] = set()
        self.trajectories: set[str] = set()
        self.exact: set[tuple[str, str]] = set()
        self.postings: dict[tuple[str, tuple[str, ...]], set[int]] = {}
        self.shingles: list[set[tuple[str, ...]]] = []

    def add(self, record: Record) -> None:
        self.repositories.add(record["provenance"]["repository"])
        self.commits.add(record["provenance"]["commit"])
        self.trajectories.add(_trajectory_hash(record))
        for field in _FIELDS:
            if field not in record:
                continue
            self.exact.add((field, _digest(_text_key(record[field]).encode("utf-8"))))
            shingles = _shingles(record[field])
            if len(shingles) < 6:
                continue
            for shingle in shingles:
                self.postings.setdefault((field, shingle), set()).add(len(self.shingles))
            self.shingles.append(shingles)

    def reasons(self, record: Record) -> set[str]:
        reasons = set()
        if record["provenance"]["repository"] in self.repositories:
            reasons.add("repository")
        if record["provenance"]["commit"] in self.commits:
            reasons.add("commit")
        if _trajectory_hash(record) in self.trajectories:
            reasons.add("exact_trajectory")
        for field in _FIELDS:
            if field not in record:
                continue
            if (field, _digest(_text_key(record[field]).encode("utf-8"))) in self.exact:
                reasons.add(f"exact_{field}")
                continue
            shingles = _shingles(record[field])
            if len(shingles) < 6:
                continue
            counts: Counter[int] = Counter()
            for shingle in shingles:
                counts.update(self.postings.get((field, shingle), ()))
            for candidate, shared in counts.items():
                union = len(shingles) + len(self.shingles[candidate]) - shared
                if 5 * shared >= 4 * union:
                    reasons.add(f"near_{field}")
                    break
        return reasons


def _index(records: list[Record]) -> _OverlapIndex:
    index = _OverlapIndex()
    for record in records:
        index.add(record)
    return index


def contamination_check(path: Path, reference: Path, registry: Record) -> Record:
    """Report counts by overlap signal without copying protected content."""
    records, digest = _read(path, registry)
    protected, reference_digest = _read(reference, registry)
    index = _index(protected)
    earliest = min(record["provenance"]["published"] for record in protected)
    reasons = [index.reasons(record) for record in records]
    return {
        "input_sha256": digest,
        "reference_sha256": reference_digest,
        "rows": len(records),
        "reference_rows": len(protected),
        "overlapping_rows": sum(map(bool, reasons)),
        "overlap_by_signal": dict(Counter(signal for matches in reasons for signal in matches)),
        "rows_on_or_after_reference_start": sum(
            record["provenance"]["published"] >= earliest for record in records
        ),
    }


def _assign(
    records: list[Record], seed: int, cutoff: date | None
) -> tuple[dict[str, list[Record]], int]:
    splits: dict[str, list[Record]] = {split: [] for split in _SPLITS}
    post_cutoff = {
        record["provenance"]["repository"]
        for record in records
        if cutoff is not None and _date(record["provenance"]["published"]) >= cutoff
    }
    excluded = 0
    for record in records:
        provenance = record["provenance"]
        repository = provenance["repository"]
        if repository in post_cutoff:
            if cutoff is not None and _date(provenance["published"]) < cutoff:
                excluded += 1
                continue
            split = "holdout"
        else:
            bucket = int(_digest(_canonical([seed, repository]))[:8], 16) % 100
            if cutoff is None and bucket >= 90:
                split = "holdout"
            else:
                split = "dev" if bucket >= 80 else "train"
        splits[split].append(record)
    return splits, excluded


def prepare_dataset(
    path: Path,
    registry: Record,
    *,
    seed: int = 42,
    cutoff: str | None = None,
    reference: Path | None = None,
) -> Record:
    records, digest = _read(path, registry)
    cutoff_date = _date(cutoff) if cutoff is not None else None
    registry_sources = registry["sources"]
    purposes = {registry_sources[row["provenance"]["source"]]["purpose"] for row in records}
    if "fixture" in purposes and "training" in purposes:
        raise ValueError("training sources and synthetic fixtures require separate preparations")
    if reference is None and "training" in purposes:
        raise ValueError("training sources require an independently supplied reference")
    reference_digest = None
    protected_index = _OverlapIndex()
    if reference is not None:
        protected, reference_digest = _read(reference, registry)
        ref_purposes = {
            registry_sources[row["provenance"]["source"]]["purpose"] for row in protected
        }
        if "training" in ref_purposes or (
            "training" in purposes and ref_purposes != {"evaluation"}
        ):
            raise ValueError("the protected reference must use evaluation sources or fixtures")
        protected_index = _index(protected)
    exclusions: Counter[str] = Counter()
    eligible = []
    for record in records:
        purpose = registry_sources[record["provenance"]["source"]]["purpose"]
        if purpose == "evaluation":
            exclusions["evaluation_source"] += 1
        elif record["execution"]["status"] != "passed":
            exclusions["execution_status"] += 1
        elif protected_index.reasons(record):
            exclusions["reference_overlap"] += 1
        else:
            eligible.append(record)
    assigned, mixed_dropped = _assign(eligible, seed, cutoff_date)
    if mixed_dropped:
        exclusions["pre_cutoff_in_holdout_repository"] = mixed_dropped
    higher_priority = _OverlapIndex()
    splits: dict[str, list[Record]] = {}
    for name in _SPLITS:
        accepted_index = _OverlapIndex()
        accepted = []
        for record in assigned[name]:
            reasons = accepted_index.reasons(record)
            same_solution = bool(reasons & {"exact_solution", "near_solution"})
            same_problem = bool(reasons & {"exact_problem", "near_problem"})
            if higher_priority.reasons(record):
                exclusions["cross_split_overlap"] += 1
            elif "exact_trajectory" in reasons or (same_solution and same_problem):
                exclusions["duplicate"] += 1
            else:
                accepted.append(record)
                accepted_index.add(record)
        splits[name] = accepted
        for record in accepted:
            higher_priority.add(record)
    manifest = {
        "schema_version": 1,
        "seed": seed,
        "cutoff": cutoff,
        "input_sha256": digest,
        "registry_sha256": _digest(_canonical(registry)),
        "reference_sha256": reference_digest,
        "input_rows": len(records),
        "exclusions": dict(exclusions),
        "splits": {
            name: {"rows": len(rows), "sha256": _digest(_canonical(rows))}
            for name, rows in splits.items()
        },
    }
    return {"manifest": manifest, "splits": splits}
