"""Bulk candidate collection from many real Claude Code session transcripts.

Reuses the existing single-file pipeline end to end — `parse_claude_jsonl`,
`inspect_trace`, `build_dataset_records`, `write_dataset_jsonl` — this
module only adds recursive discovery, a stable record identity for safe
re-running, and aggregate reporting. No detector or export logic is
duplicated or reimplemented here.
"""

from __future__ import annotations

import hashlib
import json
import os
from collections import Counter
from dataclasses import dataclass, field

from tokenleak.dataset.io import load_jsonl_tolerant
from tokenleak.inspect import build_dataset_records, inspect_trace, write_dataset_jsonl
from tokenleak.pricing import load_pricing
from tokenleak.traces import parse_claude_jsonl

CONTENT_MODE_RAW = "raw"
CONTENT_MODE_REDACTED = "redacted"
CONTENT_MODE_NO_CONTENT = "no_content"


@dataclass
class CollectionResult:
    input_dir: str
    output_path: str
    files_discovered: int
    files_parsed: int
    files_skipped: int
    sessions: int
    candidate_findings: int
    label_counts: dict
    new_records: int
    existing_records: int
    duplicates_skipped: int
    content_mode: str
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "input_dir": self.input_dir,
            "output_path": self.output_path,
            "files_discovered": self.files_discovered,
            "files_parsed": self.files_parsed,
            "files_skipped": self.files_skipped,
            "sessions": self.sessions,
            "candidate_findings": self.candidate_findings,
            "label_counts": self.label_counts,
            "new_records": self.new_records,
            "existing_records": self.existing_records,
            "duplicates_skipped": self.duplicates_skipped,
            "content_mode": self.content_mode,
            "warnings": self.warnings,
        }


def discover_jsonl_files(root: str) -> list[str]:
    """Recursively find every ``*.jsonl`` file under ``root``, sorted for a
    deterministic processing order. Does not assume any particular
    directory layout (e.g. ``~/.claude/projects``) — any directory tree
    containing Claude Code transcripts works."""
    matches = []
    for dirpath, _dirnames, filenames in os.walk(root):
        for name in filenames:
            if name.endswith(".jsonl"):
                matches.append(os.path.join(dirpath, name))
    return sorted(matches)


def compute_record_id(record: dict) -> str:
    """A stable identity for one candidate record, derived only from data
    that doesn't change across re-runs on an unchanged session: the
    source, the session id, the sorted event indices the finding's window
    covers, and the candidate label. Deliberately excludes the local file
    path (a session file can move or be re-exported from a different
    machine without becoming a "new" record) and any timestamp (export
    time isn't part of the finding's identity).
    """
    window_indices = sorted(e.get("index") for e in (record.get("events") or []) if e.get("index") is not None)
    basis = {
        "source": record.get("source"),
        "session_id": record.get("session_id"),
        "window_indices": window_indices,
        "candidate_label": record.get("candidate_label"),
    }
    digest = hashlib.sha256(json.dumps(basis, sort_keys=True).encode("utf-8")).hexdigest()
    return f"tl_{digest[:16]}"


def _strip_content(record: dict) -> dict:
    """``--no-content``: keep structural fields (event type, role, model,
    tool name, token counts, error flag) but drop anything that could
    contain raw text — the content preview and the tool target (a file
    path, URL, or command string, all of which are "content" in the sense
    this flag means to exclude)."""
    record = dict(record)
    record["events"] = [{**e, "content": None, "tool_target": None} for e in (record.get("events") or [])]
    return record


def collect_claude_dataset(
    input_dir: str,
    output_path: str,
    *,
    redact: bool = False,
    no_content: bool = False,
    pricing: dict | None = None,
) -> CollectionResult:
    """Discover, parse, and export candidate findings from every Claude Code
    transcript under ``input_dir``, appending new (non-duplicate) records to
    ``output_path``. Safe to re-run: records already present in
    ``output_path`` (matched by ``record_id``) are never re-appended.
    """
    if pricing is None:
        pricing = load_pricing()

    files = discover_jsonl_files(input_dir)
    files_parsed = 0
    files_skipped = 0
    sessions: set[str] = set()
    label_counts: Counter = Counter()
    all_records: list[dict] = []
    warnings: list[str] = []

    for path in files:
        try:
            events, _stats = parse_claude_jsonl(path)
        except (OSError, UnicodeDecodeError) as e:
            files_skipped += 1
            warnings.append(f"{path}: skipped ({e})")
            continue

        files_parsed += 1
        result = inspect_trace(events, pricing)
        if result.session_id:
            sessions.add(result.session_id)

        records = build_dataset_records(events, result, redact=redact)
        if no_content:
            records = [_strip_content(r) for r in records]
        for record in records:
            record["record_id"] = compute_record_id(record)
            label_counts[record["candidate_label"]] += 1
        all_records.extend(records)

    existing_records: list[dict] = []
    if os.path.exists(output_path):
        existing_records, load_errors = load_jsonl_tolerant(output_path)
        warnings.extend(f"{output_path} line {line_no}: {message}" for line_no, message in load_errors)
    existing_ids = {r.get("record_id") for r in existing_records if r.get("record_id")}

    seen_this_run: set[str] = set()
    to_write = []
    duplicates_skipped = 0
    for record in all_records:
        record_id = record["record_id"]
        if record_id in existing_ids or record_id in seen_this_run:
            duplicates_skipped += 1
            continue
        seen_this_run.add(record_id)
        to_write.append(record)

    write_dataset_jsonl(to_write, output_path)

    if no_content:
        content_mode = CONTENT_MODE_NO_CONTENT
    elif redact:
        content_mode = CONTENT_MODE_REDACTED
    else:
        content_mode = CONTENT_MODE_RAW

    return CollectionResult(
        input_dir=input_dir,
        output_path=output_path,
        files_discovered=len(files),
        files_parsed=files_parsed,
        files_skipped=files_skipped,
        sessions=len(sessions),
        candidate_findings=len(all_records),
        label_counts=dict(sorted(label_counts.items())),
        new_records=len(to_write),
        existing_records=len(existing_records),
        duplicates_skipped=duplicates_skipped,
        content_mode=content_mode,
        warnings=warnings,
    )
