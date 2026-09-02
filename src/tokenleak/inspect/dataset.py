"""Dataset-ready export of inspect findings for future TokenLeak model training.

Every record here is a *candidate* heuristic label produced by deterministic
detectors, never verified ground truth — ``human_verified`` is always
``False`` coming out of this module. See docs/DATASET.md for the schema,
label meanings, and the human-review workflow these records are meant to
feed.
"""

from __future__ import annotations

import json
import os
import re

from tokenleak.inspect.models import InspectResult
from tokenleak.traces.models import TraceEvent

SCHEMA_VERSION = "1.0"

_REDACTED = "[REDACTED]"
_FILE_TOOLS = {"Read", "Write", "Edit", "MultiEdit", "NotebookEdit", "NotebookRead"}
# Best-effort absolute-path matcher for redacting paths embedded in
# non-file tool targets (e.g. a Bash command). Not exhaustive secret
# detection — see docs/DATASET.md.
_ABS_PATH_RE = re.compile(r"(?:/[\w.\-]+){2,}/?")


def _redact_target(target: str | None, tool_name: str | None) -> str | None:
    if target is None:
        return None
    if tool_name in _FILE_TOOLS:
        basename = target.rsplit("/", 1)[-1]
        return f"[REDACTED_PATH]/{basename}"
    return _ABS_PATH_RE.sub("[PATH]", target)


def _event_to_dataset_dict(event: TraceEvent, redact: bool) -> dict:
    data = event.to_dict()
    if redact:
        if data.get("content"):
            data["content"] = _REDACTED
        data["tool_target"] = _redact_target(data.get("tool_target"), data.get("tool_name"))
    return data


def build_dataset_records(
    events: list[TraceEvent], result: InspectResult, *, redact: bool = False
) -> list[dict]:
    """One candidate record per finding in ``result``, windowed to the events
    that finding's evidence is based on (``LeakFinding.record_indices``)."""
    events_by_index = {e.index: e for e in events}
    records = []
    for finding in result.findings:
        window = sorted(finding.record_indices)
        window_events = [events_by_index[i] for i in window if i in events_by_index]
        session_id = result.session_id or "unknown"
        window_id = f"{session_id}:{finding.type}:{window[0] if window else 0}"
        records.append(
            {
                "schema_version": SCHEMA_VERSION,
                "source": result.source,
                "session_id": result.session_id,
                "window_id": window_id,
                "events": [_event_to_dataset_dict(e, redact) for e in window_events],
                "features": result.features,
                "candidate_label": finding.type,
                "severity": finding.severity,
                "confidence": finding.confidence,
                "evidence": finding.evidence,
                "estimated_wasted_tokens": finding.estimated_avoidable_tokens,
                "estimated_wasted_cost": round(finding.estimated_avoidable_cost, 6),
                "recommendation": finding.recommendation,
                "human_verified": False,
                "redacted": redact,
            }
        )
    return records


def write_dataset_jsonl(records: list[dict], path: str) -> None:
    """Append ``records`` to ``path`` as JSONL, one record per line.

    Appends rather than overwrites: repeated ``tokenleak inspect ...
    --export-dataset`` calls against the same path are expected to build up
    a corpus across many traces. Use a fresh path to start a new file.
    """
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(path, "a") as f:
        for record in records:
            f.write(json.dumps(record) + "\n")
