"""Transparent dataset quality checks.

Deliberately no single opaque "quality score" — every number here is a
plain, explainable count or ratio, so a warning can always be traced back
to exactly what triggered it.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field

from tokenleak.dataset.io import load_jsonl_tolerant
from tokenleak.dataset.models import VERIFIED_LABELS, ensure_review_fields, is_benchmark_ready

LOW_SUPPORT_THRESHOLD = 20
SESSION_CONCENTRATION_THRESHOLD = 0.5


@dataclass
class QualityReport:
    verified_examples: int
    sessions: int
    label_support: dict
    duplicate_window_ids: list[str]
    near_duplicate_groups: int
    missing_event_windows: int
    missing_features: int
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "verified_examples": self.verified_examples,
            "sessions": self.sessions,
            "label_support": self.label_support,
            "duplicate_window_ids": self.duplicate_window_ids,
            "near_duplicate_groups": self.near_duplicate_groups,
            "missing_event_windows": self.missing_event_windows,
            "missing_features": self.missing_features,
            "warnings": self.warnings,
        }


def _content_signature(record: dict) -> tuple:
    events = record.get("events") or []
    event_shapes = tuple(sorted((e.get("tool_name"), e.get("tool_target"), e.get("event_type")) for e in events))
    return (record.get("session_id"), record.get("verified_label"), event_shapes)


def compute_quality(path: str) -> QualityReport:
    raw_records, errors = load_jsonl_tolerant(path)
    warnings = [f"line {line_no}: {message}" for line_no, message in errors]
    records = [ensure_review_fields(dict(r)) for r in raw_records]
    ready = [r for r in records if is_benchmark_ready(r)]
    total = len(ready)

    label_support = Counter(r["verified_label"] for r in ready)
    for label in VERIFIED_LABELS:
        label_support.setdefault(label, 0)

    sessions = Counter(r["session_id"] for r in ready if r.get("session_id"))

    window_counts = Counter(r["window_id"] for r in ready if r.get("window_id"))
    duplicate_window_ids = sorted(window_id for window_id, count in window_counts.items() if count > 1)

    signature_counts = Counter(_content_signature(r) for r in ready)
    near_duplicate_groups = sum(1 for count in signature_counts.values() if count > 1)

    missing_event_windows = sum(1 for r in ready if not r.get("events"))
    missing_features = sum(1 for r in ready if not r.get("features"))

    for label in sorted(label_support):
        count = label_support[label]
        if count == 0:
            warnings.append(f"{label} has no verified examples yet")
        elif count < LOW_SUPPORT_THRESHOLD:
            warnings.append(f"{label} has fewer than {LOW_SUPPORT_THRESHOLD} examples ({count})")

    if duplicate_window_ids:
        shown = ", ".join(duplicate_window_ids[:5])
        more = f" (+{len(duplicate_window_ids) - 5} more)" if len(duplicate_window_ids) > 5 else ""
        warnings.append(f"{len(duplicate_window_ids)} duplicate window_id(s) found: {shown}{more}")

    if near_duplicate_groups:
        warnings.append(
            f"{near_duplicate_groups} group(s) of near-identical records "
            "(same session, label, and tool/target sequence)"
        )

    if missing_event_windows:
        warnings.append(f"{missing_event_windows} verified record(s) have an empty event window")
    if missing_features:
        warnings.append(f"{missing_features} verified record(s) are missing deterministic features")

    if sessions and total:
        cumulative = 0
        contributing = 0
        for _, count in sessions.most_common():
            cumulative += count
            contributing += 1
            if cumulative / total > SESSION_CONCENTRATION_THRESHOLD:
                break
        if cumulative / total > SESSION_CONCENTRATION_THRESHOLD:
            pct = int(SESSION_CONCENTRATION_THRESHOLD * 100)
            warnings.append(f"{contributing} session(s) contribute more than {pct}% of examples")

    return QualityReport(
        verified_examples=total,
        sessions=len(sessions),
        label_support=dict(sorted(label_support.items())),
        duplicate_window_ids=duplicate_window_ids,
        near_duplicate_groups=near_duplicate_groups,
        missing_event_windows=missing_event_windows,
        missing_features=missing_features,
        warnings=warnings,
    )
