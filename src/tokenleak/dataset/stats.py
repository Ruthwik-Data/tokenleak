"""Descriptive statistics over a dataset JSONL file."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field

from tokenleak.dataset.io import load_jsonl_tolerant
from tokenleak.dataset.models import ReviewStatus, ensure_review_fields


@dataclass
class DatasetStats:
    total_records: int
    reviewed: int
    unreviewed: int
    accepted: int
    changed: int
    normal: int
    rejected: int
    skipped: int
    human_verified: int
    unique_sessions: int
    verified_label_counts: dict
    candidate_label_counts: dict
    agreement_rate: float | None
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "total_records": self.total_records,
            "reviewed": self.reviewed,
            "unreviewed": self.unreviewed,
            "accepted": self.accepted,
            "changed": self.changed,
            "normal": self.normal,
            "rejected": self.rejected,
            "skipped": self.skipped,
            "human_verified": self.human_verified,
            "unique_sessions": self.unique_sessions,
            "verified_label_counts": self.verified_label_counts,
            "candidate_label_counts": self.candidate_label_counts,
            "agreement_rate": self.agreement_rate,
            "warnings": self.warnings,
        }


def compute_stats(path: str) -> DatasetStats:
    raw_records, errors = load_jsonl_tolerant(path)
    warnings = [f"line {line_no}: {message}" for line_no, message in errors]
    records = [ensure_review_fields(dict(r)) for r in raw_records]

    status_counts = Counter(r["review_status"] for r in records)
    human_verified = sum(1 for r in records if r.get("human_verified"))
    sessions = {r["session_id"] for r in records if r.get("session_id")}

    verified_counts = Counter(r["verified_label"] for r in records if r.get("verified_label"))
    candidate_counts = Counter(r["candidate_label"] for r in records if r.get("candidate_label"))

    agree = 0
    compared = 0
    for r in records:
        if r.get("human_verified") and r.get("verified_label") and r.get("candidate_label"):
            compared += 1
            if r["verified_label"] == r["candidate_label"]:
                agree += 1
    agreement_rate = round(agree / compared, 4) if compared else None

    return DatasetStats(
        total_records=len(records),
        reviewed=len(records) - status_counts.get(ReviewStatus.UNREVIEWED.value, 0),
        unreviewed=status_counts.get(ReviewStatus.UNREVIEWED.value, 0),
        accepted=status_counts.get(ReviewStatus.ACCEPTED.value, 0),
        changed=status_counts.get(ReviewStatus.CHANGED.value, 0),
        normal=status_counts.get(ReviewStatus.NORMAL.value, 0),
        rejected=status_counts.get(ReviewStatus.REJECTED.value, 0),
        skipped=status_counts.get(ReviewStatus.SKIPPED.value, 0),
        human_verified=human_verified,
        unique_sessions=len(sessions),
        verified_label_counts=dict(verified_counts),
        candidate_label_counts=dict(candidate_counts),
        agreement_rate=agreement_rate,
        warnings=warnings,
    )
