"""Shared vocabulary for the dataset review/validate/stats/split workflow.

Deliberately small and dependency-free so every other dataset/benchmark
module (and the CLI) can import from here without pulling in I/O or click.
"""

from __future__ import annotations

from enum import Enum

from tokenleak.inspect.dataset import SCHEMA_VERSION

SUPPORTED_SCHEMA_VERSIONS = {SCHEMA_VERSION}

# Detector types a heuristic finding can be exported under. No deterministic
# detector emits "normal" — a candidate record is only ever created because
# *something* fired (see tokenleak.inspect.dataset.build_dataset_records).
CANDIDATE_LABELS = {
    "retry_storm",
    "duplicate_tool_call",
    "context_bloat",
    "runaway_loop",
    "excessive_output",
}

# The v1 supervised taxonomy a verified_label may take: every candidate
# label, plus "normal" for a human reclassifying a false positive.
# "unproductive_exploration" is intentionally excluded — see docs/DATASET.md:
# no deterministic detector produces it, so it has no path into this dataset
# until a human-authored example is added on purpose, which is a deliberate
# future decision rather than an oversight.
VERIFIED_LABELS = CANDIDATE_LABELS | {"normal"}


class ReviewStatus(str, Enum):
    """Where one candidate record sits in the human review workflow."""

    UNREVIEWED = "unreviewed"
    ACCEPTED = "accepted"
    CHANGED = "changed"
    NORMAL = "normal"
    REJECTED = "rejected"
    SKIPPED = "skipped"


REVIEW_STATUSES = {status.value for status in ReviewStatus}

# review_status values that leave a record with a real, usable verified_label.
_LABELED_STATUSES = {ReviewStatus.ACCEPTED.value, ReviewStatus.CHANGED.value, ReviewStatus.NORMAL.value}


def ensure_review_fields(record: dict) -> dict:
    """Fill in the review-workflow fields with their defaults if absent, so
    a record exported before this milestone — or a fresh, never-reviewed
    export — is handled identically to an explicitly "unreviewed" one.
    Mutates and returns ``record``.
    """
    record.setdefault("verified_label", None)
    record.setdefault("review_status", ReviewStatus.UNREVIEWED.value)
    record.setdefault("reviewed_at", None)
    record.setdefault("review_method", None)
    record.setdefault("human_verified", False)
    return record


def is_benchmark_ready(record: dict) -> bool:
    """True only when a human produced a real, usable verified_label and
    did not reject the window. This is the single gate used by validate,
    split, and the benchmark runner — keep it here so all three agree."""
    return (
        record.get("human_verified") is True
        and record.get("review_status") in _LABELED_STATUSES
        and record.get("verified_label") in VERIFIED_LABELS
    )
