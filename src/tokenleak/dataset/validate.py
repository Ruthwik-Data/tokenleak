"""Structural + semantic validation for a dataset JSONL file.

Never silently drops a bad record: every problem found becomes an entry in
``ValidationResult.errors``, tied to its line number.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field

from tokenleak.dataset.io import iter_jsonl_lines
from tokenleak.dataset.models import (
    CANDIDATE_LABELS,
    REVIEW_STATUSES,
    SUPPORTED_SCHEMA_VERSIONS,
    VERIFIED_LABELS,
    ensure_review_fields,
    is_benchmark_ready,
)

REQUIRED_FIELDS = (
    "schema_version",
    "source",
    "session_id",
    "window_id",
    "candidate_label",
    "severity",
    "estimated_wasted_tokens",
    "estimated_wasted_cost",
    "human_verified",
)


@dataclass
class ValidationResult:
    total: int
    valid: int
    invalid: int
    human_verified: int
    benchmark_ready: int
    errors: list[tuple[int, str]] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return self.invalid == 0

    def to_dict(self) -> dict:
        return {
            "records": self.total,
            "valid": self.valid,
            "invalid": self.invalid,
            "human_verified": self.human_verified,
            "benchmark_ready": self.benchmark_ready,
            "errors": [{"line": line, "message": message} for line, message in self.errors],
        }


def _validate_record(record: dict) -> list[str]:
    problems = []

    for field_name in REQUIRED_FIELDS:
        if field_name not in record:
            problems.append(f"missing {field_name}")

    schema_version = record.get("schema_version")
    if schema_version is not None and schema_version not in SUPPORTED_SCHEMA_VERSIONS:
        problems.append(f"unsupported schema_version {schema_version!r}")

    candidate_label = record.get("candidate_label")
    if candidate_label is not None and candidate_label not in CANDIDATE_LABELS:
        problems.append(f"unsupported candidate_label {candidate_label!r}")

    human_verified = record.get("human_verified")
    verified_label = record.get("verified_label")
    if human_verified:
        if verified_label is None:
            problems.append("missing verified_label")
        elif verified_label not in VERIFIED_LABELS:
            problems.append(f"unsupported verified_label {verified_label!r}")

    review_status = record.get("review_status", "unreviewed")
    if review_status not in REVIEW_STATUSES:
        problems.append(f"invalid review_status {review_status!r}")

    tokens = record.get("estimated_wasted_tokens")
    if tokens is not None and (isinstance(tokens, bool) or not isinstance(tokens, (int, float)) or tokens < 0):
        problems.append("estimated_wasted_tokens must be a non-negative number")

    cost = record.get("estimated_wasted_cost")
    if cost is not None and (isinstance(cost, bool) or not isinstance(cost, (int, float)) or cost < 0):
        problems.append("estimated_wasted_cost must be a non-negative number")

    confidence = record.get("confidence")
    if confidence is not None and (
        isinstance(confidence, bool) or not isinstance(confidence, (int, float)) or not (0.0 <= confidence <= 1.0)
    ):
        problems.append("confidence must be between 0 and 1")

    if not record.get("session_id"):
        problems.append("missing or empty session_id")
    if not record.get("window_id"):
        problems.append("missing or empty window_id")

    return problems


def validate_dataset(path: str) -> ValidationResult:
    """Validate every line of ``path``. Returns aggregate counts and a full
    list of (line_number, message) errors — parse errors and schema
    problems alike."""
    total = 0
    valid = 0
    human_verified_count = 0
    benchmark_ready_count = 0
    errors: list[tuple[int, str]] = []

    for line_no, line in iter_jsonl_lines(path):
        total += 1
        try:
            record = json.loads(line)
        except json.JSONDecodeError as e:
            errors.append((line_no, f"invalid JSON: {e}"))
            continue
        if not isinstance(record, dict):
            errors.append((line_no, "record is not a JSON object"))
            continue

        problems = _validate_record(record)
        if problems:
            for problem in problems:
                errors.append((line_no, problem))
            continue

        valid += 1
        normalized = ensure_review_fields(dict(record))
        if normalized.get("human_verified"):
            human_verified_count += 1
        if is_benchmark_ready(normalized):
            benchmark_ready_count += 1

    return ValidationResult(
        total=total,
        valid=valid,
        invalid=total - valid,
        human_verified=human_verified_count,
        benchmark_ready=benchmark_ready_count,
        errors=errors,
    )
