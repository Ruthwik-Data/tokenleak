"""Benchmarks the deterministic TokenLeak detectors against human-reviewed
ground truth.

Prediction source — "stored_prediction" mode: this benchmark evaluates
``candidate_label`` (the label the deterministic detector actually produced
when the record was exported) against ``verified_label`` (the human's
judgment). It does not re-run the detectors from the dataset file. That's a
deliberate choice, not a shortcut: a dataset record only stores the *window*
of trace events a finding's evidence touched, not the full original session,
so reconstructing enough context to re-run e.g. ``retry_storm`` or
``runaway_loop`` faithfully from the export alone isn't reliably possible —
doing it anyway would risk silently under- or over-firing relative to what
actually happened at export time. Using the stored label sidesteps that
risk entirely: it's definitionally identical to that detector version's
live output, and doesn't require the original trace file to still exist on
disk. See docs/BENCHMARK.md for the fuller reasoning and how a future
``--rerun`` mode could be added once full-session context is preserved.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from tokenleak.benchmark.metrics import accuracy, confusion_matrix, macro_average, precision_recall_f1
from tokenleak.dataset.io import load_jsonl_tolerant
from tokenleak.dataset.models import VERIFIED_LABELS, ensure_review_fields, is_benchmark_ready

PREDICTION_MODE = "stored_prediction"
SYSTEM_NAME = "deterministic_tokenleak"


@dataclass
class BenchmarkResult:
    total_records: int
    verified_examples: int
    sessions: int
    labels: dict
    macro: dict
    accuracy: float
    confusion_matrix: dict
    prediction_mode: str = PREDICTION_MODE
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        """JSON contract intended to stay stable as future systems (a base
        local model, the eventual fine-tuned TokenLeak model) are benchmarked
        the same way — see docs/BENCHMARK.md. ``system`` is the field that
        varies across those future comparisons; everything else keeps the
        same shape."""
        return {
            "system": {"name": SYSTEM_NAME, "mode": self.prediction_mode},
            "dataset": {
                "records": self.total_records,
                "verified_examples": self.verified_examples,
                "sessions": self.sessions,
            },
            "labels": self.labels,
            "macro": self.macro,
            "accuracy": self.accuracy,
            "confusion_matrix": self.confusion_matrix,
            "warnings": self.warnings,
        }


def run_benchmark(records: list[dict], *, warnings: list[str] | None = None) -> BenchmarkResult:
    """Evaluate stored deterministic predictions against verified ground
    truth for the benchmark-ready subset of ``records``."""
    normalized = [ensure_review_fields(dict(r)) for r in records]
    ready = [r for r in normalized if is_benchmark_ready(r)]

    y_true = [r["verified_label"] for r in ready]
    y_pred = [r["candidate_label"] for r in ready]

    labels = sorted(VERIFIED_LABELS)
    per_label = precision_recall_f1(y_true, y_pred, labels)
    sessions = {r["session_id"] for r in ready if r.get("session_id")}

    return BenchmarkResult(
        total_records=len(normalized),
        verified_examples=len(ready),
        sessions=len(sessions),
        labels=per_label,
        macro=macro_average(per_label),
        accuracy=accuracy(y_true, y_pred),
        confusion_matrix=confusion_matrix(y_true, y_pred, labels),
        warnings=list(warnings or []),
    )


def run_benchmark_from_file(path: str) -> BenchmarkResult:
    records, errors = load_jsonl_tolerant(path)
    warnings = [f"line {line_no}: {message}" for line_no, message in errors]
    return run_benchmark(records, warnings=warnings)
