"""Benchmarks a base local model against human-reviewed ground truth.

Reuses ``tokenleak.benchmark.metrics`` verbatim — the same precision/recall/
F1/confusion-matrix definitions ``tokenleak benchmark`` (the deterministic
baseline) uses — so the two are directly comparable, which is the entire
point of ``tokenleak benchmark compare``.
"""

from __future__ import annotations

import statistics
from dataclasses import dataclass, field

from tokenleak.benchmark.metrics import accuracy, confusion_matrix, macro_average, precision_recall_f1
from tokenleak.dataset.io import load_jsonl_tolerant
from tokenleak.dataset.models import VERIFIED_LABELS, ensure_review_fields, is_benchmark_ready
from tokenleak.models.base import BaseModelRunner
from tokenleak.models.prompts import DEFAULT_PROMPT_VERSION, build_model_input
from tokenleak.models.schemas import ModelPrediction

# Never a real label — invalid predictions must count as wrong (a miss for
# the true label) without being confused for an actual "predicted X" case.
INVALID_SENTINEL = "__invalid__"


@dataclass
class ModelBenchmarkResult:
    system_name: str
    runtime: str
    model: str
    prompt_version: str
    total_records: int
    verified_examples: int
    sessions: int
    labels: dict
    macro: dict
    accuracy: float
    confusion_matrix: dict
    invalid_predictions: int
    invalid_prediction_rate: float
    latency_ms: dict
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        """Same top-level shape as ``BenchmarkResult.to_dict()``
        (dataset/labels/macro/accuracy/confusion_matrix), plus the fields
        only a model run has (latency, invalid predictions) — so
        ``tokenleak benchmark compare`` can read either shape."""
        return {
            "system": {
                "name": self.system_name,
                "runtime": self.runtime,
                "model": self.model,
                "prompt_version": self.prompt_version,
            },
            "dataset": {
                "records": self.total_records,
                "verified_examples": self.verified_examples,
                "sessions": self.sessions,
            },
            "labels": self.labels,
            "macro": self.macro,
            "accuracy": self.accuracy,
            "invalid_predictions": self.invalid_predictions,
            "invalid_prediction_rate": self.invalid_prediction_rate,
            "latency_ms": self.latency_ms,
            "confusion_matrix": self.confusion_matrix,
            "warnings": self.warnings,
        }


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    rank = (len(ordered) - 1) * pct
    lower = int(rank)
    upper = min(lower + 1, len(ordered) - 1)
    if lower == upper:
        return ordered[lower]
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (rank - lower)


def run_model_benchmark(
    records: list[dict],
    runner: BaseModelRunner,
    *,
    prompt_version: str = DEFAULT_PROMPT_VERSION,
    warnings: list[str] | None = None,
) -> tuple[ModelBenchmarkResult, list[ModelPrediction]]:
    """Classify every benchmark-ready record in ``records`` with ``runner``
    and score the predictions against ``verified_label``. Returns the
    aggregate result plus the raw per-record predictions (useful for
    debugging or a future per-record export)."""
    normalized = [ensure_review_fields(dict(r)) for r in records]
    ready = [r for r in normalized if is_benchmark_ready(r)]

    y_true: list[str] = []
    y_pred: list[str] = []
    predictions: list[ModelPrediction] = []
    latencies: list[float] = []
    invalid_count = 0

    for record in ready:
        model_input = build_model_input(record)
        prediction = runner.classify(model_input, prompt_version=prompt_version)
        predictions.append(prediction)
        latencies.append(prediction.latency_ms)
        y_true.append(record["verified_label"])
        if prediction.valid and prediction.label in VERIFIED_LABELS:
            y_pred.append(prediction.label)
        else:
            invalid_count += 1
            y_pred.append(INVALID_SENTINEL)

    labels = sorted(VERIFIED_LABELS)
    per_label = precision_recall_f1(y_true, y_pred, labels)
    sessions = {r["session_id"] for r in ready if r.get("session_id")}

    latency_stats = {
        "mean": round(statistics.fmean(latencies), 2) if latencies else 0.0,
        "p50": round(_percentile(latencies, 0.50), 2),
        "p95": round(_percentile(latencies, 0.95), 2),
    }

    result = ModelBenchmarkResult(
        system_name=runner.system_name,
        runtime=runner.runtime,
        model=runner.model,
        prompt_version=prompt_version,
        total_records=len(normalized),
        verified_examples=len(ready),
        sessions=len(sessions),
        labels=per_label,
        macro=macro_average(per_label),
        accuracy=accuracy(y_true, y_pred),
        confusion_matrix=confusion_matrix(y_true, y_pred, labels),
        invalid_predictions=invalid_count,
        invalid_prediction_rate=round(invalid_count / len(ready), 4) if ready else 0.0,
        latency_ms=latency_stats,
        warnings=list(warnings or []),
    )
    return result, predictions


def run_model_benchmark_from_file(
    path: str, runner: BaseModelRunner, *, prompt_version: str = DEFAULT_PROMPT_VERSION
) -> tuple[ModelBenchmarkResult, list[ModelPrediction]]:
    records, errors = load_jsonl_tolerant(path)
    warnings = [f"line {line_no}: {message}" for line_no, message in errors]
    return run_model_benchmark(records, runner, prompt_version=prompt_version, warnings=warnings)
