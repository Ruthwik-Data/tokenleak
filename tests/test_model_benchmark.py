import json
import os

from tokenleak.dataset.io import load_jsonl_strict
from tokenleak.models.base import BaseModelRunner
from tokenleak.models.benchmark import INVALID_SENTINEL, run_model_benchmark
from tokenleak.models.schemas import RuntimeStatus

FIXTURES = os.path.join(os.path.dirname(__file__), "fixtures", "datasets")


class ScriptedRunner(BaseModelRunner):
    """Returns predictions from a fixed script, keyed by call order — lets
    tests control exactly what each record gets classified as, without any
    real inference."""

    runtime = "scripted"

    def __init__(self, responses, *, model="scripted-model", latencies=None):
        super().__init__(model)
        self._responses = list(responses)
        self._latencies = list(latencies) if latencies else None
        self._call_index = 0

    def check(self) -> RuntimeStatus:
        return RuntimeStatus(runtime=self.runtime, endpoint="scripted://local", model=self.model, available=True, model_available=True)

    def _generate(self, system_prompt, user_prompt):
        response = self._responses[self._call_index]
        self._call_index += 1
        if isinstance(response, Exception):
            raise response
        return response


def _load(name):
    return load_jsonl_strict(os.path.join(FIXTURES, name))


def _label_response(label, confidence=0.9):
    return json.dumps({"label": label, "confidence": confidence, "reason": "synthetic"})


def test_perfect_predictions_score_one():
    records = _load("benchmark_perfect.jsonl")
    truths = [r["verified_label"] for r in records]
    runner = ScriptedRunner([_label_response(label) for label in truths])
    result, predictions = run_model_benchmark(records, runner)

    assert result.verified_examples == 5
    assert result.accuracy == 1.0
    for metrics in result.labels.values():
        if metrics["support"] > 0:
            assert metrics["precision"] == 1.0
            assert metrics["recall"] == 1.0
    assert result.invalid_predictions == 0
    assert all(p.valid for p in predictions)


def test_mixed_predictions_scored_correctly():
    records = _load("benchmark_mixed.jsonl")
    # Deliberately wrong on the first ready record, correct on the rest.
    ready_truths = []
    from tokenleak.dataset.models import ensure_review_fields, is_benchmark_ready

    for r in records:
        normalized = ensure_review_fields(dict(r))
        if is_benchmark_ready(normalized):
            ready_truths.append(normalized["verified_label"])

    responses = []
    for i, truth in enumerate(ready_truths):
        if i == 0:
            # answer something definitely wrong
            wrong = "normal" if truth != "normal" else "retry_storm"
            responses.append(_label_response(wrong))
        else:
            responses.append(_label_response(truth))

    runner = ScriptedRunner(responses)
    result, predictions = run_model_benchmark(records, runner)
    assert result.verified_examples == len(ready_truths)
    correct = sum(1 for t, r in zip(ready_truths, responses) if json.loads(r)["label"] == t)
    assert result.accuracy == round(correct / len(ready_truths), 4)


def test_invalid_predictions_counted_as_wrong():
    records = _load("benchmark_perfect.jsonl")
    # Every response is garbage -> every prediction invalid -> 0 correct.
    runner = ScriptedRunner(["not json" for _ in records])
    result, predictions = run_model_benchmark(records, runner)
    assert result.invalid_predictions == len(records)
    assert result.invalid_prediction_rate == 1.0
    assert result.accuracy == 0.0
    assert all(not p.valid for p in predictions)
    # An invalid prediction must never silently become a valid label in the
    # confusion matrix bookkeeping.
    for row in result.confusion_matrix.values():
        assert INVALID_SENTINEL not in row


def test_normal_class_can_be_correctly_predicted_by_a_model():
    # Unlike the deterministic system (which never emits "normal"), a model
    # CAN predict "normal" directly — this is exactly the gap a base model
    # is meant to help close. Verify it scores as a real true positive.
    records = [r for r in _load("verified.jsonl")]
    from tokenleak.dataset.models import ensure_review_fields, is_benchmark_ready

    normalized = [ensure_review_fields(dict(r)) for r in records]
    ready = [r for r in normalized if is_benchmark_ready(r)]
    responses = [_label_response(r["verified_label"]) for r in ready]
    runner = ScriptedRunner(responses)
    result, _ = run_model_benchmark(records, runner)
    normal_metrics = result.labels["normal"]
    if normal_metrics["support"] > 0:
        assert normal_metrics["precision"] == 1.0
        assert normal_metrics["recall"] == 1.0


def test_latency_stats_computed():
    records = _load("benchmark_perfect.jsonl")
    truths = [r["verified_label"] for r in records]
    runner = ScriptedRunner([_label_response(label) for label in truths])
    result, predictions = run_model_benchmark(records, runner)
    assert result.latency_ms["mean"] >= 0
    assert result.latency_ms["p50"] >= 0
    assert result.latency_ms["p95"] >= result.latency_ms["p50"] - 1e-6


def test_json_contract_matches_documented_shape():
    records = _load("benchmark_perfect.jsonl")
    truths = [r["verified_label"] for r in records]
    runner = ScriptedRunner([_label_response(label) for label in truths])
    result, _ = run_model_benchmark(records, runner)
    payload = result.to_dict()
    json.dumps(payload)
    assert set(payload) == {
        "system",
        "dataset",
        "labels",
        "macro",
        "accuracy",
        "invalid_predictions",
        "invalid_prediction_rate",
        "latency_ms",
        "confusion_matrix",
        "warnings",
    }
    assert set(payload["system"]) == {"name", "runtime", "model", "prompt_version"}
    assert set(payload["dataset"]) == {"records", "verified_examples", "sessions"}
    assert set(payload["latency_ms"]) == {"mean", "p50", "p95"}


def test_never_fabricates_latency_when_no_records():
    result, predictions = run_model_benchmark([], ScriptedRunner([]))
    assert result.verified_examples == 0
    assert result.latency_ms == {"mean": 0.0, "p50": 0.0, "p95": 0.0}
    assert predictions == []
