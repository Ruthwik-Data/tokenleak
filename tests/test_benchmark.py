import json
import os

from tokenleak.benchmark.metrics import accuracy, confusion_matrix, macro_average, precision_recall_f1
from tokenleak.benchmark.runner import run_benchmark_from_file
from tokenleak.dataset.io import load_jsonl_strict

FIXTURES = os.path.join(os.path.dirname(__file__), "fixtures", "datasets")


def _path(name):
    return os.path.join(FIXTURES, name)


# --- pure metrics -----------------------------------------------------------


def test_perfect_predictions_score_one():
    labels = ["a", "b"]
    y_true = ["a", "a", "b", "b"]
    y_pred = ["a", "a", "b", "b"]
    per_label = precision_recall_f1(y_true, y_pred, labels)
    for label in labels:
        assert per_label[label]["precision"] == 1.0
        assert per_label[label]["recall"] == 1.0
        assert per_label[label]["f1"] == 1.0
    assert accuracy(y_true, y_pred) == 1.0
    macro = macro_average(per_label)
    assert macro == {"precision": 1.0, "recall": 1.0, "f1": 1.0}


def test_completely_wrong_predictions_score_zero():
    labels = ["a", "b"]
    y_true = ["a", "a", "b", "b"]
    y_pred = ["b", "b", "a", "a"]
    per_label = precision_recall_f1(y_true, y_pred, labels)
    for label in labels:
        assert per_label[label]["precision"] == 0.0
        assert per_label[label]["recall"] == 0.0
        assert per_label[label]["f1"] == 0.0
    assert accuracy(y_true, y_pred) == 0.0


def test_zero_support_label_does_not_crash_and_is_excluded_from_macro():
    labels = ["a", "b", "never_appears"]
    y_true = ["a", "b"]
    y_pred = ["a", "b"]
    per_label = precision_recall_f1(y_true, y_pred, labels)
    assert per_label["never_appears"] == {"precision": 0.0, "recall": 0.0, "f1": 0.0, "support": 0}
    macro = macro_average(per_label)
    # only "a" and "b" (support > 0) should count toward the macro average
    assert macro == {"precision": 1.0, "recall": 1.0, "f1": 1.0}


def test_macro_average_with_no_supported_labels_is_zero_not_a_crash():
    labels = ["a", "b"]
    per_label = precision_recall_f1([], [], labels)
    assert macro_average(per_label) == {"precision": 0.0, "recall": 0.0, "f1": 0.0}


def test_confusion_matrix_shape_and_counts():
    labels = ["a", "b"]
    y_true = ["a", "a", "b"]
    y_pred = ["a", "b", "b"]
    matrix = confusion_matrix(y_true, y_pred, labels)
    assert matrix == {"a": {"a": 1, "b": 1}, "b": {"a": 0, "b": 1}}


def test_accuracy_empty_input_is_zero():
    assert accuracy([], []) == 0.0


# --- benchmark runner over fixture files ------------------------------------


def test_perfect_fixture_scores_one_across_the_board():
    result = run_benchmark_from_file(_path("benchmark_perfect.jsonl"))
    assert result.verified_examples == 5
    for label, metrics in result.labels.items():
        if metrics["support"] > 0:
            assert metrics["precision"] == 1.0
            assert metrics["recall"] == 1.0
            assert metrics["f1"] == 1.0
    assert result.accuracy == 1.0
    assert result.macro == {"precision": 1.0, "recall": 1.0, "f1": 1.0}


def test_mixed_fixture_excludes_unreviewed_and_rejected():
    total = len(load_jsonl_strict(_path("benchmark_mixed.jsonl")))
    result = run_benchmark_from_file(_path("benchmark_mixed.jsonl"))
    assert result.total_records == total
    assert result.verified_examples == total - 2  # 1 rejected + 1 unreviewed excluded


def test_mixed_fixture_normal_class_has_zero_precision_recall():
    # No deterministic detector ever predicts "normal" (every candidate_label
    # comes from a detector that fired on a leak pattern) — so a "normal"
    # ground-truth example can never be a true positive under this
    # architecture. This is documented, not a bug.
    result = run_benchmark_from_file(_path("benchmark_mixed.jsonl"))
    assert result.labels["normal"]["support"] > 0
    assert result.labels["normal"]["precision"] == 0.0
    assert result.labels["normal"]["recall"] == 0.0


def test_mixed_fixture_accuracy_matches_hand_count():
    result = run_benchmark_from_file(_path("benchmark_mixed.jsonl"))
    # From the fixture: retry_storm(2 correct)+duplicate_tool_call(1 correct)
    # +context_bloat(1 correct)+runaway_loop(1 correct)+excessive_output(1
    # correct) = 6 correct out of 9 verified examples.
    assert result.verified_examples == 9
    assert result.accuracy == round(6 / 9, 4)


def test_confusion_matrix_rows_are_verified_columns_are_predicted():
    result = run_benchmark_from_file(_path("benchmark_mixed.jsonl"))
    # sess_m5: candidate=duplicate_tool_call, verified(changed)=context_bloat
    assert result.confusion_matrix["context_bloat"]["duplicate_tool_call"] == 1


def test_json_output_matches_documented_contract():
    result = run_benchmark_from_file(_path("benchmark_mixed.jsonl"))
    payload = result.to_dict()
    json.dumps(payload)  # must be serializable
    assert set(payload) == {"system", "dataset", "labels", "macro", "accuracy", "confusion_matrix", "warnings"}
    assert set(payload["dataset"]) == {"records", "verified_examples", "sessions"}
    assert payload["system"]["name"] == "deterministic_tokenleak"
    assert payload["system"]["mode"] == "stored_prediction"
    for label_metrics in payload["labels"].values():
        assert set(label_metrics) == {"precision", "recall", "f1", "support"}


def test_prediction_uses_stored_candidate_label_not_a_recomputed_one():
    # Tamper with a record's evidence/features to prove the benchmark never
    # re-derives a prediction from trace data — only the stored label.
    import tempfile

    records = load_jsonl_strict(_path("benchmark_perfect.jsonl"))
    records[0]["events"] = []  # remove all trace context
    records[0]["features"] = {}
    with tempfile.NamedTemporaryFile(mode="w", suffix=".jsonl", delete=False) as f:
        for r in records:
            f.write(json.dumps(r) + "\n")
        path = f.name
    try:
        result = run_benchmark_from_file(path)
        assert result.verified_examples == 5
        assert result.accuracy == 1.0  # unaffected by stripped trace context
    finally:
        os.unlink(path)


def test_benchmark_on_empty_dataset_does_not_crash(tmp_path):
    path = tmp_path / "empty.jsonl"
    path.write_text("")
    result = run_benchmark_from_file(str(path))
    assert result.total_records == 0
    assert result.verified_examples == 0
    assert result.accuracy == 0.0


def test_malformed_line_reported_as_warning():
    import tempfile

    with tempfile.NamedTemporaryFile(mode="w", suffix=".jsonl", delete=False) as f:
        f.write("{bad json\n")
        path = f.name
    try:
        result = run_benchmark_from_file(path)
        assert result.total_records == 0
        assert any("line 1" in w for w in result.warnings)
    finally:
        os.unlink(path)
