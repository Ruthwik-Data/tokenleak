"""Small, dependency-free classification metrics.

No scikit-learn dependency: precision/recall/F1/confusion-matrix over a
closed, known label set is simple enough to implement directly and keeps
the project's "no unnecessary dependencies" rule intact.
"""

from __future__ import annotations

from collections import defaultdict


def confusion_matrix(y_true: list[str], y_pred: list[str], labels: list[str]) -> dict[str, dict[str, int]]:
    """{true_label: {predicted_label: count}} over exactly ``labels``."""
    matrix = {t: dict.fromkeys(labels, 0) for t in labels}
    for t, p in zip(y_true, y_pred):
        if t in matrix and p in matrix[t]:
            matrix[t][p] += 1
    return matrix


def precision_recall_f1(y_true: list[str], y_pred: list[str], labels: list[str]) -> dict[str, dict]:
    """Per-label precision/recall/F1/support.

    A label with zero support (never appears in ``y_true``) gets
    precision/recall/F1 all 0.0 rather than raising — see
    docs/BENCHMARK.md for why zero-support labels are excluded from the
    macro average rather than counted against it.
    """
    true_positive: dict[str, int] = defaultdict(int)
    false_positive: dict[str, int] = defaultdict(int)
    false_negative: dict[str, int] = defaultdict(int)
    support: dict[str, int] = defaultdict(int)

    for t, p in zip(y_true, y_pred):
        support[t] += 1
        if t == p:
            true_positive[t] += 1
        else:
            false_negative[t] += 1
            false_positive[p] += 1

    result = {}
    for label in labels:
        predicted_count = true_positive[label] + false_positive[label]
        actual_count = true_positive[label] + false_negative[label]
        precision = true_positive[label] / predicted_count if predicted_count else 0.0
        recall = true_positive[label] / actual_count if actual_count else 0.0
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
        result[label] = {
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
            "support": support[label],
        }
    return result


def macro_average(per_label: dict[str, dict]) -> dict[str, float]:
    """Mean precision/recall/F1 across labels that actually appear in the
    ground truth (support > 0). A label absent from this particular dataset
    would otherwise drag the macro score toward 0 for no meaningful reason —
    see docs/BENCHMARK.md."""
    scored = [metrics for metrics in per_label.values() if metrics["support"] > 0]
    if not scored:
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0}
    return {
        "precision": round(sum(m["precision"] for m in scored) / len(scored), 4),
        "recall": round(sum(m["recall"] for m in scored) / len(scored), 4),
        "f1": round(sum(m["f1"] for m in scored) / len(scored), 4),
    }


def accuracy(y_true: list[str], y_pred: list[str]) -> float:
    if not y_true:
        return 0.0
    correct = sum(1 for t, p in zip(y_true, y_pred) if t == p)
    return round(correct / len(y_true), 4)
