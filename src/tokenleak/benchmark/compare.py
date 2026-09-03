"""Compares two or more benchmark result JSON files head-to-head.

Works on the JSON *shape* both ``BenchmarkResult.to_dict()`` (deterministic)
and ``ModelBenchmarkResult.to_dict()`` (base local model, and later the
fine-tuned TokenLeak model) produce — ``dataset``/``labels``/``macro``/
``accuracy``/``confusion_matrix`` are common to both, so this module never
needs to know which kind of system produced a given file. Takes a *list* of
results, not a fixed pair, so a future three-way comparison (deterministic
vs. base model vs. fine-tuned TokenLeak model) needs no redesign.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class ComparisonResult:
    systems: list[str]
    accuracy: list[float]
    macro: dict[str, list[float]]
    labels: dict[str, list[float | None]]
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "systems": self.systems,
            "accuracy": self.accuracy,
            "macro": self.macro,
            "labels": self.labels,
            "warnings": self.warnings,
        }


def _system_display_name(result: dict, index: int) -> str:
    system = result.get("system")
    if not isinstance(system, dict):
        return f"system_{index + 1}"
    name = system.get("name") or f"system_{index + 1}"
    model = system.get("model")
    return f"{name}:{model}" if model else name


def compare_benchmarks(results: list[dict]) -> ComparisonResult:
    """Build a side-by-side comparison from parsed benchmark JSON dicts, in
    the order given. Raises ValueError if fewer than two are supplied."""
    if len(results) < 2:
        raise ValueError("compare_benchmarks needs at least two benchmark results")

    systems = [_system_display_name(r, i) for i, r in enumerate(results)]
    warnings = []

    accuracy = []
    for name, result in zip(systems, results):
        value = result.get("accuracy")
        if not isinstance(value, (int, float)):
            warnings.append(f"{name}: missing or invalid 'accuracy'; treated as 0.0")
            value = 0.0
        accuracy.append(value)

    macro: dict[str, list[float]] = {}
    for metric in ("precision", "recall", "f1"):
        row = []
        for name, result in zip(systems, results):
            macro_block = result.get("macro")
            value = macro_block.get(metric) if isinstance(macro_block, dict) else None
            if value is None:
                warnings.append(f"{name}: missing macro.{metric}; treated as 0.0")
                value = 0.0
            row.append(value)
        macro[metric] = row

    all_labels: set[str] = set()
    for result in results:
        label_block = result.get("labels")
        if isinstance(label_block, dict):
            all_labels.update(label_block)

    labels: dict[str, list[float | None]] = {}
    for label in sorted(all_labels):
        row = []
        for name, result in zip(systems, results):
            label_block = result.get("labels")
            entry = label_block.get(label) if isinstance(label_block, dict) else None
            if entry is None:
                row.append(None)  # this system has no predictions/data for this label at all
                continue
            f1 = entry.get("f1") if isinstance(entry, dict) else None
            if f1 is None:
                warnings.append(f"{name}: label {label!r} missing 'f1'; shown as n/a")
            row.append(f1)
        labels[label] = row

    return ComparisonResult(systems=systems, accuracy=accuracy, macro=macro, labels=labels, warnings=warnings)
