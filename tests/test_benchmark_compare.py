import json
import os

import pytest

from tokenleak.benchmark.compare import compare_benchmarks

FIXTURES = os.path.join(os.path.dirname(__file__), "fixtures", "benchmarks")


def _load(name):
    with open(os.path.join(FIXTURES, name)) as f:
        return json.load(f)


def test_compares_two_benchmark_files():
    rules = _load("rules.json")
    base_model = _load("base_model.json")
    comparison = compare_benchmarks([rules, base_model])

    assert comparison.systems == ["deterministic_tokenleak", "base_local_model:gemma3:4b"]
    assert comparison.accuracy == [rules["accuracy"], base_model["accuracy"]]
    assert comparison.macro["f1"] == [rules["macro"]["f1"], base_model["macro"]["f1"]]


def test_missing_label_in_one_system_shown_as_none():
    rules = _load("rules.json")
    base_model = _load("base_model.json")
    comparison = compare_benchmarks([rules, base_model])
    # base_model.json deliberately omits "excessive_output"
    assert comparison.labels["excessive_output"] == [rules["labels"]["excessive_output"]["f1"], None]


def test_all_labels_from_both_systems_present():
    rules = _load("rules.json")
    base_model = _load("base_model.json")
    comparison = compare_benchmarks([rules, base_model])
    expected_labels = set(rules["labels"]) | set(base_model["labels"])
    assert set(comparison.labels) == expected_labels


def test_needs_at_least_two_results():
    rules = _load("rules.json")
    with pytest.raises(ValueError):
        compare_benchmarks([rules])


def test_malformed_result_missing_fields_handled_with_warning():
    rules = _load("rules.json")
    broken = {"system": {"name": "broken_system"}}  # missing accuracy/macro/labels entirely
    comparison = compare_benchmarks([rules, broken])
    assert comparison.accuracy[1] == 0.0
    assert comparison.macro["f1"][1] == 0.0
    assert any("broken_system" in w for w in comparison.warnings)


def test_three_way_comparison_works_without_redesign():
    rules = _load("rules.json")
    base_model = _load("base_model.json")
    finetuned = dict(base_model)
    finetuned["system"] = {"name": "tokenleak_finetuned", "model": "tokenleak-ft-v1", "prompt_version": "v1"}
    finetuned["accuracy"] = 0.95

    comparison = compare_benchmarks([rules, base_model, finetuned])
    assert len(comparison.systems) == 3
    assert comparison.accuracy[2] == 0.95
    assert comparison.systems[2] == "tokenleak_finetuned:tokenleak-ft-v1"


def test_to_dict_is_json_serializable():
    rules = _load("rules.json")
    base_model = _load("base_model.json")
    comparison = compare_benchmarks([rules, base_model])
    json.dumps(comparison.to_dict())


def test_system_display_name_falls_back_when_missing():
    rules = _load("rules.json")
    no_system = {"accuracy": 0.5, "macro": {"precision": 0.5, "recall": 0.5, "f1": 0.5}, "labels": {}}
    comparison = compare_benchmarks([rules, no_system])
    assert comparison.systems[1] == "system_2"
