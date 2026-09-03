import os

import pytest

from tokenleak.dataset.io import load_jsonl_strict
from tokenleak.dataset.split import split_dataset, verify_no_leakage, write_splits

FIXTURES = os.path.join(os.path.dirname(__file__), "fixtures", "datasets")


def _load(name):
    return load_jsonl_strict(os.path.join(FIXTURES, name))


def _make_records(session_specs):
    """session_specs: {session_id: n_records}, all benchmark-ready."""
    records = []
    for session_id, n in session_specs.items():
        for i in range(n):
            records.append(
                {
                    "schema_version": "1.0",
                    "source": "claude_code",
                    "session_id": session_id,
                    "window_id": f"{session_id}:w{i}",
                    "candidate_label": "retry_storm",
                    "severity": "high",
                    "estimated_wasted_tokens": 1,
                    "estimated_wasted_cost": 0.0,
                    "human_verified": True,
                    "verified_label": "retry_storm",
                    "review_status": "accepted",
                }
            )
    return records


def test_deterministic_with_same_seed():
    records = _load("verified.jsonl")
    a = split_dataset(records, seed=42)
    b = split_dataset(records, seed=42)
    assert a.session_ids() == b.session_ids()
    assert [r["window_id"] for r in a.train] == [r["window_id"] for r in b.train]
    assert [r["window_id"] for r in a.validation] == [r["window_id"] for r in b.validation]
    assert [r["window_id"] for r in a.test] == [r["window_id"] for r in b.test]


def test_different_seed_can_change_assignment():
    records = _make_records({f"s{i}": 2 for i in range(20)})
    a = split_dataset(records, seed=1)
    b = split_dataset(records, seed=2)
    assert a.session_ids() != b.session_ids()


def test_no_session_leakage_across_splits():
    records = _load("verified.jsonl")
    result = split_dataset(records, seed=42)
    ids = result.session_ids()
    assert ids["train"] & ids["validation"] == set()
    assert ids["train"] & ids["test"] == set()
    assert ids["validation"] & ids["test"] == set()


def test_verify_no_leakage_raises_on_synthetic_overlap():
    from tokenleak.dataset.split import SplitResult

    bad = SplitResult(
        train=[{"session_id": "s1"}],
        validation=[{"session_id": "s1"}],
        test=[],
        excluded_count=0,
    )
    with pytest.raises(AssertionError):
        verify_no_leakage(bad)


def test_only_benchmark_ready_records_included():
    records = _load("verified.jsonl")
    result = split_dataset(records, seed=42)
    total_in_splits = len(result.train) + len(result.validation) + len(result.test)
    assert total_in_splits == 14  # 16 total minus 1 rejected minus 1 unreviewed
    assert result.excluded_count == 2


def test_rejected_records_never_appear_in_any_split():
    records = _load("verified.jsonl")
    result = split_dataset(records, seed=42)
    all_records = result.train + result.validation + result.test
    assert all(r["session_id"] != "sess_9" for r in all_records)  # sess_9 is rejected
    assert all(r["session_id"] != "sess_10" for r in all_records)  # sess_10 is unreviewed


def test_split_ratios_reasonable_on_larger_dataset():
    records = _make_records({f"s{i}": 3 for i in range(30)})  # 30 sessions, 90 records
    result = split_dataset(records, seed=42)
    total = len(result.train) + len(result.validation) + len(result.test)
    assert total == 90
    # 70/15/15 of 30 sessions => 21/4.5(round 4 or 5)/4.5 sessions, records
    # proportional since every session has the same record count here.
    train_frac = len(result.train) / total
    assert 0.6 <= train_frac <= 0.8


def test_custom_ratios_respected():
    records = _make_records({f"s{i}": 1 for i in range(10)})
    result = split_dataset(records, train=0.5, validation=0.3, test=0.2, seed=42)
    ids = result.session_ids()
    assert len(ids["train"]) == 5
    assert len(ids["validation"]) == 3
    assert len(ids["test"]) == 2


def test_ratios_must_sum_to_one():
    records = _make_records({"s1": 1})
    with pytest.raises(ValueError):
        split_dataset(records, train=0.5, validation=0.3, test=0.3)


def test_tiny_dataset_single_session_goes_to_train_with_warning():
    records = _make_records({"only_session": 4})
    result = split_dataset(records, seed=42)
    assert len(result.train) == 4
    assert result.validation == []
    assert result.test == []
    assert any("validation" in w for w in result.warnings)
    assert any("test" in w for w in result.warnings)


def test_tiny_dataset_never_splits_one_session_across_sets():
    records = _make_records({"only_session": 6})
    result = split_dataset(records, train=0.34, validation=0.33, test=0.33, seed=1)
    ids = result.session_ids()
    non_empty = [name for name, s in ids.items() if s]
    assert len(non_empty) == 1  # the single session landed entirely in one split


def test_empty_dataset_produces_empty_splits_no_crash():
    result = split_dataset([], seed=42)
    assert result.train == []
    assert result.validation == []
    assert result.test == []
    assert result.warnings == []  # nothing to warn about with 0 sessions


def test_write_splits_creates_three_files(tmp_path):
    records = _load("verified.jsonl")
    result = split_dataset(records, seed=42)
    paths = write_splits(result, str(tmp_path))
    assert set(paths) == {"train", "validation", "test"}
    for name, path in paths.items():
        assert os.path.exists(path)
        loaded = load_jsonl_strict(path)
        assert len(loaded) == len(getattr(result, name))
