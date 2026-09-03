import json
import os

from tokenleak.dataset.io import load_jsonl_strict
from tokenleak.dataset.training import (
    TASK_NAME,
    TRAINING_SCHEMA_VERSION,
    build_messages_record,
    build_training_record,
    prepare_training_records,
)

FIXTURES = os.path.join(os.path.dirname(__file__), "fixtures", "datasets")

_LEAKY_KEYS = ("candidate_label", "verified_label", "human_verified", "review_status", "evidence", "recommendation")


def _load(name):
    return load_jsonl_strict(os.path.join(FIXTURES, name))


def test_only_human_verified_examples_included():
    records = _load("verified.jsonl")
    training = prepare_training_records(records)
    # verified.jsonl has 16 total, 14 benchmark-ready (1 rejected, 1 unreviewed)
    assert len(training) == 14


def test_rejected_and_unreviewed_excluded():
    records = _load("verified.jsonl")
    training = prepare_training_records(records)
    excluded_sessions = {r["session_id"] for r in records if r.get("review_status") in ("rejected", "unreviewed")}
    assert excluded_sessions  # sanity: fixture actually has excluded sessions
    # canonical format doesn't carry session_id at all (see leakage test), so
    # the exclusion is verified indirectly: fewer training examples than
    # input records, by exactly the excluded count.
    assert len(training) == len(records) - len(excluded_sessions)


def test_no_label_leakage_in_canonical_format():
    records = _load("verified.jsonl")
    training = prepare_training_records(records, fmt="canonical")
    for example in training:
        serialized = json.dumps(example["input"])
        for key in _LEAKY_KEYS:
            assert key not in serialized


def test_no_label_leakage_in_messages_format():
    records = _load("verified.jsonl")
    training = prepare_training_records(records, fmt="messages")
    for example in training:
        user_message = next(m["content"] for m in example["messages"] if m["role"] == "user")
        for key in _LEAKY_KEYS:
            assert key not in user_message


def test_target_label_matches_verified_label_not_candidate_label():
    record = {
        "session_id": "s1",
        "window_id": "s1:retry_storm:1",
        "source": "claude_code",
        "events": [],
        "features": {},
        "candidate_label": "retry_storm",
        "verified_label": "context_bloat",  # human corrected it
        "severity": "high",
        "human_verified": True,
        "review_status": "changed",
    }
    example = build_training_record(record)
    assert example["target"]["label"] == "context_bloat"
    assert example["target"]["label"] != record["candidate_label"]


def test_target_never_uses_candidate_label_field():
    record = {
        "session_id": "s1",
        "window_id": "s1:x:1",
        "source": "claude_code",
        "events": [],
        "features": {},
        "candidate_label": "runaway_loop",
        "verified_label": "normal",
        "severity": "medium",
        "human_verified": True,
        "review_status": "normal",
    }
    example = build_training_record(record)
    assert example["target"]["label"] == "normal"


def test_canonical_record_schema():
    record = {
        "session_id": "s1",
        "window_id": "s1:retry_storm:1",
        "source": "claude_code",
        "events": [{"event_type": "tool_call", "tool_name": "Bash"}],
        "features": {"error_count": 1},
        "candidate_label": "retry_storm",
        "verified_label": "retry_storm",
        "severity": "high",
        "human_verified": True,
        "review_status": "accepted",
    }
    example = build_training_record(record)
    assert example["schema_version"] == TRAINING_SCHEMA_VERSION
    assert example["task"] == TASK_NAME
    assert set(example) == {"schema_version", "task", "input", "target"}
    assert set(example["input"]) == {"source", "events", "features"}
    assert set(example["target"]) == {"label", "severity"}


def test_messages_record_schema():
    record = {
        "session_id": "s1",
        "window_id": "s1:retry_storm:1",
        "source": "claude_code",
        "events": [],
        "features": {},
        "candidate_label": "retry_storm",
        "verified_label": "retry_storm",
        "severity": "high",
        "human_verified": True,
        "review_status": "accepted",
    }
    example = build_messages_record(record)
    roles = [m["role"] for m in example["messages"]]
    assert roles == ["system", "user", "assistant"]
    assistant_payload = json.loads(example["messages"][-1]["content"])
    assert assistant_payload == {"label": "retry_storm"}


def test_deterministic_export():
    records = _load("verified.jsonl")
    a = prepare_training_records(records)
    b = prepare_training_records(records)
    assert a == b


def test_prepare_training_rejects_unsupported_format():
    import pytest

    with pytest.raises(ValueError):
        prepare_training_records([], fmt="yaml")


def test_training_ready_fixture_produces_expected_count():
    records = _load("training_ready.jsonl")
    training = prepare_training_records(records)
    assert len(training) == 3
    labels = {example["target"]["label"] for example in training}
    assert labels == {"retry_storm", "duplicate_tool_call", "normal"}
