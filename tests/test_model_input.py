import json
import os

import pytest

from tokenleak.dataset.io import load_jsonl_strict
from tokenleak.models.prompts import build_model_input, build_prompt

FIXTURES = os.path.join(os.path.dirname(__file__), "fixtures", "datasets")

_LEAKY_FIELDS = ("candidate_label", "verified_label", "review_status", "human_verified", "evidence", "recommendation")
_LABEL_WORDS = (
    "retry_storm",
    "duplicate_tool_call",
    "context_bloat",
    "runaway_loop",
    "excessive_output",
)


def _record(**overrides):
    record = {
        "schema_version": "1.0",
        "source": "claude_code",
        "session_id": "sess_1",
        "window_id": "sess_1:retry_storm:6",
        "events": [
            {
                "index": 6,
                "session_id": "sess_1",
                "event_type": "tool_call",
                "role": "assistant",
                "model": "claude-opus-4-8",
                "tool_name": "Bash",
                "tool_target": "pytest",
                "tool_use_id": "t1",
                "input_tokens": 100,
                "output_tokens": 10,
                "content": "FAILED",
                "content_length": 6,
                "error": True,
                "metadata": {"cache_read_input_tokens": 0},
            }
        ],
        "features": {"tool_call_count": 4, "error_count": 4},
        "candidate_label": "retry_storm",
        "severity": "high",
        "confidence": 1.0,
        "evidence": {"summary": "Same failing Bash call repeated 4 times"},
        "estimated_wasted_tokens": 310,
        "estimated_wasted_cost": 0.00775,
        "recommendation": "Cap identical retries.",
        "human_verified": True,
        "verified_label": "retry_storm",
        "review_status": "accepted",
        "reviewed_at": "2026-06-05T00:00:00Z",
        "review_method": "human_cli",
    }
    record.update(overrides)
    return record


def test_model_input_excludes_all_label_fields():
    model_input = build_model_input(_record())
    prompt_dict = model_input.to_prompt_dict()
    serialized = json.dumps(prompt_dict)
    for field in _LEAKY_FIELDS:
        assert field not in serialized, f"{field} leaked into model input"


def test_model_input_events_do_not_carry_label_fields():
    record = _record()
    model_input = build_model_input(record)
    for event in model_input.events:
        assert "candidate_label" not in event
        assert "verified_label" not in event


def test_rendered_prompt_never_contains_window_id_or_label_words():
    record = _record()
    model_input = build_model_input(record)
    system_prompt, user_prompt = build_prompt(model_input)

    # window_id embeds candidate_label in its own string
    # ("sess_1:retry_storm:6") — this is the sneaky leak path.
    assert record["window_id"] not in user_prompt
    assert record["session_id"] not in user_prompt

    # The label taxonomy itself is described in the SYSTEM prompt (the
    # model must be told what the options are) — that's fine and expected.
    # But the USER prompt (the actual rendered example, built from this
    # record's raw event data) must not mention any label word, since
    # nothing in this fixture's events/features organically contains one.
    for label in _LABEL_WORDS:
        assert label not in user_prompt, f"{label!r} leaked into the user prompt"


def test_rendered_prompt_excludes_evidence_and_recommendation_text():
    record = _record()
    model_input = build_model_input(record)
    _, user_prompt = build_prompt(model_input)
    assert "Cap identical retries" not in user_prompt
    assert "Same failing Bash call repeated" not in user_prompt


def test_compact_representation_is_deterministic():
    record = _record()
    a = build_prompt(build_model_input(record))
    b = build_prompt(build_model_input(record))
    assert a == b


def test_model_input_handles_missing_events_and_features_gracefully():
    record = _record(events=[], features={})
    model_input = build_model_input(record)
    assert model_input.events == []
    assert model_input.features == {}
    # must not raise building the prompt either
    build_prompt(model_input)


def test_malformed_dataset_record_missing_required_fields_raises_or_handles():
    # A record missing "source" entirely should not crash — build_model_input
    # only reads optional-with-default fields.
    minimal = {"events": [], "features": {}}
    model_input = build_model_input(minimal)
    assert model_input.source == "unknown"


def test_unsupported_prompt_version_rejected():
    model_input = build_model_input(_record())
    with pytest.raises(ValueError):
        build_prompt(model_input, version="v99")


def test_real_fixture_records_never_leak_labels():
    records = load_jsonl_strict(os.path.join(FIXTURES, "verified.jsonl"))
    for record in records:
        model_input = build_model_input(record)
        _, user_prompt = build_prompt(model_input)
        if record.get("window_id"):
            assert record["window_id"] not in user_prompt
        if record.get("candidate_label"):
            assert record["candidate_label"] not in user_prompt
        if record.get("verified_label"):
            assert record["verified_label"] not in user_prompt
        evidence_summary = (record.get("evidence") or {}).get("summary")
        if evidence_summary:
            assert evidence_summary not in user_prompt
        if record.get("recommendation"):
            assert record["recommendation"] not in user_prompt
