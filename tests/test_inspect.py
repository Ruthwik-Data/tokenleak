import json
import os

from tokenleak.features.traces import compute_trace_features
from tokenleak.inspect.engine import inspect_trace
from tokenleak.traces.claude import parse_claude_jsonl
from tokenleak.traces.models import TraceEvent

FIXTURES = os.path.join(os.path.dirname(__file__), "fixtures", "traces")

_counter = {"i": 1000}


def _next_index():
    _counter["i"] += 1
    return _counter["i"]


def _msg(t, role, model=None, input_tokens=0, output_tokens=0, content=None):
    return TraceEvent(
        index=_next_index(),
        timestamp=f"2026-06-01T00:00:{t:02d}Z",
        session_id="s1",
        event_type="message",
        role=role,
        model=model,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        content=content,
    )


def _tool_call(t, use_id, name, tool_input):
    return TraceEvent(
        index=_next_index(),
        timestamp=f"2026-06-01T00:00:{t:02d}Z",
        session_id="s1",
        event_type="tool_call",
        role="assistant",
        tool_name=name,
        tool_target=next((v for v in tool_input.values() if isinstance(v, str)), None),
        tool_use_id=use_id,
    )


def _tool_result(t, use_id, content, error=False):
    return TraceEvent(
        index=_next_index(),
        timestamp=f"2026-06-01T00:00:{t:02d}Z",
        session_id="s1",
        event_type="tool_result",
        role="user",
        tool_use_id=use_id,
        content=content,
        content_length=len(content) if content else 0,
        error=error,
    )


def _inspect(name, pricing):
    events, _ = parse_claude_jsonl(os.path.join(FIXTURES, name))
    return events, inspect_trace(events, pricing)


def test_normal_session_has_no_findings(pricing):
    _, result = _inspect("normal.jsonl", pricing)
    assert result.findings == []


def test_retry_storm_detected(pricing):
    _, result = _inspect("retry_storm.jsonl", pricing)
    types = [f.type for f in result.findings]
    assert "retry_storm" in types
    finding = next(f for f in result.findings if f.type == "retry_storm")
    assert finding.evidence["repeat_count"] == 4
    assert finding.evidence["tool_name"] == "Bash"
    assert finding.estimated_avoidable_tokens > 0
    # A known model drove the retries, so a real dollar cost should be attached.
    assert finding.evidence["cost_available"] is True
    assert finding.estimated_avoidable_cost > 0


def test_normal_retries_not_over_flagged(pricing):
    # One failed call followed by one successful retry is normal agent
    # behavior, not a "storm" — must not be flagged.
    events = [
        _msg(0, "user", content="run the tests"),
        _tool_call(1, "b1", "Bash", {"command": "pytest"}),
        _tool_result(2, "b1", "FAILED", error=True),
        _msg(3, "assistant", model="claude-opus-4-8", input_tokens=500, output_tokens=50),
        _tool_call(4, "b2", "Bash", {"command": "pytest -x"}),
        _tool_result(5, "b2", "PASSED", error=False),
    ]
    result = inspect_trace(events, pricing)
    assert not any(f.type == "retry_storm" for f in result.findings)


def test_duplicate_tool_call_detected(pricing):
    _, result = _inspect("duplicate_reads.jsonl", pricing)
    finding = next(f for f in result.findings if f.type == "duplicate_tool_call")
    assert finding.evidence["target"] == "src/api.py"
    assert finding.evidence["repeat_count"] == 5
    assert finding.estimated_avoidable_tokens > 0
    # Duplicate tool calls only ever report an approximate token estimate,
    # never a fabricated dollar cost.
    assert finding.evidence["cost_available"] is False
    assert finding.estimated_avoidable_cost == 0.0


def test_duplicate_tool_call_cleared_by_intervening_edit(pricing):
    events = [
        _msg(0, "user", content="look at config.py"),
        _tool_call(1, "r1", "Read", {"file_path": "config.py"}),
        _tool_result(2, "r1", "original content"),
        _tool_call(3, "e1", "Edit", {"file_path": "config.py", "old_string": "a", "new_string": "b"}),
        _tool_result(4, "e1", "applied"),
        _tool_call(5, "r2", "Read", {"file_path": "config.py"}),
        _tool_result(6, "r2", "updated content"),
    ]
    result = inspect_trace(events, pricing)
    assert not any(f.type == "duplicate_tool_call" for f in result.findings)


def test_runaway_loop_detected(pricing):
    _, result = _inspect("runaway_loop.jsonl", pricing)
    finding = next(f for f in result.findings if f.type == "runaway_loop")
    assert finding.evidence["repeats"] == 3
    assert finding.evidence["pattern"] == ["Read", "Edit", "Bash"]


def test_context_growth_detected(pricing):
    _, result = _inspect("context_bloat.jsonl", pricing)
    types = [f.type for f in result.findings]
    assert types == ["context_bloat"]
    finding = result.findings[0]
    assert finding.evidence["growth_pct"] > 50
    assert finding.estimated_avoidable_tokens > 0


def test_excessive_output_detected(pricing):
    _, result = _inspect("excessive_output.jsonl", pricing)
    finding = next(f for f in result.findings if f.type == "excessive_output")
    assert finding.evidence["affected_responses"] == 1
    assert finding.estimated_avoidable_tokens > 0


def test_no_fabricated_cost_for_unknown_model(pricing):
    events = [
        _msg(0, "user", content="go"),
        _msg(1, "assistant", model="some-unreleased-model", input_tokens=1000, output_tokens=100),
        _msg(2, "assistant", model="some-unreleased-model", input_tokens=1300, output_tokens=100),
        _msg(3, "assistant", model="some-unreleased-model", input_tokens=1700, output_tokens=100),
        _msg(4, "assistant", model="some-unreleased-model", input_tokens=2200, output_tokens=100),
        _msg(5, "assistant", model="some-unreleased-model", input_tokens=3000, output_tokens=100),
    ]
    result = inspect_trace(events, pricing)
    finding = next(f for f in result.findings if f.type == "context_bloat")
    assert finding.evidence["cost_available"] is False
    assert finding.estimated_avoidable_cost == 0.0
    assert finding.estimated_avoidable_tokens > 0
    assert any("not in the pricing table" in n for n in result.notes)


def test_features_layer_computes_expected_shape(pricing):
    events, _ = parse_claude_jsonl(os.path.join(FIXTURES, "retry_storm.jsonl"))
    features = compute_trace_features(events)
    assert features["tool_call_count"] == 4
    assert features["error_count"] == 4
    assert features["error_rate"] == 1.0
    assert "Bash" in features["tool_frequency"]
    assert features["tool_diversity"] == 1


def test_json_output_is_serializable(pricing):
    _, result = _inspect("runaway_loop.jsonl", pricing)
    json.dumps(result.to_dict())  # must not raise
