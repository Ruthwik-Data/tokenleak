import json
import os

from tokenleak.traces.claude import parse_claude_jsonl

FIXTURES = os.path.join(os.path.dirname(__file__), "fixtures", "traces")


def _path(name):
    return os.path.join(FIXTURES, name)


def test_valid_claude_jsonl_parses_messages_and_tool_calls():
    events, stats = parse_claude_jsonl(_path("normal.jsonl"))
    assert stats.skipped_lines == 0
    assert any(e.event_type == "message" and e.role == "assistant" for e in events)
    assert any(e.event_type == "tool_call" and e.tool_name == "Read" for e in events)
    assert any(e.event_type == "tool_result" for e in events)


def test_session_id_extracted():
    events, _ = parse_claude_jsonl(_path("normal.jsonl"))
    assert all(e.session_id == "abc123" for e in events)


def test_tool_call_target_extraction():
    events, _ = parse_claude_jsonl(_path("duplicate_reads.jsonl"))
    reads = [e for e in events if e.event_type == "tool_call" and e.tool_name == "Read"]
    assert len(reads) == 5
    assert all(e.tool_target == "src/api.py" for e in reads)


def test_tool_result_linked_by_tool_use_id():
    events, _ = parse_claude_jsonl(_path("retry_storm.jsonl"))
    calls = {e.tool_use_id: e for e in events if e.event_type == "tool_call"}
    results = {e.tool_use_id: e for e in events if e.event_type == "tool_result"}
    assert set(calls) == set(results)
    assert all(results[use_id].error for use_id in results)


def test_malformed_json_line_is_skipped_not_crashing(tmp_path):
    p = tmp_path / "bad.jsonl"
    p.write_text('{"type": "user", "sessionId": "s1", "message": {"role": "user", "content": "hi"}}\n{not json\n')
    events, stats = parse_claude_jsonl(str(p))
    assert stats.total_lines == 2
    assert stats.skipped_lines == 1
    assert len(events) == 1


def test_unknown_event_type_preserved_not_dropped(tmp_path):
    p = tmp_path / "u.jsonl"
    p.write_text(json.dumps({"type": "weird-future-type", "sessionId": "s1", "timestamp": "t"}) + "\n")
    events, stats = parse_claude_jsonl(str(p))
    assert len(events) == 1
    assert events[0].event_type == "unknown"
    assert events[0].metadata["raw_type"] == "weird-future-type"
    assert stats.unknown_event_types == {"weird-future-type": 1}


def test_missing_message_field_does_not_crash(tmp_path):
    p = tmp_path / "m.jsonl"
    p.write_text(json.dumps({"type": "assistant", "sessionId": "s1", "timestamp": "t"}) + "\n")
    events, stats = parse_claude_jsonl(str(p))
    assert len(events) == 1
    assert events[0].event_type == "unknown"
    assert stats.skipped_lines == 0  # not malformed JSON, just an unusual shape


def test_missing_usage_defaults_to_zero_tokens(tmp_path):
    p = tmp_path / "no_usage.jsonl"
    p.write_text(
        json.dumps(
            {
                "type": "assistant",
                "sessionId": "s1",
                "timestamp": "t",
                "message": {"role": "assistant", "content": "no usage field here"},
            }
        )
        + "\n"
    )
    events, _ = parse_claude_jsonl(str(p))
    msg = next(e for e in events if e.event_type == "message")
    assert msg.input_tokens == 0
    assert msg.output_tokens == 0


def test_missing_model_name_is_none(tmp_path):
    p = tmp_path / "no_model.jsonl"
    p.write_text(
        json.dumps(
            {
                "type": "assistant",
                "sessionId": "s1",
                "timestamp": "t",
                "message": {"role": "assistant", "usage": {"input_tokens": 10, "output_tokens": 5}, "content": "hi"},
            }
        )
        + "\n"
    )
    events, _ = parse_claude_jsonl(str(p))
    msg = next(e for e in events if e.event_type == "message")
    assert msg.model is None
    assert msg.input_tokens == 10


def test_full_malformed_fixture_does_not_crash():
    events, stats = parse_claude_jsonl(_path("malformed.jsonl"))
    assert stats.skipped_lines == 1
    assert stats.unknown_event_types.get("file-history-snapshot") == 1
    assert len(events) > 0


def test_blank_lines_ignored(tmp_path):
    p = tmp_path / "blank.jsonl"
    p.write_text("\n\n" + json.dumps({"type": "summary", "sessionId": "s1"}) + "\n\n")
    events, stats = parse_claude_jsonl(str(p))
    assert stats.total_lines == 1  # blank lines don't count
    assert events == []  # "summary" entries aren't conversational events


def test_content_length_preserved_beyond_truncation_preview(tmp_path):
    long_text = "x" * 1000
    p = tmp_path / "long.jsonl"
    p.write_text(
        json.dumps(
            {
                "type": "user",
                "sessionId": "s1",
                "timestamp": "t",
                "message": {"role": "user", "content": long_text},
            }
        )
        + "\n"
    )
    events, _ = parse_claude_jsonl(str(p))
    msg = events[0]
    assert msg.content_length == 1000
    assert len(msg.content) < 1000  # preview is truncated
