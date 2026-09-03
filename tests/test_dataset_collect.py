import os

from tokenleak.dataset.collect import collect_claude_dataset, compute_record_id, discover_jsonl_files
from tokenleak.dataset.io import load_jsonl_strict

FIXTURES = os.path.join(os.path.dirname(__file__), "fixtures", "claude_projects")


def test_recursively_discovers_claude_jsonl_files():
    files = discover_jsonl_files(FIXTURES)
    names = {os.path.relpath(f, FIXTURES) for f in files}
    assert os.path.join("proj_a", "session1.jsonl") in names
    assert os.path.join("proj_a", "session2.jsonl") in names
    assert os.path.join("proj_b", "sub", "session3.jsonl") in names  # nested dir


def test_collection_produces_expected_stats(tmp_path):
    output = tmp_path / "candidates.jsonl"
    result = collect_claude_dataset(FIXTURES, str(output))

    assert result.files_discovered == 5
    assert result.files_parsed == 4  # the binary-garbage file fails to open
    assert result.files_skipped == 1
    assert result.sessions == 3
    assert result.new_records == result.candidate_findings
    assert result.duplicates_skipped == 0
    assert output.exists()


def test_malformed_file_reported_not_crashing(tmp_path):
    output = tmp_path / "candidates.jsonl"
    result = collect_claude_dataset(FIXTURES, str(output))
    assert any("not_a_transcript.jsonl" in w for w in result.warnings)


def test_empty_file_is_parsed_not_skipped(tmp_path):
    # empty.jsonl should open fine and just produce zero events -- not a
    # "skipped" file (that's reserved for files that can't be read at all).
    output = tmp_path / "candidates.jsonl"
    result = collect_claude_dataset(FIXTURES, str(output))
    assert result.files_skipped == 1  # only the binary-garbage file


def test_rerunning_collection_produces_zero_new_duplicates(tmp_path):
    output = tmp_path / "candidates.jsonl"
    first = collect_claude_dataset(FIXTURES, str(output))
    second = collect_claude_dataset(FIXTURES, str(output))

    assert first.new_records > 0
    assert second.new_records == 0
    assert second.duplicates_skipped == first.new_records
    assert second.existing_records == first.new_records

    on_disk = load_jsonl_strict(str(output))
    assert len(on_disk) == first.new_records  # no duplicate lines were appended


def test_record_id_is_stable_and_deterministic():
    record = {
        "source": "claude_code",
        "session_id": "sess_1",
        "candidate_label": "retry_storm",
        "events": [{"index": 3}, {"index": 1}, {"index": 2}],
    }
    a = compute_record_id(record)
    b = compute_record_id(dict(record))
    assert a == b
    assert a.startswith("tl_")


def test_record_id_ignores_event_order():
    record_a = {"source": "s", "session_id": "1", "candidate_label": "retry_storm", "events": [{"index": 1}, {"index": 2}]}
    record_b = {"source": "s", "session_id": "1", "candidate_label": "retry_storm", "events": [{"index": 2}, {"index": 1}]}
    assert compute_record_id(record_a) == compute_record_id(record_b)


def test_record_id_changes_with_different_label():
    base = {"source": "s", "session_id": "1", "events": [{"index": 1}]}
    a = compute_record_id({**base, "candidate_label": "retry_storm"})
    b = compute_record_id({**base, "candidate_label": "context_bloat"})
    assert a != b


def test_record_id_ignores_fields_outside_its_basis():
    # The identity is purely source/session/window-indices/label -- adding
    # unrelated fields (a window_id, a local file's timestamp, etc.) must
    # not change it, since re-exporting the same session from a different
    # machine or at a different time should still be recognized as the
    # same record.
    base = {"source": "claude_code", "session_id": "s1", "candidate_label": "retry_storm", "events": [{"index": 1}]}
    decorated = {**base, "window_id": "s1:retry_storm:1", "timestamp": "2026-01-01T00:00:00Z", "severity": "high"}
    assert compute_record_id(base) == compute_record_id(decorated)


def test_redact_option_applied(tmp_path):
    output = tmp_path / "candidates.jsonl"
    collect_claude_dataset(FIXTURES, str(output), redact=True)
    records = load_jsonl_strict(str(output))
    assert records
    assert all(r["redacted"] is True for r in records)


def test_no_content_option_strips_text_and_target(tmp_path):
    output = tmp_path / "candidates.jsonl"
    collect_claude_dataset(FIXTURES, str(output), no_content=True)
    records = load_jsonl_strict(str(output))
    assert records
    for record in records:
        for event in record["events"]:
            assert event.get("content") is None
            assert event.get("tool_target") is None


def test_no_content_reports_content_mode(tmp_path):
    output = tmp_path / "candidates.jsonl"
    result = collect_claude_dataset(FIXTURES, str(output), no_content=True)
    assert result.content_mode == "no_content"


def test_redact_without_no_content_reports_redacted_mode(tmp_path):
    output = tmp_path / "candidates.jsonl"
    result = collect_claude_dataset(FIXTURES, str(output), redact=True)
    assert result.content_mode == "redacted"


def test_raw_mode_by_default(tmp_path):
    output = tmp_path / "candidates.jsonl"
    result = collect_claude_dataset(FIXTURES, str(output))
    assert result.content_mode == "raw"


def test_label_counts_reported(tmp_path):
    output = tmp_path / "candidates.jsonl"
    result = collect_claude_dataset(FIXTURES, str(output))
    assert sum(result.label_counts.values()) == result.candidate_findings
    assert "retry_storm" in result.label_counts
    assert "duplicate_tool_call" in result.label_counts
    assert "context_bloat" in result.label_counts
