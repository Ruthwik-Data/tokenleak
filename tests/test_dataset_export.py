import json
import os

from tokenleak.inspect.dataset import SCHEMA_VERSION, build_dataset_records, write_dataset_jsonl
from tokenleak.inspect.engine import inspect_trace
from tokenleak.traces.claude import parse_claude_jsonl

FIXTURES = os.path.join(os.path.dirname(__file__), "fixtures", "traces")


def _events_and_result(name, pricing):
    events, _ = parse_claude_jsonl(os.path.join(FIXTURES, name))
    return events, inspect_trace(events, pricing)


def test_writes_valid_jsonl(tmp_path, pricing):
    events, result = _events_and_result("retry_storm.jsonl", pricing)
    records = build_dataset_records(events, result)
    out = tmp_path / "candidates.jsonl"
    write_dataset_jsonl(records, str(out))

    lines = out.read_text().splitlines()
    assert len(lines) == len(records)
    for line in lines:
        json.loads(line)  # each line must be independently valid JSON


def test_schema_version_present(tmp_path, pricing):
    events, result = _events_and_result("retry_storm.jsonl", pricing)
    records = build_dataset_records(events, result)
    assert records
    assert all(r["schema_version"] == SCHEMA_VERSION for r in records)


def test_human_verified_defaults_false(tmp_path, pricing):
    events, result = _events_and_result("retry_storm.jsonl", pricing)
    records = build_dataset_records(events, result)
    assert all(r["human_verified"] is False for r in records)


def test_exported_label_matches_generated_finding(pricing):
    events, result = _events_and_result("duplicate_reads.jsonl", pricing)
    records = build_dataset_records(events, result)
    finding_types = {f.type for f in result.findings}
    record_labels = {r["candidate_label"] for r in records}
    assert record_labels == finding_types
    for record, finding in zip(records, result.findings):
        assert record["candidate_label"] == finding.type
        assert record["severity"] == finding.severity
        assert record["estimated_wasted_tokens"] == finding.estimated_avoidable_tokens


def test_no_findings_exports_no_records(pricing):
    events, result = _events_and_result("normal.jsonl", pricing)
    records = build_dataset_records(events, result)
    assert records == []


def test_redaction_blanks_content(pricing):
    events, result = _events_and_result("duplicate_reads.jsonl", pricing)
    unredacted = build_dataset_records(events, result, redact=False)
    redacted = build_dataset_records(events, result, redact=True)

    assert any(e["content"] for r in unredacted for e in r["events"] if e["content"])
    assert all(e["content"] != "" or e["content"] is None for r in redacted for e in r["events"])
    redacted_contents = [e["content"] for r in redacted for e in r["events"] if e["content"] is not None]
    assert all(c == "[REDACTED]" for c in redacted_contents)
    assert all(r["redacted"] is True for r in redacted)
    assert all(r["redacted"] is False for r in unredacted)


def test_redaction_strips_absolute_local_path_from_target(pricing):
    events, result = _events_and_result("duplicate_reads.jsonl", pricing)
    redacted = build_dataset_records(events, result, redact=True)
    targets = [e["tool_target"] for r in redacted for e in r["events"] if e.get("tool_target")]
    assert targets
    assert all(t.startswith("[REDACTED_PATH]/") for t in targets)
    assert all("src/" not in t for t in targets)


def test_write_dataset_jsonl_appends_across_calls(tmp_path, pricing):
    events, result = _events_and_result("retry_storm.jsonl", pricing)
    records = build_dataset_records(events, result)
    out = tmp_path / "candidates.jsonl"

    write_dataset_jsonl(records, str(out))
    first_count = len(out.read_text().splitlines())
    write_dataset_jsonl(records, str(out))
    second_count = len(out.read_text().splitlines())

    assert second_count == first_count * 2


def test_events_window_reproduces_finding_record_indices(pricing):
    events, result = _events_and_result("runaway_loop.jsonl", pricing)
    records = build_dataset_records(events, result)
    by_label = {r["candidate_label"]: r for r in records}
    finding = next(f for f in result.findings if f.type == "runaway_loop")
    record = by_label["runaway_loop"]
    exported_indices = {e["index"] for e in record["events"]}
    assert exported_indices == set(finding.record_indices)
