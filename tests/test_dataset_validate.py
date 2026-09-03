import os

from tokenleak.dataset.io import write_jsonl
from tokenleak.dataset.validate import validate_dataset

FIXTURES = os.path.join(os.path.dirname(__file__), "fixtures", "datasets")


def _path(name):
    return os.path.join(FIXTURES, name)


def test_valid_dataset_has_no_errors():
    result = validate_dataset(_path("verified.jsonl"))
    assert result.invalid == 0
    assert result.errors == []
    assert result.ok is True


def test_invalid_fixture_reports_every_problem():
    result = validate_dataset(_path("invalid.jsonl"))
    assert result.total == 8
    assert result.valid == 1
    assert result.invalid == 7
    assert result.ok is False

    messages = [m for _, m in result.errors]
    assert any("invalid JSON" in m for m in messages)
    assert any("missing verified_label" in m for m in messages)
    assert any("unsupported candidate_label" in m for m in messages)
    assert any("estimated_wasted_tokens" in m for m in messages)
    assert any("estimated_wasted_cost" in m for m in messages)
    assert any("invalid review_status" in m for m in messages)
    assert any("session_id" in m for m in messages)


def test_malformed_json_line_reports_line_number(tmp_path):
    path = tmp_path / "bad.jsonl"
    path.write_text('{"a": 1}\n{not json\n')
    result = validate_dataset(str(path))
    assert any(line_no == 2 for line_no, _ in result.errors)


def test_missing_verified_label_when_human_verified(tmp_path):
    path = tmp_path / "d.jsonl"
    record = {
        "schema_version": "1.0",
        "source": "claude_code",
        "session_id": "s1",
        "window_id": "s1:a",
        "candidate_label": "retry_storm",
        "severity": "high",
        "estimated_wasted_tokens": 10,
        "estimated_wasted_cost": 0.0,
        "human_verified": True,
        "verified_label": None,
    }
    write_jsonl([record], str(path))
    result = validate_dataset(str(path))
    assert result.invalid == 1
    assert any("missing verified_label" in m for _, m in result.errors)


def test_negative_costs_and_tokens_rejected(tmp_path):
    path = tmp_path / "d.jsonl"
    record = {
        "schema_version": "1.0",
        "source": "claude_code",
        "session_id": "s1",
        "window_id": "s1:a",
        "candidate_label": "retry_storm",
        "severity": "high",
        "estimated_wasted_tokens": -1,
        "estimated_wasted_cost": -0.01,
        "human_verified": False,
    }
    write_jsonl([record], str(path))
    result = validate_dataset(str(path))
    messages = [m for _, m in result.errors]
    assert any("estimated_wasted_tokens" in m for m in messages)
    assert any("estimated_wasted_cost" in m for m in messages)


def test_rejected_records_excluded_from_benchmark_ready():
    result = validate_dataset(_path("verified.jsonl"))
    # verified.jsonl has one rejected record and one unreviewed record among
    # 16 total; neither should count toward benchmark_ready.
    assert result.benchmark_ready == 14
    assert result.human_verified == 14


def test_unsupported_schema_version_rejected(tmp_path):
    path = tmp_path / "d.jsonl"
    record = {
        "schema_version": "99.0",
        "source": "claude_code",
        "session_id": "s1",
        "window_id": "s1:a",
        "candidate_label": "retry_storm",
        "severity": "high",
        "estimated_wasted_tokens": 1,
        "estimated_wasted_cost": 0.0,
        "human_verified": False,
    }
    write_jsonl([record], str(path))
    result = validate_dataset(str(path))
    assert any("unsupported schema_version" in m for _, m in result.errors)
