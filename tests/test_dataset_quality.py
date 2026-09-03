import os

from tokenleak.dataset.quality import compute_quality

FIXTURES = os.path.join(os.path.dirname(__file__), "fixtures", "datasets")


def _path(name):
    return os.path.join(FIXTURES, name)


def test_support_counts_correct_on_clean_dataset():
    report = compute_quality(_path("verified.jsonl"))
    assert report.label_support == {
        "context_bloat": 3,
        "duplicate_tool_call": 3,
        "excessive_output": 2,
        "normal": 2,
        "retry_storm": 3,
        "runaway_loop": 1,
    }
    assert report.verified_examples == 14
    assert report.sessions == 8


def test_low_support_warnings_present_for_small_dataset():
    report = compute_quality(_path("verified.jsonl"))
    assert any("runaway_loop" in w and "fewer than" in w for w in report.warnings)


def test_zero_support_label_warns_no_examples_yet():
    report = compute_quality(_path("training_ready.jsonl"))
    assert report.label_support["excessive_output"] == 0
    assert any("excessive_output has no verified examples yet" in w for w in report.warnings)


def test_duplicate_window_ids_detected():
    report = compute_quality(_path("quality_imbalanced.jsonl"))
    assert len(report.duplicate_window_ids) == 1
    assert any("duplicate window_id" in w for w in report.warnings)


def test_session_concentration_warning():
    report = compute_quality(_path("quality_imbalanced.jsonl"))
    assert any("session(s) contribute more than" in w for w in report.warnings)


def test_near_duplicate_groups_detected():
    report = compute_quality(_path("quality_imbalanced.jsonl"))
    assert report.near_duplicate_groups >= 1
    assert any("near-identical" in w for w in report.warnings)


def test_no_quality_score_field_exists():
    report = compute_quality(_path("verified.jsonl"))
    payload = report.to_dict()
    assert "quality_score" not in payload
    assert "score" not in payload


def test_missing_events_and_features_detected(tmp_path):
    import json

    path = tmp_path / "missing.jsonl"
    record = {
        "schema_version": "1.0",
        "source": "claude_code",
        "session_id": "s1",
        "window_id": "s1:retry_storm:1",
        "candidate_label": "retry_storm",
        "verified_label": "retry_storm",
        "severity": "high",
        "estimated_wasted_tokens": 1,
        "estimated_wasted_cost": 0.0,
        "human_verified": True,
        "review_status": "accepted",
        "events": [],
        "features": {},
    }
    path.write_text(json.dumps(record) + "\n")
    report = compute_quality(str(path))
    assert report.missing_event_windows == 1
    assert report.missing_features == 1


def test_malformed_line_reported_as_warning_not_crash(tmp_path):
    path = tmp_path / "bad.jsonl"
    path.write_text('{"session_id": "s1"}\n{not json\n')
    report = compute_quality(str(path))
    assert any("line 2" in w for w in report.warnings)


def test_empty_dataset_no_crash(tmp_path):
    path = tmp_path / "empty.jsonl"
    path.write_text("")
    report = compute_quality(str(path))
    assert report.verified_examples == 0
    assert report.sessions == 0
