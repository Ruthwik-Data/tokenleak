import os

from tokenleak.dataset.stats import compute_stats

FIXTURES = os.path.join(os.path.dirname(__file__), "fixtures", "datasets")


def _path(name):
    return os.path.join(FIXTURES, name)


def test_verified_fixture_counts():
    stats = compute_stats(_path("verified.jsonl"))
    assert stats.total_records == 16
    assert stats.human_verified == 14
    assert stats.unreviewed == 1
    assert stats.rejected == 1
    assert stats.accepted == 10
    assert stats.changed == 2
    assert stats.normal == 2
    assert stats.skipped == 0
    assert stats.reviewed == 15


def test_unique_session_count():
    stats = compute_stats(_path("verified.jsonl"))
    # sess_1..sess_10 == 10 distinct sessions
    assert stats.unique_sessions == 10


def test_verified_label_counts():
    stats = compute_stats(_path("verified.jsonl"))
    assert stats.verified_label_counts == {
        "retry_storm": 3,
        "duplicate_tool_call": 3,
        "context_bloat": 3,
        "runaway_loop": 1,
        "excessive_output": 2,
        "normal": 2,
    }


def test_candidate_label_counts_include_unreviewed_and_rejected():
    stats = compute_stats(_path("verified.jsonl"))
    # candidate_label is present on every record regardless of review state
    assert sum(stats.candidate_label_counts.values()) == 16


def test_agreement_rate_matches_hand_count():
    stats = compute_stats(_path("verified.jsonl"))
    # 10 accepted (candidate == verified by construction) + 0 of the 2
    # "changed" records happen to equal candidate_label + 0 of the 2
    # "normal" records (never equal to a leak-type candidate_label)
    # => 10 / 14 human-verified-with-candidate records agree.
    assert stats.agreement_rate == round(10 / 14, 4)


def test_no_human_verified_records_reports_none_agreement(tmp_path):
    path = tmp_path / "empty_review.jsonl"
    from tokenleak.dataset.io import write_jsonl

    write_jsonl(
        [
            {
                "schema_version": "1.0",
                "source": "claude_code",
                "session_id": "s1",
                "window_id": "s1:a",
                "candidate_label": "retry_storm",
                "severity": "high",
                "estimated_wasted_tokens": 1,
                "estimated_wasted_cost": 0.0,
                "human_verified": False,
            }
        ],
        str(path),
    )
    stats = compute_stats(str(path))
    assert stats.agreement_rate is None
    assert stats.human_verified == 0


def test_malformed_line_reported_as_warning_not_crash(tmp_path):
    path = tmp_path / "d.jsonl"
    path.write_text('{"session_id": "s1", "candidate_label": "retry_storm", "human_verified": false}\n{bad json\n')
    stats = compute_stats(str(path))
    assert stats.total_records == 1
    assert any("line 2" in w for w in stats.warnings)
