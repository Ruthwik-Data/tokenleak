import json
import os

from tokenleak.dataset.io import load_jsonl_strict, write_jsonl
from tokenleak.dataset.review import apply_review_action, run_review_cli

FIXTURES = os.path.join(os.path.dirname(__file__), "fixtures", "datasets")


def _sample_record(**overrides):
    record = {
        "schema_version": "1.0",
        "source": "claude_code",
        "session_id": "sess_1",
        "window_id": "sess_1:retry_storm:1",
        "events": [],
        "features": {},
        "candidate_label": "retry_storm",
        "severity": "high",
        "confidence": 1.0,
        "evidence": {"summary": "test"},
        "estimated_wasted_tokens": 100,
        "estimated_wasted_cost": 0.01,
        "recommendation": "do the thing",
        "human_verified": False,
    }
    record.update(overrides)
    return record


# --- pure state-transition tests (apply_review_action) --------------------


def test_accept_copies_candidate_label_into_verified_label():
    record = apply_review_action(_sample_record(), "accept")
    assert record["verified_label"] == "retry_storm"
    assert record["review_status"] == "accepted"
    assert record["human_verified"] is True
    assert record["review_method"] == "human_cli"
    assert record["reviewed_at"]


def test_change_sets_a_different_label():
    record = apply_review_action(_sample_record(), "change", new_label="context_bloat")
    assert record["verified_label"] == "context_bloat"
    assert record["review_status"] == "changed"
    assert record["human_verified"] is True


def test_change_rejects_unsupported_label():
    import pytest

    with pytest.raises(ValueError):
        apply_review_action(_sample_record(), "change", new_label="not_a_label")


def test_normal_sets_verified_label_to_normal():
    record = apply_review_action(_sample_record(), "normal")
    assert record["verified_label"] == "normal"
    assert record["review_status"] == "normal"
    assert record["human_verified"] is True


def test_reject_clears_verified_label_and_human_verified():
    record = apply_review_action(_sample_record(), "reject")
    assert record["verified_label"] is None
    assert record["review_status"] == "rejected"
    assert record["human_verified"] is False


def test_skip_leaves_verified_label_untouched():
    record = apply_review_action(_sample_record(), "skip")
    assert record["verified_label"] is None
    assert record["review_status"] == "skipped"
    assert record["human_verified"] is False


def test_original_candidate_label_never_overwritten_by_any_action():
    for action, kwargs in [
        ("accept", {}),
        ("change", {"new_label": "excessive_output"}),
        ("normal", {}),
        ("reject", {}),
        ("skip", {}),
    ]:
        record = apply_review_action(_sample_record(), action, **kwargs)
        assert record["candidate_label"] == "retry_storm", f"action={action} mutated candidate_label"


def test_unknown_action_raises():
    import pytest

    with pytest.raises(ValueError):
        apply_review_action(_sample_record(), "bogus")


# --- interactive loop tests (injected fake I/O, no real terminal) ---------


def _fake_io(responses):
    it = iter(responses)
    echoed = []

    def read_line(prompt=""):
        return next(it)

    def echo(msg="", **kwargs):
        echoed.append(msg)

    return read_line, echo, echoed


def test_review_session_accept_change_normal_reject_skip(tmp_path):
    path = tmp_path / "candidates.jsonl"
    records = [
        _sample_record(session_id="s1", window_id="s1:a", candidate_label="retry_storm"),
        _sample_record(session_id="s2", window_id="s2:b", candidate_label="duplicate_tool_call"),
        _sample_record(session_id="s3", window_id="s3:c", candidate_label="context_bloat"),
        _sample_record(session_id="s4", window_id="s4:d", candidate_label="runaway_loop"),
        _sample_record(session_id="s5", window_id="s5:e", candidate_label="excessive_output"),
    ]
    write_jsonl(records, str(path))

    read_line, echo, _ = _fake_io(["a", "c", "context_bloat", "n", "r", "s"])
    summary = run_review_cli(str(path), read_line=read_line, echo=echo)

    assert summary == {
        "accepted": 1,
        "changed": 1,
        "normal": 1,
        "rejected": 1,
        "skipped": 1,
        "quit_early": False,
    }

    result = load_jsonl_strict(str(path))
    assert result[0]["review_status"] == "accepted"
    assert result[0]["verified_label"] == "retry_storm"
    assert result[1]["review_status"] == "changed"
    assert result[1]["verified_label"] == "context_bloat"
    assert result[1]["candidate_label"] == "duplicate_tool_call"  # untouched
    assert result[2]["review_status"] == "normal"
    assert result[2]["verified_label"] == "normal"
    assert result[3]["review_status"] == "rejected"
    assert result[3]["verified_label"] is None
    assert result[4]["review_status"] == "skipped"


def test_change_label_by_numeric_menu_choice(tmp_path):
    path = tmp_path / "candidates.jsonl"
    write_jsonl([_sample_record()], str(path))

    read_line, echo, _ = _fake_io(["c", "1"])  # 1 == sorted(VERIFIED_LABELS)[0] == "context_bloat"
    run_review_cli(str(path), read_line=read_line, echo=echo)

    result = load_jsonl_strict(str(path))
    assert result[0]["verified_label"] == "context_bloat"
    assert result[0]["review_status"] == "changed"


def test_save_and_quit_stops_early_and_persists_progress(tmp_path):
    path = tmp_path / "candidates.jsonl"
    records = [
        _sample_record(session_id="s1", window_id="s1:a"),
        _sample_record(session_id="s2", window_id="s2:b"),
        _sample_record(session_id="s3", window_id="s3:c"),
    ]
    write_jsonl(records, str(path))

    read_line, echo, _ = _fake_io(["a", "q"])
    summary = run_review_cli(str(path), read_line=read_line, echo=echo)

    assert summary["quit_early"] is True
    assert summary["accepted"] == 1

    result = load_jsonl_strict(str(path))
    assert result[0]["review_status"] == "accepted"
    assert result[1]["review_status"] == "unreviewed"
    assert result[2]["review_status"] == "unreviewed"


def test_resuming_only_shows_unreviewed_records(tmp_path):
    path = tmp_path / "candidates.jsonl"
    records = [
        _sample_record(session_id="s1", window_id="s1:a"),
        _sample_record(session_id="s2", window_id="s2:b"),
    ]
    write_jsonl(records, str(path))

    # First session: accept the first, quit before the second.
    read_line, echo, _ = _fake_io(["a", "q"])
    run_review_cli(str(path), read_line=read_line, echo=echo)

    # Resume: only the second (still-unreviewed) record should be shown.
    read_line2, echo2, echoed2 = _fake_io(["n"])
    summary = run_review_cli(str(path), read_line=read_line2, echo=echo2)

    assert summary["normal"] == 1
    assert summary["accepted"] == 0  # the already-accepted record wasn't re-shown
    assert any("1 of 2 record(s) need review" in line for line in echoed2)

    result = load_jsonl_strict(str(path))
    assert result[0]["review_status"] == "accepted"  # preserved from first session
    assert result[1]["review_status"] == "normal"


def test_progress_persisted_after_each_action_not_only_on_quit(tmp_path):
    path = tmp_path / "candidates.jsonl"
    records = [
        _sample_record(session_id="s1", window_id="s1:a"),
        _sample_record(session_id="s2", window_id="s2:b"),
    ]
    write_jsonl(records, str(path))

    # Only feed one response ("a") — if the loop crashed right after
    # processing the first record (simulated by StopIteration on the next
    # read), the first record's review must still have been written to disk.
    read_line, echo, _ = _fake_io(["a"])
    try:
        run_review_cli(str(path), read_line=read_line, echo=echo)
    except StopIteration:
        pass

    on_disk = load_jsonl_strict(str(path))
    assert on_disk[0]["review_status"] == "accepted"


def test_nothing_to_review_when_all_reviewed(tmp_path):
    path = tmp_path / "candidates.jsonl"
    write_jsonl([_sample_record()], str(path))
    read_line, echo, _ = _fake_io(["a"])
    run_review_cli(str(path), read_line=read_line, echo=echo)

    read_line2, echo2, echoed2 = _fake_io([])
    summary = run_review_cli(str(path), read_line=read_line2, echo=echo2)
    assert summary == {
        "accepted": 0,
        "changed": 0,
        "normal": 0,
        "rejected": 0,
        "skipped": 0,
        "quit_early": False,
    }
    assert any("already reviewed" in line for line in echoed2)


def test_review_normalizes_legacy_records_missing_review_fields(tmp_path):
    path = tmp_path / "candidates.jsonl"
    legacy = {
        "schema_version": "1.0",
        "source": "claude_code",
        "session_id": "s1",
        "window_id": "s1:a",
        "candidate_label": "retry_storm",
        "severity": "high",
        "estimated_wasted_tokens": 10,
        "estimated_wasted_cost": 0.0,
        "human_verified": False,
        # no verified_label / review_status / reviewed_at / review_method
    }
    with open(path, "w") as f:
        f.write(json.dumps(legacy) + "\n")

    read_line, echo, _ = _fake_io(["a"])
    run_review_cli(str(path), read_line=read_line, echo=echo)

    result = load_jsonl_strict(str(path))
    assert result[0]["review_status"] == "accepted"
    assert result[0]["verified_label"] == "retry_storm"


def test_review_on_real_fixture_file_end_to_end(tmp_path):
    src = os.path.join(FIXTURES, "review_candidates.jsonl")
    path = tmp_path / "candidates.jsonl"
    path.write_bytes(open(src, "rb").read())

    read_line, echo, _ = _fake_io(["a", "n", "r", "s", "a"])
    summary = run_review_cli(str(path), read_line=read_line, echo=echo)
    assert summary["accepted"] == 2
    assert summary["normal"] == 1
    assert summary["rejected"] == 1
    assert summary["skipped"] == 1
