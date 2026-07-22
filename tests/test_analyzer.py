from tokenleak.analyzer import load_csv, analyze


def _write(tmp_path, rows, header):
    p = tmp_path / "u.csv"
    p.write_text(header + "\n" + "\n".join(rows) + "\n")
    return str(p)


_HEADER = "timestamp,model,endpoint,session_id,tokens_in,tokens_out"


def test_missing_cost_computed_from_pricing(tmp_path, pricing):
    csv = _write(
        tmp_path,
        ["2026-06-01T00:00:00Z,claude-opus-4-8,/v1/chat,sess_1,1000000,0"],
        _HEADER,
    )
    records = load_csv(csv, pricing)
    assert float(records[0]["cost"]) == 5.0  # 1M input @ $5/1M


def test_analyze_flags_estimated_models(tmp_path, pricing):
    csv = _write(
        tmp_path,
        ["2026-06-01T00:00:00Z,made-up-model,/v1/chat,sess_1,1000,10"],
        _HEADER,
    )
    result = analyze(load_csv(csv, pricing))
    assert "made-up-model" in result["estimated_models"]


def test_known_model_not_flagged_estimated(tmp_path, pricing):
    csv = _write(
        tmp_path,
        ["2026-06-01T00:00:00Z,claude-opus-4-8,/v1/chat,sess_1,1000,10"],
        _HEADER,
    )
    result = analyze(load_csv(csv, pricing))
    assert result["estimated_models"] == []


def test_session_id_not_clobbered_by_trace_id(tmp_path, pricing):
    # A real session_id must survive normalization even when a trace_id is also present.
    csv = _write(
        tmp_path,
        ["2026-06-01T00:00:00Z,claude-opus-4-8,/api/agent,sess_real,trace_x,9000,40"],
        "timestamp,model,endpoint,session_id,trace_id,tokens_in,tokens_out",
    )
    records = load_csv(csv, pricing)
    assert records[0]["session_id"] == "sess_real"


def test_agent_loop_grouped_by_session(tmp_path, pricing):
    # 3 looping calls in ONE session must group as one session with count 3,
    # not fragment into 3 per-row traces.
    rows = [
        f"2026-06-01T00:0{i}:00Z,claude-opus-4-8,/api/agent,sess_loop,trace_{i},9000,40"
        for i in range(3)
    ]
    csv = _write(
        tmp_path, rows, "timestamp,model,endpoint,session_id,trace_id,tokens_in,tokens_out"
    )
    result = analyze(load_csv(csv, pricing))
    assert result["loop_suspects"].get("sess_loop") == 3


def test_trace_id_still_fallback_when_no_session(tmp_path, pricing):
    # When only trace_id is present, it still fills session_id.
    csv = _write(
        tmp_path,
        ["2026-06-01T00:00:00Z,claude-opus-4-8,/api/agent,trace_only,9000,40"],
        "timestamp,model,endpoint,trace_id,tokens_in,tokens_out",
    )
    records = load_csv(csv, pricing)
    assert records[0]["session_id"] == "trace_only"


def test_by_model_truncated_to_ten(tmp_path, pricing):
    rows = [
        f"2026-06-01T00:00:00Z,model-{i},/v1/chat,sess_{i},{100 * (i + 1)},10"
        for i in range(15)
    ]
    csv = _write(tmp_path, rows, _HEADER)
    result = analyze(load_csv(csv, pricing))
    assert len(result["by_model"]) == 10
