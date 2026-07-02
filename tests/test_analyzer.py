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


def test_by_model_truncated_to_ten(tmp_path, pricing):
    rows = [
        f"2026-06-01T00:00:00Z,model-{i},/v1/chat,sess_{i},{100 * (i + 1)},10"
        for i in range(15)
    ]
    csv = _write(tmp_path, rows, _HEADER)
    result = analyze(load_csv(csv, pricing))
    assert len(result["by_model"]) == 10
