import json
import os

import pytest
from click.testing import CliRunner

from tokenleak.cli import cli


def test_analyze_reports_estimated_models(tmp_path):
    csv = tmp_path / "u.csv"
    csv.write_text(
        "timestamp,model,endpoint,session_id,tokens_in,tokens_out\n"
        "2026-06-01T00:00:00Z,made-up-model,/v1/chat,sess_1,1000,10\n"
    )
    result = CliRunner().invoke(cli, ["analyze", str(csv)])
    assert result.exit_code == 0
    assert "ESTIMATED (UNKNOWN) MODELS" in result.output
    assert "made-up-model" in result.output


def test_analyze_real_stdout_writes_no_files(tmp_path):
    raw = tmp_path / "raw.csv"
    raw.write_text(
        "timestamp,model,input_tokens,output_tokens,num_requests,cost_usd\n"
        "2026-06-01T00:00:00Z,claude-opus-4-8,8000,3000,3,0.33\n"
    )
    runner = CliRunner()
    with runner.isolated_filesystem():
        result = runner.invoke(cli, ["analyze-real", str(raw)])
        assert result.exit_code == 0
        # nothing leaked into the working directory
        assert not os.path.exists("normalized_current.csv")
        assert not os.path.exists("analysis.txt")


def test_analyze_real_out_writes_files(tmp_path):
    raw = tmp_path / "raw.csv"
    raw.write_text(
        "timestamp,model,input_tokens,output_tokens,num_requests,cost_usd\n"
        "2026-06-01T00:00:00Z,claude-opus-4-8,8000,3000,3,0.33\n"
    )
    out = tmp_path / "reports"
    result = CliRunner().invoke(cli, ["analyze-real", str(raw), "--out", str(out)])
    assert result.exit_code == 0
    assert (out / "normalized_current.csv").exists()
    assert (out / "analysis.txt").exists()


def test_pricing_override_option(tmp_path):
    csv = tmp_path / "u.csv"
    csv.write_text(
        "timestamp,model,endpoint,session_id,tokens_in,tokens_out\n"
        "2026-06-01T00:00:00Z,my-model,/v1/chat,sess_1,1000000,0\n"
    )
    override = tmp_path / "p.json"
    override.write_text('{"models": {"my-model": {"input": 2.0, "output": 4.0}}}')
    result = CliRunner().invoke(cli, ["analyze", str(csv), "--pricing", str(override)])
    assert result.exit_code == 0
    assert "ESTIMATED (UNKNOWN) MODELS" not in result.output  # now known


def test_missing_file_exits_nonzero():
    result = CliRunner().invoke(cli, ["analyze", "/no/such/file.csv"])
    assert result.exit_code != 0


def _write_goal_csv(tmp_path):
    csv = tmp_path / "u.csv"
    csv.write_text(
        "timestamp,model,endpoint,session_id,tokens_in,tokens_out\n"
        "2026-06-01T00:00:00Z,gpt-5.5,/v1/chat,sess_1,4000,1000\n"
        "2026-06-01T00:05:00Z,gpt-5-mini,/v1/chat,sess_2,1000,200\n"
    )
    return str(csv)


def test_goal_requires_a_target(tmp_path):
    csv = _write_goal_csv(tmp_path)
    result = CliRunner().invoke(cli, ["goal", csv])
    assert result.exit_code != 0
    assert "Provide at least one of" in result.output


def test_goal_text_report(tmp_path):
    csv = _write_goal_csv(tmp_path)
    result = CliRunner().invoke(cli, ["goal", csv, "--max-cost", "0.01"])
    assert result.exit_code == 0
    assert "TOKENLEAK GOAL" in result.output
    assert "STATUS" in result.output
    assert "PROJECTED COST AFTER IDENTIFIED FIXES" in result.output


def test_goal_json_output(tmp_path):
    csv = _write_goal_csv(tmp_path)
    result = CliRunner().invoke(cli, ["goal", csv, "--max-cost", "0.01", "--json"])
    assert result.exit_code == 0
    payload = json.loads(result.output)
    assert set(payload) == {
        "current_cost",
        "target_cost",
        "required_reduction",
        "required_reduction_pct",
        "detected_avoidable_cost",
        "status",
        "projected_cost",
        "opportunities",
        "notes",
    }
    assert payload["target_cost"] == 0.01


def test_goal_target_reduction_option(tmp_path):
    csv = _write_goal_csv(tmp_path)
    result = CliRunner().invoke(cli, ["goal", csv, "--target-reduction", "25", "--json"])
    assert result.exit_code == 0
    payload = json.loads(result.output)
    assert payload["required_reduction_pct"] == pytest.approx(25.0)


def test_goal_out_writes_file(tmp_path):
    csv = _write_goal_csv(tmp_path)
    out = tmp_path / "goal.txt"
    result = CliRunner().invoke(cli, ["goal", csv, "--max-cost", "0.01", "--out", str(out)])
    assert result.exit_code == 0
    assert out.exists()
    assert "TOKENLEAK GOAL" in out.read_text()


TRACE_FIXTURES = os.path.join(os.path.dirname(__file__), "fixtures", "traces")


def test_inspect_text_report():
    trace = os.path.join(TRACE_FIXTURES, "retry_storm.jsonl")
    result = CliRunner().invoke(cli, ["inspect", trace])
    assert result.exit_code == 0
    assert "TOKENLEAK INSPECT" in result.output
    assert "RETRY STORM" in result.output


def test_inspect_no_findings_trace():
    trace = os.path.join(TRACE_FIXTURES, "normal.jsonl")
    result = CliRunner().invoke(cli, ["inspect", trace])
    assert result.exit_code == 0
    assert "No specific issues detected" in result.output


def test_inspect_json_output():
    trace = os.path.join(TRACE_FIXTURES, "runaway_loop.jsonl")
    result = CliRunner().invoke(cli, ["inspect", trace, "--json"])
    assert result.exit_code == 0
    payload = json.loads(result.output)
    assert set(payload) == {"source", "session", "metrics", "findings", "notes"}
    assert payload["source"] == "claude_code"
    assert any(f["type"] == "runaway_loop" for f in payload["findings"])


def test_inspect_malformed_trace_does_not_crash():
    trace = os.path.join(TRACE_FIXTURES, "malformed.jsonl")
    result = CliRunner().invoke(cli, ["inspect", trace])
    assert result.exit_code == 0
    assert "TOKENLEAK INSPECT" in result.output


def test_inspect_export_dataset(tmp_path):
    trace = os.path.join(TRACE_FIXTURES, "retry_storm.jsonl")
    out = tmp_path / "candidates.jsonl"
    result = CliRunner().invoke(cli, ["inspect", trace, "--export-dataset", str(out)])
    assert result.exit_code == 0
    assert "Exported" in result.output
    assert out.exists()
    lines = out.read_text().splitlines()
    assert len(lines) > 0
    for line in lines:
        record = json.loads(line)
        assert record["schema_version"] == "1.0"
        assert record["human_verified"] is False


def test_inspect_export_dataset_with_redact(tmp_path):
    trace = os.path.join(TRACE_FIXTURES, "duplicate_reads.jsonl")
    out = tmp_path / "candidates.jsonl"
    result = CliRunner().invoke(cli, ["inspect", trace, "--export-dataset", str(out), "--redact"])
    assert result.exit_code == 0
    record = json.loads(out.read_text().splitlines()[0])
    assert record["redacted"] is True


def test_inspect_missing_file_exits_nonzero():
    result = CliRunner().invoke(cli, ["inspect", "/no/such/trace.jsonl"])
    assert result.exit_code != 0


DATASET_FIXTURES = os.path.join(os.path.dirname(__file__), "fixtures", "datasets")


def test_dataset_validate_valid_file():
    path = os.path.join(DATASET_FIXTURES, "verified.jsonl")
    result = CliRunner().invoke(cli, ["dataset", "validate", path])
    assert result.exit_code == 0
    assert "TOKENLEAK DATASET VALIDATION" in result.output
    assert "Benchmark ready         14" in result.output


def test_dataset_validate_invalid_file_exits_nonzero():
    path = os.path.join(DATASET_FIXTURES, "invalid.jsonl")
    result = CliRunner().invoke(cli, ["dataset", "validate", path])
    assert result.exit_code != 0
    assert "Errors:" in result.output


def test_dataset_stats_report():
    path = os.path.join(DATASET_FIXTURES, "verified.jsonl")
    result = CliRunner().invoke(cli, ["dataset", "stats", path])
    assert result.exit_code == 0
    assert "TOKENLEAK DATASET" in result.output
    assert "Heuristic agreement" in result.output


def test_dataset_split_writes_three_files(tmp_path):
    path = os.path.join(DATASET_FIXTURES, "verified.jsonl")
    out = tmp_path / "splits"
    result = CliRunner().invoke(cli, ["dataset", "split", path, "--out", str(out), "--seed", "42"])
    assert result.exit_code == 0
    assert "Leakage check passed" in result.output
    assert (out / "train.jsonl").exists()
    assert (out / "validation.jsonl").exists()
    assert (out / "test.jsonl").exists()


def test_dataset_review_via_stdin(tmp_path):
    src = os.path.join(DATASET_FIXTURES, "review_candidates.jsonl")
    path = tmp_path / "candidates.jsonl"
    path.write_bytes(open(src, "rb").read())
    result = CliRunner().invoke(cli, ["dataset", "review", str(path)], input="a\nn\nr\ns\na\n")
    assert result.exit_code == 0
    assert "Reviewed 5 record(s)" in result.output

    reviewed = [json.loads(line) for line in path.read_text().splitlines()]
    assert reviewed[0]["review_status"] == "accepted"
    assert reviewed[2]["review_status"] == "rejected"


def test_benchmark_text_report():
    path = os.path.join(DATASET_FIXTURES, "benchmark_perfect.jsonl")
    result = CliRunner().invoke(cli, ["benchmark", path])
    assert result.exit_code == 0
    assert "TOKENLEAK BENCHMARK" in result.output
    assert "Accuracy" in result.output
    assert "1.00" in result.output


def test_benchmark_json_output():
    path = os.path.join(DATASET_FIXTURES, "benchmark_mixed.jsonl")
    result = CliRunner().invoke(cli, ["benchmark", path, "--json"])
    assert result.exit_code == 0
    payload = json.loads(result.output)
    assert payload["dataset"]["verified_examples"] == 9


def test_benchmark_from_split_test_file(tmp_path):
    verified = os.path.join(DATASET_FIXTURES, "verified.jsonl")
    out = tmp_path / "splits"
    CliRunner().invoke(cli, ["dataset", "split", verified, "--out", str(out), "--seed", "42"])
    result = CliRunner().invoke(cli, ["benchmark", str(out / "test.jsonl")])
    assert result.exit_code == 0
    assert "TOKENLEAK BENCHMARK" in result.output


def test_full_dataset_pipeline_end_to_end(tmp_path):
    trace = os.path.join(TRACE_FIXTURES, "retry_storm.jsonl")
    candidates = tmp_path / "candidates.jsonl"

    export = CliRunner().invoke(cli, ["inspect", trace, "--export-dataset", str(candidates)])
    assert export.exit_code == 0

    review = CliRunner().invoke(cli, ["dataset", "review", str(candidates)], input="a\na\n")
    assert review.exit_code == 0

    validate = CliRunner().invoke(cli, ["dataset", "validate", str(candidates)])
    assert validate.exit_code == 0

    stats = CliRunner().invoke(cli, ["dataset", "stats", str(candidates)])
    assert stats.exit_code == 0

    bench = CliRunner().invoke(cli, ["benchmark", str(candidates)])
    assert bench.exit_code == 0
    assert "TOKENLEAK BENCHMARK" in bench.output
