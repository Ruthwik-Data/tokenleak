import os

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
