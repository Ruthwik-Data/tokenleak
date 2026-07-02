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
