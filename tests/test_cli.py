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


BENCHMARK_FIXTURES = os.path.join(os.path.dirname(__file__), "fixtures", "benchmarks")


def test_dataset_quality_report():
    path = os.path.join(DATASET_FIXTURES, "verified.jsonl")
    result = CliRunner().invoke(cli, ["dataset", "quality", path])
    assert result.exit_code == 0
    assert "TOKENLEAK DATASET QUALITY" in result.output
    assert "Label support" in result.output


def test_dataset_prepare_training(tmp_path):
    path = os.path.join(DATASET_FIXTURES, "verified.jsonl")
    out = tmp_path / "train.jsonl"
    result = CliRunner().invoke(cli, ["dataset", "prepare-training", path, "--output", str(out)])
    assert result.exit_code == 0
    assert out.exists()
    lines = out.read_text().splitlines()
    assert len(lines) == 14
    for line in lines:
        record = json.loads(line)
        assert record["schema_version"] == "1.0"
        assert "candidate_label" not in json.dumps(record["input"])


def test_dataset_prepare_training_messages_format(tmp_path):
    path = os.path.join(DATASET_FIXTURES, "verified.jsonl")
    out = tmp_path / "train_messages.jsonl"
    result = CliRunner().invoke(
        cli, ["dataset", "prepare-training", path, "--output", str(out), "--format", "messages"]
    )
    assert result.exit_code == 0
    record = json.loads(out.read_text().splitlines()[0])
    assert "messages" in record


def test_dataset_prepare_training_refuses_overwrite_without_force(tmp_path):
    path = os.path.join(DATASET_FIXTURES, "verified.jsonl")
    out = tmp_path / "train.jsonl"
    out.write_text("existing content\n")
    result = CliRunner().invoke(cli, ["dataset", "prepare-training", path, "--output", str(out)])
    assert result.exit_code != 0
    assert out.read_text() == "existing content\n"


def test_dataset_prepare_training_force_overwrites(tmp_path):
    path = os.path.join(DATASET_FIXTURES, "verified.jsonl")
    out = tmp_path / "train.jsonl"
    out.write_text("existing content\n")
    result = CliRunner().invoke(cli, ["dataset", "prepare-training", path, "--output", str(out), "--force"])
    assert result.exit_code == 0
    assert "existing content" not in out.read_text()


def test_benchmark_compare_two_files():
    rules = os.path.join(BENCHMARK_FIXTURES, "rules.json")
    base_model = os.path.join(BENCHMARK_FIXTURES, "base_model.json")
    result = CliRunner().invoke(cli, ["benchmark", "compare", rules, base_model])
    assert result.exit_code == 0
    assert "TOKENLEAK BENCHMARK COMPARISON" in result.output
    assert "deterministic_tokenleak" in result.output


def test_benchmark_compare_json():
    rules = os.path.join(BENCHMARK_FIXTURES, "rules.json")
    base_model = os.path.join(BENCHMARK_FIXTURES, "base_model.json")
    result = CliRunner().invoke(cli, ["benchmark", "compare", rules, base_model, "--json"])
    assert result.exit_code == 0
    payload = json.loads(result.output)
    assert len(payload["systems"]) == 2


def test_benchmark_direct_file_still_works_alongside_compare():
    # The DefaultGroup fallback must not interfere with `compare`.
    path = os.path.join(DATASET_FIXTURES, "benchmark_mixed.jsonl")
    result = CliRunner().invoke(cli, ["benchmark", path])
    assert result.exit_code == 0
    assert "TOKENLEAK BENCHMARK" in result.output
    assert "COMPARISON" not in result.output


def test_benchmark_run_explicit_subcommand():
    path = os.path.join(DATASET_FIXTURES, "benchmark_mixed.jsonl")
    result = CliRunner().invoke(cli, ["benchmark", "run", path])
    assert result.exit_code == 0
    assert "TOKENLEAK BENCHMARK" in result.output


def test_benchmark_compare_malformed_json_file(tmp_path):
    rules = os.path.join(BENCHMARK_FIXTURES, "rules.json")
    bad = tmp_path / "bad.json"
    bad.write_text("{not valid json")
    result = CliRunner().invoke(cli, ["benchmark", "compare", rules, str(bad)])
    assert result.exit_code != 0


def test_benchmark_compare_requires_two_files():
    rules = os.path.join(BENCHMARK_FIXTURES, "rules.json")
    result = CliRunner().invoke(cli, ["benchmark", "compare", rules])
    assert result.exit_code != 0


# --- model CLI commands: runtime is always mocked, no real Ollama ---------


def _mock_ollama_unreachable(monkeypatch):
    import urllib.error

    def fake_urlopen(request, timeout=None):
        raise urllib.error.URLError("connection refused")

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)


def _mock_ollama_available_with_model(monkeypatch, model="gemma3:4b"):
    import json as _json

    class _Resp:
        def __init__(self, payload):
            self._body = _json.dumps(payload).encode()

        def read(self):
            return self._body

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    def fake_urlopen(request, timeout=None):
        if request.full_url.endswith("/api/tags"):
            return _Resp({"models": [{"name": model}]})
        return _Resp({"message": {"content": _json.dumps({"label": "normal", "confidence": 0.5, "reason": "ok"})}})

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)


def test_model_check_reports_unavailable(monkeypatch):
    _mock_ollama_unreachable(monkeypatch)
    result = CliRunner().invoke(cli, ["model", "check", "--runtime", "ollama", "--model", "gemma3:4b"])
    assert result.exit_code != 0
    assert "unavailable" in result.output
    assert "Start Ollama locally" in result.output


def test_model_check_available(monkeypatch):
    _mock_ollama_available_with_model(monkeypatch)
    result = CliRunner().invoke(cli, ["model", "check", "--runtime", "ollama", "--model", "gemma3:4b"])
    assert result.exit_code == 0
    assert "available" in result.output


def test_model_check_rejects_non_localhost_endpoint():
    result = CliRunner().invoke(
        cli, ["model", "check", "--runtime", "ollama", "--model", "gemma3:4b", "--endpoint", "http://example.com"]
    )
    assert result.exit_code != 0
    assert "localhost" in result.output.lower()


def test_model_classify_with_mocked_runtime(monkeypatch):
    _mock_ollama_available_with_model(monkeypatch)
    path = os.path.join(DATASET_FIXTURES, "verified.jsonl")
    result = CliRunner().invoke(
        cli, ["model", "classify", path, "--index", "0", "--runtime", "ollama", "--model", "gemma3:4b"]
    )
    assert result.exit_code == 0
    assert "TOKENLEAK MODEL CLASSIFY" in result.output
    assert "Predicted label    normal" in result.output
    assert "ground truth" in result.output


def test_model_classify_out_of_range_index():
    path = os.path.join(DATASET_FIXTURES, "verified.jsonl")
    result = CliRunner().invoke(
        cli, ["model", "classify", path, "--index", "999", "--runtime", "ollama", "--model", "gemma3:4b"]
    )
    assert result.exit_code != 0


def test_model_classify_json_output_excludes_ground_truth_from_input(monkeypatch):
    _mock_ollama_available_with_model(monkeypatch)
    path = os.path.join(DATASET_FIXTURES, "verified.jsonl")
    result = CliRunner().invoke(
        cli, ["model", "classify", path, "--index", "0", "--runtime", "ollama", "--model", "gemma3:4b", "--json"]
    )
    assert result.exit_code == 0
    payload = json.loads(result.output)
    assert "candidate_label" not in json.dumps(payload["input"])
    assert "prediction" in payload


def test_model_benchmark_fails_fast_when_runtime_unavailable(monkeypatch):
    _mock_ollama_unreachable(monkeypatch)
    path = os.path.join(DATASET_FIXTURES, "benchmark_mixed.jsonl")
    result = CliRunner().invoke(cli, ["model", "benchmark", path, "--runtime", "ollama", "--model", "gemma3:4b"])
    assert result.exit_code != 0
    assert "not available" in result.output.lower() or "not reachable" in result.output.lower()


def test_model_benchmark_with_mocked_runtime(monkeypatch, tmp_path):
    _mock_ollama_available_with_model(monkeypatch)
    path = os.path.join(DATASET_FIXTURES, "benchmark_mixed.jsonl")
    out = tmp_path / "base-model.json"
    result = CliRunner().invoke(
        cli,
        ["model", "benchmark", path, "--runtime", "ollama", "--model", "gemma3:4b", "--output", str(out)],
    )
    assert result.exit_code == 0
    assert out.exists()
    payload = json.loads(out.read_text())
    assert payload["system"]["name"] == "base_local_model"
    assert payload["system"]["runtime"] == "ollama"


def test_model_benchmark_refuses_overwrite_without_force(monkeypatch, tmp_path):
    _mock_ollama_available_with_model(monkeypatch)
    path = os.path.join(DATASET_FIXTURES, "benchmark_mixed.jsonl")
    out = tmp_path / "base-model.json"
    out.write_text("existing")
    result = CliRunner().invoke(
        cli, ["model", "benchmark", path, "--runtime", "ollama", "--model", "gemma3:4b", "--output", str(out)]
    )
    assert result.exit_code != 0
    assert out.read_text() == "existing"


def test_model_benchmark_json_output(monkeypatch):
    _mock_ollama_available_with_model(monkeypatch)
    path = os.path.join(DATASET_FIXTURES, "benchmark_mixed.jsonl")
    result = CliRunner().invoke(
        cli, ["model", "benchmark", path, "--runtime", "ollama", "--model", "gemma3:4b", "--json"]
    )
    assert result.exit_code == 0
    payload = json.loads(result.output)
    assert "invalid_prediction_rate" in payload
    assert "latency_ms" in payload


def test_model_and_rules_benchmarks_are_directly_comparable(monkeypatch, tmp_path):
    """End-to-end proof the two JSON contracts interoperate with compare."""
    rules_out = tmp_path / "rules.json"
    rules_result = CliRunner().invoke(
        cli, ["benchmark", os.path.join(DATASET_FIXTURES, "benchmark_mixed.jsonl"), "--json"]
    )
    rules_out.write_text(rules_result.output)

    _mock_ollama_available_with_model(monkeypatch)
    model_out = tmp_path / "base_model.json"
    CliRunner().invoke(
        cli,
        [
            "model",
            "benchmark",
            os.path.join(DATASET_FIXTURES, "benchmark_mixed.jsonl"),
            "--runtime",
            "ollama",
            "--model",
            "gemma3:4b",
            "--output",
            str(model_out),
        ],
    )

    compare_result = CliRunner().invoke(cli, ["benchmark", "compare", str(rules_out), str(model_out)])
    assert compare_result.exit_code == 0
    assert "TOKENLEAK BENCHMARK COMPARISON" in compare_result.output


# --- dataset collect-claude / freeze -------------------------------------

CLAUDE_PROJECTS_FIXTURES = os.path.join(os.path.dirname(__file__), "fixtures", "claude_projects")


def test_dataset_collect_claude_cli(tmp_path):
    out = tmp_path / "candidates.jsonl"
    result = CliRunner().invoke(cli, ["dataset", "collect-claude", CLAUDE_PROJECTS_FIXTURES, "--output", str(out)])
    assert result.exit_code == 0
    assert "TOKENLEAK DATASET COLLECTION" in result.output
    assert out.exists()


def test_dataset_collect_claude_cli_redact_and_no_content_flags(tmp_path):
    out = tmp_path / "candidates.jsonl"
    result = CliRunner().invoke(
        cli, ["dataset", "collect-claude", CLAUDE_PROJECTS_FIXTURES, "--output", str(out), "--redact"]
    )
    assert result.exit_code == 0
    assert "redacted" in result.output


def test_dataset_freeze_cli(tmp_path):
    out_dir = tmp_path / "tokenleak-v1"
    result = CliRunner().invoke(
        cli,
        [
            "dataset",
            "freeze",
            os.path.join(DATASET_FIXTURES, "verified.jsonl"),
            "--name",
            "tokenleak-v1",
            "--out",
            str(out_dir),
            "--seed",
            "42",
        ],
    )
    assert result.exit_code == 0
    assert "TOKENLEAK DATASET FREEZE" in result.output
    assert (out_dir / "manifest.json").exists()


def test_dataset_freeze_cli_refuses_overwrite_without_force(tmp_path):
    out_dir = tmp_path / "tokenleak-v1"
    args = [
        "dataset",
        "freeze",
        os.path.join(DATASET_FIXTURES, "verified.jsonl"),
        "--name",
        "tokenleak-v1",
        "--out",
        str(out_dir),
    ]
    CliRunner().invoke(cli, args)
    result = CliRunner().invoke(cli, args)
    assert result.exit_code != 0
    assert "force" in result.output.lower()


# --- train check / run / merge -------------------------------------------


def _freeze_for_training(tmp_path, name="tokenleak-v1"):
    out_dir = tmp_path / name
    CliRunner().invoke(
        cli,
        [
            "dataset",
            "freeze",
            os.path.join(DATASET_FIXTURES, "verified.jsonl"),
            "--name",
            name,
            "--out",
            str(out_dir),
            "--seed",
            "42",
        ],
    )
    return out_dir


def test_train_check_cli_reports_missing_extras_as_warning_not_failure(tmp_path):
    dataset_dir = _freeze_for_training(tmp_path)
    model_dir = tmp_path / "fake-model"
    model_dir.mkdir()
    result = CliRunner().invoke(cli, ["train", "check", "--dataset", str(dataset_dir), "--model", str(model_dir)])
    assert result.exit_code == 0
    assert "TOKENLEAK TRAINING PREFLIGHT" in result.output
    assert "pip install" in result.output


def test_train_check_cli_fails_on_missing_model(tmp_path):
    dataset_dir = _freeze_for_training(tmp_path)
    result = CliRunner().invoke(
        cli, ["train", "check", "--dataset", str(dataset_dir), "--model", str(tmp_path / "no-such-model")]
    )
    assert result.exit_code != 0


def test_train_check_cli_json_output(tmp_path):
    dataset_dir = _freeze_for_training(tmp_path)
    model_dir = tmp_path / "fake-model"
    model_dir.mkdir()
    result = CliRunner().invoke(
        cli, ["train", "check", "--dataset", str(dataset_dir), "--model", str(model_dir), "--json"]
    )
    assert result.exit_code == 0
    payload = json.loads(result.output)
    assert payload["ok"] is True


def test_train_run_cli_fails_cleanly_without_training_extras(tmp_path):
    # This environment genuinely lacks torch/transformers/peft/datasets --
    # `train run` must fail with a clean error, never a fabricated model,
    # and never an uncaught traceback.
    dataset_dir = _freeze_for_training(tmp_path)
    model_dir = tmp_path / "fake-model"
    model_dir.mkdir()
    config_path = os.path.join(
        os.path.dirname(__file__), "..", "training", "configs", "tokenleak-small.yaml"
    )
    output_dir = tmp_path / "model-out"
    result = CliRunner().invoke(
        cli,
        [
            "train",
            "run",
            "--dataset",
            str(dataset_dir),
            "--model",
            str(model_dir),
            "--config",
            config_path,
            "--output",
            str(output_dir),
        ],
    )
    assert result.exit_code != 0
    assert "Training extras not installed" in result.output
    assert "Traceback" not in result.output
    assert not output_dir.exists()


def test_train_run_cli_fails_preflight_before_attempting_training(tmp_path):
    dataset_dir = _freeze_for_training(tmp_path)
    config_path = os.path.join(
        os.path.dirname(__file__), "..", "training", "configs", "tokenleak-small.yaml"
    )
    output_dir = tmp_path / "model-out"
    result = CliRunner().invoke(
        cli,
        [
            "train",
            "run",
            "--dataset",
            str(dataset_dir),
            "--model",
            str(tmp_path / "no-such-model"),
            "--config",
            config_path,
            "--output",
            str(output_dir),
        ],
    )
    assert result.exit_code != 0
    assert "TOKENLEAK TRAINING PREFLIGHT" in result.output


def test_train_merge_cli_requires_metadata_json(tmp_path):
    model_dir = tmp_path / "trained-model"
    model_dir.mkdir()
    result = CliRunner().invoke(cli, ["train", "merge", str(model_dir), "--output", str(tmp_path / "merged")])
    assert result.exit_code != 0


# --- model runtime=transformers / --system-name --------------------------


def test_model_check_transformers_runtime_reports_missing_extras(tmp_path):
    result = CliRunner().invoke(
        cli, ["model", "check", "--runtime", "transformers", "--model", str(tmp_path / "fake-model")]
    )
    assert result.exit_code != 0
    assert "pip install" in result.output


def test_model_classify_transformers_runtime_fails_cleanly(tmp_path):
    path = os.path.join(DATASET_FIXTURES, "verified.jsonl")
    result = CliRunner().invoke(
        cli,
        [
            "model",
            "classify",
            path,
            "--index",
            "0",
            "--runtime",
            "transformers",
            "--model",
            str(tmp_path / "fake-model"),
            "--system-name",
            "tokenleak_finetuned",
        ],
    )
    # transformers isn't installed here -- classify() must still complete
    # (an invalid prediction), never crash.
    assert result.exit_code == 0
    assert "Traceback" not in result.output


def test_model_benchmark_transformers_runtime_fails_fast_when_unavailable(tmp_path):
    path = os.path.join(DATASET_FIXTURES, "benchmark_mixed.jsonl")
    result = CliRunner().invoke(
        cli,
        [
            "model",
            "benchmark",
            path,
            "--runtime",
            "transformers",
            "--model",
            str(tmp_path / "fake-model"),
            "--system-name",
            "tokenleak_finetuned",
        ],
    )
    assert result.exit_code != 0


def test_model_classify_system_name_override_with_mocked_ollama(monkeypatch):
    _mock_ollama_available_with_model(monkeypatch)
    path = os.path.join(DATASET_FIXTURES, "verified.jsonl")
    result = CliRunner().invoke(
        cli,
        [
            "model",
            "classify",
            path,
            "--index",
            "0",
            "--runtime",
            "ollama",
            "--model",
            "gemma3:4b",
            "--system-name",
            "tokenleak_finetuned",
            "--json",
        ],
    )
    assert result.exit_code == 0
    payload = json.loads(result.output)
    assert payload["prediction"]["system_name"] == "tokenleak_finetuned"


def test_model_benchmark_system_name_override_with_mocked_ollama(monkeypatch, tmp_path):
    _mock_ollama_available_with_model(monkeypatch)
    path = os.path.join(DATASET_FIXTURES, "benchmark_mixed.jsonl")
    out = tmp_path / "finetuned.json"
    result = CliRunner().invoke(
        cli,
        [
            "model",
            "benchmark",
            path,
            "--runtime",
            "ollama",
            "--model",
            "gemma3:4b",
            "--system-name",
            "tokenleak_finetuned",
            "--output",
            str(out),
        ],
    )
    assert result.exit_code == 0
    payload = json.loads(out.read_text())
    assert payload["system"]["name"] == "tokenleak_finetuned"
