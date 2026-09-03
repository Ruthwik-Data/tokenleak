import json
import os
import tempfile

import click

from tokenleak.analyzer import analyze, compare as compare_analysis, load_csv, normalize_csv
from tokenleak.benchmark import compare_benchmarks, run_benchmark_from_file
from tokenleak.dataset import (
    collect_claude_dataset,
    compute_quality,
    compute_stats,
    freeze_dataset,
    prepare_training_from_file,
    run_review_cli,
    split_dataset,
    validate_dataset,
    write_splits,
)
from tokenleak.dataset.io import load_jsonl_strict, load_jsonl_tolerant, write_jsonl
from tokenleak.dataset.split import DEFAULT_TEST, DEFAULT_TRAIN, DEFAULT_VALIDATION
from tokenleak.dataset.training import SUPPORTED_FORMATS
from tokenleak.goals import evaluate_goal
from tokenleak.inspect import build_dataset_records, inspect_trace, write_dataset_jsonl
from tokenleak.models import build_model_input, run_model_benchmark_from_file
from tokenleak.models.local import DEFAULT_ENDPOINT, OllamaRunner
from tokenleak.models.local_transformers import TransformersRunner
from tokenleak.pricing import load_pricing
from tokenleak.report import (
    print_benchmark_comparison,
    print_benchmark_report,
    print_collection_report,
    print_freeze_report,
    print_goal_report,
    print_inspect_report,
    print_model_benchmark_report,
    print_model_check_report,
    print_model_classify_report,
    print_preflight_report,
    print_quality_report,
    print_report,
    print_split_summary,
    print_stats_report,
    print_training_result,
    print_validate_report,
)
from tokenleak.traces import parse_claude_jsonl
from tokenleak.training import load_config, run_preflight, run_training
from tokenleak.training.export import merge_adapter

_SUPPORTED_RUNTIMES = ("ollama", "transformers")

_pricing_option = click.option(
    "--pricing",
    "pricing_path",
    type=click.Path(exists=True),
    default=None,
    help="Custom pricing JSON (overrides/extends bundled rates)",
)


def _run(fn):
    """Run a command body with shared error handling and exit codes."""
    try:
        fn()
    except FileNotFoundError as e:
        click.echo(f"Error: File not found - {e}", err=True)
        raise SystemExit(1)
    except (ValueError, RuntimeError) as e:
        click.echo(f"Error: {e}", err=True)
        raise SystemExit(1)


@click.command()
@click.argument("input_csv", type=click.Path(exists=True))
@click.option(
    "--compare",
    type=click.Path(exists=True),
    help="Compare with previous CSV file",
    default=None,
)
@click.option(
    "--out",
    type=click.Path(),
    help="Output file path (default: stdout)",
    default=None,
)
@_pricing_option
def analyze_command(input_csv: str, compare: str, out: str, pricing_path: str):
    """Analyze token usage and cost from CSV file.

    Example:
      tokenleak analyze usage.csv --compare previous.csv --out reports/report.txt
    """

    def body():
        pricing = load_pricing(pricing_path)
        current = analyze(load_csv(input_csv, pricing))
        comparison = None
        if compare:
            comparison = compare_analysis(current, analyze(load_csv(compare, pricing)))
        print_report(current, comparison, out)

    _run(body)


@click.command()
@click.argument("input_csv", type=click.Path(exists=True))
@click.option(
    "--compare",
    type=click.Path(exists=True),
    help="Compare with previous CSV file",
    default=None,
)
@click.option(
    "--out",
    type=click.Path(),
    help="Output directory (default: stdout)",
    default=None,
)
@_pricing_option
def analyze_real_command(input_csv: str, compare: str, out: str, pricing_path: str):
    """Analyze real usage data (auto-detects format, normalizes, analyzes).

    Supports OpenAI-style, generic app logs, or TokenLeak native format.

    Example:
      tokenleak analyze-real raw_usage.csv --compare raw_previous.csv --out reports/
    """

    def body():
        pricing = load_pricing(pricing_path)
        # When --out is given, normalized files persist there; otherwise use a
        # throwaway temp dir so stdout mode leaves nothing behind.
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = out or tmp
            if out:
                os.makedirs(out_dir, exist_ok=True)

            normalized_current = os.path.join(out_dir, "normalized_current.csv")
            click.echo(f"Normalizing {input_csv}...")
            normalize_csv(input_csv, normalized_current)

            normalized_previous = None
            if compare:
                normalized_previous = os.path.join(out_dir, "normalized_previous.csv")
                click.echo(f"Normalizing {compare}...")
                normalize_csv(compare, normalized_previous)

            current = analyze(load_csv(normalized_current, pricing))
            comparison = None
            if normalized_previous:
                comparison = compare_analysis(
                    current, analyze(load_csv(normalized_previous, pricing))
                )

            report_path = os.path.join(out_dir, "analysis.txt") if out else None
            print_report(current, comparison, report_path)

    _run(body)


@click.command()
@click.argument("input_csv", type=click.Path(exists=True))
@click.option("--max-cost", type=float, default=None, help="Target maximum total cost in USD")
@click.option(
    "--monthly-budget",
    type=float,
    default=None,
    help="Target monthly budget in USD (treated as an absolute cost ceiling for this data)",
)
@click.option(
    "--target-reduction",
    "target_reduction_pct",
    type=float,
    default=None,
    help="Target percentage cost reduction, e.g. 25 for 25%%",
)
@click.option("--json", "as_json", is_flag=True, help="Output machine-readable JSON")
@click.option(
    "--out",
    type=click.Path(),
    help="Output file path (default: stdout)",
    default=None,
)
@_pricing_option
def goal_command(
    input_csv: str,
    max_cost: float,
    monthly_budget: float,
    target_reduction_pct: float,
    as_json: bool,
    out: str,
    pricing_path: str,
):
    """Check whether usage can hit a target cost, and rank savings opportunities.

    Example:
      tokenleak goal usage.csv --max-cost 1.00
      tokenleak goal usage.csv --target-reduction 25 --json
    """

    def body():
        if max_cost is None and monthly_budget is None and target_reduction_pct is None:
            raise ValueError(
                "Provide at least one of --max-cost, --monthly-budget, --target-reduction"
            )
        pricing = load_pricing(pricing_path)
        records = load_csv(input_csv, pricing)
        current = analyze(records)
        result = evaluate_goal(
            records,
            current,
            pricing,
            max_cost=max_cost,
            monthly_budget=monthly_budget,
            target_reduction_pct=target_reduction_pct,
        )
        if as_json:
            output = json.dumps(result.to_dict(), indent=2)
            if out:
                os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
                with open(out, "w") as f:
                    f.write(output)
                click.echo(f"Report saved to: {out}")
            else:
                click.echo(output)
        else:
            print_goal_report(result, out)

    _run(body)


@click.command()
@click.argument("trace_path", type=click.Path(exists=True))
@click.option("--json", "as_json", is_flag=True, help="Output machine-readable JSON")
@click.option(
    "--export-dataset",
    "export_dataset_path",
    type=click.Path(),
    default=None,
    help="Append candidate fine-tuning examples (JSONL) built from this trace's findings",
)
@click.option(
    "--redact",
    is_flag=True,
    help="Redact file/message/shell content and local paths in the dataset export",
)
@click.option(
    "--out",
    type=click.Path(),
    help="Output file path (default: stdout)",
    default=None,
)
@_pricing_option
def inspect_command(
    trace_path: str,
    as_json: bool,
    export_dataset_path: str,
    redact: bool,
    out: str,
    pricing_path: str,
):
    """Inspect a Claude Code JSONL trace: what happened, and what looks wasteful.

    Example:
      tokenleak inspect session.jsonl
      tokenleak inspect session.jsonl --json
      tokenleak inspect session.jsonl --export-dataset datasets/candidate.jsonl --redact
    """

    def body():
        pricing = load_pricing(pricing_path)
        events, stats = parse_claude_jsonl(trace_path)
        result = inspect_trace(events, pricing)
        if stats.skipped_lines:
            result.notes.append(
                f"{stats.skipped_lines} malformed line(s) were skipped while parsing this trace."
            )
        if stats.unknown_event_types:
            kinds = ", ".join(sorted(stats.unknown_event_types))
            result.notes.append(f"Unrecognized event type(s) preserved but not analyzed: {kinds}.")

        if export_dataset_path:
            records = build_dataset_records(events, result, redact=redact)
            write_dataset_jsonl(records, export_dataset_path)
            click.echo(f"Exported {len(records)} candidate example(s) to: {export_dataset_path}")

        if as_json:
            output = json.dumps(result.to_dict(), indent=2)
            if out:
                os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
                with open(out, "w") as f:
                    f.write(output)
                click.echo(f"Report saved to: {out}")
            else:
                click.echo(output)
        else:
            print_inspect_report(result, out)

    _run(body)


@click.command()
@click.argument("dataset_path", type=click.Path(exists=True))
def dataset_review_command(dataset_path: str):
    """Interactively review candidate findings and record verified labels.

    Resumable: only records still at review_status "unreviewed" are shown,
    and progress is saved after every action, so an interrupted session can
    be continued by running the same command again.

    Example:
      tokenleak dataset review datasets/candidates.jsonl
    """

    def body():
        run_review_cli(dataset_path)

    _run(body)


@click.command()
@click.argument("dataset_path", type=click.Path(exists=True))
def dataset_validate_command(dataset_path: str):
    """Validate a dataset JSONL file's structure and field values.

    Exits non-zero if any record is invalid.

    Example:
      tokenleak dataset validate datasets/candidates.jsonl
    """

    def body():
        result = validate_dataset(dataset_path)
        print_validate_report(result)
        if not result.ok:
            raise SystemExit(1)

    _run(body)


@click.command()
@click.argument("dataset_path", type=click.Path(exists=True))
def dataset_stats_command(dataset_path: str):
    """Show review progress and label statistics for a dataset JSONL file.

    Example:
      tokenleak dataset stats datasets/candidates.jsonl
    """

    def body():
        print_stats_report(compute_stats(dataset_path))

    _run(body)


@click.command()
@click.argument("dataset_path", type=click.Path(exists=True))
@click.option("--out", "out_dir", type=click.Path(), required=True, help="Directory to write the splits into")
@click.option("--train", type=float, default=DEFAULT_TRAIN, show_default=True, help="Train split ratio")
@click.option(
    "--validation", type=float, default=DEFAULT_VALIDATION, show_default=True, help="Validation split ratio"
)
@click.option("--test", type=float, default=DEFAULT_TEST, show_default=True, help="Test split ratio")
@click.option("--seed", type=int, default=42, show_default=True, help="Deterministic shuffle seed")
def dataset_split_command(dataset_path: str, out_dir: str, train: float, validation: float, test: float, seed: int):
    """Split a verified dataset into train/validation/test, by session.

    Only human-verified, non-rejected records with a valid verified_label
    are eligible. Splitting happens at the session level — every record
    from one session_id always lands in the same split — so near-identical
    windows from the same session never leak across sets.

    Example:
      tokenleak dataset split datasets/verified.jsonl --out datasets/splits --seed 42
    """

    def body():
        records, errors = load_jsonl_tolerant(dataset_path)
        result = split_dataset(records, train=train, validation=validation, test=test, seed=seed)
        paths = write_splits(result, out_dir)
        for line_no, message in errors:
            click.echo(f"Warning: line {line_no}: {message}", err=True)
        print_split_summary(paths, result)

    _run(body)


@click.group()
def dataset_group():
    """Build, review, validate, and split the TokenLeak dataset."""
    pass


@click.command("quality")
@click.argument("dataset_path", type=click.Path(exists=True))
def dataset_quality_command(dataset_path: str):
    """Report transparent dataset quality checks: label support, class
    imbalance, duplicate/near-identical records, missing event windows or
    features, and session concentration. No single "quality score" — every
    number here is a plain, traceable count.

    Example:
      tokenleak dataset quality datasets/candidates.jsonl
    """

    def body():
        print_quality_report(compute_quality(dataset_path))

    _run(body)


@click.command("prepare-training")
@click.argument("dataset_path", type=click.Path(exists=True))
@click.option("--output", type=click.Path(), required=True, help="Where to write the training JSONL")
@click.option(
    "--format",
    "fmt",
    type=click.Choice(SUPPORTED_FORMATS),
    default="canonical",
    show_default=True,
    help="canonical: input/target pairs. messages: system/user/assistant chat format.",
)
@click.option("--force", is_flag=True, help="Overwrite --output if it already exists")
def dataset_prepare_training_command(dataset_path: str, output: str, fmt: str, force: bool):
    """Convert human-verified dataset records into a supervised training
    format. Only benchmark-ready records are included; candidate_label,
    review_status, and human_verified never appear in the output — only
    verified_label (as the target) and model-input fields. See docs/MODELS.md.

    Example:
      tokenleak dataset prepare-training datasets/splits/train.jsonl --output datasets/training/train.jsonl
    """

    def body():
        if os.path.exists(output) and not force:
            raise ValueError(f"{output} already exists. Pass --force to overwrite.")
        training_records, errors = prepare_training_from_file(dataset_path, fmt=fmt)
        for line_no, message in errors:
            click.echo(f"Warning: line {line_no}: {message}", err=True)
        write_jsonl(training_records, output)
        click.echo(f"Wrote {len(training_records)} training example(s) to: {output}")

    _run(body)


@click.command("collect-claude")
@click.argument("input_dir", type=click.Path(exists=True, file_okay=False))
@click.option("--output", "output_path", type=click.Path(), required=True, help="Dataset JSONL to append new candidates to")
@click.option("--redact", is_flag=True, help="Redact file/message/shell content and local paths")
@click.option(
    "--no-content",
    is_flag=True,
    help="Exclude raw text/file contents/tool results entirely, keeping only structural fields",
)
@_pricing_option
def dataset_collect_claude_command(input_dir: str, output_path: str, redact: bool, no_content: bool, pricing_path: str):
    """Recursively collect candidate findings from every Claude Code JSONL
    transcript under INPUT_DIR (e.g. ~/.claude/projects), appending new
    (non-duplicate) records to --output. Safe to re-run: records already
    present are never re-appended, identified by a stable record_id derived
    from source/session/window/label — never from the local file path.

    Example:
      tokenleak dataset collect-claude ~/.claude/projects --output datasets/raw/candidates.jsonl
    """

    def body():
        pricing = load_pricing(pricing_path)
        result = collect_claude_dataset(input_dir, output_path, redact=redact, no_content=no_content, pricing=pricing)
        print_collection_report(result)

    _run(body)


@click.command("freeze")
@click.argument("dataset_path", type=click.Path(exists=True))
@click.option("--name", required=True, help="Dataset name, e.g. tokenleak-v1")
@click.option("--out", "out_dir", type=click.Path(), required=True, help="Directory to write the frozen dataset into")
@click.option("--train", type=float, default=DEFAULT_TRAIN, show_default=True, help="Train split ratio")
@click.option(
    "--validation", type=float, default=DEFAULT_VALIDATION, show_default=True, help="Validation split ratio"
)
@click.option("--test", type=float, default=DEFAULT_TEST, show_default=True, help="Test split ratio")
@click.option("--seed", type=int, default=42, show_default=True, help="Deterministic shuffle seed")
@click.option("--force", is_flag=True, help="Overwrite --out if it already exists and is non-empty")
def dataset_freeze_command(
    dataset_path: str, name: str, out_dir: str, train: float, validation: float, test: float, seed: int, force: bool
):
    """Freeze a reviewed dataset into an immutable, versioned snapshot:
    validates the input, keeps only benchmark-ready records, splits by
    session, and writes full/train/validation/test.jsonl + manifest.json
    (with a SHA-256 hash per split for later tamper detection). Small
    datasets produce warnings, never a refusal to freeze.

    Example:
      tokenleak dataset freeze datasets/reviewed.jsonl --name tokenleak-v1 --out datasets/tokenleak-v1 --seed 42
    """

    def body():
        result = freeze_dataset(
            dataset_path, name=name, out_dir=out_dir, train=train, validation=validation, test=test, seed=seed, force=force
        )
        print_freeze_report(result)

    _run(body)


dataset_group.add_command(dataset_review_command, name="review")
dataset_group.add_command(dataset_validate_command, name="validate")
dataset_group.add_command(dataset_stats_command, name="stats")
dataset_group.add_command(dataset_split_command, name="split")
dataset_group.add_command(dataset_quality_command, name="quality")
dataset_group.add_command(dataset_prepare_training_command, name="prepare-training")
dataset_group.add_command(dataset_collect_claude_command, name="collect-claude")
dataset_group.add_command(dataset_freeze_command, name="freeze")


def _build_runner(runtime: str, model_name: str, endpoint: str | None, system_name: str | None = None):
    """The one place a runtime name turns into a runner instance. Adding a
    third runtime only touches this function plus a new tokenleak.models
    module — nothing else in the CLI or benchmark code needs to change.
    ``system_name`` lets the same runtime report as a different system in
    benchmark results — e.g. `transformers` running a base model vs. the
    same runtime loading a `tokenleak train run` checkpoint should be
    labeled `base_local_model` and `tokenleak_finetuned` respectively, not
    both "transformers"."""
    if runtime == "ollama":
        kwargs = {"endpoint": endpoint} if endpoint else {}
        if system_name:
            kwargs["system_name"] = system_name
        return OllamaRunner(model_name, **kwargs)
    if runtime == "transformers":
        kwargs = {"system_name": system_name} if system_name else {}
        return TransformersRunner(model_name, **kwargs)
    raise ValueError(f"Unsupported runtime: {runtime!r} (supported: {', '.join(_SUPPORTED_RUNTIMES)})")


_runtime_option = click.option(
    "--runtime",
    type=click.Choice(_SUPPORTED_RUNTIMES),
    default="ollama",
    show_default=True,
    help="Local inference runtime (transformers loads a local model/checkpoint directly, no server needed)",
)
_model_option = click.option(
    "--model", "model_name", required=True, help="Model name/tag (ollama) or local model/checkpoint path (transformers)"
)
_endpoint_option = click.option(
    "--endpoint",
    default=None,
    help=f"Override the runtime's localhost endpoint, ollama only (default: {DEFAULT_ENDPOINT}). Must be localhost.",
)
_system_name_option = click.option(
    "--system-name",
    "system_name",
    default=None,
    help="Override the reported system name, e.g. tokenleak_finetuned for a fine-tuned checkpoint "
    "(default: base_local_model)",
)


@click.command("check")
@_runtime_option
@_model_option
@_endpoint_option
@click.option("--json", "as_json", is_flag=True, help="Output machine-readable JSON")
def model_check_command(runtime: str, model_name: str, endpoint: str, as_json: bool):
    """Check whether a local inference runtime (and model) is reachable.

    Never downloads or starts anything. localhost-only: passing a
    non-local --endpoint is refused before any request is made.

    Example:
      tokenleak model check --runtime ollama --model gemma3:4b
    """

    def body():
        runner = _build_runner(runtime, model_name, endpoint)
        status = runner.check()
        if as_json:
            click.echo(json.dumps(status.to_dict(), indent=2))
        else:
            print_model_check_report(status)
        if not status.available or status.model_available is False:
            raise SystemExit(1)

    _run(body)


@click.command("classify")
@click.argument("dataset_path", type=click.Path(exists=True))
@click.option("--index", type=int, default=0, show_default=True, help="0-based record index in the dataset file")
@_runtime_option
@_model_option
@_endpoint_option
@_system_name_option
@click.option("--json", "as_json", is_flag=True, help="Output machine-readable JSON")
def model_classify_command(
    dataset_path: str, index: int, runtime: str, model_name: str, endpoint: str, system_name: str, as_json: bool
):
    """Classify one dataset record with a local model, for debugging model
    behavior before running a full benchmark. Ground truth is never shown
    to the model — only displayed afterward, for comparison.

    Example:
      tokenleak model classify datasets/candidates.jsonl --index 0 --runtime ollama --model gemma3:4b
    """

    def body():
        records = load_jsonl_strict(dataset_path)
        if not records:
            raise ValueError(f"{dataset_path} has no records.")
        if not (0 <= index < len(records)):
            raise ValueError(f"--index {index} out of range (dataset has {len(records)} record(s), 0-based)")
        record = records[index]
        model_input = build_model_input(record)
        runner = _build_runner(runtime, model_name, endpoint, system_name)
        prediction = runner.classify(model_input)
        if as_json:
            click.echo(
                json.dumps(
                    {
                        "input": model_input.to_prompt_dict(),
                        "prediction": prediction.to_dict(),
                        "verified_label": record.get("verified_label"),
                    },
                    indent=2,
                )
            )
        else:
            print_model_classify_report(model_input, prediction, verified_label=record.get("verified_label"))

    _run(body)


@click.command("benchmark")
@click.argument("dataset_path", type=click.Path(exists=True))
@_runtime_option
@_model_option
@_endpoint_option
@_system_name_option
@click.option("--prompt-version", default="v1", show_default=True, help="Classifier prompt version")
@click.option("--json", "as_json", is_flag=True, help="Output machine-readable JSON")
@click.option("--output", type=click.Path(), default=None, help="Write the JSON benchmark result to this path")
@click.option("--force", is_flag=True, help="Overwrite --output if it already exists")
def model_benchmark_command(
    dataset_path: str,
    runtime: str,
    model_name: str,
    endpoint: str,
    system_name: str,
    prompt_version: str,
    as_json: bool,
    output: str,
    force: bool,
):
    """Benchmark a local model (base or fine-tuned) against human-reviewed
    ground truth, using the same metric definitions as `tokenleak
    benchmark`. Only benchmark-ready records are scored; invalid model
    responses count as wrong. See docs/MODELS.md and docs/BENCHMARK.md.

    Example:
      tokenleak model benchmark datasets/splits/test.jsonl --runtime ollama --model gemma3:4b \\
        --output benchmarks/gemma3-4b-base.json

      tokenleak model benchmark datasets/tokenleak-v1/test.jsonl --runtime transformers \\
        --model models/tokenleak-model-1 --system-name tokenleak_finetuned \\
        --output benchmarks/tokenleak-model-1.json
    """

    def body():
        if output and os.path.exists(output) and not force:
            raise ValueError(f"{output} already exists. Pass --force to overwrite.")
        runner = _build_runner(runtime, model_name, endpoint, system_name)
        status = runner.check()
        if not status.available:
            raise ValueError(status.detail or f"Local {runtime} runtime not available.")
        if status.model_available is False:
            raise ValueError(status.detail or f"Model {model_name!r} not available locally.")

        result, _predictions = run_model_benchmark_from_file(dataset_path, runner, prompt_version=prompt_version)
        payload = json.dumps(result.to_dict(), indent=2)

        if output:
            os.makedirs(os.path.dirname(output) or ".", exist_ok=True)
            with open(output, "w") as f:
                f.write(payload)
            click.echo(f"Benchmark result saved to: {output}")

        if as_json:
            click.echo(payload)
        else:
            print_model_benchmark_report(result)

    _run(body)


@click.group()
def model_group():
    """Run and evaluate a local base model against the TokenLeak taxonomy.

    Local inference only (currently Ollama, over localhost). No cloud
    fallback, no automatic downloads, no API keys. See docs/MODELS.md.
    """
    pass


model_group.add_command(model_check_command, name="check")
model_group.add_command(model_classify_command, name="classify")
model_group.add_command(model_benchmark_command, name="benchmark")


class _DefaultGroup(click.Group):
    """A click.Group that falls back to a designated subcommand when the
    first argument doesn't name a known subcommand — so `tokenleak
    benchmark <dataset.jsonl>` keeps working exactly as before adding
    `tokenleak benchmark compare`, without a wrapper command name."""

    def __init__(self, *args, default_command: str, **kwargs):
        super().__init__(*args, **kwargs)
        self.default_command = default_command

    def resolve_command(self, ctx, args):
        try:
            return super().resolve_command(ctx, args)
        except click.UsageError:
            return super().resolve_command(ctx, [self.default_command, *args])


@click.command("run")
@click.argument("dataset_path", type=click.Path(exists=True))
@click.option("--json", "as_json", is_flag=True, help="Output machine-readable JSON")
def benchmark_run_command(dataset_path: str, as_json: bool):
    """Evaluate deterministic TokenLeak detectors against human-reviewed
    ground truth in a dataset JSONL file.

    Only benchmark-ready records (human-verified, not rejected, with a
    valid verified_label) are scored. Predictions come from each record's
    stored candidate_label — the deterministic detector's own output at
    export time — never re-invented. See docs/BENCHMARK.md.

    Example:
      tokenleak benchmark datasets/splits/test.jsonl
      tokenleak benchmark datasets/splits/test.jsonl --json
    """

    def body():
        result = run_benchmark_from_file(dataset_path)
        if as_json:
            click.echo(json.dumps(result.to_dict(), indent=2))
        else:
            print_benchmark_report(result)

    _run(body)


@click.command("compare")
@click.argument("result_paths", nargs=-1, required=True, type=click.Path(exists=True))
@click.option("--json", "as_json", is_flag=True, help="Output machine-readable JSON")
def benchmark_compare_command(result_paths: tuple, as_json: bool):
    """Compare two or more benchmark result JSON files side by side (from
    `tokenleak benchmark` and/or `tokenleak model benchmark`).

    Example:
      tokenleak benchmark compare benchmarks/rules.json benchmarks/base-model.json
    """

    def body():
        if len(result_paths) < 2:
            raise ValueError("Provide at least two benchmark result files to compare.")
        results = []
        for path in result_paths:
            with open(path) as f:
                try:
                    results.append(json.load(f))
                except json.JSONDecodeError as e:
                    raise ValueError(f"{path}: invalid JSON: {e}") from e
        comparison = compare_benchmarks(results)
        if as_json:
            click.echo(json.dumps(comparison.to_dict(), indent=2))
        else:
            print_benchmark_comparison(comparison)

    _run(body)


benchmark_group = _DefaultGroup(name="benchmark", default_command="run")
benchmark_group.help = (
    "Evaluate TokenLeak systems against human-reviewed ground truth.\n\n"
    "`tokenleak benchmark <dataset.jsonl>` scores the deterministic detectors "
    "directly (shorthand for `benchmark run`); `tokenleak benchmark compare` "
    "compares two or more saved JSON results."
)
benchmark_group.add_command(benchmark_run_command, name="run")
benchmark_group.add_command(benchmark_compare_command, name="compare")


@click.command("check")
@click.option("--dataset", "dataset_dir", type=click.Path(exists=True, file_okay=False), required=True)
@click.option("--model", "model_path", required=True, help="Local base model path (never downloaded automatically)")
@click.option("--json", "as_json", is_flag=True, help="Output machine-readable JSON")
def train_check_command(dataset_dir: str, model_path: str, as_json: bool):
    """Preflight checks before fine-tuning: frozen dataset splits present
    and hash-verified, enough training records, model path exists,
    training dependencies available, and device (CUDA/MPS/CPU) detected.
    Works even without the [train] extras installed — it tells you exactly
    what to install.

    Example:
      tokenleak train check --dataset datasets/tokenleak-v1 --model /models/gemma-2b
    """

    def body():
        report = run_preflight(dataset_dir, model_path)
        if as_json:
            click.echo(json.dumps(report.to_dict(), indent=2))
        else:
            print_preflight_report(report)
        if not report.ok:
            raise SystemExit(1)

    _run(body)


@click.command("run")
@click.option("--dataset", "dataset_dir", type=click.Path(exists=True, file_okay=False), required=True)
@click.option("--model", "model_path", required=True, help="Local base model path (never downloaded automatically)")
@click.option("--config", "config_path", type=click.Path(exists=True), required=True)
@click.option("--output", "output_dir", type=click.Path(), required=True)
@click.option("--seed", type=int, default=None, help="Override the config file's training seed")
@click.option("--runs-dir", type=click.Path(), default="runs", show_default=True, help="Where to record this run")
def train_run_command(dataset_dir: str, model_path: str, config_path: str, output_dir: str, seed: int, runs_dir: str):
    """Fine-tune a local LoRA adapter on the TokenLeak classification task.

    Uses ONLY train.jsonl and validation.jsonl from --dataset — test.jsonl
    is never opened here. Requires the [train] extras
    (pip install -e ".[train]") and a model already prepared locally; runs
    the same preflight checks as `tokenleak train check` first and refuses
    to proceed if they fail.

    Example:
      tokenleak train run --dataset datasets/tokenleak-v1 --model /models/gemma-2b \\
        --config training/configs/tokenleak-small.yaml --output models/tokenleak-model-1
    """

    def body():
        preflight = run_preflight(dataset_dir, model_path)
        print_preflight_report(preflight)
        if not preflight.ok:
            raise SystemExit(1)
        config = load_config(config_path)
        result = run_training(
            dataset_dir, model_path, config, output_dir, seed=seed, config_path=config_path, runs_dir=runs_dir
        )
        print_training_result(result)

    _run(body)


@click.command("merge")
@click.argument("model_dir", type=click.Path(exists=True, file_okay=False))
@click.option("--output", "output_dir", type=click.Path(), required=True)
def train_merge_command(model_dir: str, output_dir: str):
    """Optional: merge a trained LoRA adapter into its base model, producing
    one standalone checkpoint. Not required to use the checkpoint — see
    docs/MODELS.md — only useful for a tool that can't load a base model +
    adapter separately. Requires the [train] extras.
    """

    def body():
        result_dir = merge_adapter(model_dir, output_dir)
        click.echo(f"Merged checkpoint written to: {result_dir}")

    _run(body)


@click.group()
def train_group():
    """Local LoRA fine-tuning for the TokenLeak classifier — no cloud
    training, no hosted GPUs, no automatic model download. See
    docs/TRAINING.md."""
    pass


train_group.add_command(train_check_command, name="check")
train_group.add_command(train_run_command, name="run")
train_group.add_command(train_merge_command, name="merge")


@click.group()
def cli():
    """TokenLeak: Find the bugs behind your LLM bill spikes."""
    pass


cli.add_command(analyze_command, name="analyze")
cli.add_command(analyze_real_command, name="analyze-real")
cli.add_command(goal_command, name="goal")
cli.add_command(inspect_command, name="inspect")
cli.add_command(dataset_group, name="dataset")
cli.add_command(benchmark_group, name="benchmark")
cli.add_command(model_group, name="model")
cli.add_command(train_group, name="train")


if __name__ == "__main__":
    cli()
