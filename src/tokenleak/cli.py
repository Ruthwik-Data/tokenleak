import json
import os
import tempfile

import click

from tokenleak.analyzer import analyze, compare as compare_analysis, load_csv, normalize_csv
from tokenleak.benchmark import run_benchmark_from_file
from tokenleak.dataset import compute_stats, run_review_cli, split_dataset, validate_dataset, write_splits
from tokenleak.dataset.io import load_jsonl_tolerant
from tokenleak.dataset.split import DEFAULT_TEST, DEFAULT_TRAIN, DEFAULT_VALIDATION
from tokenleak.goals import evaluate_goal
from tokenleak.inspect import build_dataset_records, inspect_trace, write_dataset_jsonl
from tokenleak.pricing import load_pricing
from tokenleak.report import (
    print_benchmark_report,
    print_goal_report,
    print_inspect_report,
    print_report,
    print_split_summary,
    print_stats_report,
    print_validate_report,
)
from tokenleak.traces import parse_claude_jsonl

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
    except ValueError as e:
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


dataset_group.add_command(dataset_review_command, name="review")
dataset_group.add_command(dataset_validate_command, name="validate")
dataset_group.add_command(dataset_stats_command, name="stats")
dataset_group.add_command(dataset_split_command, name="split")


@click.command()
@click.argument("dataset_path", type=click.Path(exists=True))
@click.option("--json", "as_json", is_flag=True, help="Output machine-readable JSON")
def benchmark_command(dataset_path: str, as_json: bool):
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


@click.group()
def cli():
    """TokenLeak: Find the bugs behind your LLM bill spikes."""
    pass


cli.add_command(analyze_command, name="analyze")
cli.add_command(analyze_real_command, name="analyze-real")
cli.add_command(goal_command, name="goal")
cli.add_command(inspect_command, name="inspect")
cli.add_command(dataset_group, name="dataset")
cli.add_command(benchmark_command, name="benchmark")


if __name__ == "__main__":
    cli()
