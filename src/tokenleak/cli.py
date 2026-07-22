import os
import tempfile

import click

from tokenleak.analyzer import analyze, compare as compare_analysis, load_csv, normalize_csv
from tokenleak.pricing import load_pricing
from tokenleak.report import print_report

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


@click.group()
def cli():
    """TokenLeak: Find the bugs behind your LLM bill spikes."""
    pass


cli.add_command(analyze_command, name="analyze")
cli.add_command(analyze_real_command, name="analyze-real")


if __name__ == "__main__":
    cli()
