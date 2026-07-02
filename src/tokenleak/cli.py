import os

import click

from tokenleak.analyzer import analyze, compare as compare_analysis, load_csv, normalize_csv
from tokenleak.report import print_report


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
def analyze_command(input_csv: str, compare: str, out: str):
    """Analyze token usage and cost from CSV file.

    Example:
      tokenleak analyze usage.csv --compare previous.csv --out reports/report.txt
    """
    try:
        # Load current data
        records = load_csv(input_csv)
        current = analyze(records)

        # Compare with previous if provided
        comparison = None
        if compare:
            prev_records = load_csv(compare)
            prev_analysis = analyze(prev_records)
            comparison = compare_analysis(current, prev_analysis)

        # Print report
        print_report(current, comparison, out)

    except FileNotFoundError as e:
        click.echo(f"Error: File not found - {e}", err=True)
        exit(1)
    except ValueError as e:
        click.echo(f"Error: {e}", err=True)
        exit(1)
    except Exception as e:
        click.echo(f"Error: {e}", err=True)
        exit(1)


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
def analyze_real_command(input_csv: str, compare: str, out: str):
    """Analyze real usage data (auto-detects format, normalizes, analyzes).

    Supports OpenAI-style, generic app logs, or TokenLeak native format.

    Example:
      tokenleak analyze-real raw_usage.csv --compare raw_previous.csv --out reports/
    """
    try:
        # Create output directory
        output_dir = out or "."
        if out:
            os.makedirs(output_dir, exist_ok=True)

        # Normalize input files
        normalized_current = os.path.join(output_dir, "normalized_current.csv")
        normalized_previous = os.path.join(output_dir, "normalized_previous.csv")

        click.echo(f"Normalizing {input_csv}...")
        normalize_csv(input_csv, normalized_current)

        if compare:
            click.echo(f"Normalizing {compare}...")
            normalize_csv(compare, normalized_previous)
        else:
            normalized_previous = None

        # Run analysis on normalized files
        records = load_csv(normalized_current)
        current = analyze(records)

        comparison = None
        if normalized_previous:
            prev_records = load_csv(normalized_previous)
            prev_analysis = analyze(prev_records)
            comparison = compare_analysis(current, prev_analysis)

        # Generate report path
        report_path = os.path.join(output_dir, "analysis.txt") if out else None

        # Print report
        print_report(current, comparison, report_path)

    except FileNotFoundError as e:
        click.echo(f"Error: File not found - {e}", err=True)
        exit(1)
    except ValueError as e:
        click.echo(f"Error: {e}", err=True)
        exit(1)
    except Exception as e:
        click.echo(f"Error: {e}", err=True)
        exit(1)


@click.group()
def cli():
    """TokenLeak: Find the bugs behind your LLM bill spikes."""
    pass


cli.add_command(analyze_command, name="analyze")
cli.add_command(analyze_real_command, name="analyze-real")


if __name__ == "__main__":
    cli()
