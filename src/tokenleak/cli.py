import click
import os
from tokenleak.analyzer import load_csv, analyze, compare as compare_analysis, get_recommendations, normalize_csv


def format_currency(value: float) -> str:
    """Format value as currency."""
    return f"${value:.2f}"


def format_percent(value: float) -> str:
    """Format value as percentage."""
    return f"{value:.1f}%"


def format_thousands(value: int) -> str:
    """Format number with thousand separators."""
    return f"{value:,}"


def print_report(current: dict, comparison: dict = None, output_path: str = None):
    """Print formatted report."""
    lines = []

    # Header
    lines.append("=" * 70)
    lines.append("TokenLeak Cost Analysis Report")
    lines.append("=" * 70)
    lines.append("")

    # Total cost
    lines.append("TOTAL COST")
    lines.append("-" * 70)
    lines.append(f"  Current:      {format_currency(current.get('total_cost', 0))}")
    if comparison:
        prev_cost = comparison.get("prev_cost", 0)
        lines.append(f"  Previous:     {format_currency(prev_cost)}")
        delta = comparison.get("cost_delta", 0)
        delta_pct = comparison.get("cost_delta_pct", 0)
        status = "🔴 SPIKE" if delta > 0 else "🟢 DOWN"

        # Show percentage only if previous cost was significant
        if prev_cost >= 0.01:
            lines.append(f"  Change:       {status} {format_currency(delta)} ({format_percent(delta_pct)})")
        else:
            lines.append(f"  Change:       {status} {format_currency(delta)} from near-zero baseline")
    lines.append(f"  Requests:     {format_thousands(current.get('record_count', 0))}")
    lines.append(f"  Tokens (in):  {format_thousands(current.get('total_tokens_in', 0))}")
    lines.append(
        f"  Tokens (out): {format_thousands(current.get('total_tokens_out', 0))}"
    )
    lines.append("")

    # By model
    lines.append("TOP EXPENSIVE MODELS")
    lines.append("-" * 70)
    by_model = current.get("by_model", {})
    if by_model:
        total = current.get("total_cost", 1)
        for i, (model, cost) in enumerate(list(by_model.items())[:5], 1):
            pct = (cost / total * 100) if total > 0 else 0
            lines.append(f"  {i}. {model:<40} {format_currency(cost):>12} ({pct:5.1f}%)")
    lines.append("")

    # By endpoint
    lines.append("TOP EXPENSIVE ENDPOINTS")
    lines.append("-" * 70)
    by_endpoint = current.get("by_endpoint", {})
    if by_endpoint:
        total = current.get("total_cost", 1)
        for i, (endpoint, cost) in enumerate(list(by_endpoint.items())[:5], 1):
            pct = (cost / total * 100) if total > 0 else 0
            endpoint_short = endpoint[:40] if len(endpoint) > 40 else endpoint
            lines.append(
                f"  {i}. {endpoint_short:<40} {format_currency(cost):>12} ({pct:5.1f}%)"
            )
    lines.append("")

    # By session
    lines.append("TOP EXPENSIVE SESSIONS/TRACES")
    lines.append("-" * 70)
    by_session = current.get("by_session", {})
    if by_session:
        total = current.get("total_cost", 1)
        for i, (session, cost) in enumerate(list(by_session.items())[:5], 1):
            pct = (cost / total * 100) if total > 0 else 0
            session_short = session[:40] if len(session) > 40 else session
            lines.append(
                f"  {i}. {session_short:<40} {format_currency(cost):>12} ({pct:5.1f}%)"
            )
    lines.append("")

    # Loop suspects
    loop_suspects = current.get("loop_suspects", {})
    if loop_suspects:
        lines.append("🔴 POSSIBLE AGENT LOOPS DETECTED")
        lines.append("-" * 70)
        for i, (session, count) in enumerate(list(loop_suspects.items())[:3], 1):
            session_short = session[:40] if len(session) > 40 else session
            lines.append(f"  {i}. {session_short:<40} {count} suspicious calls")
        lines.append("")

    # Long prompt warnings
    total_tokens_in = current.get("total_tokens_in", 0)
    avg_tokens_in = total_tokens_in / max(current.get("record_count", 1), 1)
    if avg_tokens_in > 5000:
        lines.append("⚠️  LONG PROMPT WARNING")
        lines.append("-" * 70)
        lines.append(f"  Average input tokens: {format_thousands(int(avg_tokens_in))}")
        lines.append("  Consider chunking or summarizing inputs")
        lines.append("")

    # Recommendations
    lines.append("RECOMMENDATIONS")
    lines.append("-" * 70)
    recs = get_recommendations(current)
    for i, rec in enumerate(recs, 1):
        lines.append(f"  {i}. {rec}")
    lines.append("")

    lines.append("=" * 70)

    # Output
    report = "\n".join(lines)
    if output_path:
        # If output_path is a directory, append analysis.txt
        if output_path.endswith("/") or os.path.isdir(output_path):
            output_path = os.path.join(output_path, "analysis.txt")

        # Create parent directories if needed
        os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)

        # Write report
        with open(output_path, "w") as f:
            f.write(report)
        click.echo(f"Report saved to: {output_path}")
    else:
        click.echo(report)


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
