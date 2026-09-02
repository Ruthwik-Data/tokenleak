import os

import click

from tokenleak.analyzer import get_recommendations
from tokenleak.goals.models import GoalResult
from tokenleak.inspect.models import InspectResult

_SOURCE_LABELS = {"claude_code": "Claude Code"}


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

    # Estimated (unknown) models
    estimated = current.get("estimated_models", [])
    if estimated:
        lines.append("⚠️  ESTIMATED (UNKNOWN) MODELS")
        lines.append("-" * 70)
        lines.append("  These models are not in the pricing table; cost is a fallback estimate:")
        for m in estimated[:10]:
            lines.append(f"    - {m}")
        lines.append("  Pass --pricing <file> with real rates for accuracy.")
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


def print_goal_report(result: GoalResult, output_path: str = None):
    """Print the TOKENLEAK GOAL report for a GoalResult."""
    lines = []

    lines.append("TOKENLEAK GOAL")
    lines.append("-" * 40)
    lines.append(f"Current cost              {format_currency(result.current_cost)}")
    if result.target_cost is not None:
        lines.append(f"Target                    {format_currency(result.target_cost)}")
        lines.append(f"Reduction needed          {format_currency(result.required_reduction)}")
        lines.append(f"Required reduction        {format_percent(result.required_reduction_pct)}")
    lines.append(f"Detected avoidable spend  {format_currency(result.detected_avoidable_cost)}")
    lines.append(f"STATUS                     {result.status.label}")
    lines.append("")

    if result.findings:
        lines.append("TOP OPPORTUNITIES")
        for i, finding in enumerate(result.findings[:5], 1):
            title = finding.type.upper().replace("_", " ")
            lines.append(f"{i}. {title}")
            lines.append(f"   Estimated saving       {format_currency(finding.estimated_avoidable_cost)}")
            lines.append(f"   Evidence               {finding.evidence.get('summary', '')}")
            lines.append(f"   Recommendation         {finding.recommendation}")
        lines.append("")
    else:
        lines.append("No specific savings opportunities detected in this data.")
        lines.append("")

    lines.append("PROJECTED COST AFTER IDENTIFIED FIXES")
    lines.append(format_currency(result.projected_cost))

    if result.notes:
        lines.append("")
        lines.append("NOTES")
        for note in result.notes:
            lines.append(f"  - {note}")

    report = "\n".join(lines)
    if output_path:
        if output_path.endswith("/") or os.path.isdir(output_path):
            output_path = os.path.join(output_path, "goal.txt")
        os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
        with open(output_path, "w") as f:
            f.write(report)
        click.echo(f"Report saved to: {output_path}")
    else:
        click.echo(report)


def print_inspect_report(result: InspectResult, output_path: str = None):
    """Print the TOKENLEAK INSPECT report for an InspectResult."""
    lines = []

    lines.append("TOKENLEAK INSPECT")
    lines.append("-" * 40)
    lines.append(f"Source                  {_SOURCE_LABELS.get(result.source, result.source)}")
    lines.append(f"Session                 {result.session_id or 'unknown'}")
    lines.append(f"Events                  {result.event_count}")
    lines.append(f"Tool calls              {result.tool_call_count}")
    lines.append(f"Input tokens            {format_thousands(result.input_tokens)}")
    lines.append(f"Output tokens           {format_thousands(result.output_tokens)}")
    lines.append("")

    if result.findings:
        lines.append("FINDINGS")
        for i, finding in enumerate(result.findings, 1):
            title = finding.type.upper().replace("_", " ")
            lines.append(f"{i}. {title:<30}{finding.severity.upper()}")
            lines.append("   Evidence")
            lines.append(f"     {finding.evidence.get('summary', '')}")
            if finding.estimated_avoidable_tokens:
                lines.append(
                    f"   Estimated wasted tokens   {format_thousands(finding.estimated_avoidable_tokens)}"
                )
            if finding.evidence.get("cost_available") and finding.estimated_avoidable_cost > 0:
                lines.append(f"   Estimated avoidable cost  {format_currency(finding.estimated_avoidable_cost)}")
            lines.append("   Recommendation")
            lines.append(f"     {finding.recommendation}")
            lines.append("")
    else:
        lines.append("No specific issues detected in this trace.")
        lines.append("")

    if result.notes:
        lines.append("NOTES")
        for note in result.notes:
            lines.append(f"  - {note}")

    report = "\n".join(lines)
    if output_path:
        if output_path.endswith("/") or os.path.isdir(output_path):
            output_path = os.path.join(output_path, "inspect.txt")
        os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
        with open(output_path, "w") as f:
            f.write(report)
        click.echo(f"Report saved to: {output_path}")
    else:
        click.echo(report)
