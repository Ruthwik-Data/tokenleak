import os

import click

from tokenleak.analyzer import get_recommendations
from tokenleak.benchmark.compare import ComparisonResult
from tokenleak.benchmark.runner import BenchmarkResult
from tokenleak.dataset.collect import CollectionResult
from tokenleak.dataset.freeze import FreezeResult
from tokenleak.dataset.quality import QualityReport
from tokenleak.dataset.split import SplitResult
from tokenleak.dataset.stats import DatasetStats
from tokenleak.dataset.validate import ValidationResult
from tokenleak.goals.models import GoalResult
from tokenleak.inspect.models import InspectResult
from tokenleak.models.benchmark import ModelBenchmarkResult
from tokenleak.models.schemas import ModelInput, ModelPrediction, RuntimeStatus
from tokenleak.training.preflight import PreflightReport
from tokenleak.training.train import TrainingResult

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


def print_validate_report(result: ValidationResult) -> None:
    lines = [
        "TOKENLEAK DATASET VALIDATION",
        "-" * 30,
        f"Records                 {result.total}",
        f"Valid                   {result.valid}",
        f"Invalid                 {result.invalid}",
        f"Human verified          {result.human_verified}",
        f"Benchmark ready         {result.benchmark_ready}",
    ]
    if result.errors:
        lines.append("Errors:")
        for line_no, message in result.errors:
            lines.append(f"  line {line_no}  {message}")
    click.echo("\n".join(lines))


def print_stats_report(stats: DatasetStats) -> None:
    lines = [
        "TOKENLEAK DATASET",
        "-" * 30,
        f"Records                  {stats.total_records}",
        f"Reviewed                 {stats.reviewed}",
        f"Unreviewed               {stats.unreviewed}",
        f"  Accepted               {stats.accepted}",
        f"  Changed                {stats.changed}",
        f"  Normal                 {stats.normal}",
        f"  Rejected               {stats.rejected}",
        f"  Skipped                {stats.skipped}",
        f"Human verified           {stats.human_verified}",
        f"Sessions                 {stats.unique_sessions}",
    ]
    if stats.verified_label_counts:
        lines.append("Verified labels")
        for label, count in sorted(stats.verified_label_counts.items(), key=lambda kv: kv[0]):
            lines.append(f"  {label:<24} {count}")
    if stats.candidate_label_counts:
        lines.append("Candidate labels")
        for label, count in sorted(stats.candidate_label_counts.items(), key=lambda kv: kv[0]):
            lines.append(f"  {label:<24} {count}")
    if stats.agreement_rate is not None:
        lines.append(f"Heuristic agreement      {stats.agreement_rate * 100:.1f}%")
    else:
        lines.append("Heuristic agreement      n/a (no human-verified records yet)")
    if stats.warnings:
        lines.append("Warnings:")
        for warning in stats.warnings:
            lines.append(f"  - {warning}")
    click.echo("\n".join(lines))


def print_split_summary(paths: dict, result: SplitResult) -> None:
    lines = ["TOKENLEAK DATASET SPLIT", "-" * 30]
    ids = result.session_ids()
    for name in ("train", "validation", "test"):
        records = getattr(result, name)
        lines.append(
            f"{name.capitalize():<12} {len(records):>5} records  {len(ids[name]):>4} sessions  -> {paths[name]}"
        )
    if result.excluded_count:
        lines.append(f"Excluded     {result.excluded_count} record(s) not benchmark-ready")
    lines.append("Leakage check passed: no session_id appears in more than one split.")
    if result.warnings:
        lines.append("Warnings:")
        for warning in result.warnings:
            lines.append(f"  - {warning}")
    click.echo("\n".join(lines))


def _abbr(label: str, limit: int = 8) -> str:
    return label if len(label) <= limit else label[:limit]


def _label_metrics_table(labels_dict: dict) -> list[str]:
    lines = [f"{'Label':<22}{'Prec':>7}{'Recall':>9}{'F1':>7}{'Support':>9}"]
    for label in sorted(labels_dict):
        m = labels_dict[label]
        lines.append(f"{label:<22}{m['precision']:>7.2f}{m['recall']:>9.2f}{m['f1']:>7.2f}{m['support']:>9}")
    return lines


def _macro_accuracy_lines(macro: dict, acc: float) -> list[str]:
    return [
        f"{'Macro precision':<22}{macro['precision']:>7.2f}",
        f"{'Macro recall':<22}{macro['recall']:>7.2f}",
        f"{'Macro F1':<22}{macro['f1']:>7.2f}",
        f"{'Accuracy':<22}{acc:>7.2f}",
    ]


def _confusion_matrix_lines(matrix: dict, labels: list[str]) -> list[str]:
    if not labels:
        return []
    lines = ["Confusion matrix (rows = verified, columns = predicted):"]
    col_width = max(6, max(len(_abbr(label)) for label in labels))
    header = " " * 22 + "".join(f"{_abbr(label):>{col_width + 2}}" for label in labels)
    lines.append(header)
    for true_label in labels:
        row = matrix.get(true_label, {})
        cells = "".join(f"{row.get(pred, 0):>{col_width + 2}}" for pred in labels)
        lines.append(f"{true_label:<22}{cells}")
    return lines


def _warning_lines(warnings: list[str]) -> list[str]:
    if not warnings:
        return []
    return ["Warnings:"] + [f"  - {w}" for w in warnings]


def print_benchmark_report(result: BenchmarkResult) -> None:
    lines = [
        "TOKENLEAK BENCHMARK",
        "-" * 40,
        f"Dataset records          {result.total_records}",
        f"Verified examples        {result.verified_examples}",
        f"Sessions                 {result.sessions}",
        f"Prediction mode          {result.prediction_mode}",
        "",
    ]
    lines += _label_metrics_table(result.labels)
    lines.append("")
    lines += _macro_accuracy_lines(result.macro, result.accuracy)

    labels = sorted(result.labels)
    if labels:
        lines.append("")
        lines += _confusion_matrix_lines(result.confusion_matrix, labels)

    if result.warnings:
        lines.append("")
        lines += _warning_lines(result.warnings)

    click.echo("\n".join(lines))


def print_model_check_report(status: RuntimeStatus) -> None:
    lines = [
        f"Runtime            {status.runtime}",
        f"Endpoint           {status.endpoint}",
        f"Model              {status.model}",
    ]
    if not status.available:
        lines.append("Status             unavailable")
        click.echo("\n".join(lines))
        click.echo("")
        click.echo(status.detail or f"Local {status.runtime} runtime not available.")
        return
    if status.model_available is False:
        lines.append("Status             model not found")
        click.echo("\n".join(lines))
        click.echo("")
        click.echo(status.detail)
        return
    lines.append("Status             available")
    click.echo("\n".join(lines))


def print_model_classify_report(
    model_input: ModelInput, prediction: ModelPrediction, *, verified_label: str | None = None
) -> None:
    lines = [
        "TOKENLEAK MODEL CLASSIFY",
        "-" * 40,
        f"Source             {model_input.source}",
        f"Events             {len(model_input.events)}",
        f"Runtime            {prediction.runtime}",
        f"Model              {prediction.model}",
        f"Prompt version     {prediction.prompt_version}",
        f"Latency            {prediction.latency_ms:.0f} ms",
        "",
    ]
    if prediction.valid:
        lines.append(f"Predicted label    {prediction.label}")
        if prediction.confidence is not None:
            lines.append(f"Confidence         {prediction.confidence:.2f}")
        if prediction.reason:
            lines.append(f"Reason             {prediction.reason}")
    else:
        lines.append(f"INVALID PREDICTION ({prediction.error})")
        if prediction.error_detail:
            lines.append(f"Detail             {prediction.error_detail}")
    if verified_label is not None:
        lines.append("")
        lines.append(f"Verified label     {verified_label}  (ground truth — not shown to the model)")
    click.echo("\n".join(lines))


def print_model_benchmark_report(result: ModelBenchmarkResult) -> None:
    lines = [
        "TOKENLEAK MODEL BENCHMARK",
        "-" * 40,
        f"System                   {result.system_name}",
        f"Runtime                  {result.runtime}",
        f"Model                    {result.model}",
        f"Prompt version           {result.prompt_version}",
        f"Dataset records          {result.total_records}",
        f"Verified examples        {result.verified_examples}",
        f"Sessions                 {result.sessions}",
        f"Invalid predictions      {result.invalid_predictions} ({result.invalid_prediction_rate * 100:.1f}%)",
        f"Latency (ms)             mean {result.latency_ms['mean']:.0f}  "
        f"p50 {result.latency_ms['p50']:.0f}  p95 {result.latency_ms['p95']:.0f}",
        "",
    ]
    lines += _label_metrics_table(result.labels)
    lines.append("")
    lines += _macro_accuracy_lines(result.macro, result.accuracy)

    labels = sorted(result.labels)
    if labels:
        lines.append("")
        lines += _confusion_matrix_lines(result.confusion_matrix, labels)

    if result.warnings:
        lines.append("")
        lines += _warning_lines(result.warnings)

    click.echo("\n".join(lines))


def print_benchmark_comparison(comparison: ComparisonResult) -> None:
    lines = ["TOKENLEAK BENCHMARK COMPARISON", "-" * 40]
    col_width = max(16, max((len(name) for name in comparison.systems), default=16) + 2)
    header = f"{'Metric':<22}" + "".join(f"{name:>{col_width}}" for name in comparison.systems)
    lines.append(header)
    lines.append(f"{'Accuracy':<22}" + "".join(f"{v:>{col_width}.2f}" for v in comparison.accuracy))
    lines.append(f"{'Macro Precision':<22}" + "".join(f"{v:>{col_width}.2f}" for v in comparison.macro["precision"]))
    lines.append(f"{'Macro Recall':<22}" + "".join(f"{v:>{col_width}.2f}" for v in comparison.macro["recall"]))
    lines.append(f"{'Macro F1':<22}" + "".join(f"{v:>{col_width}.2f}" for v in comparison.macro["f1"]))
    for label in sorted(comparison.labels):
        row = comparison.labels[label]
        cells = "".join(f"{v:>{col_width}.2f}" if v is not None else f"{'n/a':>{col_width}}" for v in row)
        lines.append(f"{label + ' F1':<22}{cells}")
    if comparison.warnings:
        lines.append("")
        lines += _warning_lines(comparison.warnings)
    click.echo("\n".join(lines))


def print_quality_report(report: QualityReport) -> None:
    lines = [
        "TOKENLEAK DATASET QUALITY",
        "-" * 40,
        f"Verified examples        {report.verified_examples}",
        f"Sessions                 {report.sessions}",
        "Label support",
    ]
    for label, count in sorted(report.label_support.items()):
        lines.append(f"  {label:<24} {count}")
    if report.warnings:
        lines.append("Warnings")
        for warning in report.warnings:
            lines.append(f"  ! {warning}")
    click.echo("\n".join(lines))


def print_collection_report(result: CollectionResult) -> None:
    lines = [
        "TOKENLEAK DATASET COLLECTION",
        "-" * 40,
        f"Files discovered         {result.files_discovered}",
        f"Files parsed             {result.files_parsed}",
        f"Files skipped            {result.files_skipped}",
        f"Sessions                 {result.sessions}",
        f"Candidate findings       {result.candidate_findings}",
    ]
    for label, count in sorted(result.label_counts.items()):
        lines.append(f"  {label:<24} {count}")
    lines.append(f"New records              {result.new_records}")
    lines.append(f"Existing records         {result.existing_records}")
    lines.append(f"Duplicates skipped       {result.duplicates_skipped}")
    lines.append(f"Content mode             {result.content_mode}")
    lines.append("Output")
    lines.append(f"  {result.output_path}")
    if result.warnings:
        lines.append("Warnings")
        for warning in result.warnings[:10]:
            lines.append(f"  ! {warning}")
        if len(result.warnings) > 10:
            lines.append(f"  ... and {len(result.warnings) - 10} more")
    click.echo("\n".join(lines))


def print_freeze_report(result: FreezeResult) -> None:
    manifest = result.manifest
    lines = [
        "TOKENLEAK DATASET FREEZE",
        "-" * 40,
        f"Name                     {manifest['dataset_name']}",
        f"Records                  {manifest['record_count']}",
        f"Sessions                 {manifest['session_count']}",
        f"Split seed               {manifest['split_seed']}",
        f"Content mode             {manifest['content_mode']}",
        "Label counts",
    ]
    for label, count in sorted(manifest["label_counts"].items()):
        lines.append(f"  {label:<24} {count}")
    lines.append("Splits")
    for split_name in ("train", "validation", "test"):
        split_info = manifest["splits"][split_name]
        lines.append(
            f"  {split_name:<12} {split_info['records']:>5} records  {split_info['sessions']:>4} sessions  "
            f"sha256={split_info['sha256'][:12]}…"
        )
    lines.append(f"Output directory: {result.out_dir}")
    if manifest["warnings"]:
        lines.append("Warnings")
        for warning in manifest["warnings"]:
            lines.append(f"  ! {warning}")
    click.echo("\n".join(lines))


def print_preflight_report(report: PreflightReport) -> None:
    env = report.environment
    lines = [
        "TOKENLEAK TRAINING PREFLIGHT",
        "-" * 40,
        f"Dataset                  {report.dataset_name or report.dataset_dir}",
        f"Train records            {report.train_records}",
        f"Validation records       {report.validation_records}",
        f"Manifest present         {'yes' if report.manifest_present else 'no'}",
        f"Hashes match             {'yes' if report.hashes_match else 'no'}",
        f"Model path               {report.model_path}",
        f"Model available          {'yes' if report.model_available else 'no'}",
        f"Training extras          {'available' if env.training_extras_available else 'missing'}",
    ]
    if not env.training_extras_available:
        lines.append(f"  Missing: {', '.join(env.missing_packages)}")
        lines.append('  Install: pip install -e ".[train]"')
    else:
        lines.append(f"Device                   {env.device} ({env.device_detail})")
    if report.warnings:
        lines.append("Warnings")
        for warning in report.warnings:
            lines.append(f"  ! {warning}")
    if report.errors:
        lines.append("Errors")
        for error in report.errors:
            lines.append(f"  ! {error}")
    lines.append(f"Status                   {'OK' if report.ok else 'FAILED'}")
    click.echo("\n".join(lines))


def print_training_result(result: TrainingResult) -> None:
    metrics = result.metrics
    lines = [
        "TOKENLEAK TRAINING COMPLETE",
        "-" * 40,
        f"Model name               {result.metadata['name']}",
        f"Base model               {result.metadata['base_model']}",
        f"Training examples        {metrics.num_train_examples}",
        f"Validation examples      {metrics.num_validation_examples}",
        f"Epochs completed         {metrics.epochs_completed}",
        f"Train loss               {metrics.train_loss}",
        f"Validation loss          {metrics.validation_loss}",
        f"Elapsed seconds          {metrics.elapsed_seconds:.1f}",
        f"Seed                     {result.metadata['training_seed']}",
        "Artifacts",
        f"  adapter:    {result.adapter_dir}",
        f"  metadata:   {result.metadata_path}",
        f"  metrics:    {result.metrics_path}",
    ]
    if result.run_dir:
        lines.append(f"  run record: {result.run_dir}")
    click.echo("\n".join(lines))
