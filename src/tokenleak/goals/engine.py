"""Deterministic goal engine: can this usage data hit a target cost, and why not?

All numbers here come from arithmetic over the input records and the pricing
table — nothing is inferred by an LLM. Detectors emit ``LeakFinding`` objects
(see models.py) so the same evaluation path can later accept findings from a
locally fine-tuned TokenLeak model without changing this module's contract.
"""

from __future__ import annotations

from collections import defaultdict
from statistics import mean

from tokenleak.goals.models import Goal, GoalResult, GoalStatus, LeakFinding

# Detector thresholds. Chosen to be conservative (flag only clearly excessive
# usage) rather than tuned against any one dataset.
CONTEXT_BLOAT_MIN_TOKENS = 3000
CONTEXT_BLOAT_MULTIPLIER = 1.5
HIGH_OUTPUT_MULTIPLIER = 3.0
HIGH_OUTPUT_MIN_TOKENS = 500
LOOP_TOKENS_OUT_MAX = 100
LOOP_TOKENS_IN_MIN = 500

HIGH_SEVERITY_COST_SHARE = 0.15
MEDIUM_SEVERITY_COST_SHARE = 0.05


def _model_rate(model: str, pricing: dict) -> dict:
    """Same prefix-match rule as pricing.get_cost, exposed for rate comparisons."""
    model_lower = (model or "").lower()
    for key in sorted(pricing["models"], key=len, reverse=True):
        if key in model_lower:
            return pricing["models"][key]
    return pricing["fallback"]


def _cost_for(model: str, tokens_in: int, tokens_out: int, pricing: dict) -> float:
    rate = _model_rate(model, pricing)
    return (tokens_in * rate["input"] + tokens_out * rate["output"]) / 1_000_000


def _is_known_model(model: str, pricing: dict) -> bool:
    """True if the model matches a real pricing-table entry (not the fallback)."""
    model_lower = (model or "").lower()
    return any(key in model_lower for key in pricing["models"])


def _severity(cost: float, total_cost: float) -> str:
    if total_cost <= 0:
        return "low"
    share = cost / total_cost
    if share >= HIGH_SEVERITY_COST_SHARE:
        return "high"
    if share >= MEDIUM_SEVERITY_COST_SHARE:
        return "medium"
    return "low"


def _detect_context_bloat(records: list[dict], pricing: dict, total_cost: float) -> LeakFinding | None:
    """Flag requests whose input tokens are far above the dataset's own average."""
    tokens_in_list = [int(r.get("tokens_in", 0) or 0) for r in records]
    if not tokens_in_list:
        return None
    avg_in = mean(tokens_in_list)
    threshold = max(CONTEXT_BLOAT_MIN_TOKENS, avg_in * CONTEXT_BLOAT_MULTIPLIER)

    idxs = []
    wasted_tokens = 0
    wasted_cost = 0.0
    for i, r in enumerate(records):
        tin = int(r.get("tokens_in", 0) or 0)
        if tin > threshold:
            excess = tin - threshold
            wasted_cost += _cost_for(r.get("model", "unknown"), excess, 0, pricing)
            wasted_tokens += int(excess)
            idxs.append(i)
    if not idxs:
        return None

    return LeakFinding(
        type="context_bloat",
        severity=_severity(wasted_cost, total_cost),
        confidence=1.0,
        evidence={
            "summary": f"High average input-token usage ({int(avg_in):,} avg); "
            f"{len(idxs)} of {len(records)} requests exceed {int(threshold):,} tokens",
            "average_input_tokens": round(avg_in, 1),
            "bloat_threshold_tokens": round(threshold, 1),
            "affected_requests": len(idxs),
            "total_requests": len(records),
        },
        estimated_avoidable_tokens=wasted_tokens,
        estimated_avoidable_cost=wasted_cost,
        recommendation="Reduce persistent context or summarize older context.",
        record_indices=tuple(idxs),
    )


def _detect_expensive_model_concentration(
    records: list[dict], pricing: dict, total_cost: float
) -> LeakFinding | None:
    """Flag a dominant, expensive model whose simplest (low-output) calls could
    plausibly run on the cheapest model already present in the dataset."""
    if not records or total_cost <= 0:
        return None

    by_model_cost: dict = defaultdict(float)
    by_model_count: dict = defaultdict(int)
    for r in records:
        model = r.get("model", "unknown")
        by_model_cost[model] += float(r.get("cost", 0) or 0)
        by_model_count[model] += 1

    top_model, top_cost = max(by_model_cost.items(), key=lambda kv: kv[1])
    cost_share = top_cost / total_cost
    request_share = by_model_count[top_model] / len(records)

    # Only flag genuine concentration: this model dominates cost more than it
    # dominates request volume.
    if cost_share < 0.5 or (cost_share - request_share) < 0.15:
        return None

    # Only compare against models with a real (non-fallback) rate in the
    # pricing table: two unknown models both priced at the same fallback
    # rate would otherwise look like a "cheaper" swap that saves nothing in
    # reality, and comparing against an unpriced guess isn't explainable.
    known_models_used = sorted(m for m in by_model_cost if _is_known_model(m, pricing))
    if not known_models_used:
        return None
    cheapest_model = min(
        known_models_used, key=lambda m: _model_rate(m, pricing)["input"] + _model_rate(m, pricing)["output"]
    )
    if cheapest_model == top_model:
        return None  # nothing cheaper is actually in use

    top_records = [(i, r) for i, r in enumerate(records) if r.get("model", "unknown") == top_model]
    outs = sorted(int(r.get("tokens_out", 0) or 0) for _, r in top_records)
    median_out = outs[len(outs) // 2]

    idxs = []
    wasted_cost = 0.0
    wasted_tokens = 0
    for i, r in top_records:
        tout = int(r.get("tokens_out", 0) or 0)
        if tout > median_out:
            continue  # only "simple" (below-median output) calls are candidates
        tin = int(r.get("tokens_in", 0) or 0)
        actual_cost = float(r.get("cost", 0) or 0)
        alt_cost = _cost_for(cheapest_model, tin, tout, pricing)
        if alt_cost >= actual_cost:
            continue
        idxs.append(i)
        wasted_cost += actual_cost - alt_cost
        wasted_tokens += tin + tout
    if not idxs:
        return None

    return LeakFinding(
        type="expensive_model_concentration",
        severity=_severity(wasted_cost, total_cost),
        confidence=1.0,
        evidence={
            "summary": f"{round(request_share * 100)}% of requests ({top_model}) account for "
            f"{round(cost_share * 100)}% of total cost",
            "expensive_model": top_model,
            "cost_share_pct": round(cost_share * 100, 1),
            "request_share_pct": round(request_share * 100, 1),
            "cheaper_model_available": cheapest_model,
            "candidate_requests": len(idxs),
        },
        estimated_avoidable_tokens=wasted_tokens,
        estimated_avoidable_cost=wasted_cost,
        recommendation=f"Review whether {cheapest_model} can handle simple requests currently sent to {top_model}.",
        record_indices=tuple(idxs),
    )


def _detect_repeated_requests(records: list[dict], total_cost: float) -> LeakFinding | None:
    """Flag sessions with repeated high-input/low-output calls (retry- or
    agent-loop-like behavior). Reuses the same signal as analyzer.loop_suspects."""
    by_session: dict = defaultdict(list)
    for i, r in enumerate(records):
        tin = int(r.get("tokens_in", 0) or 0)
        tout = int(r.get("tokens_out", 0) or 0)
        if tout < LOOP_TOKENS_OUT_MAX and tin > LOOP_TOKENS_IN_MIN:
            by_session[r.get("session_id", "unknown")].append(i)

    flagged = {s: idxs for s, idxs in by_session.items() if len(idxs) > 1}
    if not flagged:
        return None

    idxs = []
    wasted_cost = 0.0
    wasted_tokens = 0
    for session_idxs in flagged.values():
        # Assume the first call in the repeated pattern was necessary; the rest
        # (retries/loop iterations) are the avoidable portion.
        for i in session_idxs[1:]:
            r = records[i]
            wasted_cost += float(r.get("cost", 0) or 0)
            wasted_tokens += int(r.get("tokens_in", 0) or 0) + int(r.get("tokens_out", 0) or 0)
            idxs.append(i)
    if not idxs:
        return None

    return LeakFinding(
        type="repeated_requests",
        severity=_severity(wasted_cost, total_cost),
        confidence=1.0,
        evidence={
            "summary": f"Similar high-token calls occurred repeatedly in {len(flagged)} session(s)",
            "sessions_with_repetition": len(flagged),
            "repeated_calls": len(idxs),
        },
        estimated_avoidable_tokens=wasted_tokens,
        estimated_avoidable_cost=wasted_cost,
        recommendation="Cache reusable results or cap retries.",
        record_indices=tuple(idxs),
    )


def _detect_duplicate_activity(records: list[dict], total_cost: float) -> LeakFinding | None:
    """Flag exact-duplicate rows (same model/endpoint/session/token counts) —
    likely duplicate logging or accidental repeat calls."""
    groups: dict = defaultdict(list)
    for i, r in enumerate(records):
        key = (
            r.get("model"),
            r.get("endpoint"),
            r.get("session_id"),
            r.get("tokens_in"),
            r.get("tokens_out"),
        )
        groups[key].append(i)

    idxs = []
    wasted_cost = 0.0
    wasted_tokens = 0
    duplicate_groups = 0
    for group_idxs in groups.values():
        if len(group_idxs) <= 1:
            continue
        duplicate_groups += 1
        for i in group_idxs[1:]:
            r = records[i]
            wasted_cost += float(r.get("cost", 0) or 0)
            wasted_tokens += int(r.get("tokens_in", 0) or 0) + int(r.get("tokens_out", 0) or 0)
            idxs.append(i)
    if not idxs:
        return None

    return LeakFinding(
        type="duplicate_activity",
        severity=_severity(wasted_cost, total_cost),
        confidence=1.0,
        evidence={
            "summary": f"{len(idxs)} request(s) across {duplicate_groups} group(s) look like exact duplicates",
            "duplicate_groups": duplicate_groups,
            "duplicate_calls": len(idxs),
        },
        estimated_avoidable_tokens=wasted_tokens,
        estimated_avoidable_cost=wasted_cost,
        recommendation="Deduplicate identical requests before sending; check for accidental retries or duplicate logging.",
        record_indices=tuple(idxs),
    )


def _detect_verbose_output(records: list[dict], pricing: dict, total_cost: float) -> LeakFinding | None:
    """Flag requests with output tokens far above the dataset's own average."""
    outs = [int(r.get("tokens_out", 0) or 0) for r in records]
    if not outs:
        return None
    avg_out = mean(outs)
    if avg_out <= 0:
        return None
    threshold = avg_out * HIGH_OUTPUT_MULTIPLIER

    idxs = []
    wasted_tokens = 0
    wasted_cost = 0.0
    for i, r in enumerate(records):
        tout = int(r.get("tokens_out", 0) or 0)
        if tout > threshold and tout > HIGH_OUTPUT_MIN_TOKENS:
            excess = tout - threshold
            wasted_cost += _cost_for(r.get("model", "unknown"), 0, excess, pricing)
            wasted_tokens += int(excess)
            idxs.append(i)
    if not idxs:
        return None

    return LeakFinding(
        type="verbose_output",
        severity=_severity(wasted_cost, total_cost),
        confidence=1.0,
        evidence={
            "summary": f"{len(idxs)} request(s) produced far more output tokens than the "
            f"{int(avg_out):,}-token average",
            "average_output_tokens": round(avg_out, 1),
            "threshold_tokens": round(threshold, 1),
            "affected_requests": len(idxs),
        },
        estimated_avoidable_tokens=wasted_tokens,
        estimated_avoidable_cost=wasted_cost,
        recommendation="Cap max output tokens or ask the model for more concise responses.",
        record_indices=tuple(idxs),
    )


def _resolve_target_cost(current_cost: float, goal: Goal) -> float | None:
    """max_cost wins over monthly_budget over target_reduction_pct when more
    than one is supplied. A monthly budget is treated as an absolute cost
    ceiling for the supplied usage set (TokenLeak does not infer billing
    periods from timestamps)."""
    if goal.max_cost is not None:
        return float(goal.max_cost)
    if goal.monthly_budget is not None:
        return float(goal.monthly_budget)
    if goal.target_reduction_pct is not None:
        return current_cost * (1 - goal.target_reduction_pct / 100.0)
    return None


def _dedupe_avoidable_cost(findings: list[LeakFinding], current_cost: float) -> float:
    """Conservative overlap guard: when multiple findings touch the same
    record, that record's spend is only counted once (at the highest single
    estimate among the findings that touch it), evenly spreading each
    finding's total across the records it covers. This avoids double-counting
    the same dollar of spend under two different finding types, at the cost
    of the per-record split being an approximation rather than exact
    attribution.
    """
    per_record_best: dict[int, float] = {}
    for finding in findings:
        if not finding.record_indices:
            continue
        per_record_share = finding.estimated_avoidable_cost / len(finding.record_indices)
        for idx in finding.record_indices:
            if per_record_share > per_record_best.get(idx, 0.0):
                per_record_best[idx] = per_record_share
    total = sum(per_record_best.values())
    return min(total, current_cost) if current_cost > 0 else min(total, 0.0)


def evaluate_goal(
    records: list[dict],
    analysis: dict,
    pricing: dict,
    *,
    max_cost: float | None = None,
    monthly_budget: float | None = None,
    target_reduction_pct: float | None = None,
) -> GoalResult:
    """Evaluate whether the usage in ``records`` can reach a target cost.

    ``records`` is the output of ``tokenleak.analyzer.load_csv`` (per-row
    cost already computed); ``analysis`` is ``tokenleak.analyzer.analyze()``
    on those same records; ``pricing`` is the loaded pricing table. Exactly
    one of ``max_cost``, ``monthly_budget``, ``target_reduction_pct`` is
    normally given.
    """
    if max_cost is None and monthly_budget is None and target_reduction_pct is None:
        raise ValueError("Provide at least one of max_cost, monthly_budget, target_reduction_pct")

    goal = Goal(max_cost=max_cost, monthly_budget=monthly_budget, target_reduction_pct=target_reduction_pct)
    current_cost = float(analysis.get("total_cost", 0.0)) if analysis else 0.0
    target_cost = _resolve_target_cost(current_cost, goal)

    notes = []
    if not records:
        return GoalResult(
            current_cost=0.0,
            target_cost=target_cost,
            required_reduction=0.0,
            required_reduction_pct=0.0,
            detected_avoidable_cost=0.0,
            status=GoalStatus.INSUFFICIENT_EVIDENCE,
            projected_cost=0.0,
            findings=[],
            goal=goal,
            notes=["No usage records to evaluate."],
        )

    findings = []
    for finding in (
        _detect_context_bloat(records, pricing, current_cost),
        _detect_expensive_model_concentration(records, pricing, current_cost),
        _detect_repeated_requests(records, current_cost),
        _detect_duplicate_activity(records, current_cost),
        _detect_verbose_output(records, pricing, current_cost),
    ):
        if finding is not None:
            findings.append(finding)
    findings.sort(key=lambda f: f.estimated_avoidable_cost, reverse=True)

    detected_avoidable_cost = _dedupe_avoidable_cost(findings, current_cost)

    estimated_models = analysis.get("estimated_models") or []
    if estimated_models:
        notes.append(
            f"{len(estimated_models)} model(s) priced via fallback estimate "
            f"({', '.join(estimated_models[:5])}); avoidable-cost estimates touching them "
            "are less precise. Pass --pricing with real rates for accuracy."
        )

    required_reduction = 0.0
    required_reduction_pct = 0.0
    if target_cost is None:
        status = GoalStatus.INSUFFICIENT_EVIDENCE
    else:
        required_reduction = max(0.0, current_cost - target_cost)
        required_reduction_pct = (required_reduction / current_cost * 100) if current_cost > 0 else 0.0
        if required_reduction <= 0:
            status = GoalStatus.ALREADY_MET
        elif detected_avoidable_cost >= required_reduction:
            status = GoalStatus.LIKELY_ACHIEVABLE
        else:
            status = GoalStatus.AT_RISK

    projected_cost = max(0.0, current_cost - detected_avoidable_cost)

    return GoalResult(
        current_cost=current_cost,
        target_cost=target_cost,
        required_reduction=required_reduction,
        required_reduction_pct=required_reduction_pct,
        detected_avoidable_cost=detected_avoidable_cost,
        status=status,
        projected_cost=projected_cost,
        findings=findings,
        goal=goal,
        notes=notes,
    )
