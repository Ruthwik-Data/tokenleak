"""Deterministic trace-level leak detectors.

Same idea as ``tokenleak.goals.engine``: every detector emits a
``LeakFinding`` (see ``tokenleak.goals.models``), so a future locally
fine-tuned TokenLeak model can contribute findings alongside these without
``inspect`` needing a second findings system.

Two token-accounting rules apply throughout:

- Wherever a finding can be tied to a real assistant turn, its wasted-token
  estimate uses that turn's *actual* ``usage.input_tokens`` /
  ``usage.output_tokens`` — never an invented number.
- Where no such turn exists (e.g. a redundant tool result that was never
  turned into another LLM call), the estimate falls back to a documented
  ``len(text) // 4`` approximation and is clearly labeled as approximate in
  the finding's evidence. Dollar cost is only ever attached to the former
  kind of estimate, and only when the responsible model has a real
  (non-fallback) pricing-table rate — see ``evidence["cost_available"]``.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from statistics import median

from tokenleak.features.traces import compute_trace_features
from tokenleak.goals.models import LeakFinding
from tokenleak.inspect.models import InspectResult
from tokenleak.pricing import get_cost, is_known_model
from tokenleak.traces.models import TraceEvent

RETRY_STORM_MIN_REPEATS = 3
DUPLICATE_TOOL_MIN_REPEATS = 3
RUNAWAY_LOOP_MIN_CYCLE_LEN = 2
RUNAWAY_LOOP_MAX_CYCLE_LEN = 5
RUNAWAY_LOOP_MIN_REPEATS = 3
EXCESSIVE_OUTPUT_MULTIPLIER = 3.0
EXCESSIVE_OUTPUT_MIN_TOKENS = 500
CONTEXT_GROWTH_THRESHOLD_PCT = 50.0

HIGH_SEVERITY_SHARE = 0.15
MEDIUM_SEVERITY_SHARE = 0.05

# Tools whose calls plausibly change the state of their target, making a
# later read of the same target *not* redundant.
_STATE_CHANGING_TOOLS = {"Edit", "Write", "MultiEdit", "NotebookEdit"}
# Tools whose repeated calls against the same target are candidates for
# "duplicate tool call" (reads/fetches, not writes).
_READ_LIKE_TOOLS = {"Read", "WebFetch", "Bash", "Grep", "Glob", "NotebookRead"}


def _approx_tokens_from_chars(char_count: int) -> int:
    """~4 characters per token: a standard, deterministic rule-of-thumb used
    only when no real usage number is available. Always labeled as
    approximate in the finding evidence that uses it."""
    return char_count // 4


def _severity(wasted_tokens: int, wasted_cost: float, total_tokens: int, total_cost: float) -> str:
    if total_cost > 0 and wasted_cost > 0:
        share = wasted_cost / total_cost
    elif total_tokens > 0:
        share = wasted_tokens / total_tokens
    else:
        return "low"
    if share >= HIGH_SEVERITY_SHARE:
        return "high"
    if share >= MEDIUM_SEVERITY_SHARE:
        return "medium"
    return "low"


def _link_tool_results(events: list[TraceEvent]) -> dict[str, TraceEvent]:
    return {e.tool_use_id: e for e in events if e.event_type == "tool_result" and e.tool_use_id}


def _next_assistant_message(events: list[TraceEvent], after_index: int) -> TraceEvent | None:
    for event in events:
        if event.index > after_index and event.event_type == "message" and event.role == "assistant":
            return event
    return None


def _detect_retry_storm(
    events: list[TraceEvent], pricing: dict, total_tokens: int, total_cost: float
) -> LeakFinding | None:
    """Same tool call, same target, repeatedly failing."""
    result_by_id = _link_tool_results(events)
    tool_calls = [e for e in events if e.event_type == "tool_call" and e.tool_name]

    groups: dict = defaultdict(list)
    for call in tool_calls:
        groups[(call.tool_name, call.tool_target)].append(call)

    best = None
    for (tool_name, target), calls in groups.items():
        errored = [c for c in calls if (r := result_by_id.get(c.tool_use_id)) and r.error]
        if len(errored) < RETRY_STORM_MIN_REPEATS:
            continue
        if best is None or len(errored) > len(best[2]):
            best = (tool_name, target, errored)
    if best is None:
        return None

    tool_name, target, calls = best
    avoidable = calls[1:]  # the first failure is informative; repeats are avoidable

    idxs = []
    wasted_tokens = 0
    wasted_cost = 0.0
    cost_available = False
    for call in avoidable:
        result = result_by_id.get(call.tool_use_id)
        anchor = result.index if result else call.index
        idxs.append(call.index)
        if result:
            idxs.append(result.index)
        reaction = _next_assistant_message(events, anchor)
        if reaction:
            idxs.append(reaction.index)
            wasted_tokens += reaction.output_tokens
            if reaction.model and is_known_model(reaction.model, pricing):
                wasted_cost += get_cost(reaction.model, 0, reaction.output_tokens, pricing)[0]
                cost_available = True

    error_texts = Counter(
        result_by_id[c.tool_use_id].content
        for c in calls
        if result_by_id.get(c.tool_use_id) and result_by_id[c.tool_use_id].content
    )
    same_error_count = error_texts.most_common(1)[0][1] if error_texts else 0

    target_desc = f" against {target}" if target else ""
    return LeakFinding(
        type="retry_storm",
        severity=_severity(wasted_tokens, wasted_cost, total_tokens, total_cost),
        confidence=1.0,
        evidence={
            "summary": f"Same failing {tool_name} call{target_desc} repeated {len(calls)} times",
            "tool_name": tool_name,
            "target": target,
            "repeat_count": len(calls),
            "same_error_repeat_count": same_error_count,
            "cost_available": cost_available,
        },
        estimated_avoidable_tokens=wasted_tokens,
        estimated_avoidable_cost=wasted_cost,
        recommendation="Cap identical retries and stop after repeated unchanged failure.",
        record_indices=tuple(sorted(set(idxs))),
    )


def _detect_duplicate_tool_call(
    events: list[TraceEvent], total_tokens: int, total_cost: float
) -> LeakFinding | None:
    """Same target read/fetched again with no state-changing call to that
    target in between — conservative: only read-like tools count, and any
    intervening Edit/Write/MultiEdit to the same target clears the flag."""
    tool_calls = [e for e in events if e.event_type == "tool_call" and e.tool_name and e.tool_target]

    by_target: dict = defaultdict(list)
    for call in tool_calls:
        by_target[call.tool_target].append(call)

    result_by_id = _link_tool_results(events)

    best = None  # (target, tool_name, redundant_calls)
    for target, calls in by_target.items():
        reads = [c for c in calls if c.tool_name in _READ_LIKE_TOOLS]
        if len(reads) < 2:
            continue
        redundant = []
        last_kept_index = reads[0].index
        for call in reads[1:]:
            changed = any(
                other.tool_name in _STATE_CHANGING_TOOLS and last_kept_index < other.index < call.index
                for other in calls
            )
            if changed:
                last_kept_index = call.index
            else:
                redundant.append(call)
        if len(redundant) + 1 < DUPLICATE_TOOL_MIN_REPEATS:
            continue
        if best is None or len(redundant) > len(best[2]):
            best = (target, reads[0].tool_name, redundant)

    if best is None:
        return None
    target, tool_name, redundant = best

    idxs = [c.index for c in redundant]
    wasted_tokens = 0
    for call in redundant:
        result = result_by_id.get(call.tool_use_id)
        if result:
            idxs.append(result.index)
            wasted_tokens += _approx_tokens_from_chars(result.content_length)

    if wasted_tokens <= 0:
        return None

    return LeakFinding(
        type="duplicate_tool_call",
        severity=_severity(wasted_tokens, 0.0, total_tokens, total_cost),
        confidence=1.0,
        evidence={
            "summary": f"{target} was accessed {len(redundant) + 1} times via {tool_name} "
            "with no detected change in between",
            "tool_name": tool_name,
            "target": target,
            "repeat_count": len(redundant) + 1,
            "token_estimate_method": "approximate (~4 characters per token, from re-fetched content size)",
            "cost_available": False,
        },
        estimated_avoidable_tokens=wasted_tokens,
        estimated_avoidable_cost=0.0,
        recommendation="Reuse unchanged file/command/fetch results instead of repeating the call.",
        record_indices=tuple(sorted(set(idxs))),
    )


def _detect_context_bloat(
    events: list[TraceEvent], pricing: dict, total_tokens: int, total_cost: float
) -> LeakFinding | None:
    """Input tokens (context) grew sharply across the session."""
    assistant_msgs = [
        e for e in events if e.event_type == "message" and e.role == "assistant" and e.input_tokens > 0
    ]
    if len(assistant_msgs) < 2:
        return None

    baseline = assistant_msgs[0].input_tokens
    growth_pct = (assistant_msgs[-1].input_tokens - baseline) / baseline * 100
    if growth_pct < CONTEXT_GROWTH_THRESHOLD_PCT:
        return None

    idxs = []
    wasted_tokens = 0
    wasted_cost = 0.0
    cost_available = False
    for msg in assistant_msgs[1:]:
        excess = msg.input_tokens - baseline
        if excess <= 0:
            continue
        idxs.append(msg.index)
        wasted_tokens += excess
        if msg.model and is_known_model(msg.model, pricing):
            wasted_cost += get_cost(msg.model, excess, 0, pricing)[0]
            cost_available = True
    if not idxs:
        return None

    return LeakFinding(
        type="context_bloat",
        severity=_severity(wasted_tokens, wasted_cost, total_tokens, total_cost),
        confidence=1.0,
        evidence={
            "summary": f"Input tokens increased {round(growth_pct)}% across the session",
            "baseline_input_tokens": baseline,
            "final_input_tokens": assistant_msgs[-1].input_tokens,
            "growth_pct": round(growth_pct, 1),
            "cost_available": cost_available,
        },
        estimated_avoidable_tokens=wasted_tokens,
        estimated_avoidable_cost=wasted_cost,
        recommendation="Summarize older context or reduce persistent history.",
        record_indices=tuple(idxs),
    )


def _detect_runaway_loop(
    events: list[TraceEvent], pricing: dict, total_tokens: int, total_cost: float
) -> LeakFinding | None:
    """A short tool-call sequence (e.g. read, edit, test) repeats back-to-back
    several times — classic edit/fail retry loop, detected purely from the
    sequence of tool names, no semantic interpretation involved."""
    tool_calls = [e for e in events if e.event_type == "tool_call" and e.tool_name]
    names = [c.tool_name for c in tool_calls]
    n = len(names)

    best = None  # (cycle_len, start, pattern, span, repeats)
    for cycle_len in range(RUNAWAY_LOOP_MIN_CYCLE_LEN, RUNAWAY_LOOP_MAX_CYCLE_LEN + 1):
        i = 0
        while i + cycle_len * RUNAWAY_LOOP_MIN_REPEATS <= n:
            pattern = tuple(names[i : i + cycle_len])
            repeats = 1
            j = i + cycle_len
            while j + cycle_len <= n and tuple(names[j : j + cycle_len]) == pattern:
                repeats += 1
                j += cycle_len
            if repeats >= RUNAWAY_LOOP_MIN_REPEATS:
                span = repeats * cycle_len
                if best is None or span > best[3]:
                    best = (cycle_len, i, pattern, span, repeats)
                i = j
            else:
                i += 1
    if best is None:
        return None

    cycle_len, start, pattern, span, repeats = best
    matched_calls = tool_calls[start : start + span]
    idxs = [c.index for c in matched_calls]

    wasted_tokens = 0
    wasted_cost = 0.0
    cost_available = False
    # The first cycle is the initial, presumably necessary, attempt; later
    # cycles are the avoidable repetition.
    for cycle_idx in range(1, repeats):
        cycle_calls = matched_calls[cycle_idx * cycle_len : (cycle_idx + 1) * cycle_len]
        reaction = _next_assistant_message(events, cycle_calls[-1].index)
        if reaction:
            idxs.append(reaction.index)
            wasted_tokens += reaction.output_tokens
            if reaction.model and is_known_model(reaction.model, pricing):
                wasted_cost += get_cost(reaction.model, 0, reaction.output_tokens, pricing)[0]
                cost_available = True
    if wasted_tokens <= 0:
        return None

    return LeakFinding(
        type="runaway_loop",
        severity=_severity(wasted_tokens, wasted_cost, total_tokens, total_cost),
        confidence=1.0,
        evidence={
            "summary": f"Repeated {' → '.join(pattern)} sequence {repeats} times in a row",
            "pattern": list(pattern),
            "repeats": repeats,
            "cost_available": cost_available,
        },
        estimated_avoidable_tokens=wasted_tokens,
        estimated_avoidable_cost=wasted_cost,
        recommendation="Break the repeating action sequence: stop after repeated unchanged results.",
        record_indices=tuple(sorted(set(idxs))),
    )


def _detect_excessive_output(
    events: list[TraceEvent], pricing: dict, total_tokens: int, total_cost: float
) -> LeakFinding | None:
    """A handful of responses produced far more output than the session's own
    baseline (same idea as goals.engine's verbose_output, applied per-trace).

    Uses the *median* output size as the baseline rather than the mean: a
    single huge outlier drags a mean up enough to hide itself behind its own
    threshold, which the median doesn't.
    """
    assistant_msgs = [e for e in events if e.event_type == "message" and e.role == "assistant"]
    outs = [e.output_tokens for e in assistant_msgs if e.output_tokens > 0]
    if len(outs) < 2:
        return None
    baseline_out = median(outs)
    if baseline_out <= 0:
        return None
    threshold = baseline_out * EXCESSIVE_OUTPUT_MULTIPLIER

    idxs = []
    wasted_tokens = 0
    wasted_cost = 0.0
    cost_available = False
    for msg in assistant_msgs:
        if msg.output_tokens > threshold and msg.output_tokens > EXCESSIVE_OUTPUT_MIN_TOKENS:
            excess = msg.output_tokens - threshold
            idxs.append(msg.index)
            wasted_tokens += int(excess)
            if msg.model and is_known_model(msg.model, pricing):
                wasted_cost += get_cost(msg.model, 0, excess, pricing)[0]
                cost_available = True
    if not idxs:
        return None

    return LeakFinding(
        type="excessive_output",
        severity=_severity(wasted_tokens, wasted_cost, total_tokens, total_cost),
        confidence=1.0,
        evidence={
            "summary": f"{len(idxs)} response(s) produced far more output than the "
            f"{int(baseline_out):,}-token session baseline",
            "baseline_output_tokens": round(baseline_out, 1),
            "threshold_tokens": round(threshold, 1),
            "affected_responses": len(idxs),
            "cost_available": cost_available,
        },
        estimated_avoidable_tokens=wasted_tokens,
        estimated_avoidable_cost=wasted_cost,
        recommendation="Ask for more concise responses or cap max output tokens.",
        record_indices=tuple(idxs),
    )


def inspect_trace(events: list[TraceEvent], pricing: dict, *, source: str = "claude_code") -> InspectResult:
    features = compute_trace_features(events)
    assistant_msgs = [e for e in events if e.event_type == "message" and e.role == "assistant"]

    total_tokens = sum(e.input_tokens + e.output_tokens for e in assistant_msgs)
    total_cost = sum(
        get_cost(e.model, e.input_tokens, e.output_tokens, pricing)[0]
        for e in assistant_msgs
        if e.model and is_known_model(e.model, pricing)
    )

    findings = []
    for finding in (
        _detect_retry_storm(events, pricing, total_tokens, total_cost),
        _detect_duplicate_tool_call(events, total_tokens, total_cost),
        _detect_context_bloat(events, pricing, total_tokens, total_cost),
        _detect_runaway_loop(events, pricing, total_tokens, total_cost),
        _detect_excessive_output(events, pricing, total_tokens, total_cost),
    ):
        if finding is not None:
            findings.append(finding)
    findings.sort(key=lambda f: (f.estimated_avoidable_cost, f.estimated_avoidable_tokens), reverse=True)

    session_id = next((e.session_id for e in events if e.session_id), None)

    notes = []
    unpriced_models = sorted(
        {e.model for e in assistant_msgs if e.model and not is_known_model(e.model, pricing)}
    )
    if unpriced_models:
        notes.append(
            f"{len(unpriced_models)} model(s) not in the pricing table "
            f"({', '.join(unpriced_models[:5])}); findings touching them report avoidable tokens "
            "only, not a dollar cost."
        )

    return InspectResult(
        source=source,
        session_id=session_id,
        event_count=len(events),
        tool_call_count=features["tool_call_count"],
        input_tokens=features["total_input_tokens"],
        output_tokens=features["total_output_tokens"],
        findings=findings,
        features=features,
        notes=notes,
    )
