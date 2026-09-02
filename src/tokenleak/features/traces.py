"""Deterministic feature computation over a normalized trace.

Kept separate from both the parser (traces/) and the detectors (inspect/) so
the same numbers can be reused by CLI reporting, detectors, and — later —
as model input features, without recomputing them in each place.
"""

from __future__ import annotations

from collections import Counter
from datetime import datetime

from tokenleak.traces.models import TraceEvent


def _parse_timestamp(ts: str | None) -> datetime | None:
    if not ts:
        return None
    try:
        return datetime.fromisoformat(ts.replace("Z", "+00:00"))
    except ValueError:
        return None


def _session_duration_seconds(events: list[TraceEvent]) -> float | None:
    timestamps = [_parse_timestamp(e.timestamp) for e in events]
    timestamps = [t for t in timestamps if t is not None]
    if len(timestamps) < 2:
        return None
    return (max(timestamps) - min(timestamps)).total_seconds()


def _growth_pct(seq: list[int]) -> float | None:
    """Percent change from the first to the last nonzero value in ``seq``."""
    nonzero = [v for v in seq if v > 0]
    if len(nonzero) < 2 or nonzero[0] <= 0:
        return None
    return round((nonzero[-1] - nonzero[0]) / nonzero[0] * 100, 1)


def compute_trace_features(events: list[TraceEvent]) -> dict:
    """Deterministic, reusable features describing one trace.

    These are the numbers detectors are built on, and are also what gets
    attached to dataset-export records as candidate model input features.
    """
    messages = [e for e in events if e.event_type == "message"]
    assistant_messages = [e for e in messages if e.role == "assistant"]
    tool_calls = [e for e in events if e.event_type == "tool_call"]
    tool_results = [e for e in events if e.event_type == "tool_result"]

    tool_frequency = Counter(e.tool_name for e in tool_calls if e.tool_name)
    target_frequency = Counter(
        (e.tool_name, e.tool_target) for e in tool_calls if e.tool_name and e.tool_target
    )
    repeated_targets = {
        f"{name}:{target}": count for (name, target), count in target_frequency.items() if count > 1
    }

    error_count = sum(1 for e in tool_results if e.error)
    error_rate = round(error_count / len(tool_results), 4) if tool_results else 0.0

    input_tokens_seq = [e.input_tokens for e in assistant_messages]
    output_tokens_seq = [e.output_tokens for e in assistant_messages]

    return {
        "event_count": len(events),
        "message_count": len(messages),
        "assistant_message_count": len(assistant_messages),
        "tool_call_count": len(tool_calls),
        "tool_result_count": len(tool_results),
        "tool_frequency": dict(tool_frequency),
        "tool_diversity": len(tool_frequency),
        "repeated_target_frequency": repeated_targets,
        "error_count": error_count,
        "error_rate": error_rate,
        "total_input_tokens": sum(input_tokens_seq),
        "total_output_tokens": sum(output_tokens_seq),
        "input_token_growth_pct": _growth_pct(input_tokens_seq),
        "output_token_values": output_tokens_seq,
        "session_duration_seconds": _session_duration_seconds(events),
    }
