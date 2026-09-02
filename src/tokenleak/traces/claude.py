"""Parses Claude Code session transcripts (JSONL) into normalized TraceEvents.

Each line of a Claude Code transcript is a JSON object with a top-level
``type`` ("user", "assistant", "system", "summary", ...). "user" and
"assistant" entries carry a ``message`` dict whose ``content`` is either a
plain string or a list of content blocks (``text``, ``tool_use``,
``tool_result``, and others). This parser never raises on a malformed line
or an unrecognized shape — it skips what it can't parse and counts it in
``ParseStats`` instead, so one bad line doesn't lose the rest of the trace.
"""

from __future__ import annotations

import json
from collections import defaultdict

from tokenleak.traces.models import ParseStats, TraceEvent

CONTENT_PREVIEW_LIMIT = 300

# Where a tool's "target" (the thing it acted on) is likely to live in its
# input, roughly in order of specificity.
_TARGET_KEYS = ("file_path", "path", "notebook_path", "url", "command", "pattern", "query")


def _safe_int(value) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return 0


def _truncate(text: str | None, limit: int = CONTENT_PREVIEW_LIMIT) -> str | None:
    if text is None:
        return None
    if len(text) <= limit:
        return text
    return text[:limit] + "…"


def _extract_text(content) -> str | None:
    """Best-effort text extraction from a message's ``content`` field."""
    if isinstance(content, str):
        return content or None
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, dict) and block.get("type") == "text":
                text = block.get("text")
                if isinstance(text, str):
                    parts.append(text)
        return "\n".join(parts) if parts else None
    return None


def _extract_result_text(content) -> str | None:
    """Same idea as _extract_text but for a tool_result block's ``content``,
    which can also be a plain string, an error string, or a block list."""
    if isinstance(content, str):
        return content or None
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, dict):
                text = block.get("text")
                if isinstance(text, str):
                    parts.append(text)
        return "\n".join(parts) if parts else None
    return None


def _tool_target(tool_input) -> str | None:
    if not isinstance(tool_input, dict):
        return None
    for key in _TARGET_KEYS:
        value = tool_input.get(key)
        if isinstance(value, str) and value:
            return value
    return None


def _append_event(events: list[TraceEvent], **kwargs) -> TraceEvent:
    event = TraceEvent(index=len(events), **kwargs)
    events.append(event)
    return event


def _parse_message_entry(
    entry: dict, entry_type: str, timestamp, session_id, events: list[TraceEvent]
) -> None:
    message = entry.get("message")
    if not isinstance(message, dict):
        _append_event(
            events,
            timestamp=timestamp,
            session_id=session_id,
            event_type="unknown",
            role=entry_type if isinstance(entry_type, str) else None,
            metadata={"reason": "missing_or_malformed_message"},
        )
        return

    role = message.get("role") or entry_type
    model = message.get("model") if isinstance(message.get("model"), str) else None
    usage = message.get("usage") if isinstance(message.get("usage"), dict) else {}
    input_tokens = _safe_int(usage.get("input_tokens"))
    output_tokens = _safe_int(usage.get("output_tokens"))
    cache_read = _safe_int(usage.get("cache_read_input_tokens"))
    cache_creation = _safe_int(usage.get("cache_creation_input_tokens"))

    content = message.get("content")
    text = _extract_text(content)

    _append_event(
        events,
        timestamp=timestamp,
        session_id=session_id,
        event_type="message",
        role=role,
        model=model,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        content=_truncate(text),
        content_length=len(text) if text else 0,
        metadata={
            "cache_read_input_tokens": cache_read,
            "cache_creation_input_tokens": cache_creation,
        },
    )

    if not isinstance(content, list):
        return

    for block in content:
        if not isinstance(block, dict):
            continue
        block_type = block.get("type")

        if block_type == "tool_use":
            tool_name = block.get("name") if isinstance(block.get("name"), str) else None
            tool_input = block.get("input") if isinstance(block.get("input"), dict) else {}
            _append_event(
                events,
                timestamp=timestamp,
                session_id=session_id,
                event_type="tool_call",
                role=role,
                tool_name=tool_name,
                tool_target=_tool_target(tool_input),
                tool_use_id=block.get("id") if isinstance(block.get("id"), str) else None,
                metadata={"input_keys": sorted(tool_input.keys())},
            )

        elif block_type == "tool_result":
            result_text = _extract_result_text(block.get("content"))
            _append_event(
                events,
                timestamp=timestamp,
                session_id=session_id,
                event_type="tool_result",
                role=role,
                tool_use_id=block.get("tool_use_id") if isinstance(block.get("tool_use_id"), str) else None,
                error=bool(block.get("is_error")),
                content=_truncate(result_text),
                content_length=len(result_text) if result_text else 0,
            )

        # Other block types (image, thinking, redacted_thinking, ...) aren't
        # turned into their own events yet — the parent "message" event
        # above already accounts for this line, so nothing is silently lost
        # at the line level, just not broken out further in v1.


def parse_claude_jsonl(path: str) -> tuple[list[TraceEvent], ParseStats]:
    """Parse a Claude Code JSONL transcript into normalized TraceEvents.

    Never raises on a malformed or unrecognized line; such lines are counted
    in the returned ``ParseStats`` instead.
    """
    events: list[TraceEvent] = []
    total_lines = 0
    skipped_lines = 0
    unknown_types: dict = defaultdict(int)
    session_id: str | None = None

    with open(path, "r") as f:
        for raw_line in f:
            line = raw_line.strip()
            if not line:
                continue
            total_lines += 1

            try:
                entry = json.loads(line)
            except json.JSONDecodeError:
                skipped_lines += 1
                continue
            if not isinstance(entry, dict):
                skipped_lines += 1
                continue

            entry_type = entry.get("type")
            timestamp = entry.get("timestamp") if isinstance(entry.get("timestamp"), str) else None
            sid = entry.get("sessionId") or entry.get("session_id")
            if isinstance(sid, str) and sid:
                session_id = sid

            if entry_type in ("user", "assistant"):
                _parse_message_entry(entry, entry_type, timestamp, session_id, events)
            elif entry_type == "system":
                content = entry.get("content") if isinstance(entry.get("content"), str) else None
                _append_event(
                    events,
                    timestamp=timestamp,
                    session_id=session_id,
                    event_type="system",
                    role="system",
                    content=_truncate(content),
                    content_length=len(content) if content else 0,
                    metadata={"subtype": entry.get("subtype")},
                )
            elif entry_type == "summary":
                # Session metadata, not a conversational event — not an error.
                continue
            else:
                unknown_types[str(entry_type)] += 1
                _append_event(
                    events,
                    timestamp=timestamp,
                    session_id=session_id,
                    event_type="unknown",
                    metadata={"raw_type": entry_type},
                )

    stats = ParseStats(
        source="claude_code",
        total_lines=total_lines,
        parsed_lines=len(events),
        skipped_lines=skipped_lines,
        unknown_event_types=dict(unknown_types),
    )
    return events, stats
