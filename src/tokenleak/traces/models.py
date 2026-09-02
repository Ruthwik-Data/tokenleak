from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class TraceEvent:
    """One normalized unit of activity inside an agent trace.

    Provider-specific parsers (``claude.py`` today, a future ``codex.py``)
    turn their raw format into a list of these; nothing downstream (feature
    computation, detectors, ``inspect``) needs to know which provider
    produced an event. A single raw trace line commonly expands into more
    than one ``TraceEvent`` (a message plus the tool calls/results embedded
    in it).

    ``content`` is a short, truncated preview kept for evidence/dataset
    display — never the full text. ``content_length`` is the untruncated
    character count of that same text, kept so token-size estimates aren't
    skewed by the truncation.
    """

    index: int
    timestamp: str | None
    session_id: str | None
    event_type: str  # "message" | "tool_call" | "tool_result" | "system" | "unknown"
    role: str | None = None  # "user" | "assistant" | "system" | None
    model: str | None = None
    tool_name: str | None = None
    tool_target: str | None = None
    tool_use_id: str | None = None
    input_tokens: int = 0
    output_tokens: int = 0
    content: str | None = None
    content_length: int = 0
    error: bool = False
    metadata: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "index": self.index,
            "timestamp": self.timestamp,
            "session_id": self.session_id,
            "event_type": self.event_type,
            "role": self.role,
            "model": self.model,
            "tool_name": self.tool_name,
            "tool_target": self.tool_target,
            "tool_use_id": self.tool_use_id,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "content": self.content,
            "content_length": self.content_length,
            "error": self.error,
            "metadata": self.metadata,
        }


@dataclass
class ParseStats:
    """Bookkeeping from parsing a raw trace file, surfaced so a malformed or
    partially-unrecognized trace is visible rather than silently dropped."""

    source: str
    total_lines: int = 0
    parsed_lines: int = 0
    skipped_lines: int = 0
    unknown_event_types: dict = field(default_factory=dict)
