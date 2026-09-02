from __future__ import annotations

from dataclasses import dataclass, field

from tokenleak.goals.models import LeakFinding


@dataclass
class InspectResult:
    """Outcome of inspecting one normalized trace. Reuses ``LeakFinding`` —
    trace-level detectors are just another producer of the same schema
    ``goal`` uses, per tokenleak.goals.models.LeakFinding's docstring."""

    source: str
    session_id: str | None
    event_count: int
    tool_call_count: int
    input_tokens: int
    output_tokens: int
    findings: list[LeakFinding]
    features: dict
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        """JSON-serializable form. This is the contract the future
        ``POST /v1/inspect`` local API endpoint will reuse verbatim."""
        return {
            "source": self.source,
            "session": {
                "id": self.session_id,
                "event_count": self.event_count,
            },
            "metrics": {
                "input_tokens": self.input_tokens,
                "output_tokens": self.output_tokens,
                "tool_call_count": self.tool_call_count,
            },
            "findings": [f.to_dict() for f in self.findings],
            "notes": self.notes,
        }
