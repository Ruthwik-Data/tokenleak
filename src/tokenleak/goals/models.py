from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum


class GoalStatus(str, Enum):
    """How confident TokenLeak is that a cost target is reachable."""

    ALREADY_MET = "already_met"
    LIKELY_ACHIEVABLE = "likely_achievable"
    AT_RISK = "at_risk"
    INSUFFICIENT_EVIDENCE = "insufficient_evidence"

    @property
    def label(self) -> str:
        return {
            GoalStatus.ALREADY_MET: "GOAL ALREADY MET",
            GoalStatus.LIKELY_ACHIEVABLE: "LIKELY ACHIEVABLE",
            GoalStatus.AT_RISK: "AT RISK",
            GoalStatus.INSUFFICIENT_EVIDENCE: "INSUFFICIENT EVIDENCE",
        }[self]


@dataclass
class Goal:
    """A cost target requested by the user. Exactly one field is normally set;
    when more than one is given, max_cost wins over monthly_budget over
    target_reduction_pct (see engine.evaluate_goal)."""

    max_cost: float | None = None
    monthly_budget: float | None = None
    target_reduction_pct: float | None = None


@dataclass
class LeakFinding:
    """A single detected source of avoidable spend.

    This schema is shared between deterministic heuristics (this module) and
    a future locally fine-tuned TokenLeak model: both are expected to emit
    ``LeakFinding`` objects, so ``/goal`` (and later ``/inspect``, the local
    API) never has to know which one produced a given finding. ``source``
    and ``confidence`` exist for that reason today even though every
    detector currently in this repo is deterministic (confidence 1.0).
    """

    type: str
    severity: str  # "low" | "medium" | "high"
    confidence: float  # 0.0-1.0; always 1.0 for deterministic detectors
    evidence: dict
    estimated_avoidable_tokens: int
    estimated_avoidable_cost: float
    recommendation: str
    record_indices: tuple[int, ...] = field(default_factory=tuple)
    source: str = "deterministic"  # "deterministic" | "model"

    def to_dict(self) -> dict:
        return {
            "type": self.type,
            "severity": self.severity,
            "confidence": self.confidence,
            "evidence": self.evidence,
            "estimated_avoidable_tokens": self.estimated_avoidable_tokens,
            "estimated_avoidable_cost": round(self.estimated_avoidable_cost, 6),
            "recommendation": self.recommendation,
            "source": self.source,
        }


@dataclass
class GoalResult:
    """Outcome of evaluating a :class:`Goal` against an analyzed usage set."""

    current_cost: float
    target_cost: float | None
    required_reduction: float
    required_reduction_pct: float
    detected_avoidable_cost: float
    status: GoalStatus
    projected_cost: float
    findings: list[LeakFinding]
    goal: Goal
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        """JSON-serializable form. This is the contract the future
        ``POST /v1/goal`` local API endpoint will reuse verbatim."""
        return {
            "current_cost": round(self.current_cost, 6),
            "target_cost": round(self.target_cost, 6) if self.target_cost is not None else None,
            "required_reduction": round(self.required_reduction, 6),
            "required_reduction_pct": round(self.required_reduction_pct, 4),
            "detected_avoidable_cost": round(self.detected_avoidable_cost, 6),
            "status": self.status.value,
            "projected_cost": round(self.projected_cost, 6),
            "opportunities": [f.to_dict() for f in self.findings],
            "notes": self.notes,
        }
