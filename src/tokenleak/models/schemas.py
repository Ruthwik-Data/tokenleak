"""Typed I/O for the model inference layer.

``ModelInput`` and ``ModelPrediction`` are the two boundary objects the rest
of TokenLeak needs to know about — everything runtime-specific (Ollama's
HTTP shape today, another runtime's tomorrow) stays inside
``tokenleak.models.local``/future runtime modules and never leaks out here.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class ModelInput:
    """Everything a classifier (base model today, the future fine-tuned
    TokenLeak model later) is allowed to see for one trace window.

    Deliberately excludes ``candidate_label``, ``verified_label``,
    ``review_status``, ``human_verified``, ``evidence``, ``severity``,
    ``recommendation``, and the detector's own wasted-token/cost estimate —
    all of those either state or closely paraphrase the label a detector or
    a human already assigned, which would make any benchmark against this
    input dishonest. See docs/MODELS.md.

    ``session_id``/``window_id`` are kept here for TokenLeak's own
    bookkeeping (matching a prediction back to its source record) but are
    NOT included in the rendered prompt — ``window_id`` in particular
    embeds ``candidate_label`` in its own string
    (``"{session_id}:{candidate_label}:{index}"``), so it must never reach
    model input text. Use :meth:`to_prompt_dict` for what actually gets
    shown to the model.
    """

    source: str
    session_id: str | None
    window_id: str | None
    events: list[dict]
    features: dict

    def to_prompt_dict(self) -> dict:
        """Only the fields that are actually rendered into the prompt."""
        return {"source": self.source, "events": self.events, "features": self.features}


@dataclass
class ModelPrediction:
    """One classification result, from any system — a base local model
    today, a future fine-tuned TokenLeak model later. Kept intentionally
    close to ``tokenleak.goals.models.LeakFinding`` in spirit (a
    provider-agnostic result schema), but distinct: a model prediction has
    latency, a runtime, and can be *invalid* in ways a deterministic
    detector's output never is.
    """

    system_name: str
    runtime: str
    model: str
    prompt_version: str
    label: str | None
    confidence: float | None
    reason: str | None
    valid: bool
    latency_ms: float
    error: str | None = None
    error_detail: str | None = None
    raw_response: str | None = None

    def to_dict(self) -> dict:
        return {
            "system_name": self.system_name,
            "runtime": self.runtime,
            "model": self.model,
            "prompt_version": self.prompt_version,
            "label": self.label,
            "confidence": self.confidence,
            "reason": self.reason,
            "valid": self.valid,
            "latency_ms": round(self.latency_ms, 2),
            "error": self.error,
            "error_detail": self.error_detail,
        }


@dataclass
class RuntimeStatus:
    """Result of ``ModelRunner.check()`` — never raises, always reports."""

    runtime: str
    endpoint: str
    model: str
    available: bool
    model_available: bool | None  # None when the runtime can't report this
    detail: str = ""

    def to_dict(self) -> dict:
        return {
            "runtime": self.runtime,
            "endpoint": self.endpoint,
            "model": self.model,
            "available": self.available,
            "model_available": self.model_available,
            "detail": self.detail,
        }
