"""Robust parsing of a model's raw text response into a ModelPrediction.

Models don't reliably emit clean JSON. This never raises on a malformed
response — it always produces a ``ModelPrediction``, valid or not. An
unsupported/missing label, invalid confidence, or unparseable text is never
silently coerced into something usable; it's marked ``valid=False`` with a
specific ``error`` code, and the benchmark runner counts it as wrong (see
``tokenleak.models.benchmark``).
"""

from __future__ import annotations

import json
import re

from tokenleak.dataset.models import VERIFIED_LABELS
from tokenleak.models.schemas import ModelPrediction

_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)
_BRACE_RE = re.compile(r"\{.*\}", re.DOTALL)


def extract_json_object(text: str) -> dict | None:
    """Best-effort extraction of a JSON object from arbitrary model output:
    a clean JSON response, JSON inside a markdown code fence, or a JSON
    object embedded in surrounding text. Returns None if nothing usable is
    found — never raises."""
    if not text:
        return None
    candidates = [text.strip()]

    fence_match = _FENCE_RE.search(text)
    if fence_match:
        candidates.append(fence_match.group(1).strip())

    brace_match = _BRACE_RE.search(text)
    if brace_match:
        candidates.append(brace_match.group(0))

    for candidate in candidates:
        try:
            parsed = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, dict):
            return parsed
    return None


def _valid_confidence(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and 0.0 <= value <= 1.0


def _safe_reason(value) -> str | None:
    return value if isinstance(value, str) and value.strip() else None


def parse_model_response(
    raw: str | None,
    *,
    system_name: str,
    runtime: str,
    model: str,
    prompt_version: str,
    latency_ms: float,
) -> ModelPrediction:
    """Turn one raw model response into a ModelPrediction. Always succeeds —
    a malformed response becomes ``valid=False`` with a specific error
    code, never an exception and never a silently-coerced label."""
    base = {
        "system_name": system_name,
        "runtime": runtime,
        "model": model,
        "prompt_version": prompt_version,
        "latency_ms": latency_ms,
        "raw_response": raw,
    }

    if not raw or not raw.strip():
        return ModelPrediction(
            **base, label=None, confidence=None, reason=None, valid=False, error="empty_response"
        )

    obj = extract_json_object(raw)
    if obj is None:
        return ModelPrediction(
            **base, label=None, confidence=None, reason=None, valid=False, error="unparseable_response"
        )

    label = obj.get("label")
    reason = _safe_reason(obj.get("reason"))
    confidence_raw = obj.get("confidence")
    confidence = confidence_raw if _valid_confidence(confidence_raw) else None

    if label is None:
        return ModelPrediction(
            **base, label=None, confidence=confidence, reason=reason, valid=False, error="missing_label"
        )
    if not isinstance(label, str) or label not in VERIFIED_LABELS:
        return ModelPrediction(
            **base, label=None, confidence=confidence, reason=reason, valid=False, error="unsupported_label"
        )
    if confidence_raw is not None and confidence is None:
        return ModelPrediction(
            **base, label=label, confidence=None, reason=reason, valid=False, error="invalid_confidence"
        )

    return ModelPrediction(
        **base, label=label, confidence=confidence, reason=reason, valid=True, error=None
    )
