"""Builds model input and prompts from dataset records.

Two responsibilities live here on purpose, together: stripping a dataset
record down to what a classifier may see (``build_model_input``), and
rendering that into the actual prompt text (``build_prompt``). Keeping them
in one module makes the leakage boundary easy to audit in one place —
see docs/MODELS.md and tests/test_model_input.py, which assert directly
that no label field, and no label *string*, ever reaches the rendered
prompt text.
"""

from __future__ import annotations

import json

from tokenleak.models.schemas import ModelInput

DEFAULT_PROMPT_VERSION = "v1"

TOKENLEAK_CLASSIFIER_PROMPT_V1 = """You are a strict, careful classifier for TokenLeak, a tool that analyzes AI \
coding agent traces for wasted tokens.

You will be given a compact window of trace events (tool calls, tool results, and \
assistant messages) plus deterministic session features, extracted from a real \
Claude Code agent session.

Classify the SUPPLIED WINDOW into exactly one of these labels:
- retry_storm: the same tool call, same target, failed repeatedly
- duplicate_tool_call: the same target was read, fetched, or run again with no \
state change in between
- context_bloat: input tokens grew sharply across the session with no clear reason
- runaway_loop: a short tool-call sequence repeats back-to-back several times
- excessive_output: a response produced far more output than the session's own \
baseline
- normal: none of the above — the window does not show a clear, evidence-backed \
waste pattern

Rules:
- Base your answer only on the supplied window and features. Do not assume or \
invent events that are not present.
- Choose "normal" whenever the evidence for a specific waste pattern is weak, \
ambiguous, or absent. Do not guess a leak label just because one is expected.
- Do not compute or state a dollar cost unless one is explicitly supplied in the \
input.
- Do not narrate step-by-step reasoning. Give exactly one concise, evidence-based \
sentence.
- Respond with JSON only, matching exactly this shape, and nothing else — no \
markdown fences, no surrounding text:
{"label": "<one of the labels above>", "confidence": <number between 0 and 1>, \
"reason": "<one concise sentence>"}
"""

_PROMPT_VERSIONS = {DEFAULT_PROMPT_VERSION: TOKENLEAK_CLASSIFIER_PROMPT_V1}

# Per-event fields that are safe to show a classifier: raw, observable trace
# facts. Explicitly excludes "session_id" (redundant with the trace-level
# session — dropped to keep the prompt lean, not for privacy reasons).
_EVENT_FIELDS = (
    "index",
    "event_type",
    "role",
    "model",
    "tool_name",
    "tool_target",
    "tool_use_id",
    "input_tokens",
    "output_tokens",
    "content",
    "content_length",
    "error",
)


def _strip_event(event: dict) -> dict:
    return {key: event.get(key) for key in _EVENT_FIELDS if key in event}


def build_model_input(record: dict) -> ModelInput:
    """Strip a dataset record down to only what a classifier may see.

    Never includes ``candidate_label``, ``verified_label``, ``review_status``,
    ``human_verified``, ``evidence``, ``severity``, ``recommendation``, or the
    detector's wasted-token/cost estimate — see ``ModelInput``'s docstring
    for why each of those would leak the answer.
    """
    events = [_strip_event(e) for e in (record.get("events") or [])]
    features = dict(record.get("features") or {})
    return ModelInput(
        source=record.get("source", "unknown"),
        session_id=record.get("session_id"),
        window_id=record.get("window_id"),
        events=events,
        features=features,
    )


def build_prompt(model_input: ModelInput, *, version: str = DEFAULT_PROMPT_VERSION) -> tuple[str, str]:
    """Returns ``(system_prompt, user_prompt)``.

    ``user_prompt`` is pure JSON of :meth:`ModelInput.to_prompt_dict` — it
    never includes ``session_id``/``window_id`` (the latter embeds the
    detector's own ``candidate_label`` in its id string, e.g.
    ``"sess:retry_storm:6"``, so it must never reach model input text).
    """
    if version not in _PROMPT_VERSIONS:
        raise ValueError(f"Unsupported prompt version: {version!r}")
    payload = model_input.to_prompt_dict()
    user_prompt = "Trace window to classify:\n" + json.dumps(payload, indent=2, sort_keys=True)
    return _PROMPT_VERSIONS[version], user_prompt
