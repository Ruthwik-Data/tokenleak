"""Converts human-verified dataset records into a supervised training format.

Independent of benchmark metadata on purpose: a training example only needs
model input + target, not review bookkeeping (``review_status``,
``reviewed_at``, ...) or benchmark plumbing (``candidate_label`` is a
*prediction*, never a training target — see the leakage note below).

Two output formats:

- ``"canonical"`` (default): TokenLeak's own format — stable regardless of
  which fine-tuning framework eventually consumes it.
- ``"messages"``: a system/user/assistant chat-messages array, the shape
  most fine-tuning frameworks expect. Generated *from* the canonical
  input/target via the same ``build_model_input``/``build_prompt`` the
  model layer itself uses for inference, so the training prompt and the
  inference prompt can never silently drift apart. This does not couple
  the dataset to Ollama or any other runtime — it's plain chat-message
  JSON.
"""

from __future__ import annotations

import json

from tokenleak.dataset.io import load_jsonl_tolerant
from tokenleak.dataset.models import ensure_review_fields, is_benchmark_ready

TRAINING_SCHEMA_VERSION = "1.0"
TASK_NAME = "tokenleak_classification"
SUPPORTED_FORMATS = ("canonical", "messages")
DEFAULT_PROMPT_VERSION = "v1"


def build_training_record(record: dict) -> dict:
    """One canonical training example. ``target`` is built solely from
    ``verified_label``/``severity`` — never from ``candidate_label``
    (a prediction, not ground truth) and never from ``evidence``/
    ``recommendation`` text (the heuristic detector's own explanation,
    not something a human wrote or confirmed)."""
    from tokenleak.models.prompts import build_model_input  # local: avoid a package-level dataset<->models cycle

    model_input = build_model_input(record)
    return {
        "schema_version": TRAINING_SCHEMA_VERSION,
        "task": TASK_NAME,
        "input": model_input.to_prompt_dict(),
        "target": {
            "label": record["verified_label"],
            "severity": record.get("severity"),
        },
    }


def build_messages_record(record: dict, *, prompt_version: str = DEFAULT_PROMPT_VERSION) -> dict:
    """One chat-messages-format training example, for frameworks that
    expect that shape directly."""
    from tokenleak.models.prompts import build_model_input, build_prompt  # local: see build_training_record

    model_input = build_model_input(record)
    system_prompt, user_prompt = build_prompt(model_input, version=prompt_version)
    assistant_content = json.dumps({"label": record["verified_label"]})
    return {
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
            {"role": "assistant", "content": assistant_content},
        ]
    }


def prepare_training_records(records: list[dict], *, fmt: str = "canonical") -> list[dict]:
    """Only human-verified, non-rejected records with a valid verified_label
    are exported — the same ``is_benchmark_ready`` gate the benchmark and
    dataset split use, so "training-ready" and "benchmark-ready" never
    silently diverge into two different notions of "reviewed"."""
    if fmt not in SUPPORTED_FORMATS:
        raise ValueError(f"Unsupported format: {fmt!r} (expected one of {SUPPORTED_FORMATS})")
    normalized = [ensure_review_fields(dict(r)) for r in records]
    ready = [r for r in normalized if is_benchmark_ready(r)]
    ready.sort(key=lambda r: (r.get("session_id") or "", r.get("window_id") or ""))
    if fmt == "messages":
        return [build_messages_record(r) for r in ready]
    return [build_training_record(r) for r in ready]


def prepare_training_from_file(path: str, *, fmt: str = "canonical") -> tuple[list[dict], list[str]]:
    records, errors = load_jsonl_tolerant(path)
    warnings = [f"line {line_no}: {message}" for line_no, message in errors]
    return prepare_training_records(records, fmt=fmt), warnings
