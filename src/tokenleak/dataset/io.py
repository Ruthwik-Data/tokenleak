"""Small shared JSONL helpers for the dataset workflow.

Kept separate from validate.py/stats.py/etc. so "read/write a JSONL file"
has exactly one implementation each direction, reused everywhere.
"""

from __future__ import annotations

import json
import os
from collections.abc import Iterator


def iter_jsonl_lines(path: str) -> Iterator[tuple[int, str]]:
    """Yield (1-indexed line number, raw line) for every non-blank line."""
    with open(path, "r") as f:
        for line_no, raw in enumerate(f, start=1):
            line = raw.strip()
            if line:
                yield line_no, line


def load_jsonl_strict(path: str) -> list[dict]:
    """Parse every line; raises ValueError naming the line on the first
    invalid one. Use when a bad line should stop the whole operation."""
    records = []
    for line_no, line in iter_jsonl_lines(path):
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError as e:
            raise ValueError(f"line {line_no}: invalid JSON: {e}") from e
    return records


def load_jsonl_tolerant(path: str) -> tuple[list[dict], list[tuple[int, str]]]:
    """Parse every line; invalid lines are skipped and reported instead of
    raising, so a single malformed line doesn't block review/stats/split.
    Never silent: callers are expected to surface the returned errors."""
    records = []
    errors: list[tuple[int, str]] = []
    for line_no, line in iter_jsonl_lines(path):
        try:
            parsed = json.loads(line)
        except json.JSONDecodeError as e:
            errors.append((line_no, f"invalid JSON: {e}"))
            continue
        if not isinstance(parsed, dict):
            errors.append((line_no, "record is not a JSON object"))
            continue
        records.append(parsed)
    return records, errors


def write_jsonl(records: list[dict], path: str) -> None:
    """Overwrite ``path`` with one JSON object per line.

    Unlike ``tokenleak.inspect.dataset.write_dataset_jsonl`` (which appends,
    for building up a corpus across many `inspect --export-dataset` calls),
    this always overwrites — the review workflow and dataset split rewrite
    the *same* logical dataset in place rather than appending to it.
    """
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(path, "w") as f:
        for record in records:
            f.write(json.dumps(record) + "\n")
