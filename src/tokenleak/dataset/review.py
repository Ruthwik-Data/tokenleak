"""Local terminal review workflow for dataset candidates.

Split in two on purpose: ``apply_review_action`` is a pure function (no I/O,
no terminal) that anyone — including tests — can call directly to reason
about state transitions; ``run_review_cli`` is the thin interactive loop
built on top of it, with its input/output injectable so it can be driven by
a script in tests instead of a real terminal.
"""

from __future__ import annotations

from datetime import datetime, timezone

import click

from tokenleak.dataset.io import load_jsonl_tolerant, write_jsonl
from tokenleak.dataset.models import ReviewStatus, VERIFIED_LABELS, ensure_review_fields

REVIEW_METHOD = "human_cli"

_ACTIONS = {"a", "c", "n", "r", "s", "q"}


def apply_review_action(record: dict, action: str, *, new_label: str | None = None, now: str | None = None) -> dict:
    """Return a *new* record dict reflecting one review action.

    ``action`` is one of "accept", "change", "normal", "reject", "skip".
    ``candidate_label`` — the original deterministic detector output — is
    never touched by any action; only ``verified_label`` and the review
    bookkeeping fields change. That separation is the whole point: the
    benchmark must always be able to compare the untouched detector output
    against this human judgment, never against itself.
    """
    record = ensure_review_fields(dict(record))
    timestamp = now or datetime.now(timezone.utc).isoformat()

    if action == "accept":
        record["verified_label"] = record.get("candidate_label")
        record["review_status"] = ReviewStatus.ACCEPTED.value
        record["human_verified"] = True
    elif action == "change":
        if new_label not in VERIFIED_LABELS:
            raise ValueError(f"Unsupported label: {new_label!r}")
        record["verified_label"] = new_label
        record["review_status"] = ReviewStatus.CHANGED.value
        record["human_verified"] = True
    elif action == "normal":
        record["verified_label"] = "normal"
        record["review_status"] = ReviewStatus.NORMAL.value
        record["human_verified"] = True
    elif action == "reject":
        record["verified_label"] = None
        record["review_status"] = ReviewStatus.REJECTED.value
        record["human_verified"] = False
    elif action == "skip":
        record["review_status"] = ReviewStatus.SKIPPED.value
        # human_verified / verified_label deliberately untouched: skipping
        # is "come back later," not a judgment.
    else:
        raise ValueError(f"Unknown review action: {action!r}")

    record["reviewed_at"] = timestamp
    record["review_method"] = REVIEW_METHOD
    return record


def _truncate(text: str, limit: int = 70) -> str:
    return text if len(text) <= limit else text[:limit] + "…"


def format_record_for_display(record: dict, index: int, total: int) -> str:
    """Compact, human-readable rendering of one candidate for the reviewer."""
    lines = [
        f"[{index}/{total}]",
        f"Source            {record.get('source', 'unknown')}",
        f"Session           {record.get('session_id') or 'unknown'}",
        f"Window            {record.get('window_id') or 'unknown'}",
        f"Candidate label   {record.get('candidate_label', 'unknown')}",
        f"Severity          {record.get('severity', 'unknown')}",
    ]

    tokens = record.get("estimated_wasted_tokens")
    if tokens:
        lines.append(f"Est. wasted tokens {tokens:,}")
    cost = record.get("estimated_wasted_cost")
    if cost:
        lines.append(f"Est. wasted cost   ${cost:.4f}")

    summary = (record.get("evidence") or {}).get("summary")
    if summary:
        lines.append(f"Evidence          {summary}")

    events = record.get("events") or []
    if events:
        lines.append("Trace context:")
        for event in events[:6]:
            preview = event.get("content") or event.get("tool_target") or ""
            tool = f" {event['tool_name']}" if event.get("tool_name") else ""
            line = f"  [{event.get('index')}] {event.get('event_type')}{tool} {preview}".rstrip()
            lines.append(_truncate(line, 90))
        if len(events) > 6:
            lines.append(f"  … and {len(events) - 6} more event(s)")

    return "\n".join(lines)


def _prompt_for_label(read_line, echo) -> str | None:
    labels = sorted(VERIFIED_LABELS)
    echo("Choose a label:")
    for i, label in enumerate(labels, 1):
        echo(f"  {i}. {label}")
    choice = (read_line("label> ") or "").strip()
    if choice.isdigit() and 1 <= int(choice) <= len(labels):
        return labels[int(choice) - 1]
    if choice in VERIFIED_LABELS:
        return choice
    return None


def run_review_cli(path: str, *, read_line=input, echo=click.echo) -> dict:
    """Interactive review loop over the JSONL at ``path``.

    Persists the full record list back to ``path`` after *every* action —
    not just on quit — so an interrupted session never loses reviewed
    examples. Resuming re-invokes this against the same path: only records
    still at ``review_status == "unreviewed"`` are shown again.

    ``read_line``/``echo`` default to real stdin/stdout but are injectable
    so tests can drive a full session with a canned response sequence
    instead of a real terminal.
    """
    records, errors = load_jsonl_tolerant(path)
    for line_no, message in errors:
        echo(f"Warning: line {line_no}: {message}", err=True)

    records = [ensure_review_fields(dict(r)) for r in records]
    total = len(records)
    pending = [i for i, r in enumerate(records) if r["review_status"] == ReviewStatus.UNREVIEWED.value]

    summary = {"accepted": 0, "changed": 0, "normal": 0, "rejected": 0, "skipped": 0, "quit_early": False}

    if not pending:
        echo(f"Nothing to review — all {total} record(s) already reviewed.")
        return summary

    echo(f"{len(pending)} of {total} record(s) need review.\n")

    for i in pending:
        echo(format_record_for_display(records[i], i + 1, total))
        echo("[a]ccept  [c]hange  [n]ormal  [r]eject  [s]kip  [q]uit")
        action = (read_line("> ") or "").strip().lower()

        if action == "q":
            summary["quit_early"] = True
            echo("Saving progress and quitting.")
            break
        if action not in _ACTIONS:
            echo(f"Unrecognized action: {action!r}; leaving this record unreviewed.\n")
            continue

        if action == "a":
            records[i] = apply_review_action(records[i], "accept")
            summary["accepted"] += 1
        elif action == "c":
            new_label = _prompt_for_label(read_line, echo)
            if new_label is None:
                echo("No valid label chosen; leaving this record unreviewed.\n")
                continue
            records[i] = apply_review_action(records[i], "change", new_label=new_label)
            summary["changed"] += 1
        elif action == "n":
            records[i] = apply_review_action(records[i], "normal")
            summary["normal"] += 1
        elif action == "r":
            records[i] = apply_review_action(records[i], "reject")
            summary["rejected"] += 1
        elif action == "s":
            records[i] = apply_review_action(records[i], "skip")
            summary["skipped"] += 1

        write_jsonl(records, path)
        echo("")

    write_jsonl(records, path)
    reviewed_now = sum(v for k, v in summary.items() if k != "quit_early")
    echo(f"Reviewed {reviewed_now} record(s) this session. Progress saved to {path}.")
    return summary
