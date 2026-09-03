"""Session-level train/validation/test split.

Splitting by individual record would leak near-identical windows from the
same session across sets (e.g. two overlapping findings on the same
retry_storm) — this always splits whole *sessions*, never breaking one
session across multiple sets, even at the cost of imperfect class balance.
See docs/BENCHMARK.md for the tradeoff and how tiny datasets are handled.
"""

from __future__ import annotations

import os
import random
from dataclasses import dataclass, field

from tokenleak.dataset.io import write_jsonl
from tokenleak.dataset.models import ensure_review_fields, is_benchmark_ready

DEFAULT_TRAIN = 0.7
DEFAULT_VALIDATION = 0.15
DEFAULT_TEST = 0.15
_SPLIT_NAMES = ("train", "validation", "test")


@dataclass
class SplitResult:
    train: list[dict]
    validation: list[dict]
    test: list[dict]
    excluded_count: int
    warnings: list[str] = field(default_factory=list)

    def session_ids(self) -> dict[str, set]:
        return {
            "train": {r["session_id"] for r in self.train},
            "validation": {r["session_id"] for r in self.validation},
            "test": {r["session_id"] for r in self.test},
        }

    def to_dict(self) -> dict:
        ids = self.session_ids()
        return {
            "train": {"records": len(self.train), "sessions": len(ids["train"])},
            "validation": {"records": len(self.validation), "sessions": len(ids["validation"])},
            "test": {"records": len(self.test), "sessions": len(ids["test"])},
            "excluded_count": self.excluded_count,
            "warnings": self.warnings,
        }


def _session_counts(n_sessions: int, train_ratio: float, val_ratio: float) -> tuple[int, int, int]:
    """Deterministically turn ratios into whole-session counts that always
    sum to ``n_sessions`` exactly, without ever going negative. Rounding
    error is absorbed by test first, then validation, then train — see
    docs/BENCHMARK.md for why (and how a 1-2 session dataset degenerates)."""
    if n_sessions == 0:
        return 0, 0, 0
    train_n = round(n_sessions * train_ratio)
    val_n = round(n_sessions * val_ratio)
    test_n = n_sessions - train_n - val_n
    if test_n < 0:
        deficit = -test_n
        take_from_train = min(deficit, train_n)
        train_n -= take_from_train
        deficit -= take_from_train
        val_n = max(0, val_n - deficit)
        test_n = 0
    return train_n, val_n, test_n


def split_dataset(
    records: list[dict],
    *,
    train: float = DEFAULT_TRAIN,
    validation: float = DEFAULT_VALIDATION,
    test: float = DEFAULT_TEST,
    seed: int = 42,
) -> SplitResult:
    """Split benchmark-ready records into train/validation/test by session.

    Only ``human_verified`` records with a non-rejected review outcome and a
    valid ``verified_label`` are eligible (``is_benchmark_ready``) — an
    unreviewed or rejected record is excluded, not assigned to a split.
    """
    total = train + validation + test
    if abs(total - 1.0) > 1e-6:
        raise ValueError(f"--train/--validation/--test must sum to 1.0 (got {total})")

    warnings: list[str] = []
    normalized = [ensure_review_fields(dict(r)) for r in records]
    ready = [r for r in normalized if is_benchmark_ready(r)]
    excluded_count = len(normalized) - len(ready)
    if excluded_count:
        warnings.append(
            f"{excluded_count} record(s) excluded: not benchmark-ready "
            "(unreviewed, rejected, or missing a valid verified_label)."
        )

    by_session: dict[str, list[dict]] = {}
    for r in ready:
        by_session.setdefault(r["session_id"], []).append(r)

    session_ids = sorted(by_session)  # deterministic order before shuffling
    random.Random(seed).shuffle(session_ids)

    train_n, val_n, test_n = _session_counts(len(session_ids), train, validation)
    session_buckets = {
        "train": session_ids[:train_n],
        "validation": session_ids[train_n : train_n + val_n],
        "test": session_ids[train_n + val_n : train_n + val_n + test_n],
    }

    for name in _SPLIT_NAMES:
        if session_ids and not session_buckets[name]:
            warnings.append(f"No sessions assigned to {name} — too few sessions for this ratio.")

    def _flatten(session_list: list[str]) -> list[dict]:
        out = []
        for sid in session_list:
            out.extend(sorted(by_session[sid], key=lambda r: r.get("window_id") or ""))
        return out

    result = SplitResult(
        train=_flatten(session_buckets["train"]),
        validation=_flatten(session_buckets["validation"]),
        test=_flatten(session_buckets["test"]),
        excluded_count=excluded_count,
        warnings=warnings,
    )
    verify_no_leakage(result)
    return result


def verify_no_leakage(result: SplitResult) -> None:
    """Raise loudly if any session_id appears in more than one split.

    By construction this can't happen (each session is assigned to exactly
    one bucket before flattening) — this is a safety net, not the mechanism,
    so a future refactor that breaks that invariant fails loudly instead of
    silently leaking.
    """
    ids = result.session_ids()
    overlaps = [
        (a, b, ids[a] & ids[b])
        for a, b in (("train", "validation"), ("train", "test"), ("validation", "test"))
        if ids[a] & ids[b]
    ]
    if overlaps:
        details = "; ".join(f"{a}∩{b}={sorted(shared)}" for a, b, shared in overlaps)
        raise AssertionError(f"Session leakage detected across splits: {details}")


def write_splits(result: SplitResult, out_dir: str) -> dict[str, str]:
    os.makedirs(out_dir, exist_ok=True)
    paths = {name: os.path.join(out_dir, f"{name}.jsonl") for name in _SPLIT_NAMES}
    write_jsonl(result.train, paths["train"])
    write_jsonl(result.validation, paths["validation"])
    write_jsonl(result.test, paths["test"])
    return paths
