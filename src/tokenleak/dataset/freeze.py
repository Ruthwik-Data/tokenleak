"""Freezes a reviewed dataset into an immutable, versioned TokenLeak dataset.

A frozen dataset is the unit training and benchmarking are meant to operate
on: a named, hashed, session-split snapshot that stops changing the moment
it's created. Re-running collection or review after a freeze does not
retroactively change ``datasets/tokenleak-v1/`` — a new freeze (a new name
or directory) is required to pick up more reviewed data.
"""

from __future__ import annotations

import hashlib
import json
import os
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timezone

from tokenleak.dataset.io import load_jsonl_tolerant, write_jsonl
from tokenleak.dataset.models import ensure_review_fields, is_benchmark_ready
from tokenleak.dataset.split import DEFAULT_TEST, DEFAULT_TRAIN, DEFAULT_VALIDATION, split_dataset
from tokenleak.dataset.validate import validate_dataset

MANIFEST_SCHEMA_VERSION = "1.0"
COLLECTOR_VERSION = "1.0"
LOW_LABEL_SUPPORT_THRESHOLD = 20
LOW_SESSION_COUNT_THRESHOLD = 20
LOW_NORMAL_SHARE_THRESHOLD = 0.05


@dataclass
class FreezeResult:
    name: str
    out_dir: str
    paths: dict
    manifest: dict
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {"name": self.name, "out_dir": self.out_dir, "paths": self.paths, "manifest": self.manifest}


def _sha256_file(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _infer_content_mode(records: list[dict]) -> str:
    if not records:
        return "raw"
    any_content = any(e.get("content") for r in records for e in (r.get("events") or []))
    if not any_content:
        return "no_content"
    if all(r.get("redacted") for r in records):
        return "redacted"
    return "raw"


def _quality_warnings(records: list[dict], label_counts: dict, session_count: int) -> list[str]:
    """Transparent, documented heuristics — no opaque "quality score." A
    pilot-scale dataset is still usable; these are warnings, never a reason
    to refuse freezing (see freeze_dataset's docstring)."""
    warnings = []
    total = len(records)
    for label, count in sorted(label_counts.items()):
        if count < LOW_LABEL_SUPPORT_THRESHOLD:
            warnings.append(f"only {count} verified {label} example(s)")
    if session_count < LOW_SESSION_COUNT_THRESHOLD:
        warnings.append(f"only {session_count} unique session(s)")
    if total:
        normal_share = label_counts.get("normal", 0) / total
        if normal_share < LOW_NORMAL_SHARE_THRESHOLD:
            warnings.append(f"normal class represents {normal_share * 100:.1f}% of the dataset")
    return warnings


def freeze_dataset(
    input_path: str,
    *,
    name: str,
    out_dir: str,
    train: float = DEFAULT_TRAIN,
    validation: float = DEFAULT_VALIDATION,
    test: float = DEFAULT_TEST,
    seed: int = 42,
    force: bool = False,
) -> FreezeResult:
    """Validate, filter to benchmark-ready records, split by session, and
    write a frozen dataset directory (``full/train/validation/test.jsonl``
    + ``manifest.json``) at ``out_dir``.

    Requires ``input_path`` to pass ``tokenleak dataset validate`` and to
    contain at least one benchmark-ready (human-verified, non-rejected,
    validly-labeled) record. Never blocks solely because the dataset is
    small — small datasets produce warnings (recorded in the manifest), not
    errors. Raises if ``out_dir`` already exists and is non-empty, unless
    ``force`` is set.
    """
    if os.path.exists(out_dir) and os.listdir(out_dir) and not force:
        raise ValueError(f"{out_dir} already exists and is not empty. Pass --force to overwrite.")

    validation_result = validate_dataset(input_path)
    if not validation_result.ok:
        detail = "; ".join(f"line {line_no}: {message}" for line_no, message in validation_result.errors[:5])
        raise ValueError(
            f"{input_path} failed validation ({validation_result.invalid} invalid record(s)): {detail}"
        )

    records, load_errors = load_jsonl_tolerant(input_path)
    warnings = [f"line {line_no}: {message}" for line_no, message in load_errors]
    normalized = [ensure_review_fields(dict(r)) for r in records]
    ready = [r for r in normalized if is_benchmark_ready(r)]
    if not ready:
        raise ValueError(f"{input_path} has no benchmark-ready (human-verified, non-rejected) records to freeze.")

    split_result = split_dataset(ready, train=train, validation=validation, test=test, seed=seed)
    warnings.extend(split_result.warnings)

    full_sorted = sorted(ready, key=lambda r: (r.get("session_id") or "", r.get("window_id") or ""))

    os.makedirs(out_dir, exist_ok=True)
    paths = {
        "full": os.path.join(out_dir, "full.jsonl"),
        "train": os.path.join(out_dir, "train.jsonl"),
        "validation": os.path.join(out_dir, "validation.jsonl"),
        "test": os.path.join(out_dir, "test.jsonl"),
        "manifest": os.path.join(out_dir, "manifest.json"),
    }
    write_jsonl(full_sorted, paths["full"])
    write_jsonl(split_result.train, paths["train"])
    write_jsonl(split_result.validation, paths["validation"])
    write_jsonl(split_result.test, paths["test"])

    label_counts = dict(sorted(Counter(r["verified_label"] for r in ready).items()))
    session_ids = split_result.session_ids()
    all_sessions = session_ids["train"] | session_ids["validation"] | session_ids["test"]
    quality_warnings = _quality_warnings(ready, label_counts, len(all_sessions))

    manifest = {
        "dataset_name": name,
        "schema_version": MANIFEST_SCHEMA_VERSION,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "record_count": len(ready),
        "session_count": len(all_sessions),
        "label_counts": label_counts,
        "source": sorted({r.get("source", "unknown") for r in ready}),
        "split_seed": seed,
        "split_ratios": {"train": train, "validation": validation, "test": test},
        "collector_version": COLLECTOR_VERSION,
        "content_mode": _infer_content_mode(ready),
        "splits": {
            split_name: {
                "records": len(getattr(split_result, split_name)),
                "sessions": len(session_ids[split_name]),
                "sha256": _sha256_file(paths[split_name]),
            }
            for split_name in ("train", "validation", "test")
        },
        "full_sha256": _sha256_file(paths["full"]),
        "warnings": quality_warnings,
    }
    with open(paths["manifest"], "w") as f:
        json.dump(manifest, f, indent=2)
        f.write("\n")

    return FreezeResult(name=name, out_dir=out_dir, paths=paths, manifest=manifest, warnings=warnings + quality_warnings)
