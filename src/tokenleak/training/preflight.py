"""`tokenleak train check` — preflight validation before fine-tuning.

Always works, even with the ``[train]`` extras missing: every check reports
what's wrong and how to fix it rather than raising an ImportError partway
through.
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass, field

from tokenleak.dataset.io import load_jsonl_strict
from tokenleak.training.environment import EnvironmentReport, check_environment

MIN_TRAIN_RECORDS = 20
REQUIRED_SPLIT_FILES = ("train.jsonl", "validation.jsonl", "test.jsonl", "manifest.json")


@dataclass
class PreflightReport:
    dataset_dir: str
    dataset_name: str | None
    model_path: str
    train_records: int
    validation_records: int
    manifest_present: bool
    hashes_match: bool
    model_available: bool
    environment: EnvironmentReport
    errors: list = field(default_factory=list)
    warnings: list = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.errors

    def to_dict(self) -> dict:
        return {
            "dataset_dir": self.dataset_dir,
            "dataset_name": self.dataset_name,
            "model_path": self.model_path,
            "train_records": self.train_records,
            "validation_records": self.validation_records,
            "manifest_present": self.manifest_present,
            "hashes_match": self.hashes_match,
            "model_available": self.model_available,
            "environment": self.environment.to_dict(),
            "errors": self.errors,
            "warnings": self.warnings,
            "ok": self.ok,
        }


def _sha256_file(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def run_preflight(dataset_dir: str, model_path: str) -> PreflightReport:
    errors: list = []
    warnings: list = []

    for filename in REQUIRED_SPLIT_FILES:
        if not os.path.exists(os.path.join(dataset_dir, filename)):
            errors.append(f"missing {filename} in {dataset_dir}")

    manifest = None
    manifest_path = os.path.join(dataset_dir, "manifest.json")
    manifest_present = os.path.exists(manifest_path)
    if manifest_present:
        try:
            with open(manifest_path) as f:
                manifest = json.load(f)
        except json.JSONDecodeError as e:
            errors.append(f"manifest.json is not valid JSON: {e}")

    hashes_match = True
    if manifest and not errors:
        for split_name in ("train", "validation", "test"):
            split_path = os.path.join(dataset_dir, f"{split_name}.jsonl")
            expected = manifest.get("splits", {}).get(split_name, {}).get("sha256")
            if expected and os.path.exists(split_path):
                actual = _sha256_file(split_path)
                if actual != expected:
                    hashes_match = False
                    errors.append(
                        f"{split_name}.jsonl hash mismatch (expected {expected[:12]}…, got {actual[:12]}…) "
                        "— the frozen split may have been modified since freezing."
                    )

    train_records = 0
    validation_records = 0
    if not errors:
        try:
            train_records = len(load_jsonl_strict(os.path.join(dataset_dir, "train.jsonl")))
            validation_records = len(load_jsonl_strict(os.path.join(dataset_dir, "validation.jsonl")))
        except ValueError as e:
            errors.append(f"could not read split files: {e}")

    if train_records and train_records < MIN_TRAIN_RECORDS:
        warnings.append(
            f"only {train_records} training record(s) — this is a pilot-scale run "
            "(see docs/TRAINING.md for guidance targets), not a robust training set."
        )
    if train_records == 0 and not errors:
        errors.append("train.jsonl has zero records — nothing to train on.")

    model_available = os.path.isdir(model_path) or os.path.isfile(model_path)
    if not model_available:
        errors.append(
            f"model path {model_path!r} does not exist locally. Prepare it manually first "
            "(see docs/TRAINING.md) — TokenLeak never downloads a model automatically."
        )

    environment = check_environment()
    if not environment.training_extras_available:
        warnings.append(
            f"training extras not installed (missing: {', '.join(environment.missing_packages)}). "
            'Install with: pip install -e ".[train]"'
        )

    return PreflightReport(
        dataset_dir=dataset_dir,
        dataset_name=manifest.get("dataset_name") if manifest else None,
        model_path=model_path,
        train_records=train_records,
        validation_records=validation_records,
        manifest_present=manifest_present,
        hashes_match=hashes_match,
        model_available=model_available,
        environment=environment,
        errors=errors,
        warnings=warnings,
    )
