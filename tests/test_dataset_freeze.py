import hashlib
import json
import os

import pytest

from tokenleak.dataset.freeze import freeze_dataset
from tokenleak.dataset.io import load_jsonl_strict, write_jsonl

FIXTURES = os.path.join(os.path.dirname(__file__), "fixtures", "datasets")


def _sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        digest.update(f.read())
    return digest.hexdigest()


def test_freeze_produces_expected_files(tmp_path):
    out_dir = tmp_path / "tokenleak-v1"
    result = freeze_dataset(
        os.path.join(FIXTURES, "verified.jsonl"), name="tokenleak-v1", out_dir=str(out_dir), seed=42
    )
    for name in ("full.jsonl", "train.jsonl", "validation.jsonl", "test.jsonl", "manifest.json"):
        assert (out_dir / name).exists()
    assert result.manifest["dataset_name"] == "tokenleak-v1"


def test_only_benchmark_ready_records_included(tmp_path):
    out_dir = tmp_path / "tokenleak-v1"
    result = freeze_dataset(os.path.join(FIXTURES, "verified.jsonl"), name="tokenleak-v1", out_dir=str(out_dir), seed=42)
    # verified.jsonl has 16 total, 14 benchmark-ready (1 rejected, 1 unreviewed)
    assert result.manifest["record_count"] == 14
    full_records = load_jsonl_strict(str(out_dir / "full.jsonl"))
    assert len(full_records) == 14


def test_rejected_excluded_from_frozen_dataset(tmp_path):
    out_dir = tmp_path / "tokenleak-v1"
    freeze_dataset(os.path.join(FIXTURES, "verified.jsonl"), name="tokenleak-v1", out_dir=str(out_dir), seed=42)
    full_records = load_jsonl_strict(str(out_dir / "full.jsonl"))
    assert all(r["session_id"] != "sess_9" for r in full_records)  # sess_9 is rejected
    assert all(r["session_id"] != "sess_10" for r in full_records)  # sess_10 is unreviewed


def test_reproducible_split_for_same_seed(tmp_path):
    out_a = tmp_path / "a"
    out_b = tmp_path / "b"
    result_a = freeze_dataset(os.path.join(FIXTURES, "verified.jsonl"), name="v1", out_dir=str(out_a), seed=42)
    result_b = freeze_dataset(os.path.join(FIXTURES, "verified.jsonl"), name="v1", out_dir=str(out_b), seed=42)
    assert result_a.manifest["splits"] == result_b.manifest["splits"]
    for split in ("train", "validation", "test"):
        assert (out_a / f"{split}.jsonl").read_text() == (out_b / f"{split}.jsonl").read_text()


def test_no_session_leakage_across_frozen_splits(tmp_path):
    out_dir = tmp_path / "tokenleak-v1"
    freeze_dataset(os.path.join(FIXTURES, "verified.jsonl"), name="tokenleak-v1", out_dir=str(out_dir), seed=42)
    sessions = {}
    for split in ("train", "validation", "test"):
        records = load_jsonl_strict(str(out_dir / f"{split}.jsonl"))
        sessions[split] = {r["session_id"] for r in records}
    assert sessions["train"] & sessions["validation"] == set()
    assert sessions["train"] & sessions["test"] == set()
    assert sessions["validation"] & sessions["test"] == set()


def test_manifest_generated_with_required_fields(tmp_path):
    out_dir = tmp_path / "tokenleak-v1"
    result = freeze_dataset(os.path.join(FIXTURES, "verified.jsonl"), name="tokenleak-v1", out_dir=str(out_dir), seed=42)
    manifest = result.manifest
    for field in (
        "dataset_name",
        "schema_version",
        "created_at",
        "record_count",
        "session_count",
        "label_counts",
        "source",
        "split_seed",
        "collector_version",
        "content_mode",
        "splits",
    ):
        assert field in manifest


def test_manifest_hashes_match_actual_files(tmp_path):
    out_dir = tmp_path / "tokenleak-v1"
    result = freeze_dataset(os.path.join(FIXTURES, "verified.jsonl"), name="tokenleak-v1", out_dir=str(out_dir), seed=42)
    for split in ("train", "validation", "test"):
        expected = result.manifest["splits"][split]["sha256"]
        actual = _sha256(str(out_dir / f"{split}.jsonl"))
        assert expected == actual
    assert result.manifest["full_sha256"] == _sha256(str(out_dir / "full.jsonl"))


def test_manifest_does_not_contain_local_filesystem_paths(tmp_path):
    out_dir = tmp_path / "tokenleak-v1"
    input_path = os.path.join(FIXTURES, "verified.jsonl")
    result = freeze_dataset(input_path, name="tokenleak-v1", out_dir=str(out_dir), seed=42)
    manifest_text = json.dumps(result.manifest)
    assert input_path not in manifest_text
    assert str(out_dir) not in manifest_text


def test_destination_overwrite_protection(tmp_path):
    out_dir = tmp_path / "tokenleak-v1"
    freeze_dataset(os.path.join(FIXTURES, "verified.jsonl"), name="tokenleak-v1", out_dir=str(out_dir), seed=42)
    with pytest.raises(ValueError):
        freeze_dataset(os.path.join(FIXTURES, "verified.jsonl"), name="tokenleak-v1", out_dir=str(out_dir), seed=42)


def test_force_allows_overwrite(tmp_path):
    out_dir = tmp_path / "tokenleak-v1"
    freeze_dataset(os.path.join(FIXTURES, "verified.jsonl"), name="tokenleak-v1", out_dir=str(out_dir), seed=42)
    # must not raise
    freeze_dataset(os.path.join(FIXTURES, "verified.jsonl"), name="tokenleak-v1", out_dir=str(out_dir), seed=1, force=True)


def test_corrupted_dataset_rejected_by_validation(tmp_path):
    bad_path = tmp_path / "bad.jsonl"
    bad_path.write_text('{"schema_version": "1.0", "candidate_label": "not_a_real_label"}\n')
    with pytest.raises(ValueError):
        freeze_dataset(str(bad_path), name="v1", out_dir=str(tmp_path / "out"), seed=42)


def test_no_benchmark_ready_records_rejected(tmp_path):
    path = tmp_path / "unreviewed.jsonl"
    write_jsonl(
        [
            {
                "schema_version": "1.0",
                "source": "claude_code",
                "session_id": "s1",
                "window_id": "s1:retry_storm:1",
                "candidate_label": "retry_storm",
                "severity": "high",
                "estimated_wasted_tokens": 1,
                "estimated_wasted_cost": 0.0,
                "human_verified": False,
            }
        ],
        str(path),
    )
    with pytest.raises(ValueError):
        freeze_dataset(str(path), name="v1", out_dir=str(tmp_path / "out"), seed=42)


def test_small_dataset_produces_warnings_not_rejection(tmp_path):
    result = freeze_dataset(
        os.path.join(FIXTURES, "verified.jsonl"), name="tiny", out_dir=str(tmp_path / "out"), seed=42
    )
    assert result.manifest["warnings"]  # verified.jsonl fixture is small -> warnings expected
    assert result.manifest["record_count"] > 0  # but freeze still succeeded


def test_content_mode_inferred_correctly(tmp_path):
    result = freeze_dataset(
        os.path.join(FIXTURES, "verified.jsonl"), name="v1", out_dir=str(tmp_path / "out"), seed=42
    )
    assert result.manifest["content_mode"] in ("raw", "redacted", "no_content")
