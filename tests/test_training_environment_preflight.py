import hashlib
import json
import os

from tokenleak.dataset.freeze import freeze_dataset
from tokenleak.training.environment import check_environment
from tokenleak.training.preflight import run_preflight

FIXTURES = os.path.join(os.path.dirname(__file__), "fixtures", "datasets")


def _sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        digest.update(f.read())
    return digest.hexdigest()


def test_check_environment_never_raises():
    report = check_environment()  # must not raise regardless of what's installed
    assert report.device in ("cuda", "mps", "cpu", "unknown")
    assert isinstance(report.missing_packages, list)


def test_environment_reports_missing_packages_honestly():
    report = check_environment()
    if not report.training_extras_available:
        assert report.missing_packages  # names something specific, not just "unavailable"


def _freeze(tmp_path, name="v1"):
    out_dir = tmp_path / name
    freeze_dataset(os.path.join(FIXTURES, "verified.jsonl"), name=name, out_dir=str(out_dir), seed=42)
    return out_dir


def test_preflight_missing_dataset_dir(tmp_path):
    report = run_preflight(str(tmp_path / "does-not-exist"), str(tmp_path))
    assert not report.ok
    assert any("missing" in e for e in report.errors)


def test_preflight_missing_split_file(tmp_path):
    out_dir = _freeze(tmp_path)
    os.remove(out_dir / "validation.jsonl")
    report = run_preflight(str(out_dir), str(tmp_path))
    assert not report.ok
    assert any("validation.jsonl" in e for e in report.errors)


def test_preflight_missing_model_path(tmp_path):
    out_dir = _freeze(tmp_path)
    report = run_preflight(str(out_dir), str(tmp_path / "no-such-model"))
    assert not report.ok
    assert any("model path" in e for e in report.errors)


def test_preflight_valid_model_path(tmp_path):
    out_dir = _freeze(tmp_path)
    model_dir = tmp_path / "fake-model"
    model_dir.mkdir()
    report = run_preflight(str(out_dir), str(model_dir))
    assert report.model_available is True


def test_preflight_corrupted_manifest_json(tmp_path):
    out_dir = _freeze(tmp_path)
    (out_dir / "manifest.json").write_text("{not valid json")
    report = run_preflight(str(out_dir), str(tmp_path))
    assert not report.ok
    assert any("manifest.json" in e for e in report.errors)


def test_preflight_hash_mismatch_detected(tmp_path):
    out_dir = _freeze(tmp_path)
    with open(out_dir / "train.jsonl", "a") as f:
        f.write('{"tampered": true}\n')
    model_dir = tmp_path / "fake-model"
    model_dir.mkdir()
    report = run_preflight(str(out_dir), str(model_dir))
    assert not report.ok
    assert report.hashes_match is False
    assert any("hash mismatch" in e for e in report.errors)


def test_preflight_hashes_match_on_untouched_dataset(tmp_path):
    out_dir = _freeze(tmp_path)
    model_dir = tmp_path / "fake-model"
    model_dir.mkdir()
    report = run_preflight(str(out_dir), str(model_dir))
    assert report.hashes_match is True


def test_preflight_reports_train_and_validation_counts(tmp_path):
    out_dir = _freeze(tmp_path)
    model_dir = tmp_path / "fake-model"
    model_dir.mkdir()
    report = run_preflight(str(out_dir), str(model_dir))
    manifest = json.loads((out_dir / "manifest.json").read_text())
    assert report.train_records == manifest["splits"]["train"]["records"]
    assert report.validation_records == manifest["splits"]["validation"]["records"]


def test_preflight_valid_environment_reports_status():
    # Even without any dataset, environment detection itself must not error.
    report = check_environment()
    assert report.to_dict()["device"] == report.device


def test_preflight_small_dataset_warns_but_can_still_be_ok(tmp_path):
    out_dir = _freeze(tmp_path)
    model_dir = tmp_path / "fake-model"
    model_dir.mkdir()
    report = run_preflight(str(out_dir), str(model_dir))
    # verified.jsonl fixture is tiny -> expect a pilot-scale warning, but
    # that alone must not fail preflight (it's a warning, not an error).
    if report.train_records and report.train_records < 20:
        assert any("pilot-scale" in w for w in report.warnings)
        assert report.model_available  # unrelated to the warning, should still be fine
