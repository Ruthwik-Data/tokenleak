import json
import os

import pytest

from tokenleak.dataset.freeze import freeze_dataset
from tokenleak.training.config import TrainingConfig
from tokenleak.training.train import render_training_text, run_training

FIXTURES = os.path.join(os.path.dirname(__file__), "fixtures", "datasets")


def _freeze(tmp_path, name="v1"):
    out_dir = tmp_path / name
    freeze_dataset(os.path.join(FIXTURES, "verified.jsonl"), name=name, out_dir=str(out_dir), seed=42)
    return out_dir


def _fake_fit_fn(train_texts, validation_texts, config):
    from tokenleak.training.train import TrainingMetrics

    return TrainingMetrics(
        train_loss=0.5,
        validation_loss=0.6,
        epochs_completed=config.epochs,
        elapsed_seconds=0.01,
        num_train_examples=len(train_texts),
        num_validation_examples=len(validation_texts),
    )


def _config(output_dir):
    return TrainingConfig(base_model="fake-base-model", output_dir=output_dir, epochs=1)


def test_run_training_never_reads_test_split(tmp_path):
    dataset_dir = _freeze(tmp_path)
    # Corrupt test.jsonl so any attempt to read it would raise.
    with open(dataset_dir / "test.jsonl", "w") as f:
        f.write("{this is not valid json\n")

    output_dir = tmp_path / "model-out"
    result = run_training(
        str(dataset_dir), "fake-model-path", _config(str(output_dir)), str(output_dir),
        runs_dir=None, fit_fn=_fake_fit_fn,
    )
    assert result.metrics.num_train_examples > 0


def test_run_training_uses_train_and_validation_record_counts(tmp_path):
    dataset_dir = _freeze(tmp_path)
    manifest = json.loads((dataset_dir / "manifest.json").read_text())
    output_dir = tmp_path / "model-out"
    result = run_training(
        str(dataset_dir), "fake-model-path", _config(str(output_dir)), str(output_dir),
        runs_dir=None, fit_fn=_fake_fit_fn,
    )
    assert result.metrics.num_train_examples == manifest["splits"]["train"]["records"]
    assert result.metrics.num_validation_examples == manifest["splits"]["validation"]["records"]


def test_run_training_creates_adapter_dir(tmp_path):
    dataset_dir = _freeze(tmp_path)
    output_dir = tmp_path / "model-out"
    result = run_training(
        str(dataset_dir), "fake-model-path", _config(str(output_dir)), str(output_dir),
        runs_dir=None, fit_fn=_fake_fit_fn,
    )
    assert os.path.isdir(result.adapter_dir)
    assert result.adapter_dir == os.path.join(str(output_dir), "adapter")


def test_run_training_writes_metadata_with_required_fields(tmp_path):
    dataset_dir = _freeze(tmp_path)
    output_dir = tmp_path / "model-out"
    result = run_training(
        str(dataset_dir), "fake-model-path", _config(str(output_dir)), str(output_dir),
        runs_dir=None, fit_fn=_fake_fit_fn,
    )
    metadata = json.loads((output_dir / "metadata.json").read_text())
    for field in (
        "name",
        "base_model",
        "dataset",
        "dataset_manifest_hash",
        "training_config",
        "prompt_version",
        "taxonomy_version",
        "created_at",
        "training_seed",
        "schema_version",
    ):
        assert field in metadata
    assert metadata["base_model"] == "fake-base-model"
    assert metadata == result.metadata


def test_run_training_metadata_dataset_manifest_hash_matches_actual_manifest(tmp_path):
    import hashlib

    dataset_dir = _freeze(tmp_path)
    output_dir = tmp_path / "model-out"
    result = run_training(
        str(dataset_dir), "fake-model-path", _config(str(output_dir)), str(output_dir),
        runs_dir=None, fit_fn=_fake_fit_fn,
    )
    expected = hashlib.sha256((dataset_dir / "manifest.json").read_bytes()).hexdigest()
    assert result.metadata["dataset_manifest_hash"] == expected


def test_run_training_writes_training_metrics_json(tmp_path):
    dataset_dir = _freeze(tmp_path)
    output_dir = tmp_path / "model-out"
    result = run_training(
        str(dataset_dir), "fake-model-path", _config(str(output_dir)), str(output_dir),
        runs_dir=None, fit_fn=_fake_fit_fn,
    )
    metrics = json.loads((output_dir / "training_metrics.json").read_text())
    assert metrics["train_loss"] == 0.5
    assert metrics["validation_loss"] == 0.6
    assert metrics == result.metrics.to_dict()


def test_run_training_never_fabricates_metrics_from_nothing():
    # TrainingMetrics has no default values -- constructing it forces every
    # field to be explicitly supplied by whatever fit_fn produced it, so
    # there is no way to "accidentally" report an untrained model's metrics.
    import dataclasses

    from tokenleak.training.train import TrainingMetrics

    for f in dataclasses.fields(TrainingMetrics):
        assert f.default is dataclasses.MISSING
        assert f.default_factory is dataclasses.MISSING


def test_run_training_writes_readme(tmp_path):
    dataset_dir = _freeze(tmp_path)
    output_dir = tmp_path / "model-out"
    run_training(
        str(dataset_dir), "fake-model-path", _config(str(output_dir)), str(output_dir),
        runs_dir=None, fit_fn=_fake_fit_fn,
    )
    readme = (output_dir / "README.md").read_text()
    assert "tokenleak_finetuned" in readme
    assert "fake-base-model" in readme


def test_run_training_output_dir_overrides_config_output_dir(tmp_path):
    dataset_dir = _freeze(tmp_path)
    output_dir = tmp_path / "actual-output"
    config = TrainingConfig(base_model="fake-base-model", output_dir="/completely/different/path", epochs=1)
    result = run_training(
        str(dataset_dir), "fake-model-path", config, str(output_dir), runs_dir=None, fit_fn=_fake_fit_fn,
    )
    assert result.output_dir == str(output_dir)
    assert result.metadata["training_config"]["output_dir"] == str(output_dir)


def test_run_training_seed_overrides_config_seed(tmp_path):
    dataset_dir = _freeze(tmp_path)
    output_dir = tmp_path / "model-out"
    config = TrainingConfig(base_model="fake-base-model", output_dir=str(output_dir), epochs=1, seed=1)
    result = run_training(
        str(dataset_dir), "fake-model-path", config, str(output_dir), seed=999, runs_dir=None, fit_fn=_fake_fit_fn,
    )
    assert result.metadata["training_seed"] == 999


def test_run_training_writes_run_record_when_runs_dir_given(tmp_path):
    dataset_dir = _freeze(tmp_path)
    output_dir = tmp_path / "model-out"
    runs_dir = tmp_path / "runs"
    result = run_training(
        str(dataset_dir), "fake-model-path", _config(str(output_dir)), str(output_dir),
        runs_dir=str(runs_dir), fit_fn=_fake_fit_fn,
    )
    assert result.run_dir is not None
    assert os.path.isdir(result.run_dir)
    for name in ("config.yaml", "dataset_manifest.json", "training_metrics.json", "validation_metrics.json", "model_metadata.json"):
        assert os.path.exists(os.path.join(result.run_dir, name))


def test_run_training_no_run_record_when_runs_dir_none(tmp_path):
    dataset_dir = _freeze(tmp_path)
    output_dir = tmp_path / "model-out"
    result = run_training(
        str(dataset_dir), "fake-model-path", _config(str(output_dir)), str(output_dir),
        runs_dir=None, fit_fn=_fake_fit_fn,
    )
    assert result.run_dir is None


def test_run_training_missing_train_file_raises(tmp_path):
    dataset_dir = tmp_path / "empty-dataset"
    dataset_dir.mkdir()
    output_dir = tmp_path / "model-out"
    with pytest.raises(ValueError, match="train.jsonl"):
        run_training(str(dataset_dir), "fake-model-path", _config(str(output_dir)), str(output_dir), fit_fn=_fake_fit_fn)


def test_run_training_missing_validation_file_raises(tmp_path):
    dataset_dir = tmp_path / "partial-dataset"
    dataset_dir.mkdir()
    (dataset_dir / "train.jsonl").write_text("")
    output_dir = tmp_path / "model-out"
    with pytest.raises(ValueError, match="validation.jsonl"):
        run_training(str(dataset_dir), "fake-model-path", _config(str(output_dir)), str(output_dir), fit_fn=_fake_fit_fn)


def test_run_training_with_real_fit_fn_requires_training_extras(tmp_path):
    # No fit_fn override -- exercises the real dependency-check gate. This
    # environment has no torch/transformers/peft/datasets installed, so this
    # must fail loudly rather than silently fabricate a trained model.
    dataset_dir = _freeze(tmp_path)
    output_dir = tmp_path / "model-out"
    with pytest.raises(RuntimeError, match="Training extras not installed"):
        run_training(str(dataset_dir), "fake-model-path", _config(str(output_dir)), str(output_dir))


def test_render_training_text_never_leaks_candidate_label(tmp_path):
    dataset_dir = _freeze(tmp_path)
    from tokenleak.dataset.io import load_jsonl_strict

    records = load_jsonl_strict(str(dataset_dir / "train.jsonl"))
    for record in records:
        text = render_training_text(record)
        # The window_id embeds the detector's candidate_label (e.g.
        # "sess:retry_storm:6") -- it must never appear in the rendered
        # prompt half of the training text (only in the JSON target).
        assert record["window_id"] not in text


def test_render_training_text_includes_verified_label_as_target(tmp_path):
    dataset_dir = _freeze(tmp_path)
    from tokenleak.dataset.io import load_jsonl_strict

    records = load_jsonl_strict(str(dataset_dir / "train.jsonl"))
    for record in records:
        text = render_training_text(record)
        assert json.dumps({"label": record["verified_label"]}) in text
