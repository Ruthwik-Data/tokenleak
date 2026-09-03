"""TransformersRunner tests. This sandboxed environment genuinely lacks
torch/transformers/peft, so most of these exercise the *real* code paths
(check() reporting missing extras, _generate() gracefully failing without
crashing) rather than mocks. check_environment() is monkeypatched only to
exercise the "extras are installed" branches without actually installing
anything.
"""

import json

import pytest

from tokenleak.models.base import RuntimeUnavailableError
from tokenleak.models.local_transformers import TransformersRunner
from tokenleak.models.prompts import build_model_input
from tokenleak.training.environment import EnvironmentReport


def _input():
    return build_model_input({"source": "claude_code", "events": [], "features": {}})


def test_check_reports_missing_training_extras():
    # Real check_environment() call -- this environment has no torch/etc.
    runner = TransformersRunner("/tmp/does-not-matter")
    status = runner.check()
    assert status.available is False
    assert status.model_available is None
    assert "pip install" in status.detail


def test_check_never_raises_even_with_nonexistent_model():
    runner = TransformersRunner("/tmp/definitely-not-a-real-model-path")
    status = runner.check()  # must not raise
    assert status.runtime == "transformers"


def test_check_reports_model_available_when_extras_present(monkeypatch, tmp_path):
    monkeypatch.setattr(
        "tokenleak.training.environment.check_environment",
        lambda: EnvironmentReport(True, [], "cpu", "fake cpu"),
    )
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    runner = TransformersRunner(str(model_dir))
    status = runner.check()
    assert status.available is True
    assert status.model_available is True
    assert status.detail == ""


def test_check_reports_model_not_available_when_extras_present_but_missing_model(monkeypatch, tmp_path):
    monkeypatch.setattr(
        "tokenleak.training.environment.check_environment",
        lambda: EnvironmentReport(True, [], "cpu", "fake cpu"),
    )
    runner = TransformersRunner(str(tmp_path / "no-such-model"))
    status = runner.check()
    assert status.available is True
    assert status.model_available is False
    assert "not found locally" in status.detail


def test_generate_failure_becomes_runtime_unavailable_not_crash():
    # transformers really isn't installed here -- _load()'s "from
    # transformers import ..." raises ImportError, which _generate must
    # turn into RuntimeUnavailableError, never an uncaught exception.
    runner = TransformersRunner("/tmp/does-not-matter")
    with pytest.raises(RuntimeUnavailableError):
        runner._generate("system prompt", "user prompt")


def test_classify_with_missing_extras_yields_invalid_prediction_not_exception():
    runner = TransformersRunner("/tmp/does-not-matter")
    prediction = runner.classify(_input())  # must not raise
    assert prediction.valid is False
    assert prediction.error == "runtime_unavailable"
    assert prediction.runtime == "transformers"


def test_adapter_dir_detected_when_metadata_and_adapter_present(tmp_path):
    model_dir = tmp_path / "trained-model"
    model_dir.mkdir()
    (model_dir / "metadata.json").write_text(json.dumps({"base_model": "some/base"}))
    adapter_dir = model_dir / "adapter"
    adapter_dir.mkdir()

    runner = TransformersRunner(str(model_dir))
    assert runner._adapter_dir() == str(adapter_dir)


def test_adapter_dir_none_without_metadata(tmp_path):
    model_dir = tmp_path / "raw-base-model"
    model_dir.mkdir()
    runner = TransformersRunner(str(model_dir))
    assert runner._adapter_dir() is None


def test_adapter_dir_none_when_metadata_present_but_no_adapter_subdir(tmp_path):
    model_dir = tmp_path / "half-model"
    model_dir.mkdir()
    (model_dir / "metadata.json").write_text(json.dumps({"base_model": "some/base"}))
    runner = TransformersRunner(str(model_dir))
    assert runner._adapter_dir() is None


def test_base_model_id_reads_from_metadata(tmp_path):
    model_dir = tmp_path / "trained-model"
    model_dir.mkdir()
    (model_dir / "metadata.json").write_text(json.dumps({"base_model": "meta-llama/some-base"}))
    (model_dir / "adapter").mkdir()

    runner = TransformersRunner(str(model_dir))
    assert runner._base_model_id() == "meta-llama/some-base"


def test_base_model_id_falls_back_to_model_path_without_metadata(tmp_path):
    model_dir = tmp_path / "raw-base-model"
    model_dir.mkdir()
    runner = TransformersRunner(str(model_dir))
    assert runner._base_model_id() == str(model_dir)


def test_default_system_name_is_base_local_model():
    runner = TransformersRunner("/tmp/whatever")
    assert runner.system_name == "base_local_model"


def test_system_name_override_for_finetuned_model():
    runner = TransformersRunner("/tmp/whatever", system_name="tokenleak_finetuned")
    assert runner.system_name == "tokenleak_finetuned"


def test_runtime_attribute_is_transformers():
    assert TransformersRunner.runtime == "transformers"


def test_model_path_stored_verbatim():
    runner = TransformersRunner("/some/local/path")
    assert runner.model_path == "/some/local/path"
    assert runner.model == "/some/local/path"
