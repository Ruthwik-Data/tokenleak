import os

import pytest

from tokenleak.training.config import TrainingConfig, load_config, parse_simple_config, parse_training_config

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def test_parses_valid_config():
    text = """
    base_model: "/models/base"
    output_dir: "models/out"
    learning_rate: 0.0002
    epochs: 3
    lora_r: 16
    """
    config = parse_training_config(text)
    assert config.base_model == "/models/base"
    assert config.output_dir == "models/out"
    assert config.learning_rate == 0.0002
    assert config.epochs == 3
    assert config.lora_r == 16


def test_defaults_applied_for_omitted_fields():
    config = parse_training_config('base_model: "m"\noutput_dir: "o"\n')
    assert config.seed == 42
    assert config.batch_size == 4
    assert config.lora_alpha == 32


def test_comments_and_blank_lines_ignored():
    text = """
    # This is a comment
    base_model: "m"  # inline comment

    output_dir: "o"
    """
    config = parse_training_config(text)
    assert config.base_model == "m"
    assert config.output_dir == "o"


def test_missing_required_field_rejected():
    with pytest.raises(ValueError):
        parse_training_config('output_dir: "o"\n')


def test_unknown_field_rejected():
    with pytest.raises(ValueError):
        parse_training_config('base_model: "m"\noutput_dir: "o"\nnonexistent_field: 1\n')


def test_malformed_line_rejected():
    with pytest.raises(ValueError):
        parse_simple_config("this line has no colon\n")


def test_non_numeric_value_for_numeric_field_rejected():
    with pytest.raises(ValueError):
        parse_training_config('base_model: "m"\noutput_dir: "o"\nepochs: "not-a-number"\n')


def test_seed_is_deterministic_field():
    config_a = parse_training_config('base_model: "m"\noutput_dir: "o"\nseed: 7\n')
    config_b = parse_training_config('base_model: "m"\noutput_dir: "o"\nseed: 7\n')
    assert config_a.seed == config_b.seed == 7


def test_quoted_and_unquoted_strings_both_work():
    config = parse_training_config("base_model: unquoted-model\noutput_dir: 'quoted-output'\n")
    assert config.base_model == "unquoted-model"
    assert config.output_dir == "quoted-output"


def test_load_config_from_file(tmp_path):
    path = tmp_path / "config.yaml"
    path.write_text('base_model: "m"\noutput_dir: "o"\nepochs: 5\n')
    config = load_config(str(path))
    assert config.epochs == 5


def test_shipped_example_config_parses():
    config = load_config(os.path.join(REPO_ROOT, "training", "configs", "tokenleak-small.yaml"))
    assert config.base_model
    assert config.output_dir
    assert config.lora_r > 0


def test_to_dict_round_trip():
    config = TrainingConfig(base_model="m", output_dir="o")
    as_dict = config.to_dict()
    assert as_dict["base_model"] == "m"
    assert TrainingConfig(**as_dict) == config
