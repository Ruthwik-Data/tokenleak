"""Training configuration: a flat set of fields, parsed without a PyYAML
dependency.

The config schema here is deliberately flat (no nesting, no lists) so a
small hand-rolled parser is enough — this keeps `tokenleak train check` and
config validation free of any dependency, even PyYAML; only the actual
training *execution* needs the optional ``[train]`` extras (torch,
transformers, peft, datasets).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields

_INT_FIELDS = ("epochs", "batch_size", "gradient_accumulation_steps", "lora_r", "max_sequence_length", "seed")
_FLOAT_FIELDS = ("learning_rate", "lora_alpha", "lora_dropout")
_REQUIRED_FIELDS = ("base_model", "output_dir")


@dataclass
class TrainingConfig:
    """One LoRA fine-tuning run's configuration. Defaults are sensible
    starting points for a 1B-4B causal LM on a single local GPU/MPS device
    — not claimed to be optimal for any specific model; see
    docs/TRAINING.md."""

    base_model: str
    output_dir: str
    learning_rate: float = 2e-4
    epochs: int = 3
    batch_size: int = 4
    gradient_accumulation_steps: int = 4
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    max_sequence_length: int = 2048
    seed: int = 42

    def to_dict(self) -> dict:
        return asdict(self)


_FIELD_NAMES = {f.name for f in fields(TrainingConfig)}


def _parse_scalar(raw: str):
    raw = raw.strip()
    if len(raw) >= 2 and raw[0] == raw[-1] and raw[0] in "\"'":
        return raw[1:-1]
    if raw.lower() in ("true", "false"):
        return raw.lower() == "true"
    try:
        return int(raw)
    except ValueError:
        pass
    try:
        return float(raw)
    except ValueError:
        pass
    return raw


def parse_simple_config(text: str) -> dict:
    """Parse a flat ``key: value`` config file (``#`` comments, blank lines
    ignored). Not a general YAML parser — no nesting, no lists, no anchors —
    but that's exactly the shape a `TrainingConfig` needs."""
    data: dict = {}
    for line_no, raw_line in enumerate(text.splitlines(), start=1):
        line = raw_line.split("#", 1)[0].strip()
        if not line:
            continue
        if ":" not in line:
            raise ValueError(f"line {line_no}: expected 'key: value', got {raw_line!r}")
        key, _, value = line.partition(":")
        key = key.strip()
        if not key:
            raise ValueError(f"line {line_no}: missing key")
        data[key] = _parse_scalar(value)
    return data


def _coerce_numeric_fields(raw: dict) -> dict:
    coerced = dict(raw)
    for field_name in _INT_FIELDS:
        if field_name in coerced:
            try:
                coerced[field_name] = int(coerced[field_name])
            except (TypeError, ValueError) as e:
                raise ValueError(f"{field_name} must be an integer, got {coerced[field_name]!r}") from e
    for field_name in _FLOAT_FIELDS:
        if field_name in coerced:
            try:
                coerced[field_name] = float(coerced[field_name])
            except (TypeError, ValueError) as e:
                raise ValueError(f"{field_name} must be a number, got {coerced[field_name]!r}") from e
    return coerced


def parse_training_config(text: str) -> TrainingConfig:
    """Parse and validate config text into a ``TrainingConfig``. Raises
    ``ValueError`` naming the exact problem (unknown field, missing
    required field, wrong type) — never silently drops or coerces
    something unexpected."""
    raw = parse_simple_config(text)
    unknown = set(raw) - _FIELD_NAMES
    if unknown:
        raise ValueError(f"Unknown config field(s): {', '.join(sorted(unknown))}")
    missing = [name for name in _REQUIRED_FIELDS if name not in raw]
    if missing:
        raise ValueError(f"Missing required config field(s): {', '.join(missing)}")
    coerced = _coerce_numeric_fields(raw)
    try:
        return TrainingConfig(**coerced)
    except TypeError as e:
        raise ValueError(f"Invalid config: {e}") from e


def load_config(path: str) -> TrainingConfig:
    with open(path) as f:
        return parse_training_config(f.read())
