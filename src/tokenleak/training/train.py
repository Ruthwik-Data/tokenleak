"""Local LoRA fine-tuning for the TokenLeak classification task.

Uses Hugging Face Transformers + PEFT (LoRA) — see docs/TRAINING.md for why
this stack was chosen. Heavy ML imports (torch/transformers/peft/datasets)
happen lazily, inside ``_fit_lora`` only, never at module import time — so
importing this module, and wiring ``tokenleak train run`` into the CLI,
never requires the optional ``[train]`` extras until training actually
starts.

Test/train isolation: ``run_training`` only ever opens ``train.jsonl`` and
``validation.jsonl`` from the dataset directory. There is no code path here
that reads ``test.jsonl`` — see tests/test_training_isolation.py, which
asserts this by making ``test.jsonl`` unreadable and confirming training
still proceeds.
"""

from __future__ import annotations

import dataclasses
import json
import os
import random
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone

from tokenleak.dataset.io import load_jsonl_strict
from tokenleak.training.config import TrainingConfig
from tokenleak.training.environment import check_environment

MODEL_SCHEMA_VERSION = "1.0"
PROMPT_VERSION = "v1"
TAXONOMY_VERSION = "v1"


@dataclass
class TrainingMetrics:
    train_loss: float | None
    validation_loss: float | None
    epochs_completed: int
    elapsed_seconds: float
    num_train_examples: int
    num_validation_examples: int

    def to_dict(self) -> dict:
        return {
            "train_loss": self.train_loss,
            "validation_loss": self.validation_loss,
            "epochs_completed": self.epochs_completed,
            "elapsed_seconds": round(self.elapsed_seconds, 2),
            "num_train_examples": self.num_train_examples,
            "num_validation_examples": self.num_validation_examples,
        }


@dataclass
class TrainingResult:
    output_dir: str
    adapter_dir: str
    metadata_path: str
    metrics_path: str
    run_dir: str | None
    metrics: TrainingMetrics
    metadata: dict
    warnings: list = field(default_factory=list)


def set_all_seeds(seed: int) -> None:
    """Seeds Python's ``random``, NumPy (if installed), and torch (if
    installed) — whichever are actually present. Perfect bit-for-bit
    reproducibility isn't guaranteed on GPU/MPS (non-deterministic
    kernels), but the dataset, configuration, split identity, and model
    metadata are all reproducible regardless — see docs/TRAINING.md."""
    random.seed(seed)
    try:
        import numpy as np

        np.random.seed(seed)
    except ImportError:
        pass
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def render_training_text(record: dict) -> str:
    """Render one verified record into the exact prompt+target text the
    model is trained to produce — built from the same
    build_model_input/build_prompt the inference path uses (see
    tokenleak.models.prompts), so the training signal and the inference-time
    prompt can never silently diverge. The target is the classification
    label only — never heuristic evidence/recommendation text, and never
    candidate_label (see tokenleak.dataset.training's leakage note)."""
    from tokenleak.models.prompts import build_model_input, build_prompt

    model_input = build_model_input(record)
    system_prompt, user_prompt = build_prompt(model_input, version=PROMPT_VERSION)
    target = json.dumps({"label": record["verified_label"]})
    return f"{system_prompt}\n\n{user_prompt}\n\n{target}"


def _fit_lora(train_texts: list, validation_texts: list, config: TrainingConfig) -> TrainingMetrics:
    """The real local LoRA fine-tuning loop — only ever called when the
    ``[train]`` extras are installed (``run_training`` checks first).
    Standard causal-LM SFT: the rendered prompt+target text is the full
    training sequence, LoRA adapters are injected via PEFT, and only the
    adapter (not the base model) is saved.
    """
    from datasets import Dataset
    from peft import LoraConfig, get_peft_model
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        DataCollatorForLanguageModeling,
        Trainer,
        TrainingArguments,
    )

    start = time.monotonic()

    tokenizer = AutoTokenizer.from_pretrained(config.base_model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    def _tokenize(batch):
        return tokenizer(batch["text"], truncation=True, max_length=config.max_sequence_length, padding="max_length")

    train_dataset = Dataset.from_dict({"text": train_texts}).map(_tokenize, batched=True)
    eval_dataset = (
        Dataset.from_dict({"text": validation_texts}).map(_tokenize, batched=True) if validation_texts else None
    )

    model = AutoModelForCausalLM.from_pretrained(config.base_model)
    lora_config = LoraConfig(
        r=config.lora_r,
        lora_alpha=config.lora_alpha,
        lora_dropout=config.lora_dropout,
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_config)

    os.makedirs(config.output_dir, exist_ok=True)
    training_args = TrainingArguments(
        output_dir=os.path.join(config.output_dir, "_trainer_state"),
        num_train_epochs=config.epochs,
        per_device_train_batch_size=config.batch_size,
        gradient_accumulation_steps=config.gradient_accumulation_steps,
        learning_rate=config.learning_rate,
        seed=config.seed,
        logging_steps=10,
        save_strategy="no",
        report_to=[],  # never phone home to a hosted experiment tracker
        eval_strategy="epoch" if eval_dataset is not None else "no",
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=DataCollatorForLanguageModeling(tokenizer, mlm=False),
    )
    train_output = trainer.train()

    validation_loss = None
    if eval_dataset is not None:
        validation_loss = trainer.evaluate().get("eval_loss")

    adapter_dir = os.path.join(config.output_dir, "adapter")
    model.save_pretrained(adapter_dir)
    tokenizer.save_pretrained(adapter_dir)

    return TrainingMetrics(
        train_loss=train_output.training_loss,
        validation_loss=validation_loss,
        epochs_completed=config.epochs,
        elapsed_seconds=time.monotonic() - start,
        num_train_examples=len(train_texts),
        num_validation_examples=len(validation_texts),
    )


def _dataset_manifest_hash(dataset_dir: str) -> str | None:
    import hashlib

    manifest_path = os.path.join(dataset_dir, "manifest.json")
    if not os.path.exists(manifest_path):
        return None
    with open(manifest_path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def _write_json(path: str, payload: dict) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as f:
        json.dump(payload, f, indent=2)
        f.write("\n")


def _write_model_readme(output_dir: str, metadata: dict) -> None:
    lines = [
        f"# {metadata['name']}",
        "",
        "A TokenLeak fine-tuned classifier checkpoint (LoRA adapter). Not a full model —",
        f"load it on top of its base model: `{metadata['base_model']}`.",
        "",
        "## Contents",
        "",
        "- `adapter/` — the trained LoRA adapter + tokenizer (PEFT format).",
        "- `metadata.json` — base model, dataset identity, training config, seed.",
        "- `training_metrics.json` — train/validation loss, epochs, elapsed time.",
        "",
        "## Using this checkpoint",
        "",
        "```bash",
        "tokenleak model benchmark datasets/tokenleak-v1/test.jsonl \\",
        f"  --runtime transformers --model {output_dir} --system-name tokenleak_finetuned",
        "```",
        "",
        "`tokenleak.models.local_transformers.TransformersRunner` reads `metadata.json` to find the",
        "base model and loads `adapter/` on top of it via PEFT — see docs/MODELS.md.",
        "",
        "See docs/TRAINING.md for the full training lineage and docs/BENCHMARK.md for how this",
        "checkpoint's evaluation compares to the deterministic and base-model baselines.",
        "",
    ]
    with open(os.path.join(output_dir, "README.md"), "w") as f:
        f.write("\n".join(lines))


def run_training(
    dataset_dir: str,
    model_path: str,
    config: TrainingConfig,
    output_dir: str,
    *,
    seed: int | None = None,
    config_path: str | None = None,
    runs_dir: str | None = "runs",
    fit_fn=_fit_lora,
) -> TrainingResult:
    """Orchestrates one fine-tuning run.

    Reads ONLY ``train.jsonl`` and ``validation.jsonl`` from ``dataset_dir``
    — there is no parameter or code path that accepts or opens
    ``test.jsonl`` here. ``fit_fn`` defaults to the real ``_fit_lora`` (which
    requires the ``[train]`` extras); tests substitute a fake to exercise
    this orchestration without ever importing torch.
    """
    effective_seed = seed if seed is not None else config.seed
    set_all_seeds(effective_seed)
    config = dataclasses.replace(config, output_dir=output_dir, seed=effective_seed)

    train_path = os.path.join(dataset_dir, "train.jsonl")
    validation_path = os.path.join(dataset_dir, "validation.jsonl")
    if not os.path.exists(train_path):
        raise ValueError(f"Missing {train_path}")
    if not os.path.exists(validation_path):
        raise ValueError(f"Missing {validation_path}")

    train_records = load_jsonl_strict(train_path)
    validation_records = load_jsonl_strict(validation_path)
    if not train_records:
        raise ValueError(f"{train_path} has no records.")

    train_texts = [render_training_text(r) for r in train_records]
    validation_texts = [render_training_text(r) for r in validation_records]

    if fit_fn is _fit_lora:
        environment = check_environment()
        if not environment.training_extras_available:
            raise RuntimeError(
                "Training extras not installed (missing: "
                f"{', '.join(environment.missing_packages)}). Install with: pip install -e \".[train]\""
            )
        if not (os.path.isdir(model_path) or os.path.isfile(model_path)):
            raise ValueError(
                f"Model path {model_path!r} does not exist locally. TokenLeak never downloads a model "
                "automatically — see docs/TRAINING.md for how to prepare one."
            )

    metrics = fit_fn(train_texts, validation_texts, config)

    os.makedirs(output_dir, exist_ok=True)
    adapter_dir = os.path.join(output_dir, "adapter")
    os.makedirs(adapter_dir, exist_ok=True)

    metadata = {
        "name": os.path.basename(os.path.normpath(output_dir)),
        "base_model": config.base_model,
        "dataset": os.path.basename(os.path.normpath(dataset_dir)),
        "dataset_manifest_hash": _dataset_manifest_hash(dataset_dir),
        "training_config": config.to_dict(),
        "prompt_version": PROMPT_VERSION,
        "taxonomy_version": TAXONOMY_VERSION,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "training_seed": effective_seed,
        "schema_version": MODEL_SCHEMA_VERSION,
    }
    metadata_path = os.path.join(output_dir, "metadata.json")
    _write_json(metadata_path, metadata)

    metrics_path = os.path.join(output_dir, "training_metrics.json")
    _write_json(metrics_path, metrics.to_dict())
    _write_model_readme(output_dir, metadata)

    run_dir = None
    if runs_dir:
        run_dir = _write_run_record(runs_dir, dataset_dir, config_path, config, metadata, metrics)

    return TrainingResult(
        output_dir=output_dir,
        adapter_dir=adapter_dir,
        metadata_path=metadata_path,
        metrics_path=metrics_path,
        run_dir=run_dir,
        metrics=metrics,
        metadata=metadata,
    )


def _write_run_record(
    runs_dir: str,
    dataset_dir: str,
    config_path: str | None,
    config: TrainingConfig,
    metadata: dict,
    metrics: TrainingMetrics,
) -> str:
    """A plain local directory recording exactly what produced this
    checkpoint — no experiment-tracking platform, just files."""
    date = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    run_dir = os.path.join(runs_dir, f"{date}-{metadata['name']}")
    os.makedirs(run_dir, exist_ok=True)

    if config_path and os.path.exists(config_path):
        with open(config_path) as f:
            config_text = f.read()
    else:
        config_text = "\n".join(f"{k}: {v}" for k, v in config.to_dict().items()) + "\n"
    with open(os.path.join(run_dir, "config.yaml"), "w") as f:
        f.write(config_text)

    manifest_path = os.path.join(dataset_dir, "manifest.json")
    if os.path.exists(manifest_path):
        with open(manifest_path) as src, open(os.path.join(run_dir, "dataset_manifest.json"), "w") as dst:
            dst.write(src.read())

    metrics_dict = metrics.to_dict()
    training_metrics = {
        "train_loss": metrics_dict["train_loss"],
        "epochs_completed": metrics_dict["epochs_completed"],
        "elapsed_seconds": metrics_dict["elapsed_seconds"],
        "num_train_examples": metrics_dict["num_train_examples"],
    }
    validation_metrics = {
        "validation_loss": metrics_dict["validation_loss"],
        "num_validation_examples": metrics_dict["num_validation_examples"],
    }
    _write_json(os.path.join(run_dir, "training_metrics.json"), training_metrics)
    _write_json(os.path.join(run_dir, "validation_metrics.json"), validation_metrics)
    _write_json(os.path.join(run_dir, "model_metadata.json"), metadata)

    return run_dir
