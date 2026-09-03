# TokenLeak training configs

This directory holds example fine-tuning configs for `tokenleak train run`.
The actual training code lives in `src/tokenleak/training/` (a normal,
testable Python package) — this directory is just user-facing config, kept
at the repo root the way `examples/` is.

See [docs/TRAINING.md](../docs/TRAINING.md) for the full pipeline (dataset
collection → review → freeze → deterministic/base-model baselines → LoRA
fine-tuning → held-out evaluation) and exact commands.

## Configs

- `configs/tokenleak-small.yaml` — a starting point for a 1B-4B causal LM.
  Copy it, set `base_model` to a model you've prepared locally, and adjust
  `output_dir`/hyperparameters as needed. Every field is documented inline.

Training dependencies (`torch`, `transformers`, `peft`, `datasets`) are an
optional extra — install with:

```bash
pip install -e ".[train]"
```

`tokenleak train check` works without them installed; it tells you exactly
what's missing. `tokenleak train run` requires them.
