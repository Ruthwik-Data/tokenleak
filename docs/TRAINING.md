# TokenLeak local fine-tuning

This document covers `tokenleak dataset collect-claude`, `tokenleak dataset
freeze`, and `tokenleak train check`/`run`/`merge` — the pipeline that turns
many reviewed Claude Code sessions into a real, locally fine-tuned TokenLeak
model. Read docs/DATASET.md first for the review workflow that produces the
verified records this pipeline consumes, docs/MODELS.md for the inference
abstraction the resulting checkpoint runs through, and docs/BENCHMARK.md for
how it gets evaluated.

**Has a TokenLeak model been trained in this repository? No.** This
environment has no GPU-capable machine with `torch`/`transformers`/`peft`/
`datasets` installed — `tokenleak train check` here reports exactly that
(see **What this environment can and can't do**, below). Everything in this
document is real, runnable code, not a placeholder — it has been exercised
end-to-end with a fake `fit_fn` substituted for the actual GPU training loop
(see **Testing without a GPU**) and with the CLI's natural failure paths, but
no adapter has actually been produced here.

## The full lifecycle

```
Many real Claude Code sessions (~/.claude/projects/...)
        ↓
tokenleak dataset collect-claude          (bulk, deduplicated candidate collection)
        ↓
tokenleak dataset review                  (human sets verified_label)
        ↓
tokenleak dataset validate / quality
        ↓
tokenleak dataset freeze                  (immutable, hashed, versioned snapshot)
        ↓
   ┌────┴────────────────┬──────────────────┐
   ↓                      ↓                  ↓
tokenleak benchmark   tokenleak model    tokenleak train check
(deterministic)       benchmark          (dataset+model+deps+hash preflight)
                       (base model)             ↓
                                          tokenleak train run
                                          (LoRA fine-tune on train+validation only)
                                                 ↓
                                          models/tokenleak-model-1/
                                          (adapter + metadata + metrics)
                                                 ↓
                                          tokenleak model benchmark
                                          --system-name tokenleak_finetuned
                                          (scored against the untouched test split)
                                                 ↓
                                          tokenleak benchmark compare
                                          (rules vs. base model vs. fine-tuned, 3-way)
```

## Step 1: collect candidates from many real sessions

`tokenleak inspect --export-dataset` (docs/DATASET.md) handles one trace at a
time. `tokenleak dataset collect-claude` handles many at once:

```bash
tokenleak dataset collect-claude ~/.claude/projects \
  --output datasets/raw/candidates.jsonl
```

- Recursively discovers every `*.jsonl` file under the input directory
  (`tokenleak.dataset.collect.discover_jsonl_files`).
- Parses each with the same `parse_claude_jsonl` + `inspect_trace` +
  `build_dataset_records` path `tokenleak inspect` uses — no separate
  collection logic to keep in sync.
- A file that can't be opened or decoded (binary garbage, permissions) is
  counted as **skipped**, with a warning naming it, never crashes the run. An
  empty file is not "skipped" — it opens fine and simply contributes zero
  events.
- **Safe to re-run.** Every candidate record gets a stable `record_id`
  (`tokenleak.dataset.collect.compute_record_id`) — a SHA-256 hash over
  `source`, `session_id`, the sorted event window indices, and
  `candidate_label` only. **Never derived from the local file path** — the
  same session re-exported from a different machine, a different clone, or
  at a different time produces the same id, so running collection again
  after adding more transcripts only appends genuinely new records.
- `--redact` / `--no-content` control what's captured, same semantics as
  `tokenleak inspect --export-dataset` (docs/DATASET.md's **Privacy and
  redaction** section) — `--no-content` goes further, blanking `content` and
  `tool_target` on every event entirely rather than truncating/masking them.

The report shows files discovered/parsed/skipped, sessions covered, findings
by label, and new vs. already-present vs. duplicate-skipped counts — so a
second run over a growing `~/.claude/projects` directory clearly shows how
much is actually new.

Then review, validate, and check quality exactly as in docs/DATASET.md:

```bash
tokenleak dataset review datasets/raw/candidates.jsonl
tokenleak dataset validate datasets/raw/candidates.jsonl
tokenleak dataset quality datasets/raw/candidates.jsonl
```

## Step 2: freeze a versioned dataset snapshot

```bash
tokenleak dataset freeze datasets/raw/candidates.jsonl \
  --name tokenleak-v1 \
  --out datasets/tokenleak-v1 \
  --seed 42
```

`tokenleak.dataset.freeze.freeze_dataset` (`tokenleak dataset freeze`)
produces an **immutable snapshot** — re-running collection or review later
never changes `datasets/tokenleak-v1/` in place; a new freeze (new name or
directory) is required to pick up more reviewed data. This is deliberate:
training and benchmarking should always be able to name *exactly* which
dataset snapshot they ran against.

- **Requires** `dataset validate` to pass and at least one benchmark-ready
  record (same `is_benchmark_ready` gate as `validate`/`split`/`benchmark` —
  docs/BENCHMARK.md). Refuses to write into an existing non-empty directory
  unless `--force`.
- Splits by `session_id` — reuses `tokenleak.dataset.split.split_dataset`
  unchanged, so the no-leakage guarantee from docs/DATASET.md/BENCHMARK.md
  carries over exactly.
- Writes `full.jsonl`, `train.jsonl`, `validation.jsonl`, `test.jsonl`, and
  `manifest.json` into `--out`.
- **Quality warnings are transparent, not blocking**: low label support,
  fewer than 20 unique sessions, or a very small `normal` share each add a
  plain-language warning to the manifest — a pilot-scale dataset still
  freezes successfully; only a *malformed* or *empty* dataset is refused.

### `manifest.json`

```json
{
  "dataset_name": "tokenleak-v1",
  "schema_version": "1.0",
  "created_at": "2026-09-03T00:00:00+00:00",
  "record_count": 14,
  "session_count": 9,
  "label_counts": {"normal": 2, "retry_storm": 4, "...": "..."},
  "source": ["claude_code"],
  "split_seed": 42,
  "split_ratios": {"train": 0.7, "validation": 0.15, "test": 0.15},
  "collector_version": "1.0",
  "content_mode": "raw",
  "splits": {
    "train": {"records": 9, "sessions": 6, "sha256": "..."},
    "validation": {"records": 2, "sessions": 2, "sha256": "..."},
    "test": {"records": 3, "sessions": 3, "sha256": "..."}
  },
  "full_sha256": "...",
  "warnings": ["only 2 verified normal example(s)", "only 9 unique session(s)"]
}
```

No local filesystem path is ever written into the manifest — only names,
counts, and hashes, so a manifest committed to a shared repo (the JSONL data
files themselves are a separate, deliberate decision — see **Privacy**
below) never leaks where it was produced.

The per-split SHA-256 hashes are the tamper-detection mechanism `tokenleak
train check` uses in step 3 — if a split file changes after freezing (hand
edit, partial re-export, filesystem corruption), preflight catches it before
training silently runs on altered data.

## Step 3: baselines (unchanged from prior milestones)

```bash
tokenleak benchmark datasets/tokenleak-v1/test.jsonl --json > benchmarks/rules.json

tokenleak model check --runtime ollama --model gemma3:4b
tokenleak model benchmark datasets/tokenleak-v1/test.jsonl \
  --runtime ollama --model gemma3:4b --output benchmarks/base-model.json
```

Both untouched from docs/BENCHMARK.md/MODELS.md — freezing didn't change
either command's contract, only where the input file comes from.

## Step 4: preflight

```bash
tokenleak train check --dataset datasets/tokenleak-v1 --model /path/to/local/base-model
```

`tokenleak.training.preflight.run_preflight` checks, and **always completes
without raising**, even with the `[train]` extras completely missing:

- `train.jsonl` / `validation.jsonl` / `test.jsonl` / `manifest.json` all
  present in `--dataset`.
- `manifest.json` parses as JSON.
- Each split's actual SHA-256 matches what `manifest.json` recorded at
  freeze time — a mismatch is a hard error (**hash mismatch**), not a
  warning, since training on a silently-altered split would be worse than
  refusing to train at all.
- Train/validation record counts (from the files, not the manifest, so the
  report reflects what will actually be read).
- Fewer than 20 training records → a **pilot-scale run** warning, not an
  error; zero training records → a hard error.
- `--model` exists locally (a directory or file) — **never triggers a
  download**. Missing model path is a hard error, with the exact reminder
  that TokenLeak never fetches one for you.
- Training dependencies (`torch`, `transformers`, `peft`, `datasets`) and,
  if present, which device (`cuda`/`mps`/`cpu`) would be used
  (`tokenleak.training.environment.check_environment`). Missing dependencies
  is a **warning**, not an error — `train check` is useful specifically
  *because* it works before you've installed anything, to plan out what's
  missing.

`--json` prints the same report as a machine-readable object. Exit code is
non-zero only when `report.ok` is `False` (i.e. there's a real **error**,
not just a warning).

## Step 5: fine-tune

```bash
pip install -e ".[train]"   # torch, transformers, peft, datasets, accelerate

tokenleak train run \
  --dataset datasets/tokenleak-v1 \
  --model /path/to/local/base-model \
  --config training/configs/tokenleak-small.yaml \
  --output models/tokenleak-model-1
```

`tokenleak train run` (`tokenleak.training.train.run_training`) always runs
the same preflight as step 4 first and refuses to proceed if it fails.

### What actually happens

`tokenleak.training.train._fit_lora` is a genuine local LoRA supervised
fine-tuning loop, not a stub:

1. Each benchmark-ready record in `train.jsonl`/`validation.jsonl` is
   rendered into training text by `render_training_text` — the exact
   `system_prompt` + `user_prompt` from `tokenleak.models.prompts.
   build_model_input`/`build_prompt` (the same functions inference uses —
   see docs/MODELS.md) followed by the target: `{"label": verified_label}`.
   Using the identical prompt-building code for training and inference means
   the two can never silently drift apart.
2. `AutoTokenizer`/`AutoModelForCausalLM.from_pretrained(base_model)` loads
   the base model **from the local `--model` path only** — no Hugging Face
   Hub download is triggered by TokenLeak itself (see **No automatic model
   download**, below).
3. A `peft.LoraConfig` (rank, alpha, dropout — all from the config file) is
   applied via `get_peft_model` — only the adapter's parameters train, the
   base model's weights are frozen.
4. `transformers.Trainer` runs standard causal-LM supervised fine-tuning
   (`DataCollatorForLanguageModeling(mlm=False)`) for `config.epochs` epochs,
   evaluating on `validation.jsonl` once per epoch when it's non-empty.
   `report_to=[]` — no experiment tracker is ever contacted.
5. Only the **adapter** (not a merged full checkpoint) plus its tokenizer are
   saved to `<output>/adapter/` via `PeftModel.save_pretrained`. Merging into
   a standalone checkpoint is a separate, explicit step (`tokenleak train
   merge`, below) — never automatic.

### Test-split isolation, enforced structurally

`run_training` takes `dataset_dir` and reads **only**
`os.path.join(dataset_dir, "train.jsonl")` and
`os.path.join(dataset_dir, "validation.jsonl")`. There is no parameter, no
branch, and no helper function anywhere in `tokenleak/training/` that ever
constructs a path to `test.jsonl`. This isn't just a documented convention —
`tests/test_training_isolation.py::test_run_training_never_reads_test_split`
proves it by **corrupting `test.jsonl` with invalid JSON** after freezing and
confirming a training run still completes successfully; if training ever
started reading it, that test would fail with a parse error, not silently
pass.

The test split is only ever touched by `tokenleak model benchmark` in step 6
— never by anything under `tokenleak train`.

### Model metadata — real provenance, nothing invented

Every training run writes `<output>/metadata.json`:

```json
{
  "name": "tokenleak-model-1",
  "base_model": "/path/to/local/base-model",
  "dataset": "tokenleak-v1",
  "dataset_manifest_hash": "<sha256 of the frozen dataset's manifest.json>",
  "training_config": { "...": "the exact resolved TrainingConfig used" },
  "prompt_version": "v1",
  "taxonomy_version": "v1",
  "created_at": "2026-09-03T00:00:00+00:00",
  "training_seed": 42,
  "schema_version": "1.0"
}
```

`dataset_manifest_hash` ties a checkpoint back to the *exact* frozen dataset
snapshot it trained on (SHA-256 of `manifest.json`'s own bytes) — if the
dataset directory is later refrozen or altered, the mismatch is immediately
visible by comparing this field against a fresh hash. `training_config`
records the resolved hyperparameters actually used (not just the path to a
config file that could later change).

`<output>/training_metrics.json` records only what the training run actually
measured — `train_loss`, `validation_loss` (nullable — only present when
`validation.jsonl` had records), `epochs_completed`, `elapsed_seconds`,
`num_train_examples`, `num_validation_examples`. There is no field for GPU
utilization, memory usage, throughput, or energy consumption anywhere in
this schema, because none of those are measured — adding them without
measurement would be fabrication (see **Explicitly not implemented**,
below).

`<output>/README.md` documents the checkpoint's contents and the exact
`tokenleak model benchmark ... --runtime transformers --model <output>
--system-name tokenleak_finetuned` command to evaluate it.

### Reproducibility, honestly scoped

`--seed` (falls back to the config file's `seed`) seeds Python's `random`,
NumPy (if installed), and `torch` (CPU and CUDA) via
`tokenleak.training.train.set_all_seeds`. This makes the **dataset split
identity, configuration, and model metadata** fully reproducible given the
same seed. It does **not** claim bit-for-bit reproducible *training
numerics* — CUDA/MPS kernels for operations like attention are not
guaranteed deterministic across runs even with a fixed seed, a well-known
property of GPU floating-point execution, not a TokenLeak limitation. Two
runs with the same seed on the same GPU will be very close but are not
guaranteed byte-identical; two runs on CPU are far more likely to match
exactly.

### `runs/` — a plain-file experiment record

Unless `--runs-dir ""`/`--runs-dir none` (or `runs_dir=None` when calling
`run_training` directly) is set, each run also writes
`runs/<date>-<model-name>/`: a copy of the config, the dataset's
`manifest.json`, `training_metrics.json`, `validation_metrics.json`, and
`model_metadata.json`. No experiment-tracking platform, no network call —
just files, so a later `git log`/`ls runs/` shows exactly what produced each
checkpoint.

## Step 6: benchmark the fine-tuned model

```bash
tokenleak model benchmark datasets/tokenleak-v1/test.jsonl \
  --runtime transformers --model models/tokenleak-model-1 \
  --system-name tokenleak_finetuned \
  --output benchmarks/tokenleak-model-1.json
```

`tokenleak.models.local_transformers.TransformersRunner` is the **same
`BaseModelRunner` interface** `OllamaRunner` implements (docs/MODELS.md) — no
separate inference path for a fine-tuned checkpoint. Given
`--model models/tokenleak-model-1`, it:

- detects `<model>/metadata.json` + `<model>/adapter/` (exactly the layout
  step 5 produces) and reads `base_model` from the metadata to know what to
  load underneath the adapter;
- given a plain base model directory instead (no `metadata.json`), loads it
  directly with no adapter — so the **same runner and the same `model
  benchmark` command** also work as the "base local model, run via
  Transformers instead of Ollama" case, no code branch needed;
- loads weights lazily, only inside `check()`/`_generate()` — importing
  `tokenleak.models.local_transformers` never requires the `[train]` extras.

`--system-name tokenleak_finetuned` is what makes the benchmark's output
`"system": {"name": "tokenleak_finetuned", ...}` instead of the default
`"base_local_model"` — this is purely a labeling override in
`tokenleak.cli._build_runner`; the metrics themselves
(`tokenleak.benchmark.metrics`, identical to the rules and base-model
benchmarks) don't change based on the name.

## Step 7: three-way comparison

```bash
tokenleak benchmark compare \
  benchmarks/rules.json benchmarks/base-model.json benchmarks/tokenleak-model-1.json
```

`tokenleak.benchmark.compare.compare_benchmarks` already takes a **list** of
results, not a fixed pair — this needed no redesign for a third system (see
docs/BENCHMARK.md's "Future comparisons this schema is designed for").
`tests/test_benchmark_compare.py::test_three_way_comparison_works_without_redesign`
proves exactly this shape.

## Merging an adapter (optional, explicit)

```bash
tokenleak train merge models/tokenleak-model-1 --output models/tokenleak-model-1-merged
```

`tokenleak.training.export.merge_adapter` loads the base model named in
`metadata.json`, applies the adapter via `PeftModel.from_pretrained`, calls
`merge_and_unload()`, and saves a standalone checkpoint. This is never done
automatically by `train run` — the adapter-only artifact is the default,
portable output; merging is an opt-in convenience for tools that only accept
a single, non-PEFT checkpoint directory.

## What this environment can and can't do

Run `tokenleak train check` (or call `check_environment()` directly) to see
exactly what's missing wherever you're reading this. In the sandboxed
environment this milestone was built in:

```
$ python3 -c "from tokenleak.training.environment import check_environment; print(check_environment())"
EnvironmentReport(training_extras_available=False,
                   missing_packages=['torch', 'transformers', 'peft', 'datasets'],
                   device='unknown',
                   device_detail='Training extras not installed; device cannot be probed.')
```

All four `[train]` packages are absent, and there is no GPU. **No training
was run and no checkpoint was produced in this environment** — `tokenleak
train run` here fails immediately and honestly with `Training extras not
installed (missing: torch, transformers, peft, datasets). Install with: pip
install -e ".[train]"`, never a fabricated success. To actually produce a
checkpoint:

1. `pip install -e ".[train]"` on a machine with those packages available
   (a CUDA GPU is strongly recommended for anything beyond a tiny smoke
   test; Apple Silicon MPS and CPU both work, just much slower).
2. Prepare a small (1B-4B parameter) causal LM locally — TokenLeak never
   downloads one for you. Either point `--model` at an already-cached
   Hugging Face repo id (one you've separately run
   `huggingface-cli download <repo-id>` for) or a local checkpoint
   directory you already have.
3. Run steps 1-7 above for real.

## Testing without a GPU

`run_training(..., fit_fn=...)` accepts an injectable fit function — it
defaults to the real `_fit_lora`, but every orchestration test in
`tests/test_training_isolation.py` substitutes a tiny fake that returns a
`TrainingMetrics` instantly, with no `torch` import anywhere in the test
process. This exercises the **entire** surrounding pipeline — dataset
loading, the train/validation/test isolation guarantee, output directory
creation, `metadata.json`/`training_metrics.json`/`README.md` generation,
`runs/` record writing, config `output_dir`/seed overriding — without a GPU,
without the `[train]` extras installed, and in well under a second, so CI
never needs a real training run or a running Ollama instance to verify this
code is wired correctly. The one thing this doesn't (and can't) verify
without the real extras installed is `_fit_lora` itself; that function is
exercised only by direct reading/review and by running it for real on a
machine that has `torch`/`transformers`/`peft`/`datasets`.

## No automatic model download, no hub upload, no cloud training

- `AutoModelForCausalLM.from_pretrained(config.base_model)` /
  `AutoTokenizer.from_pretrained(...)` are only ever called with a value
  that came from `--model`/`base_model` verbatim. TokenLeak does not call
  `huggingface_hub.snapshot_download`, does not set
  `HF_HUB_OFFLINE`-overriding behavior, and does not otherwise fetch weights
  itself — if the path isn't already there, `transformers` will either use
  its own cache (if `--model` happens to be a hub id already cached from a
  prior manual download) or raise, and preflight (`train check`/`train run`)
  catches a non-existent local **path** before ever reaching that call.
- `model.save_pretrained(...)`/`tokenizer.save_pretrained(...)` only ever
  write to a local directory under `--output`. Nothing in `tokenleak.training`
  or `tokenleak.models.local_transformers` calls `push_to_hub` or any
  networked upload.
- `TrainingArguments(..., report_to=[])` — no experiment tracker (Weights &
  Biases, MLflow, etc.) is ever contacted, even if one happens to be
  installed in the environment.
- Training runs as a local process on whatever device
  `check_environment()` detects (CPU/CUDA/MPS) — there is no cloud-training
  code path, no API key for a hosted training service, and no code that
  makes an outbound network request as part of `train run`.

## Privacy

The same considerations from docs/DATASET.md's **Privacy and redaction**
section apply directly — `dataset collect-claude --redact`/`--no-content`
control what a bulk collection captures before it ever reaches
`dataset freeze`/`train run`. A frozen dataset is a plain JSONL + JSON
directory; treat it (and any model trained on it) with the same care you'd
give the original transcripts, especially if `--redact`/`--no-content`
weren't used.

## Explicitly not implemented in this milestone

- No API (`/v1/inspect`, `/v1/goal`, `/v1/classify`) — see **Next
  milestone**, below.
- No dashboard, no live watch mode, no Codex trace adapter.
- No forced/automatic adapter merging — `train merge` is a separate, opt-in
  command.
- No multi-GPU/distributed training support, no quantized (QLoRA 4-bit)
  loading path specifically — the config/CLI surface doesn't prevent adding
  one later, but only standard (non-quantized) LoRA is wired up today.
- No `unproductive_exploration` training target — same reasoning as
  docs/DATASET.md: there's no reliable path into the reviewed dataset for it
  yet, so it's not offered as a classification target.
- No energy, memory, throughput, or GPU-utilization metrics anywhere in
  `TrainingMetrics` — none of these were measured (no training ran), and
  inventing plausible-looking numbers for them would violate the basic
  premise of this document.

## Next milestone

Expose the trained TokenLeak model and deterministic engine through a fully
local `/v1/inspect`, `/v1/goal`, and `/v1/classify` API without changing the
core intelligence contracts (docs/ARCHITECTURE.md's **Planned local API**
section already sketches the intended shape). Not built in this milestone.
