# Changelog

## Unreleased
- Add `tokenleak dataset collect-claude` — recursively discovers and collects
  candidate findings from every Claude Code JSONL transcript under a directory
  (e.g. `~/.claude/projects`) in one pass. Safe to re-run: records are deduplicated by
  a stable `record_id` (SHA-256 over source/session/window-indices/label) that is
  **never** derived from the local file path, so re-exporting the same session from a
  different machine or clone is still recognized as the same record. Supports
  `--redact`/`--no-content`.
- Add `tokenleak dataset freeze` — turns a reviewed dataset into an immutable,
  versioned snapshot: validates the input, keeps only benchmark-ready records, splits
  by session (reusing the existing leakage-safe split logic), and writes
  `full/train/validation/test.jsonl` + `manifest.json` (record/session/label counts,
  split ratios, and a SHA-256 hash per split for later tamper detection). Refuses to
  overwrite a non-empty output directory unless `--force`; small datasets produce
  transparent warnings, never a refusal.
- Add a local LoRA fine-tuning pipeline: `tokenleak train check` (dataset-hash,
  record-count, model-path, and training-dependency preflight — works even without
  the `[train]` extras installed, and never raises) and `tokenleak train run` (real
  local LoRA supervised fine-tuning via Hugging Face Transformers + PEFT, reading
  only `train.jsonl`/`validation.jsonl` from a frozen dataset — there is no code path
  that opens `test.jsonl` during training). Writes an adapter (never a forced merge)
  plus `metadata.json` (base model, dataset identity, dataset manifest hash, resolved
  training config, prompt/taxonomy version, seed, timestamp) and
  `training_metrics.json` (train/validation loss, epochs, elapsed time, example
  counts — nothing fabricated, no energy/memory/throughput/GPU-utilization numbers
  since none are measured). `tokenleak train merge` optionally merges an adapter into
  a standalone checkpoint, as an explicit, separate step. Training dependencies
  (`torch`, `transformers`, `peft`, `datasets`, `accelerate`) are an optional
  `[train]` extra — core TokenLeak never imports them. No automatic model
  download/upload, no hosted training, no experiment-tracking telemetry. **No model
  has been trained in this repository's own environment** (no GPU, extras not
  installed, confirmed via `tokenleak train check`) — the full orchestration pipeline
  is instead verified without a GPU via an injectable `fit_fn`. See docs/TRAINING.md.
- Add `tokenleak.models.local_transformers.TransformersRunner` — a second
  `BaseModelRunner` implementation that loads a model directly into the local process
  via Hugging Face Transformers, for a raw base model directory or a `tokenleak train
  run` checkpoint (detected via `metadata.json` + `adapter/`, loaded via PEFT
  automatically). Add `--system-name` to `model classify`/`model benchmark` to label
  a benchmark result `tokenleak_finetuned` instead of the default
  `base_local_model`, so the exact same command and metrics evaluate a fine-tuned
  checkpoint as evaluate a base model.
- `tokenleak benchmark compare` now has a real three-system exercise (rules vs. base
  model vs. fine-tuned TokenLeak model) — no schema or code change was needed; the
  existing N-way comparison already supported it.
- Add `docs/TRAINING.md` documenting the full collection → review → freeze → train →
  benchmark → compare lifecycle, and update `docs/MODELS.md`, `docs/DATASET.md`,
  `docs/BENCHMARK.md`, and `docs/ARCHITECTURE.md` accordingly.
- Add `tokenleak model check`/`classify`/`benchmark` — a local base-model inference
  and evaluation layer (Ollama, over localhost HTTP only, stdlib `urllib`, no new
  dependency). `check` reports runtime/model availability without ever downloading or
  starting anything; `classify` debugs one dataset record; `benchmark` scores a base
  model against human-reviewed ground truth using the exact same metrics as
  `tokenleak benchmark`. **No TokenLeak model has been fine-tuned** — this evaluates
  an existing, unmodified small model only.
- Add `tokenleak.models` package: `BaseModelRunner` (runtime-agnostic
  `check()`/`classify()` interface), `OllamaRunner`, leakage-safe prompt/input
  building (`prompts.py` — strips `candidate_label`/`verified_label`/`review_status`/
  `human_verified`/evidence/`window_id`/etc. before anything reaches a model prompt),
  and robust response parsing that never crashes on a malformed response and never
  silently coerces an unsupported label.
- Add `tokenleak benchmark compare` — side-by-side comparison of two or more saved
  benchmark JSON results (deterministic and/or base-model), designed to extend to a
  future fine-tuned TokenLeak model with no schema change.
- Add `tokenleak dataset quality` — transparent dataset quality checks (label
  support/imbalance, duplicate and near-identical window IDs, missing event windows
  or features, session concentration) with no single opaque "quality score."
- Add `tokenleak dataset prepare-training` — converts benchmark-ready records into a
  supervised training format (`canonical` or chat `messages`), independent of
  benchmark metadata, built on the same leakage-safe input builder the model layer
  uses for inference so the two can never silently drift apart.
- Add `docs/MODELS.md` documenting the model layer, and update `docs/BENCHMARK.md`,
  `docs/DATASET.md`, and `docs/ARCHITECTURE.md` accordingly.
- Add `tokenleak goal` — evaluates whether usage can hit a target cost (`--max-cost`,
  `--monthly-budget`, or `--target-reduction`) and ranks deterministic savings
  opportunities (context bloat, expensive model concentration, repeated requests,
  duplicate activity, verbose output), with `--json` output.
- Add a reusable goal engine (`tokenleak.goals`) with a `LeakFinding` schema shared
  between deterministic detectors and a future locally fine-tuned TokenLeak model.
- Add `docs/ARCHITECTURE.md` describing the target trace-ingestion/detector/model/API
  architecture.
- Reposition the README around the local AI-debugger-for-wasted-tokens direction, with
  a roadmap.
- Add `tokenleak inspect` — parses a real Claude Code JSONL session trace and runs
  deterministic trace-level leak detectors (`retry_storm`, `duplicate_tool_call`,
  `context_bloat`, `runaway_loop`, `excessive_output`), emitting the same
  `LeakFinding` schema `goal` uses, with `--json` output.
- Add `tokenleak.traces` (Claude Code JSONL → normalized `TraceEvent[]`, never raising
  on a malformed or unrecognized line) and `tokenleak.features` (deterministic,
  reusable trace feature computation).
- Add `--export-dataset`/`--redact` to `tokenleak inspect`: writes candidate,
  unverified fine-tuning examples (JSONL, `human_verified: false`) built from a
  trace's findings. Documented in the new `docs/DATASET.md`.
- Extract `model_rate()`/`is_known_model()` into `pricing.py` (previously duplicated
  inside the goal engine) so both `goal` and `inspect` share one prefix-matching and
  unknown-model policy.
- Update `docs/ARCHITECTURE.md` and the README with the trace-ingestion architecture
  and dataset-preparation workflow.
- Add `tokenleak dataset review` — a local, resumable, terminal-only human review
  workflow for dataset candidates. Never overwrites `candidate_label`; adds
  `verified_label`, `review_status` (`accepted`/`changed`/`normal`/`rejected`/
  `skipped`), `reviewed_at`, and `review_method` instead, so a benchmark can always
  compare a detector's real prediction against a human's real judgment.
- Add `tokenleak dataset validate` — structural/semantic validation of a dataset JSONL
  file (schema version, required fields, label taxonomy, non-negative numeric fields,
  session/window identifiers), with a non-zero exit code on any invalid record.
- Add `tokenleak dataset stats` — review progress, label counts, unique-session count,
  and heuristic/human agreement rate.
- Add `tokenleak dataset split` — deterministic (seeded) train/validation/test split of
  benchmark-ready records, always by `session_id` (never by individual record), with an
  automatic leakage check that raises loudly if any session ever ends up in more than
  one split.
- Add `tokenleak benchmark` — evaluates deterministic detectors' stored predictions
  (`candidate_label`) against human-reviewed ground truth (`verified_label`): per-label
  precision/recall/F1/support, macro averages, accuracy, and a confusion matrix, with
  `--json` output designed to stay stable as a future base local model and fine-tuned
  TokenLeak model are benchmarked the same way. Implemented without scikit-learn.
- Add `tokenleak.dataset` and `tokenleak.benchmark` packages, and `docs/BENCHMARK.md`
  documenting methodology, known limitations, and the rules that keep the benchmark
  honest (no auto-promoted labels, no tuning against the test split, etc).

## 0.1.0 — 2026-07-02
- First packaged release: pip-installable CLI with a `tokenleak` console entry point.
- Externalized pricing to a bundled, dated `pricing.json` (per-1M, 2026 rates sourced from
  official provider docs) with a `--pricing` override and explicit unknown-model warnings.
- Longest-key-first prefix matching prevents version shadowing (e.g. `gpt-5` vs `gpt-5.5`).
- Test suite (pytest), CI (GitHub Actions, Python 3.10–3.12), and a tag-triggered PyPI
  publish workflow using Trusted Publishing (OIDC).
