# Changelog

## Unreleased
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
