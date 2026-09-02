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

## 0.1.0 — 2026-07-02
- First packaged release: pip-installable CLI with a `tokenleak` console entry point.
- Externalized pricing to a bundled, dated `pricing.json` (per-1M, 2026 rates sourced from
  official provider docs) with a `--pricing` override and explicit unknown-model warnings.
- Longest-key-first prefix matching prevents version shadowing (e.g. `gpt-5` vs `gpt-5.5`).
- Test suite (pytest), CI (GitHub Actions, Python 3.10–3.12), and a tag-triggered PyPI
  publish workflow using Trusted Publishing (OIDC).
