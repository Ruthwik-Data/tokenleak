# TokenLeak — Production Hardening Design

**Date:** 2026-07-01
**Status:** Approved
**Goal:** Turn the TokenLeak prototype into a shippable, pip-installable CLI published to PyPI, with tests, CI, packaging, refreshed/externalized pricing, and a clean repo — without changing the tool's core behavior beyond the pricing accuracy fix.

## Context

TokenLeak is a local-first CLI that analyzes LLM usage CSVs and reports where token budget leaked (expensive models/endpoints/sessions, agent loops, long prompts, cost spikes). Current state is a working prototype:

- `analyzer.py` — pure functions (load/normalize/analyze/compare/recommend + pricing). Cleanly separated from I/O.
- `cli.py` — Click commands + `print_report` presentation.
- `tokenleak` — shell entry point doing `from cli import cli` (fragile; only works from repo root).
- Root directory cluttered with ~12 sample CSVs and committed output dirs.
- No tests, no CI, no LICENSE, no packaging. Pricing table hardcoded at 2024 rates with a silent GPT-4-rate fallback for unknown models.

## Decisions (locked)

- **Target:** Ship as a real tool — hardening **plus** publish to PyPI (`pip install tokenleak`). PyPI name `tokenleak` confirmed available.
- **Pricing:** Externalize to a bundled `pricing.json` (refreshed 2026 rates), user-overridable via `--pricing <file>`; unknown models emit an explicit warning instead of a silent fallback.
- **License:** MIT.
- **Python floor:** 3.10 (CI matrix 3.10 / 3.11 / 3.12).
- **Packaging:** `src/` layout + `pyproject.toml` (hatchling). Console entry point `tokenleak`.
- **Deps:** runtime = `click` only (pricing via stdlib `json`). dev = `pytest`, `ruff`.

## Target structure

```
tokenleak/
├── src/tokenleak/
│   ├── __init__.py         # __version__ = "0.1.0"
│   ├── analyzer.py         # pure logic (moved, ~unchanged)
│   ├── cli.py              # Click commands (moved), --pricing option
│   ├── report.py           # print_report extracted out of cli.py
│   ├── pricing.py          # load/resolve pricing, unknown-model warning
│   └── data/pricing.json   # bundled 2026 rates (per-1M tokens, dated + sourced)
├── tests/
│   ├── conftest.py
│   ├── fixtures/           # small representative CSVs (from old root samples)
│   ├── test_analyzer.py
│   ├── test_pricing.py
│   └── test_cli.py         # Click CliRunner
├── examples/               # 2-3 representative CSVs only
├── .github/workflows/ci.yml
├── .github/workflows/publish.yml   # tag-triggered PyPI Trusted Publishing (OIDC)
├── pyproject.toml
├── LICENSE                 # MIT
├── README.md               # rewritten: pip install, usage, architecture, CI badge
├── CHANGELOG.md
└── .gitignore
```

**Removed from repo:** scattered root CSVs (`bad.csv`, `bad2.csv`, `bad3.csv`, `good_alt.csv`, `test_leak.csv`, `test_full.csv`, `real_usage.csv`, `previous_usage.csv`, `sample_*.csv`), committed output dirs (`test_out1/`, `test_out2/`, `test_reports/`), the `tokenleak` shell script, and `QUICKSTART.md`. Representative CSVs are preserved as `tests/fixtures/` and `examples/`.

## Components

### `pricing.py` and `data/pricing.json` — 2026 credibility (hard requirement)
A cost tool shipped in 2026 must reflect 2026 models and 2026 rates; stale prices produce confidently-wrong verdicts, which is worse than no tool. Requirements:
- **Unit:** prices stored **per 1M tokens** (2026 industry convention — copy/paste directly from provider pricing pages). `get_cost` divides by 1_000_000.
- **Provenance:** `pricing.json` carries top-level `"_meta": {"last_updated": "2026-07-01", "sources": {...}}` so the numbers are auditable and staleness is visible.
- **Sourced, not guessed:** Anthropic rates taken from the versioned claude-api reference (Opus 4.8/4.7/4.6 = $5/$25; Sonnet 5 = $3/$15, intro $2/$10 through 2026-08-31; Sonnet 4.6 = $3/$15; Haiku 4.5 = $1/$5; Fable 5 = $10/$50). OpenAI + Google/Gemini rates pulled from their official pricing pages at implementation time (WebSearch/WebFetch) — no rates written from memory.
- **2026 model coverage:** current families — Claude 4.x/5 (above), OpenAI GPT-4o / GPT-4.1 / o-series / GPT-5-tier as published, Gemini 2.x — not the retired 2024 GPT-4/GPT-3.5/Claude-3 table. Legacy IDs may remain as aliases so old CSVs still resolve.

Functions:
- `load_pricing(path: str | None) -> dict` — loads bundled `data/pricing.json`; if `path` given, merges/overrides with the user file.
- `get_cost(model, tokens_in, tokens_out, pricing) -> tuple[float, bool]` — returns `(cost, is_estimated)`. Prefix-match model name (preserving current `key in model.lower()` matching). On no match, use a documented fallback rate and flag `is_estimated=True`.
- Unknown-model warnings collected and surfaced once in the report (not per row).

### `analyzer.py`
- Unchanged responsibilities: `load_csv`, `validate_csv_columns`, `normalize_columns`, `analyze`, `compare`, `get_recommendations`, `detect_csv_format`, `normalize_csv`.
- Cost calls delegate to `pricing.get_cost`. `analyze` tracks unknown/estimated models for reporting.
- Fix: `by_model` truncated to top 10 for consistency with `by_endpoint`/`by_session`.

### `report.py`
- `print_report(current, comparison, pricing_warnings, output_path)` moved out of `cli.py`. Adds a section listing any estimated (unknown) models.

### `cli.py`
- `analyze` and `analyze-real` commands, adding a shared `--pricing <file>` option.
- Fix: extract the duplicated try/except into one helper/decorator.
- Fix: `analyze-real` writes normalized CSVs only when `--out` is provided (stdout mode stays clean).

## Data flow

`CSV → load_csv/normalize → analyze (uses pricing.get_cost) → {metrics + estimated-model flags} → report.print_report → stdout or file`. Compare path runs the same analyze on the previous file and diffs totals.

## Error handling

Preserve current model: `FileNotFoundError` / `ValueError` → friendly stderr message + exit 1. Add: malformed pricing file → clear error. Unknown model → warning (not error), cost estimated and flagged in report.

## Testing

- `test_pricing.py` — known-model cost math per provider; unknown-model fallback returns `is_estimated=True`; user-override file merges/overrides; malformed file errors.
- `test_analyzer.py` — normalization for native/openai/generic formats; column validation (missing columns raise); loop-suspect heuristic (tokens_out<100 & tokens_in>500); compare/spike math incl. near-zero baseline; empty-input handling.
- `test_cli.py` — `CliRunner` smoke tests for `analyze`, `analyze --compare`, `analyze-real`, `--out` to file and to directory, and error exit codes.

## CI

`.github/workflows/ci.yml` — on push + PR: matrix Python 3.10/3.11/3.12; steps: install (`pip install -e .[dev]`), `ruff check`, `pytest`. README carries the status badge.

## PyPI release

`.github/workflows/publish.yml` — triggered on `v*` tag: build wheel/sdist and publish via PyPI Trusted Publishing (OIDC; no stored token). Version 0.1.0. The wheel is built and validated locally (`python -m build`, `twine check`) during implementation; the **user performs the first tag/publish** and configures the Trusted Publisher on PyPI.

## Out of scope (YAGNI)

Live API pull (still CSV-in), web dashboard, additional providers beyond the refreshed table, non-CSV outputs (JSON export). Can follow later.

## Success criteria

1. `pip install -e .` then `tokenleak analyze <csv>` runs from any directory.
2. `pytest` green locally and in CI across 3.10/3.11/3.12; `ruff check` clean.
3. Pricing loaded from `pricing.json` (per-1M, 2026 rates, `_meta` provenance, current Claude/OpenAI/Gemini families sourced not guessed); `--pricing` override works; unknown model produces a visible warning, not a silent GPT-4 guess.
4. Repo root free of stray CSVs/output dirs; LICENSE + README + CHANGELOG present.
5. `python -m build` + `twine check` pass; publish workflow present (first publish done by user).
