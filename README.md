# TokenLeak

![CI](https://github.com/Ruthwik-Data/tokenleak/actions/workflows/ci.yml/badge.svg)

**Find wasted tokens inside your AI agents.**

TokenLeak is a local-first CLI for analyzing LLM and agent usage: it detects avoidable
token spend, explains the likely cause, and helps you hit a cost target. It analyzes
local usage logs and agent traces, detects inefficient token usage (expensive models,
costly endpoints, runaway sessions, repeated agent loops, long prompts, duplicate
calls), and estimates avoidable cost — all with deterministic, explainable arithmetic.

- **Local-first** — no cloud inference, no trace uploads, no SaaS backend, no telemetry.
- **No API key required** for core functionality. Logs in, leak report out.
- **Deterministic cost math** — every number traces back to token counts and a pricing
  table you can inspect and override; nothing is invented by an LLM.
- **JSON output** on `goal` for scripting and future API integration.

## Install

```bash
pip install tokenleak
```

## Usage

```bash
# Analyze a usage CSV
tokenleak analyze usage.csv

# Compare against a previous period (spot spikes)
tokenleak analyze usage.csv --compare previous.csv

# Auto-detect and normalize any supported format, then analyze
tokenleak analyze-real raw_export.csv --compare raw_previous.csv --out reports/

# Save the report to a file or directory
tokenleak analyze usage.csv --out report.txt

# Use your own price table
tokenleak analyze usage.csv --pricing my_pricing.json

# Can this usage hit a target cost? Rank the savings opportunities.
tokenleak goal usage.csv --max-cost 1.00
tokenleak goal usage.csv --monthly-budget 100
tokenleak goal usage.csv --target-reduction 25
tokenleak goal usage.csv --max-cost 1.00 --json
```

## Supported CSV formats

`analyze-real` auto-detects and normalizes these:

**OpenAI-style export** — `timestamp,model,input_tokens,output_tokens,num_requests[,cost_usd]`
**Generic app logs** — `timestamp,model,route,user,session,prompt_tokens,completion_tokens[,cost]`
**TokenLeak native** — `timestamp,model,endpoint,session_id,tokens_in,tokens_out[,cost]`

If a row has no cost column, TokenLeak computes it from the pricing table.

## Example output

```
$ tokenleak analyze-real examples/openai_usage.csv

TOTAL COST
----------------------------------------------------------------------
  Current:      $0.59
  Requests:     7
  Tokens (in):  82,000
  Tokens (out): 9,200

TOP EXPENSIVE MODELS
----------------------------------------------------------------------
  1. gpt-5.5                                         $0.58 ( 98.9%)
  2. gpt-5-mini                                      $0.01 (  1.1%)

⚠️  LONG PROMPT WARNING
----------------------------------------------------------------------
  Average input tokens: 11,714
  Consider chunking or summarizing inputs
```

## Goal: can this usage hit a target cost?

`tokenleak goal` runs the same analysis, then asks a specific question: given this
usage, can you reach a target cost, and what's the biggest lever to pull?

```bash
$ tokenleak goal examples/usage.csv --max-cost 0.50
```

```
TOKENLEAK GOAL
----------------------------------------
Current cost              $0.87
Target                    $0.50
Reduction needed          $0.37
Required reduction        42.4%
Detected avoidable spend  $0.65
STATUS                     LIKELY ACHIEVABLE

TOP OPPORTUNITIES
1. CONTEXT BLOAT
   Estimated saving       $0.49
   Evidence               High average input-token usage (10,660 avg); 4 of 16 requests exceed 15,990 tokens
   Recommendation         Reduce persistent context or summarize older context.
2. EXPENSIVE MODEL CONCENTRATION
   Estimated saving       $0.20
   Evidence               50% of requests (claude-opus-4-8) account for 98% of total cost
   Recommendation         Review whether claude-haiku-4-5 can handle simple requests currently sent to claude-opus-4-8.
3. REPEATED REQUESTS
   Estimated saving       $0.02
   Evidence               Similar high-token calls occurred repeatedly in 1 session(s)
   Recommendation         Cache reusable results or cap retries.

PROJECTED COST AFTER IDENTIFIED FIXES
$0.22
```

Target the cost ceiling with `--max-cost` or `--monthly-budget` (both are treated as an
absolute dollar ceiling for the supplied usage — TokenLeak doesn't infer billing periods
from timestamps), or set a relative goal with `--target-reduction 25` (percent). Add
`--json` for a machine-readable version of the same result — the contract that will back
the future `POST /v1/goal` local API endpoint:

```json
{
  "current_cost": 0.869,
  "target_cost": 0.5,
  "required_reduction": 0.369,
  "required_reduction_pct": 42.4,
  "detected_avoidable_cost": 0.652,
  "status": "likely_achievable",
  "projected_cost": 0.217,
  "opportunities": [ { "type": "context_bloat", "severity": "high", "...": "..." } ],
  "notes": []
}
```

Status is always one of `already_met`, `likely_achievable`, `at_risk`, or
`insufficient_evidence` — never a false guarantee. Detectors currently implemented:
**context bloat** (input tokens far above the dataset's own average), **expensive model
concentration** (a dominant model whose simple, low-output calls could plausibly run on
a cheaper model already present in the data), **repeated requests** (retry/loop-like
sessions), **duplicate activity** (exact-duplicate rows), and **verbose output** (output
tokens far above average). A detector only fires when the data actually shows the
pattern — TokenLeak does not claim a leak type the input doesn't support, and only
compares against alternative models with a real (non-fallback) rate in the pricing
table, never against another unpriced guess.

When findings overlap the same requests, TokenLeak does not sum their savings blindly:
`detected_avoidable_cost` deduplicates by taking the largest single estimate touching
each request (see `tokenleak.goals.engine._dedupe_avoidable_cost`), so it is always
`<=` the sum of the individual opportunities shown above it.

## Pricing

Costs come from a bundled, dated `pricing.json` with **2026 rates in USD per 1M tokens**,
sourced from official provider docs (Anthropic, OpenAI, Google). Model names are
prefix-matched longest-key-first, so a specific version (`gpt-5.5`) is never shadowed by
a shorter prefix (`gpt-5`).

- A model that isn't in the table is priced at a documented fallback rate and flagged with
  an **⚠️ ESTIMATED (UNKNOWN) MODELS** warning — never a silent guess.
- Override or extend the rates with your own file: `--pricing my_pricing.json`
  (its `models` merge over the bundled ones).

## Architecture

- `pricing.py` — load/merge the price table; `get_cost()` → `(cost, is_estimated)`.
- `analyzer.py` — pure logic: load, validate, normalize, analyze, compare.
- `goals/` — the goal engine (`evaluate_goal`) and its data model (`LeakFinding`,
  `Goal`, `GoalResult`, `GoalStatus`); reusable outside the CLI.
- `report.py` — formats the plain-text reports (`analyze` and `goal`).
- `cli.py` — Click commands (`analyze`, `analyze-real`, `goal`).

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for the target architecture — how trace
ingestion, deterministic detectors, and a future locally fine-tuned TokenLeak model are
meant to fit together behind the same `LeakFinding` interface, and the local API surface
that `goal`'s JSON output is designed to become.

## Roadmap

- [x] Usage normalization
- [x] Cost analysis
- [x] Leak detection
- [x] Goal engine (`tokenleak goal`)
- [ ] Agent JSONL ingestion (Claude/Codex trace adapters)
- [ ] Local TokenLeak model (fine-tuned leak classifier)
- [ ] TokenLeak benchmark
- [ ] Local API (`POST /v1/analyze`, `/inspect`, `/goal`, `/classify`, `GET /health`)
- [ ] Live watch mode

## Development

```bash
pip install -e ".[dev]"
pytest
ruff check .
```

## License

MIT — see [LICENSE](LICENSE).
