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

# Inspect a real Claude Code session trace for wasted tokens
tokenleak inspect path/to/claude-session.jsonl
tokenleak inspect path/to/claude-session.jsonl --json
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

## Inspect: real Claude Code trace inspection

TokenLeak now supports inspecting a real Claude Code session transcript (JSONL) — what
happened in the session, and what looks wasteful:

```bash
$ tokenleak inspect path/to/claude-session.jsonl
```

```
TOKENLEAK INSPECT
----------------------------------------
Source                  Claude Code
Session                 abc123
Events                  18
Tool calls              4
Input tokens            3,860
Output tokens           450

FINDINGS
1. RETRY STORM                   HIGH
   Evidence
     Same failing Bash call against pytest tests/test_auth.py repeated 4 times
   Estimated wasted tokens   310
   Estimated avoidable cost  $0.01
   Recommendation
     Cap identical retries and stop after repeated unchanged failure.

2. DUPLICATE TOOL CALL           LOW
   Evidence
     pytest tests/test_auth.py was accessed 4 times via Bash with no detected change in between
   Estimated wasted tokens   39
   Recommendation
     Reuse unchanged file/command/fetch results instead of repeating the call.
```

Add `--json` for the machine-readable version (the contract behind the future `POST
/v1/inspect` local API endpoint). Detectors implemented today: **retry storm** (the
same tool call failing repeatedly), **duplicate tool call** (the same file/URL/command
re-read or re-run with no detected change in between), **context bloat** (input tokens
growing sharply across the session), **runaway loop** (a short tool-call sequence like
read → edit → test repeating back-to-back), and **excessive output** (a response far
larger than the session's own baseline). Wherever a finding can be tied to a real
assistant turn's actual token usage, its cost estimate uses that real number and the
model's real pricing-table rate — never a fabricated price for an unpriced model (see
`evidence.cost_available` in the JSON output).

## Dataset preparation

Every trace inspection can also export candidate examples toward a future locally
fine-tuned TokenLeak model:

```bash
tokenleak inspect trace.jsonl \
  --export-dataset datasets/candidate.jsonl
```

Add `--redact` to blank file/message/shell content and strip absolute local paths from
the export.

**Exported labels are candidate heuristic labels and must be human-reviewed before
being used as supervised training data.** They come from the same deterministic
detectors as `tokenleak inspect`'s report — not from a model, and not from a person.
Every record ships with `"human_verified": false`; nothing in TokenLeak ever sets it to
`true` on its own.

Review, validate, summarize, and split that dataset entirely locally — no web UI:

```bash
# Review candidates one at a time in the terminal (resumable — safe to stop and restart)
tokenleak dataset review datasets/candidate.jsonl

# Check the file is well-formed; exits non-zero if not
tokenleak dataset validate datasets/candidate.jsonl

# See review progress and label counts
tokenleak dataset stats datasets/candidate.jsonl

# Check dataset quality: label support, imbalance, duplicates — no opaque "score"
tokenleak dataset quality datasets/candidate.jsonl

# Split into train/validation/test BY SESSION (never by individual record —
# this is what prevents near-identical windows from leaking across sets)
tokenleak dataset split datasets/candidate.jsonl --out datasets/splits --seed 42

# Benchmark the deterministic detectors against the held-out test split
tokenleak benchmark datasets/splits/test.jsonl

# Prepare a supervised training export (not trained on yet — see below)
tokenleak dataset prepare-training datasets/splits/train.jsonl --output datasets/training/train.jsonl
```

`tokenleak dataset review` never overwrites the original `candidate_label` — it adds a
separate `verified_label` plus `review_status` (`accepted` / `changed` / `normal` /
`rejected` / `skipped`), so the benchmark can always compare the deterministic
detector's real prediction against a human's real judgment, never against itself.

`tokenleak benchmark` reports precision/recall/F1 per label, macro averages, accuracy,
and a confusion matrix (also via `--json`) — the deterministic baseline every other
system gets measured against. See [docs/DATASET.md](docs/DATASET.md) for the full
schema, review workflow, and taxonomy, and [docs/BENCHMARK.md](docs/BENCHMARK.md) for
methodology, known limitations (e.g. why `normal` can't score a true positive for the
*deterministic* system), and the rules that keep every benchmark honest (never tune
against the test split, never auto-promote a heuristic label to ground truth).

## Evaluating a local base model

Before fine-tuning anything, TokenLeak can benchmark an existing, off-the-shelf small
model — a **base local model**, never called "the TokenLeak model" until one is
actually fine-tuned (none exists yet) — against the same held-out test split, fully
locally via [Ollama](https://ollama.com):

```bash
# Is the runtime (and model) available? Never auto-installed or downloaded.
tokenleak model check --runtime ollama --model gemma3:4b

# Debug one example before running a full benchmark
tokenleak model classify datasets/candidate.jsonl --index 0 --runtime ollama --model gemma3:4b

# Benchmark it the same way as the rules baseline, and save the result
tokenleak model benchmark datasets/splits/test.jsonl --runtime ollama --model gemma3:4b \
  --output benchmarks/base-model.json

# Compare head-to-head
tokenleak benchmark compare benchmarks/rules.json benchmarks/base-model.json
```

localhost-only, always: passing a non-local `--endpoint` is refused before any request
is made, there is no hosted-inference fallback, and nothing is downloaded or started
automatically — if Ollama isn't running, you get a clear error, not a silent switch to
something else. The model never sees `candidate_label`, `verified_label`,
`review_status`, or the detector's own evidence text — only the raw trace window and
deterministic features (`tokenleak.models.prompts.build_model_input`), so the benchmark
comparison is honest. See [docs/MODELS.md](docs/MODELS.md) for the full inference
architecture, prompt versioning, and how invalid model responses are parsed and scored.

## Local fine-tuning: a first TokenLeak model

Once enough sessions are reviewed, TokenLeak can fine-tune its own small
classifier locally — a real LoRA adapter trained via Hugging Face
Transformers + PEFT, never a hosted training service:

```bash
# Bulk-collect candidates from many real sessions at once (dedup-safe, re-runnable)
tokenleak dataset collect-claude ~/.claude/projects --output datasets/raw/candidates.jsonl

# Freeze an immutable, hashed, versioned snapshot once reviewed
tokenleak dataset freeze datasets/reviewed.jsonl --name tokenleak-v1 --out datasets/tokenleak-v1

# Preflight: dataset hashes, record counts, model path, training deps -- never raises
tokenleak train check --dataset datasets/tokenleak-v1 --model /path/to/local/base-model

# Fine-tune (requires: pip install -e ".[train]")
tokenleak train run --dataset datasets/tokenleak-v1 --model /path/to/local/base-model \
  --config training/configs/tokenleak-small.yaml --output models/tokenleak-model-1

# Benchmark the fine-tuned checkpoint on the untouched test split, through the
# same BaseModelRunner interface as the base-model benchmark above
tokenleak model benchmark datasets/tokenleak-v1/test.jsonl \
  --runtime transformers --model models/tokenleak-model-1 \
  --system-name tokenleak_finetuned --output benchmarks/tokenleak-model-1.json

# Three-way comparison: rules vs. base model vs. fine-tuned
tokenleak benchmark compare benchmarks/rules.json benchmarks/base-model.json \
  benchmarks/tokenleak-model-1.json
```

`tokenleak train run` reads only `train.jsonl`/`validation.jsonl` from a
frozen dataset — there is no code path that opens `test.jsonl` during
training. **No model has actually been trained in this repository's own
environment** — it has no GPU and no `[train]` extras installed, and
`tokenleak train check`/`train run` say so plainly rather than fabricating a
result; the full pipeline is instead verified end-to-end with an injected
fake training function. See [docs/TRAINING.md](docs/TRAINING.md) for the
complete lifecycle, exact commands, model metadata/provenance, and what's
required to actually produce a checkpoint on a real machine.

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

- `pricing.py` — load/merge the price table; `get_cost()` → `(cost, is_estimated)`;
  `model_rate()` / `is_known_model()` for rate lookups elsewhere in the codebase.
- `analyzer.py` — pure logic: load, validate, normalize, analyze, compare (CSV usage).
- `traces/` — Claude Code JSONL parsing (`parse_claude_jsonl`) into normalized
  `TraceEvent`s; provider-independent enough for a future Codex adapter alongside it.
- `features/` — deterministic, reusable feature computation over a normalized trace
  (`compute_trace_features`) — the trace-side equivalent of `analyzer.analyze()`.
- `goals/` — the goal engine (`evaluate_goal`) and the shared data model (`LeakFinding`,
  `Goal`, `GoalResult`, `GoalStatus`) used by both `goal` and `inspect`.
- `inspect/` — trace-level leak detectors (`inspect_trace`) and dataset export
  (`build_dataset_records`, `write_dataset_jsonl`); reusable outside the CLI.
- `dataset/` — the human review workflow (`run_review_cli`, `apply_review_action`),
  validation, statistics, quality checks, bulk collection across many transcripts
  (`collect.py`), immutable hashed dataset snapshots (`freeze.py`), session-level
  train/validation/test splitting, and supervised-training export.
- `benchmark/` — dependency-free precision/recall/F1/confusion-matrix metrics
  (`metrics.py`), the runner that scores deterministic detectors against
  human-reviewed ground truth (`runner.py`), and multi-system comparison
  (`compare.py`).
- `models/` — the local inference abstraction: `BaseModelRunner` (runtime-agnostic
  `check()`/`classify()`), `OllamaRunner` (localhost-only, stdlib `urllib`, no new
  dependency), `TransformersRunner` (in-process Hugging Face Transformers + optional
  PEFT adapter, for a base model or a `tokenleak train run` checkpoint), leakage-safe
  prompt/input building (`prompts.py`), robust response parsing (`parsing.py`), and
  the base-model benchmark runner (`benchmark.py`).
- `training/` — local LoRA fine-tuning: dependency/device detection
  (`environment.py`), preflight checks (`preflight.py`), the config parser
  (`config.py`), the training loop and model export (`train.py`, `export.py`) — see
  docs/TRAINING.md. Only imported when `tokenleak train ...`/`--runtime transformers`
  actually run; the `[train]` extras are optional.
- `report.py` — formats the plain-text reports (`analyze`, `goal`, `inspect`, dataset
  `validate`/`stats`/`split`/`quality`/`collect-claude`/`freeze`, `benchmark`, `model
  check`/`classify`/`benchmark`, `benchmark compare`, `train check`/`run`).
- `cli.py` — Click commands (`analyze`, `analyze-real`, `goal`, `inspect`, `dataset`,
  `benchmark`, `model`, `train`).

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for the full target architecture — how
trace ingestion, deterministic detectors, dataset review, the base-model layer, and the
local fine-tuning pipeline fit together behind the same `LeakFinding` interface,
[docs/BENCHMARK.md](docs/BENCHMARK.md) for benchmark methodology,
[docs/MODELS.md](docs/MODELS.md) for the local inference layer, and
[docs/TRAINING.md](docs/TRAINING.md) for the local fine-tuning pipeline specifically.

## Roadmap

- [x] Usage normalization
- [x] Cost analysis
- [x] Leak detection
- [x] Goal engine (`tokenleak goal`)
- [x] Claude Code JSONL trace ingestion + `tokenleak inspect`
- [x] Dataset-ready export for future fine-tuning (`--export-dataset`, unreviewed)
- [x] Human review workflow (`tokenleak dataset review`, resumable, local-only)
- [x] Dataset validation, statistics, quality checks, and session-level train/validation/test split
- [x] Reproducible deterministic benchmark harness (`tokenleak benchmark`)
- [x] Local base-model inference + evaluation layer (`tokenleak model`, Ollama, localhost-only)
- [x] Base local model benchmarked against the deterministic baseline (`tokenleak benchmark compare`)
- [x] Training-ready dataset export (`tokenleak dataset prepare-training`, not trained on yet)
- [x] Bulk dataset collection across many sessions (`tokenleak dataset collect-claude`) and
      immutable, hashed dataset snapshots (`tokenleak dataset freeze`)
- [x] Local LoRA fine-tuning pipeline (`tokenleak train check`/`run`/`merge`) — real training
      code, optional `[train]` extras; no checkpoint has been trained in this environment
      (no GPU, extras not installed) — see docs/TRAINING.md
- [x] Fine-tuned checkpoint served through the same model interface (`--runtime
      transformers --system-name tokenleak_finetuned`) and 3-way benchmark comparison
- [ ] Codex trace adapter
- [ ] A first real, sizeable human-reviewed TokenLeak dataset
- [ ] An actual trained TokenLeak model checkpoint (pipeline exists; needs a real run on
      a machine with the `[train]` extras and a GPU)
- [ ] Local API (`POST /v1/inspect`, `/goal`, `/classify`, `GET /health`) over the
      deterministic engine and the (once trained) TokenLeak model
- [ ] Live watch mode

## Development

```bash
pip install -e ".[dev]"
pytest
ruff check .
```

Local fine-tuning (`tokenleak train run`, `--runtime transformers`) needs an
additional, optional dependency group — core TokenLeak (`analyze`/`goal`/
`inspect`/`dataset`/the deterministic benchmark/`tokenleak model ... --runtime
ollama`) never imports any of it:

```bash
pip install -e ".[train]"   # torch, transformers, peft, datasets, accelerate
```

## License

MIT — see [LICENSE](LICENSE).
