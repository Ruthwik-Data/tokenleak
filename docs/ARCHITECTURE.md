# TokenLeak architecture

This document describes where TokenLeak is headed: a fully local AI debugger for
wasted tokens in LLM and agent workflows. It is a design target, not a description of
what's implemented today — see the [README](../README.md) roadmap for current status.

## Principles

- **Local-first, always.** No cloud inference, no external trace uploads, no SaaS
  backend, no telemetry by default, no external API required for core functionality.
- **Deterministic and explainable first.** Every cost number traces back to token
  counts and a pricing table a user can inspect. A future local model *adds* findings;
  it never becomes the only source of a number the CLI reports.
- **CLI-first.** No web dashboard, auth, teams, billing, or cloud database. The local
  API (described below) is a thin, optional layer over the same engine the CLI uses.

## Target data flow

Two normalized inputs feed the same `LeakFinding` interface: CSV usage logs (via
`analyzer`, for `analyze`/`goal`) and agent traces (via `traces`/`features`, for
`inspect`). Trace ingestion — the newer of the two — looks like this:

```
Claude Code JSONL
       ↓
Claude trace adapter
       ↓
Normalized TraceEvent[]
       ↓
Trace feature engine
       ↓
Deterministic detectors
       ↓
LeakFinding[]
       ↓
inspect / goal / dataset export
```

Turning candidate findings into a trustworthy dataset — implemented this milestone —
looks like this:

```
LeakFinding[] (candidate_label)
        ↓
tokenleak inspect --export-dataset
        ↓
Candidate dataset (JSONL, human_verified=false)
        ↓
tokenleak dataset review        (human sets verified_label, never touches candidate_label)
        ↓
tokenleak dataset validate / stats
        ↓
tokenleak dataset split          (by session_id — see docs/BENCHMARK.md)
        ↓
   ┌────┴────┐
   ↓         ↓
tokenleak   tokenleak model benchmark   (base local model — Ollama; not a TokenLeak model, see docs/MODELS.md)
benchmark        ↓
   ↓        ModelInput (candidate_label/verified_label/window_id stripped — docs/MODELS.md)
   └────┬────┘
        ↓
tokenleak benchmark compare      (deterministic vs. base model, N-way — implemented this milestone)
        ↓
tokenleak dataset prepare-training  (verified_label as target — training-ready, not trained on yet)
```

And the future path once a fine-tuned TokenLeak model exists:

```
Reviewed dataset + deterministic/base-model baselines
              ↓
    TokenLeak fine-tuned model   (not implemented — no training in this milestone)
              ↓
    deterministic + model findings
              ↓
      inspect / goal / API
```

- **Trace adapters** (`tokenleak.traces.claude.parse_claude_jsonl` today; a future
  `tokenleak.traces.codex` alongside it) turn a provider-specific transcript into a
  list of normalized `TraceEvent`s (`tokenleak.traces.models.TraceEvent`) —
  `event_type` (`message` / `tool_call` / `tool_result` / `system` / `unknown`), role,
  model, token usage, a truncated content preview, and enough linkage (`tool_use_id`)
  to connect a tool call to its result. A parser never raises on a malformed or
  unrecognized line — it's counted in `ParseStats` instead, so one bad line doesn't
  lose the rest of the trace. On the CSV side, `analyzer.normalize_csv` plays the same
  role for OpenAI-style, generic app-log, and TokenLeak-native CSVs.
- **The trace feature engine** (`tokenleak.features.traces.compute_trace_features`) is
  the trace-side equivalent of `analyzer.analyze()`: deterministic, reusable numbers
  (tool call frequency, error rate, input-token growth, output-token distribution,
  session duration) that both the detectors below and dataset-export records consume,
  computed once rather than re-derived in each place.
- **The `LeakFinding` interface** (`tokenleak.goals.models.LeakFinding`) is the
  contract every leak signal is expected to emit, whatever produced it — a CSV-usage
  detector, a trace detector, or (later) a model:

  ```python
  LeakFinding(
      type="context_bloat",
      severity="high",
      confidence=0.92,
      evidence={...},
      estimated_avoidable_tokens=...,
      estimated_avoidable_cost=...,
      recommendation="...",
  )
  ```

  Deterministic detectors (`tokenleak.goals.engine` for CSV usage,
  `tokenleak.inspect.engine` for traces) are the only producers of `LeakFinding`s
  today, always at `confidence=1.0` and `source="deterministic"`. A future locally
  fine-tuned TokenLeak model is expected to emit the same schema (`source="model"`,
  and a `confidence` that reflects real model uncertainty) so that `goal`, `inspect`,
  and the local API can consume both without knowing which produced a given finding.
  This is why neither engine is hard-coded against a fixed set of heuristics: each
  fans a list of findings out of its detectors and reduces them, and a model is just
  another producer of that list. `tokenleak.inspect.dataset` turns today's
  deterministic findings into *candidate* labels for that future model's training
  data — see `docs/DATASET.md` for the schema and, importantly, why none of it is
  ground truth until a human reviews it.
- **`goal` / `inspect` / the local API** consume the finding list. `goal`
  (`tokenleak.goals.engine.evaluate_goal`) computes the required reduction toward a
  cost target and checks it against deduplicated avoidable spend. `inspect`
  (`tokenleak.inspect.engine.inspect_trace`) explains what happened in one trace and
  what looks wasteful — implemented today for Claude Code traces via 5 detectors:
  `retry_storm`, `duplicate_tool_call`, `context_bloat`, `runaway_loop`, and
  `excessive_output`. A 6th category, `unproductive_exploration` (broad exploration
  with no forward progress), is deliberately not implemented — reliably detecting it
  needs semantic judgment a threshold rule can't provide honestly; it's left as a
  named candidate for the future model rather than faked with a heuristic that would
  overclaim. The local API is not implemented yet.
- **The dataset workflow** (`tokenleak.dataset`) turns candidate exports into
  trustworthy ground truth without ever letting a heuristic label promote itself:
  `tokenleak dataset review` is the only thing that sets `human_verified: true`, and
  it always preserves the original `candidate_label` alongside the human's
  `verified_label` — `tokenleak.dataset.models.is_benchmark_ready` is the single gate
  (shared by `validate`, `split`, and the benchmark runner) for what counts as usable
  ground truth. `tokenleak dataset split` groups by `session_id`, never by individual
  record, so near-identical windows from one session can't leak across train/test —
  see docs/BENCHMARK.md.
- **The benchmark** (`tokenleak.benchmark`) evaluates `candidate_label` against
  `verified_label` for benchmark-ready records — the deterministic baseline every
  future system (a base local model, then the fine-tuned TokenLeak model) must beat.
  It does not re-run detectors from the dataset file (a record only stores a finding's
  event *window*, not the full session) — see docs/BENCHMARK.md for why using the
  stored prediction is the more reproducible choice, not a shortcut.
- **The model layer** (`tokenleak.models`) evaluates an existing, off-the-shelf
  **base local model** — never a TokenLeak model; none has been fine-tuned yet, see
  docs/MODELS.md — the same way: `tokenleak.models.base.BaseModelRunner` is the
  runtime-agnostic interface (`check()` for availability, `classify()` for one
  prediction), implemented today by `tokenleak.models.local.OllamaRunner` over
  localhost HTTP only, using nothing but the standard library. `tokenleak model
  benchmark` (`tokenleak.models.benchmark.run_model_benchmark`) reuses
  `tokenleak.benchmark.metrics` verbatim so its results are directly comparable to
  the deterministic baseline via `tokenleak benchmark compare`
  (`tokenleak.benchmark.compare`), which takes a *list* of results so a third system
  (the eventual fine-tuned TokenLeak model) needs no redesign to add. The same
  leakage boundary that protects the benchmark protects training data prep too:
  `tokenleak.models.prompts.build_model_input` is the one function both inference and
  `tokenleak dataset prepare-training` build on, so a trace window is stripped of
  `candidate_label`/`verified_label`/evidence/`window_id`/etc. in exactly one place —
  see docs/MODELS.md and docs/DATASET.md.

## Planned local API

A thin HTTP layer over the same engine the CLI already uses — no new business logic,
just a local surface other tools (an IDE plugin, a CI check, a dashboard someone builds
themselves) can call without shelling out.

```
POST /v1/analyze    -> analyzer.analyze() over an uploaded/normalized usage set
POST /v1/inspect     -> inspect.engine.inspect_trace(); JSON contract == `tokenleak inspect --json` output
POST /v1/goal        -> goals.engine.evaluate_goal(); JSON contract == `tokenleak goal --json` output
POST /v1/classify    -> run leak detectors (and, later, the local model) over a trace
GET  /health         -> liveness check
```

`GoalResult.to_dict()` and `InspectResult.to_dict()` are both written to already match
their respective endpoint response shapes, so shipping the API should not require
changing the JSON contracts users are scripting against today.

## Non-goals

Explicitly out of scope, now and as a matter of product direction: a web dashboard,
authentication, multi-tenant teams, billing infrastructure, a cloud database, or any
frontend beyond what's needed to view a local report.
