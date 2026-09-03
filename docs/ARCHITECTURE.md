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

And the local fine-tuning path, implemented this milestone
(docs/TRAINING.md):

```
Many real Claude Code sessions
        ↓
tokenleak dataset collect-claude   (bulk, deduplicated candidate collection)
        ↓
tokenleak dataset review / validate / quality
        ↓
tokenleak dataset freeze           (immutable, hashed, versioned snapshot)
        ↓
tokenleak train check              (dataset/model/deps/hash preflight -- never raises)
        ↓
tokenleak train run                (real local LoRA fine-tune, train+validation only --
        ↓                           test.jsonl is never opened here)
models/tokenleak-model-1/          (adapter + metadata + metrics; not a merged model)
        ↓
tokenleak model benchmark --system-name tokenleak_finetuned   (scored on the untouched test split)
        ↓
tokenleak benchmark compare        (rules vs. base model vs. fine-tuned, 3-way)
```

No training has actually been run in this repository's own environment —
see docs/TRAINING.md's **What this environment can and can't do** for the
honest accounting of why (missing `[train]` extras, no GPU) and how the
pipeline is nonetheless verified end-to-end via an injectable `fit_fn`.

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
  `tokenleak dataset collect-claude` bulk-collects candidates across many transcripts
  (deduplicated by a stable `record_id`, never derived from a local file path);
  `tokenleak dataset review` is the only thing that sets `human_verified: true`, and
  it always preserves the original `candidate_label` alongside the human's
  `verified_label` — `tokenleak.dataset.models.is_benchmark_ready` is the single gate
  (shared by `validate`, `split`, `freeze`, and the benchmark runner) for what counts
  as usable ground truth. `tokenleak dataset split`/`tokenleak dataset freeze` group by
  `session_id`, never by individual record, so near-identical windows from one session
  can't leak across train/test — see docs/BENCHMARK.md. `tokenleak dataset freeze`
  additionally hashes each split (SHA-256) into a `manifest.json` so `tokenleak train
  check` can detect a split modified after freezing — see docs/TRAINING.md.
- **The benchmark** (`tokenleak.benchmark`) evaluates `candidate_label` against
  `verified_label` for benchmark-ready records — the deterministic baseline every
  future system (a base local model, then the fine-tuned TokenLeak model) must beat.
  It does not re-run detectors from the dataset file (a record only stores a finding's
  event *window*, not the full session) — see docs/BENCHMARK.md for why using the
  stored prediction is the more reproducible choice, not a shortcut.
- **The model layer** (`tokenleak.models`) evaluates both an existing, off-the-shelf
  **base local model** and a real, locally fine-tuned **TokenLeak model** (see
  docs/MODELS.md for the naming distinction) through one interface:
  `tokenleak.models.base.BaseModelRunner` (`check()` for availability, `classify()`
  for one prediction), implemented by `tokenleak.models.local.OllamaRunner` over
  localhost HTTP (stdlib only) and `tokenleak.models.local_transformers.
  TransformersRunner` (a local in-process Hugging Face Transformers + optional PEFT
  adapter runtime — the same runtime a `tokenleak train run` checkpoint loads
  through, via `--system-name tokenleak_finetuned`). `tokenleak model benchmark`
  (`tokenleak.models.benchmark.run_model_benchmark`) reuses `tokenleak.benchmark.metrics`
  verbatim so its results are directly comparable to the deterministic baseline via
  `tokenleak benchmark compare` (`tokenleak.benchmark.compare`), which takes a *list*
  of results — a three-way rules/base-model/fine-tuned comparison needs no redesign.
  The same leakage boundary that protects the benchmark protects training data prep
  and fine-tuning itself: `tokenleak.models.prompts.build_model_input`/`build_prompt`
  is the one function inference, `tokenleak dataset prepare-training`, *and*
  `tokenleak.training.train.render_training_text` all build on, so a trace window is
  stripped of `candidate_label`/`verified_label`/evidence/`window_id`/etc. in exactly
  one place — see docs/MODELS.md and docs/DATASET.md.
- **The training layer** (`tokenleak.training`) turns a frozen dataset
  (`tokenleak.dataset.freeze`) into a real local LoRA fine-tuning run:
  `tokenleak.training.environment.check_environment` (dependency/device detection
  that never raises), `tokenleak.training.preflight.run_preflight` (dataset hash
  verification, record counts, model path, dependency check — `tokenleak train
  check`), and `tokenleak.training.train.run_training` (`tokenleak train run`) — which
  reads only `train.jsonl`/`validation.jsonl` from the frozen dataset directory, never
  `test.jsonl`. See docs/TRAINING.md for the full pipeline, why no model has actually
  been trained in this repository's own environment, and how the pipeline is verified
  without a GPU via an injectable `fit_fn`.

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
