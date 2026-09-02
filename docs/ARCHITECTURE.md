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

```
Claude / Codex / generic agent traces
                ↓
          trace adapters
                ↓
        normalized events
                ↓
     deterministic features
                ↓
      LeakFinding interface
           ↙         ↘
    detectors      local FT model
           ↘         ↙
            findings
               ↓
       goal / inspect / API
```

- **Trace adapters** turn a provider-specific export (Claude Code sessions, Codex
  traces, a generic app log, a raw CSV) into TokenLeak's normalized event shape. Today
  this is `analyzer.normalize_csv`, which handles OpenAI-style, generic app-log, and
  TokenLeak-native CSVs; JSONL agent traces are the next adapter (see roadmap).
- **Deterministic features** are the per-record and aggregate numbers computed from
  normalized events: token counts, per-model/per-endpoint/per-session cost, averages,
  loop signals. This is `analyzer.analyze()` today.
- **The `LeakFinding` interface** (`tokenleak.goals.models.LeakFinding`) is the
  contract every leak signal is expected to emit, whatever produced it:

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

  Deterministic detectors (`tokenleak.goals.engine`) are the only producer of
  `LeakFinding`s today, always at `confidence=1.0` and `source="deterministic"`. A
  future locally fine-tuned TokenLeak model is expected to emit the same schema
  (`source="model"`, and a `confidence` that reflects real model uncertainty) so that
  `goal`, `inspect`, and the local API can consume both without knowing which produced
  a given finding. This is why `evaluate_goal` is not hard-coded against a fixed set of
  heuristics: it fans a list of findings out of detectors and reduces them, and a model
  is just another producer of that list.
- **`goal` / `inspect` / the local API** consume the finding list. `goal`
  (`tokenleak.goals.engine.evaluate_goal`) is implemented today: given a target cost it
  computes the required reduction and checks it against the deduplicated avoidable
  spend across all findings. `inspect` (explain *why* a specific session/request is
  expensive) and the local API are not implemented yet.

## Planned local API

A thin HTTP layer over the same engine the CLI already uses — no new business logic,
just a local surface other tools (an IDE plugin, a CI check, a dashboard someone builds
themselves) can call without shelling out.

```
POST /v1/analyze    -> analyzer.analyze() over an uploaded/normalized usage set
POST /v1/inspect     -> why is this session/request expensive? (not yet implemented)
POST /v1/goal        -> goals.engine.evaluate_goal(); JSON contract == `tokenleak goal --json` output
POST /v1/classify    -> run leak detectors (and, later, the local model) over a trace
GET  /health         -> liveness check
```

`GoalResult.to_dict()` is written to already match the `POST /v1/goal` response shape,
so shipping that endpoint should not require changing the JSON contract users are
scripting against today.

## Non-goals

Explicitly out of scope, now and as a matter of product direction: a web dashboard,
authentication, multi-tenant teams, billing infrastructure, a cloud database, or any
frontend beyond what's needed to view a local report.
