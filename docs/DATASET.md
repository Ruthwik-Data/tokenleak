# TokenLeak dataset format

`tokenleak inspect <trace.jsonl> --export-dataset <path>` writes candidate
training examples for a future locally fine-tuned TokenLeak model. This
document describes that format: what each field means, what's heuristic
versus verified, the review workflow these records are meant to feed, and
the privacy/redaction expectations around them.

**No TokenLeak model exists yet.** This is dataset preparation, not
training. Nothing produced by this export has been reviewed by a human, and
none of it should be treated as ground truth until it has.

## Why this exists

`tokenleak inspect` already finds leaks with deterministic detectors (see
`docs/ARCHITECTURE.md`). The long-term plan is for a small locally
fine-tuned model to *supplement* those detectors — catching patterns that
aren't reliably expressible as a threshold rule. Training that model needs
labeled examples. This export turns the deterministic detectors' own output
into *candidate* labels: a starting point for a human reviewer, not a
finished dataset.

## File format

Newline-delimited JSON (JSONL): one record per line, one line per detected
finding. `tokenleak inspect ... --export-dataset out.jsonl` **appends** to
`out.jsonl` — run it across many traces to build up a corpus in one file;
use a fresh path to start over.

## Record schema

```json
{
  "schema_version": "1.0",
  "source": "claude_code",
  "session_id": "abc123",
  "window_id": "abc123:retry_storm:6",
  "events": [ /* normalized TraceEvent dicts covering this finding */ ],
  "features": { /* full compute_trace_features() output for the trace */ },
  "candidate_label": "retry_storm",
  "severity": "high",
  "confidence": 1.0,
  "evidence": { /* the same evidence dict shown in the CLI report */ },
  "estimated_wasted_tokens": 310,
  "estimated_wasted_cost": 0.00775,
  "recommendation": "Cap identical retries and stop after repeated unchanged failure.",
  "human_verified": false,
  "redacted": false
}
```

| Field | Meaning |
|---|---|
| `schema_version` | Format version of this record. Bump it if the shape changes; consumers should check it before assuming field meaning. |
| `source` | Trace provider. Only `"claude_code"` exists today; a future Codex adapter would use `"codex"`. |
| `session_id` | The trace's session id, if the trace carried one. |
| `window_id` | A stable-ish identifier for this specific window: `{session_id}:{candidate_label}:{first_event_index}`. Not guaranteed unique across re-exports if detector logic changes. |
| `events` | The normalized `TraceEvent` objects (see `tokenleak.traces.models.TraceEvent`) that the finding's evidence is based on — enough to reproduce *why* the detector fired, without dumping the entire trace. |
| `features` | The full session-level feature dict from `tokenleak.features.traces.compute_trace_features` — same numbers a future model would train on as input features. |
| `candidate_label` | The detector type that produced this record — see **Label meanings** below. This is the proposed classification label, not a confirmed one. |
| `severity` | `"low"` / `"medium"` / `"high"`, from the same heuristic used in the CLI report. |
| `confidence` | Always `1.0` for today's deterministic detectors. A future model-produced finding would carry a real (lower) confidence. |
| `evidence` | The structured evidence dict backing the finding — the numbers a human reviewer needs to agree or disagree with the label. |
| `estimated_wasted_tokens` / `estimated_wasted_cost` | The detector's own estimate. Cost is `0.0` whenever no known-priced model could be attached to the estimate — see **Heuristic vs. verified** below; it is never a guess. |
| `human_verified` | **Always `false` on export.** See **Human review workflow**. |
| `redacted` | Whether `--redact` was used for this export. |

## Label meanings

These mirror the detectors in `tokenleak.inspect.engine` (see that module's
docstring for the exact accounting rules):

- **`retry_storm`** — the same tool call, same target, failed repeatedly.
- **`duplicate_tool_call`** — the same target was read/fetched again with no
  detected state change (edit/write) to it in between.
- **`context_bloat`** — input tokens grew sharply across the session
  relative to its own first turn.
- **`runaway_loop`** — a short tool-call sequence (e.g. read → edit → test)
  repeated back-to-back several times.
- **`excessive_output`** — a response produced far more output than the
  session's own baseline.

`unproductive_exploration` (broad, unfocused exploration with no forward
progress) is intentionally **not** in this list yet — reliably detecting it
needs semantic judgment the current deterministic detectors don't have.
It's documented in `docs/ARCHITECTURE.md` as a candidate for the future
model to contribute, not faked here.

## Heuristic vs. verified

Every record in this export comes from a deterministic rule, not a model
and not a person. Two things distinguish "the detector fired" from "this is
correct":

1. **`estimated_wasted_cost` is only ever a real number** when the finding
   could be tied to a specific pricing-table-known model's actual token
   usage. Otherwise it's `0.0` — never an invented dollar figure computed
   against an unpriced/fallback rate. Check `evidence["cost_available"]`
   (or `"token_estimate_method"` on `duplicate_tool_call`, which only ever
   reports an approximate token count from re-fetched content size, never a
   cost) before treating the number as precise.
2. **The label itself is a hypothesis.** A detector firing means the
   pattern matched a threshold rule — it does not mean a human has
   confirmed the flagged behavior was actually wasteful in context. That's
   what `human_verified` is for.

## Human review workflow

1. Export candidates from real traces: `tokenleak inspect session.jsonl
   --export-dataset datasets/candidates.jsonl` (repeat across many
   sessions/traces to build up volume in one file).
2. A human reviewer opens `datasets/candidates.jsonl`, reads each record's
   `events` + `evidence`, and decides whether `candidate_label` is correct
   for that window.
3. Confirmed records get `human_verified` flipped to `true` (and, if the
   label was wrong, corrected) in a **copy** of the record — this export
   tool never sets `human_verified: true` itself, on principle: an
   automated export should never be able to claim its own output as
   ground truth.
4. Only `human_verified: true` records are candidates for use as supervised
   fine-tuning data. Unreviewed records stay clearly marked as such and
   should not be trained on.

There is no tooling for step 2–3 yet (no review UI) — for now this is a
manual JSONL edit. That's expected to change once volume makes it worth
building.

## Privacy and redaction

By default, `events` in an exported record include truncated (≤300 char)
text previews (`content`) and tool targets (`tool_target`, e.g. a file path
or URL) exactly as they appeared in the source trace — because reproducing
*why* a finding fired usually requires seeing what was actually read or
run.

Pass `--redact` to reduce what's captured:

- **Text content** (`content` on any event — file previews, message text,
  shell output) is fully replaced with `"[REDACTED]"`.
- **File/edit tool targets** (`Read`, `Write`, `Edit`, `MultiEdit`,
  `NotebookEdit`, `NotebookRead`) are reduced to `"[REDACTED_PATH]/<basename>"`
  — the local directory structure is dropped, the filename is kept (useful
  for pattern-matching duplicate reads without leaking a local path).
- **Absolute local paths embedded in other tool targets** (e.g. a `Bash`
  command containing `/home/alice/project/...`) are best-effort replaced
  with `"[PATH]"` via a regex match.

**What `--redact` does *not* do**: it is not a secret scanner. It does not
look for API keys, tokens, or credentials embedded in command strings, tool
inputs, or anywhere else. Deliberately — building a reliable secret
detector is its own project and out of scope for this milestone. Review
exported datasets, especially unredacted ones, before sharing them anywhere
outside your own machine.

`features` (the session-level feature dict) is never redacted — it's
already aggregate numbers (counts, frequencies, growth percentages), not
raw content.
