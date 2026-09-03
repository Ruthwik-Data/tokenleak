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
  "redacted": false,
  "verified_label": null,
  "review_status": "unreviewed",
  "reviewed_at": null,
  "review_method": null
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
| `candidate_label` | The detector type that produced this record — see **Label meanings** below. This is the proposed classification label, not a confirmed one, and reviewing a record never changes it. |
| `severity` | `"low"` / `"medium"` / `"high"`, from the same heuristic used in the CLI report. |
| `confidence` | Always `1.0` for today's deterministic detectors. A future model-produced finding would carry a real (lower) confidence. |
| `evidence` | The structured evidence dict backing the finding — the numbers a human reviewer needs to agree or disagree with the label. |
| `estimated_wasted_tokens` / `estimated_wasted_cost` | The detector's own estimate. Cost is `0.0` whenever no known-priced model could be attached to the estimate — see **Heuristic vs. verified** below; it is never a guess. |
| `human_verified` | `false` until a human reviews the record (see **Review fields** below); export itself never sets this to `true`. |
| `redacted` | Whether `--redact` was used for this export. |
| `verified_label` / `review_status` / `reviewed_at` / `review_method` | Set by `tokenleak dataset review` — see **Review fields**. `null`/`"unreviewed"` on a fresh export. |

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

## Review fields

Reviewing a candidate never overwrites `candidate_label` — the original
deterministic detector output. Instead it adds:

| Field | Meaning |
|---|---|
| `verified_label` | The human's judgment: a value from `VERIFIED_LABELS` (every `candidate_label` value, plus `"normal"`), or `null` if not yet reviewed or rejected. |
| `review_status` | One of `unreviewed` (default), `accepted`, `changed`, `normal`, `rejected`, `skipped`. See below. |
| `reviewed_at` | ISO 8601 UTC timestamp of the review action, or `null`. |
| `review_method` | Always `"human_cli"` once reviewed — no other review path exists yet. No personal identity field is recorded. |

A record exported before these fields existed (or freshly exported today,
which still only ever sets `human_verified: false`) is treated identically
to one explicitly marked `review_status: "unreviewed"` —
`tokenleak.dataset.models.ensure_review_fields` fills in the defaults
wherever a dataset file is read.

### review_status meanings

| Status | Meaning | `human_verified` | `verified_label` |
|---|---|---|---|
| `unreviewed` | Never looked at. | `false` | `null` |
| `accepted` | The candidate label is correct. | `true` | = `candidate_label` |
| `changed` | The window is a real example, but of a *different* label. | `true` | the corrected label |
| `normal` | The detector fired, but this window isn't actually a problem — a false positive. | `true` | `"normal"` |
| `rejected` | The window itself isn't a usable example (bad extraction, ambiguous, corrupted) — not a judgment about the label. | `false` | `null` |
| `skipped` | Reviewer deferred; come back to it later. | unchanged | unchanged |

**The benchmark must never evaluate a detector against its own output.**
`candidate_label` (the prediction) and `verified_label` (the ground truth)
are two separate fields precisely so this can't happen by accident — see
docs/BENCHMARK.md.

## Human review workflow

```bash
tokenleak dataset review datasets/candidates.jsonl
```

A local, terminal-only review loop — no web UI, no external dependency. For
each still-`unreviewed` record it shows progress (`[N/total]`), source,
session and window identifiers, the candidate label and severity, evidence,
estimated wasted tokens/cost, and a compact preview of the trace events the
finding is based on, then prompts:

```
[a]ccept  [c]hange  [n]ormal  [r]eject  [s]kip  [q]uit
```

`[c]` (change) prompts for a replacement label from the supported taxonomy
(by number or name). Progress is written back to the **same file** after
*every* action, not just on quit — an interrupted session (Ctrl-C, a crash,
closing the terminal) never loses already-reviewed examples. Running the
command again on the same path resumes automatically: only records still at
`review_status: "unreviewed"` are shown.

The v1 supported taxonomy for `verified_label` is exactly:

```
normal
retry_storm
duplicate_tool_call
context_bloat
runaway_loop
excessive_output
```

`unproductive_exploration` is deliberately **not** offered as a review
choice yet — no deterministic detector produces it as a candidate, and
adding it to the taxonomy without a real detector or a deliberately
hand-authored example would just be inventing ground truth. It stays
documented in docs/ARCHITECTURE.md as a named candidate for a future
model-driven detector.

## Validating a dataset

```bash
tokenleak dataset validate datasets/candidates.jsonl
```

Checks every line for: valid JSON, a supported `schema_version`, all
required fields present, a `candidate_label` in the known detector-label
set, a `verified_label` in the full taxonomy whenever `human_verified` is
`true`, a recognized `review_status`, non-negative numeric fields
(`estimated_wasted_tokens`, `estimated_wasted_cost`, and `confidence` in
`[0, 1]`), and a non-empty `session_id`/`window_id`. Every problem found is
reported with its line number — nothing is silently dropped. Exits non-zero
if any record is invalid.

## Dataset statistics

```bash
tokenleak dataset stats datasets/candidates.jsonl
```

Reports total/reviewed/unreviewed counts, the breakdown by `review_status`,
the human-verified count, the number of unique sessions, counts by
`verified_label` and by `candidate_label`, and the **heuristic agreement
rate**: among human-verified records, the fraction where `verified_label ==
candidate_label`. A `normal` reclassification is always a disagreement by
construction (no detector ever outputs `"normal"` as its candidate label) —
see docs/BENCHMARK.md for why that's an expected, documented property of
this dataset, not a bug.

## Collecting from many sessions at once

`tokenleak inspect --export-dataset` handles one trace at a time.
`tokenleak dataset collect-claude` recursively discovers and collects from
every Claude Code JSONL transcript under a directory (e.g.
`~/.claude/projects`) in one pass, safe to re-run — records already present
are never re-appended, identified by a stable `record_id` derived from
source/session/window/label, **never** from the local file path a
transcript happened to live at:

```bash
tokenleak dataset collect-claude ~/.claude/projects --output datasets/raw/candidates.jsonl
```

Supports the same `--redact` semantics as `inspect --export-dataset`, plus
`--no-content` (blanks `content`/`tool_target` on every event entirely,
rather than truncating/masking them). See docs/TRAINING.md for how this
feeds into a frozen dataset and, eventually, a locally fine-tuned model.

## Freezing an immutable dataset snapshot

```bash
tokenleak dataset freeze datasets/reviewed.jsonl --name tokenleak-v1 --out datasets/tokenleak-v1 --seed 42
```

`tokenleak dataset freeze` filters to benchmark-ready records, splits by
session (reusing the exact split logic below), and writes
`full/train/validation/test.jsonl` plus a `manifest.json` (record/session
counts, label counts, split ratios, and a **SHA-256 hash per split** for
later tamper detection) into an immutable output directory — re-running
collection or review afterward never changes an already-frozen snapshot in
place. Refuses to overwrite an existing non-empty output directory unless
`--force`. See docs/TRAINING.md for the full rationale and how frozen
datasets feed `tokenleak train check`/`run`.

## Splitting into train/validation/test

```bash
tokenleak dataset split datasets/verified.jsonl --out datasets/splits --seed 42
```

Only benchmark-ready records (`human_verified: true`, non-rejected, valid
`verified_label`) are eligible. **Splitting happens by `session_id`, never
by individual record** — every example from one session always lands in
the same split, even if that session produced several overlapping findings.
Splitting by record instead would let near-identical windows from the same
session leak across train and test, inflating any future model's apparent
performance without it actually generalizing. `tokenleak dataset split`
verifies this itself after splitting and raises loudly if any session_id
ever appears in more than one output file.

Default ratios are 70% train / 15% validation / 15% test; override with
`--train`/`--validation`/`--test` (must sum to 1.0). `--seed` (default 42)
makes the session shuffle — and therefore the whole split — deterministic:
the same input file and seed always produce the same three files.

**Tiny datasets**: ratios are converted to whole *session* counts, rounded,
with any rounding shortfall absorbed by test first, then validation, then
train — so counts always sum exactly and never go negative. A dataset with
only 1-2 benchmark-ready sessions will end up with some splits empty (a
warning is printed); a session is *never* broken across sets just to avoid
that. Prioritizing session integrity over perfect class balance is
intentional — see docs/BENCHMARK.md.

## Dataset quality checks

```bash
tokenleak dataset quality datasets/candidates.jsonl
```

Transparent checks over the benchmark-ready subset — **no single opaque
"quality score"**, only plain, traceable counts:

- Label support (and a warning below a fixed threshold, currently 20, or
  when a label has zero examples yet).
- Duplicate `window_id`s.
- "Near-identical" record groups — same `session_id`, `verified_label`, and
  tool/target sequence — a simple, documented rule
  (`tokenleak.dataset.quality._content_signature`), not fuzzy matching.
- Missing event windows or missing deterministic features on a
  benchmark-ready record (both should be impossible from a normal
  `tokenleak inspect --export-dataset` export; a warning here usually means
  a hand-edited or corrupted record).
- Session concentration: whether a small number of sessions account for
  more than half the dataset, which would make a "representative" sample
  misleading regardless of raw example count.

## Preparing a supervised training export

```bash
tokenleak dataset prepare-training datasets/splits/train.jsonl --output datasets/training/train.jsonl
```

Converts benchmark-ready records (the same `is_benchmark_ready` gate as
`validate`/`split`/`benchmark`) into a training format that's independent
of review/benchmark bookkeeping — see **Preventing label leakage** below
for what's excluded. Two formats:

- `canonical` (default): TokenLeak's own stable shape —
  `{"schema_version", "task", "input", "target"}`, where `input` is exactly
  `ModelInput.to_prompt_dict()` (the same function `tokenleak model
  classify`/`benchmark` use for inference) and `target` is
  `{"label": verified_label, "severity": ...}`.
- `messages` (`--format messages`): a `{"messages": [system, user,
  assistant]}` chat array, generated from the same `build_model_input`/
  `build_prompt` — built for common fine-tuning frameworks, but this does
  not couple the dataset to Ollama or any other runtime; it's plain JSON.

**The primary v1 training target is classification** (`target.label`).
Heuristic `evidence`/`recommendation` text is never included as if it were
a human-verified explanation — nothing in today's review workflow collects
free-text confirmation, so including that text would misrepresent a
detector's own guess as verified ground truth. This stays true even for
`--format messages`: the assistant message is exactly
`{"label": verified_label}`, nothing more.

## Preventing label leakage

Both model inference (`tokenleak model classify`/`benchmark`) and training
export build on the same `tokenleak.models.prompts.build_model_input`, so
there is exactly one place this boundary is enforced. It never includes:

`candidate_label`, `verified_label`, `review_status`, `human_verified`,
`evidence`, `severity`, `recommendation`, `estimated_wasted_tokens`,
`estimated_wasted_cost` — and, easy to overlook, `window_id` and
`session_id`. **`window_id` embeds `candidate_label` in its own string**
(e.g. `"sess_1:retry_storm:6"`), so it's excluded from rendered model input
even though it's kept on the internal `ModelInput` object for TokenLeak's
own bookkeeping. `tests/test_model_input.py` asserts this directly against
both synthetic and real fixture records — including checking the fully
rendered prompt text, not just the structured input dict, since a
leak could otherwise hide inside string formatting. See docs/MODELS.md.

## Building the dataset, end to end

```bash
# 1. Export candidates from a real Claude Code session
tokenleak inspect ~/.claude/projects/.../session.jsonl \
  --export-dataset datasets/candidates.jsonl

# 2. Review them (resumable — safe to stop and restart)
tokenleak dataset review datasets/candidates.jsonl

# 3. Check the file is well-formed
tokenleak dataset validate datasets/candidates.jsonl

# 4. Inspect quality: support, imbalance, duplicates
tokenleak dataset quality datasets/candidates.jsonl

# 5. Split into train/validation/test by session
tokenleak dataset split datasets/candidates.jsonl \
  --out datasets/splits \
  --seed 42

# 6. Rules baseline
tokenleak benchmark datasets/splits/test.jsonl --json > benchmarks/rules.json

# 7. Check the local model runtime, then run the base-model baseline
tokenleak model check --runtime ollama --model gemma3:4b
tokenleak model benchmark datasets/splits/test.jsonl --runtime ollama --model gemma3:4b \
  --output benchmarks/base-model.json

# 8. Compare
tokenleak benchmark compare benchmarks/rules.json benchmarks/base-model.json

# 9. Prepare the future training set (not trained on in this milestone)
tokenleak dataset prepare-training datasets/splits/train.jsonl \
  --output datasets/training/train.jsonl
```

Repeat steps 1-2 across many sessions to build up volume before splitting —
or use `tokenleak dataset collect-claude ~/.claude/projects --output
datasets/candidates.jsonl` to do that in one pass across an entire
`~/.claude/projects` directory. Once a dataset has enough reviewed volume,
`tokenleak dataset freeze` (above) replaces steps 5+6's manual split with an
immutable, hashed snapshot that `tokenleak train check`/`run` can verify
against — see docs/TRAINING.md for the full local fine-tuning pipeline this
feeds into.

See docs/BENCHMARK.md for what each benchmark measures, known limitations,
and the rules that keep them honest (never tune against the test split,
never turn a heuristic label into ground truth automatically, etc), and
docs/MODELS.md for the base-model layer specifically.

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
