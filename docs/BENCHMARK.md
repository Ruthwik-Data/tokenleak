# TokenLeak benchmark

`tokenleak benchmark <dataset.jsonl>` measures how well the current
deterministic detectors (`tokenleak.goals.engine`, `tokenleak.inspect.engine`)
agree with human-reviewed ground truth. This is the baseline every future
system — a small base local model, then the fine-tuned TokenLeak model —
must beat. **No such model exists yet.** This document describes the
methodology and its known limitations, and the rules that keep the
benchmark honest as those future systems get compared against it.

## What gets evaluated

A dataset record is **benchmark-ready** only when all of the following hold
(`tokenleak.dataset.models.is_benchmark_ready`):

- `human_verified` is `true`
- `review_status` is `"accepted"`, `"changed"`, or `"normal"` (never
  `"rejected"`, `"unreviewed"`, or `"skipped"`)
- `verified_label` is a real value in the supported taxonomy

Everything else in the file is counted (`dataset records`) but excluded from
scoring (`verified examples`). Running `tokenleak benchmark` on a mix of
reviewed and unreviewed candidates is safe — the unreviewed ones just don't
count — but the *intended* input is a `dataset validate`-clean, fully
reviewed file, ideally the `test.jsonl` produced by `tokenleak dataset split`.

## Prediction source: "stored_prediction" mode

The benchmark compares each record's `candidate_label` (the deterministic
detector's own output, captured at export time) against its `verified_label`
(the human's judgment). It does **not** re-run the detectors against the
dataset file.

That's a deliberate architectural choice, not a shortcut. A dataset record
only stores the *window* of trace events a finding's evidence touched (see
docs/DATASET.md) — not the full original session. Detectors like
`retry_storm` or `runaway_loop` reason about ordering and context across the
*whole* trace; reconstructing enough of that from a partial window isn't
reliably possible, and doing it anyway risks silently under- or
over-firing relative to what the detector actually produced at export time.

Using the stored `candidate_label` sidesteps that risk: it *is* that
detector version's real output, by construction, and doesn't require the
original trace file to still exist on disk — which matters, because a
dataset is meant to outlive the traces it was built from. `--json` output
reports this explicitly as `"system": {"mode": "stored_prediction"}` so a
future benchmark run using a different mode (e.g. a `--rerun` mode that
replays a full preserved trace) is clearly distinguishable in stored
results.

## Known limitation: "normal" can never be a true positive today

No deterministic detector emits `"normal"` — a candidate record only exists
because *some* detector fired on a leak pattern (see
`tokenleak.inspect.dataset.build_dataset_records`: one record per
`LeakFinding`). A `verified_label: "normal"` example only enters the dataset
when a human reclassifies a detector's false positive via the review
workflow's `[n]` action.

The consequence: under today's architecture, the deterministic system's
prediction for a `"normal"`-labeled example is always some leak type — never
`"normal"` itself — so `normal`'s precision and recall are structurally
stuck reporting the false-positive rate, never a genuine true-positive rate.
This is expected, not a bug, and the benchmark does not paper over it. A
future detector or model that can predict `"normal"` directly (e.g. by
scoring windows where nothing fired) would change this — out of scope for
this milestone.

## Metrics

Implemented directly in `tokenleak.benchmark.metrics` — no scikit-learn
dependency; precision/recall/F1/confusion-matrix over a closed, known label
set doesn't need one, and the project avoids unnecessary dependencies.

- **Per-label precision, recall, F1, support** — standard definitions.
  Support 0 (a label that never appears in this dataset's ground truth)
  reports `0.0` for every metric rather than raising a division error.
- **Macro average** — the mean of precision/recall/F1 **across labels with
  support > 0 only**. A label absent from this particular dataset (or
  split) is excluded rather than counted as a 0, so a small or
  class-imbalanced dataset doesn't get an artificially deflated macro score
  purely because some label happened not to appear.
- **Accuracy** — exact match rate over all benchmark-ready examples.
- **Confusion matrix** — `{verified_label: {predicted_label: count}}`; rows
  are ground truth, columns are the deterministic system's prediction.

## Session-level splitting and why it matters here

`tokenleak dataset split` groups by `session_id`, never by individual
record — see docs/DATASET.md for the full mechanics. This matters
specifically for the benchmark because overlapping findings from the same
session (e.g. `retry_storm` and `duplicate_tool_call` both firing on
overlapping tool calls — see "Multi-label policy" below) share most of
their trace context. Splitting by record instead of session would let
near-identical examples leak between train and test, inflating apparent
benchmark performance for anything trained on `train.jsonl` without
actually generalizing. `tokenleak dataset split` raises loudly
(`verify_no_leakage`) if this invariant is ever violated.

**The test split should remain untouched during model development.**
Iterate against `validation.jsonl`; run `tokenleak benchmark
datasets/splits/test.jsonl` only for a final, reportable number.

## Multi-label policy (v1)

A single trace window can trigger more than one detector (e.g. the same
repeated-Bash pattern is both a `retry_storm` and a `duplicate_tool_call`).
TokenLeak's dataset export already handles this the simple way: **one record
per finding** (`tokenleak.inspect.dataset.build_dataset_records`), each with
its own `candidate_label` and independently reviewable `verified_label`.
Overlapping findings share the same `session_id` but get distinct
`window_id`s. The benchmark evaluates each such record as its own,
single-label example — it does not attempt multi-label scoring (a window
"really being" two things at once) in v1. This keeps training/evaluation
simple and matches how the review workflow already presents each finding
separately.

## Rules that keep this benchmark honest

Straightforward to violate by accident, so stated explicitly:

- **Never auto-promote a heuristic label to ground truth.** Only
  `tokenleak dataset review` (a human, explicitly) sets `human_verified:
  true`. `tokenleak inspect --export-dataset` never does.
- **Never benchmark on unreviewed candidates.** `is_benchmark_ready` is the
  single gate, shared by `validate`, `split`, and `benchmark` — there's one
  place this rule lives, not three copies of it.
- **Never include rejected examples.** A rejection means the window itself
  is unusable as an example (bad extraction, ambiguous), not that it's
  "wrong" ground truth — it's excluded entirely, not scored as a miss.
- **Never modify labels based on benchmark results.** The benchmark reads a
  dataset; it never writes one. Improving a low score means fixing a
  detector's logic and re-running the benchmark to check, or sending more
  examples through review — never hand-editing `verified_label` to match
  what a detector already predicts.
- **Never tune detector thresholds against the test split.** Use
  `validation.jsonl` for that. The test split exists to produce one honest,
  reportable number per candidate system (deterministic baseline today;
  base local model and fine-tuned TokenLeak model later) — tuning against
  it defeats the purpose of having a held-out set at all.
- **Never use the test split to invent new heuristics.** A pattern noticed
  only by staring at test-split failures and turned into a new detector
  rule is a leak of the same kind as session-level leakage, just slower and
  by hand.

## Future comparisons this schema is designed for

`BenchmarkResult.to_dict()`'s `"system"` field (currently always
`{"name": "deterministic_tokenleak", "mode": "stored_prediction"}`) is the
part expected to vary as more systems are benchmarked the same way:

```
Deterministic TokenLeak   (this milestone)
        vs
Base local model          (future — a small pretrained model, unmodified)
        vs
TokenLeak fine-tuned model (future — trained on the reviewed dataset)
```

Everything else in the JSON contract (`dataset`, `labels`, `macro`,
`accuracy`, `confusion_matrix`) is designed to stay identical across all
three, so results become directly comparable without a schema change: run
`tokenleak benchmark test.jsonl` today for the deterministic baseline: a
future model runner writes the same shape with a different `system.name`.
