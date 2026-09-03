# TokenLeak model layer

This document covers `tokenleak model` and the inference abstraction behind
it: what it's for, what it isn't, how it stays local, and how it prevents
label leakage. It covers both an existing, off-the-shelf small model — a
*base local model* — and a checkpoint produced by `tokenleak train run`
(docs/TRAINING.md) — a *TokenLeak fine-tuned model*, run through the exact
same interface.

## Naming: base local model vs. TokenLeak model

This distinction is deliberate and load-bearing throughout the docs and code:

- **base local model** / `base_local_model` — an existing, off-the-shelf,
  unmodified small model (e.g. `gemma3:4b` pulled via Ollama, or a raw base
  checkpoint loaded via the `transformers` runtime), used to answer "how well
  can a model classify this without any TokenLeak-specific training?"
- **TokenLeak model** / `tokenleak_finetuned` — a checkpoint actually
  produced by `tokenleak train run` (docs/TRAINING.md): a real LoRA adapter
  trained on TokenLeak's own reviewed dataset, never just an untouched base
  model wearing a different `--system-name`. **Earning this name requires an
  actual training run to have happened** — `tokenleak train run` refuses to
  proceed (with a clear error, not a fabricated result) if the `[train]`
  extras aren't installed or the base model path doesn't exist locally.

Don't use "TokenLeak model" to refer to whatever `--model` you pass unless it
is genuinely the output directory of a `tokenleak train run` — a base model
run through the `transformers` runtime is still a base model, however
capable it turns out to be, and `--system-name` is just a label you choose;
it does not by itself make something a TokenLeak model.

## Why this milestone exists

The deterministic detectors (`tokenleak inspect`) can't predict `normal` —
by construction, a candidate record only exists because *some* detector
fired (see docs/DATASET.md). A model doesn't have that limitation: given
the same trace window, it can say "actually, nothing's wrong here." Before
spending effort fine-tuning a TokenLeak-specific model, it's worth knowing
how far an existing small model gets on its own. That's the whole scope of
this milestone: a fair evaluation harness, not a product feature.

## Local-only, no exceptions

- Inference happens over `localhost` HTTP only. `tokenleak.models.local.assert_localhost`
  checks the endpoint's hostname against `{localhost, 127.0.0.1, ::1}` in the
  runner's constructor — before any request is built — and there is no
  configuration path that skips this check. Passing `--endpoint
  http://example.com` raises immediately.
- No hosted-inference fallback exists. If the local runtime isn't running,
  the command fails with a clear error (see below) — it never silently
  tries something else.
- No API keys are read, required, or accepted.
- No model is downloaded automatically. `tokenleak model check` only
  queries what's already pulled locally; it never runs `ollama pull`.
- No telemetry. Nothing about a trace, a prediction, or a benchmark result
  leaves the machine unless you explicitly move a file yourself.

## Supported runtimes

### Ollama

Over its local HTTP API (`http://localhost:11434` by default), implemented
in `tokenleak.models.local.OllamaRunner` using only the standard library
(`urllib`) — no `requests`, no `ollama` client package, so supporting local
inference added zero new dependencies.

```bash
tokenleak model check --runtime ollama --model gemma3:4b
```

```
Runtime            ollama
Endpoint           http://localhost:11434
Model              gemma3:4b
Status             available
```

If Ollama isn't running:

```
Runtime            ollama
Endpoint           http://localhost:11434
Model              gemma3:4b
Status             unavailable

Local Ollama runtime not available at http://localhost:11434: ...
Start Ollama locally and try again.
```

TokenLeak never starts, installs, or configures Ollama for you.

### `transformers` — local process, no server

`tokenleak.models.local_transformers.TransformersRunner` loads a model
directly into the local Python process via Hugging Face Transformers,
instead of talking to a separate server. It's the runtime used for a
`tokenleak train run` checkpoint (docs/TRAINING.md), and also works for a
raw base model directory as an Ollama alternative:

```bash
# A raw base model directory (no metadata.json) -- runs as a base model.
tokenleak model check --runtime transformers --model /path/to/local/base-model

# A tokenleak train run checkpoint (metadata.json + adapter/ present) --
# TransformersRunner reads metadata.json to find the base model and loads
# the adapter on top of it via PEFT automatically.
tokenleak model benchmark datasets/tokenleak-v1/test.jsonl \
  --runtime transformers --model models/tokenleak-model-1 \
  --system-name tokenleak_finetuned --output benchmarks/tokenleak-model-1.json
```

Requires the `[train]` extras (`pip install -e ".[train]"`) — `check()`
reports this plainly, with the exact install command, rather than raising an
`ImportError` partway through a benchmark run. Heavy imports
(`torch`/`transformers`/`peft`) are lazy, touched only inside
`check()`/`_generate()`, so importing `tokenleak.models.local_transformers`
(and wiring `--runtime transformers` into the CLI) never requires the
extras until inference actually runs. Like Ollama, **no model is ever
downloaded automatically** — `AutoModelForCausalLM.from_pretrained` is only
called with the local path given, and `check()` reports `model_available:
false` for a path that doesn't exist rather than attempting to fetch it.

`--system-name` (both `model classify` and `model benchmark`) overrides the
reported system name — this is what turns the same runtime + a fine-tuned
checkpoint's directory into `"system": {"name": "tokenleak_finetuned", ...}`
in a benchmark result, instead of the default `"base_local_model"`. It's a
pure labeling choice; it doesn't change how inference runs.

### Adding another runtime

The abstraction (`tokenleak.models.base.BaseModelRunner`) exists precisely
so a new runtime (a llama.cpp-compatible local HTTP server, MLX, ...) can be
added without touching `model classify`, `model benchmark`, or the
dataset/training code. A new runtime only needs to implement two methods:

- `check() -> RuntimeStatus` — report availability without raising.
- `_generate(system_prompt, user_prompt) -> str` — return the model's raw
  text response, or raise `RuntimeUnavailableError`/`ModelTimeoutError`.

`BaseModelRunner.classify()` (prompt building, timing, response parsing,
turning any failure into a typed, never-raising `ModelPrediction`) is
shared and does not change. Register the new runtime in
`tokenleak.cli._build_runner` and add its name to `_SUPPORTED_RUNTIMES`.

## The classification task

The base model is a **strict classifier**, not a chatbot. Given one
compact trace window, it must return exactly one label from the taxonomy
plus a confidence and a one-sentence reason — nothing else. The taxonomy
matches `tokenleak.dataset.models.VERIFIED_LABELS`:

```
normal
retry_storm
duplicate_tool_call
context_bloat
runaway_loop
excessive_output
```

`unproductive_exploration` is not offered — same reasoning as the
deterministic detectors and the dataset taxonomy (docs/DATASET.md): it has
no reliable path into the reviewed dataset yet.

Critically, **the model is allowed — and expected — to answer `normal`**.
This is the one thing a base model can do that the deterministic detectors
structurally cannot (see docs/BENCHMARK.md's note on why `normal` can never
score a true positive for the rules baseline).

## Model input: what the model is allowed to see

`tokenleak.models.prompts.build_model_input` strips a dataset record down
to exactly:

```json
{
  "source": "claude_code",
  "events": [ /* trimmed TraceEvent dicts: tool calls, results, messages */ ],
  "features": { /* the full compute_trace_features() output */ }
}
```

**Never included** — checked directly by `tests/test_model_input.py`:

- `candidate_label`, `verified_label`, `review_status`, `human_verified` —
  the prediction and the ground truth themselves.
- `evidence`, `severity`, `recommendation`, `estimated_wasted_tokens`,
  `estimated_wasted_cost` — the deterministic detector's own conclusion and
  its supporting narrative. Even though these don't literally spell out a
  label name, showing them would hand the model the detector's answer
  wrapped in prose — an indirect leak that would make any benchmark
  comparison meaningless.
- `session_id` and, especially, `window_id` — **`window_id` embeds
  `candidate_label` in its own string** (e.g.
  `"sess_1:retry_storm:6"`). This is the easiest leak to miss, since it
  looks like an innocuous identifier. `ModelInput` keeps both fields for
  TokenLeak's own bookkeeping (matching a prediction back to its source
  record) but `to_prompt_dict()` — the only thing ever rendered into the
  prompt — excludes them entirely.

The rendered prompt is deterministic: the same record always produces
byte-identical prompt text (`json.dumps(..., sort_keys=True)`).

## Prompt versioning

`tokenleak.models.prompts.TOKENLEAK_CLASSIFIER_PROMPT_V1` is the current
(and only) system prompt, tracked as `prompt_version="v1"` on every
`ModelPrediction` and in every benchmark result's `system` block. It
instructs the model to: classify only the supplied window, prefer `normal`
when evidence is weak or absent, never invent unseen events, never state a
cost unless one is supplied, skip step-by-step reasoning, and respond with
JSON only (`{"label": ..., "confidence": ..., "reason": ...}`) — no
markdown fences, no surrounding text, no hidden chain-of-thought. A future
prompt revision gets a new version string (`v2`, ...) rather than mutating
`v1` in place, so old benchmark results stay attributable to the exact
prompt that produced them.

## Robust output parsing

Models don't reliably emit clean JSON. `tokenleak.models.parsing` never
raises on a bad response — it always returns a `ModelPrediction`, valid or
not:

| Situation | `error` |
|---|---|
| Empty or whitespace-only response | `empty_response` |
| No JSON object recoverable (plain text, JSON array/string instead of an object) | `unparseable_response` |
| JSON object present but no `label` key | `missing_label` |
| `label` present but not one of the six supported values | `unsupported_label` |
| `confidence` present but not a number in `[0, 1]` | `invalid_confidence` |

Valid JSON inside a markdown code fence (```` ```json ... ``` ````) or
surrounded by other text is recovered automatically. **An unsupported label
is never silently mapped to a supported one** — it's marked invalid and
counted as wrong (see docs/BENCHMARK.md's invalid-prediction handling).

## Runtime failure modes

`ModelPrediction.valid=False` also covers runtime-level failures, each with
its own `error` code so a benchmark's invalid-rate is diagnosable:

- `runtime_unavailable` — the endpoint refused the connection (Ollama not running).
- `timeout` — the endpoint was reachable but didn't respond in time.
- `runtime_error` — anything else unexpected from the runtime.

None of these ever raise out of `classify()` — a full benchmark run over
many records never aborts because one classification failed.

## `tokenleak model classify`: debugging one example

```bash
tokenleak model classify datasets/candidates.jsonl --index 0 --runtime ollama --model gemma3:4b
```

Loads one record, strips it to `ModelInput`, classifies it, and prints the
result — including, afterward, the record's `verified_label` for
comparison, explicitly labeled "ground truth — not shown to the model."
Useful for sanity-checking model behavior before running a full benchmark.

## `tokenleak model benchmark`: the baseline measurement

```bash
tokenleak model benchmark datasets/splits/test.jsonl --runtime ollama --model gemma3:4b \
  --output benchmarks/gemma3-4b-base.json
```

Reuses `tokenleak.benchmark.metrics` verbatim — the same precision/recall/
F1/confusion-matrix code `tokenleak benchmark` (the deterministic baseline)
uses — plus model-specific fields: invalid-prediction count/rate and
latency (mean/p50/p95, measured directly around each `_generate()` call,
never fabricated for records that weren't actually classified). See
docs/BENCHMARK.md for full methodology and how the two JSON contracts stay
compatible for `tokenleak benchmark compare`.

Fails fast with a clear error if the runtime or model isn't available —
it does not attempt to classify records with a dead runtime and report a
useless 0% score.

## Training data preparation

`tokenleak dataset prepare-training` (docs/DATASET.md) builds on the same
`build_model_input` used for inference, so a training example's input and
an inference-time prompt can never silently drift apart. The training
target comes solely from `verified_label` — never `candidate_label` (a
prediction) and never heuristic `evidence`/`recommendation` text (not
something a human wrote or confirmed).

## Fine-tuning a TokenLeak model

See docs/TRAINING.md for the full local LoRA fine-tuning pipeline
(`tokenleak dataset collect-claude`/`freeze`, `tokenleak train
check`/`run`/`merge`) that produces the checkpoint directory
`--runtime transformers --model <checkpoint> --system-name
tokenleak_finetuned` above loads.
