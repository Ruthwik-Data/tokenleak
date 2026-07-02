# TokenLeak Production Hardening Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Turn the TokenLeak prototype into a pip-installable, tested, CI-verified CLI published to PyPI, with 2026-credible externalized pricing — without changing core analysis behavior beyond the pricing accuracy fix.

**Architecture:** Move the flat scripts into a `src/tokenleak/` package with a console entry point. Keep `analyzer.py` as pure logic; extract presentation into `report.py`; add a `pricing.py` module backed by a dated, per-1M `pricing.json`. Add a pytest suite, GitHub Actions CI, and a tag-triggered PyPI publish workflow.

**Tech Stack:** Python 3.10+, Click (runtime), hatchling (build), pytest + ruff (dev), GitHub Actions, PyPI Trusted Publishing (OIDC).

## Global Constraints

- Python floor: **3.10**; CI matrix **3.10 / 3.11 / 3.12**.
- Runtime dependency: **`click` only** (pricing via stdlib `json`). Dev: `pytest`, `ruff`.
- License: **MIT**.
- `src/` layout; console entry point named **`tokenleak`**; version **0.1.0**.
- Pricing stored **per 1M tokens**; `get_cost` divides by 1_000_000. `pricing.json` carries `_meta.last_updated` + `_meta.sources`. Rates **sourced, not guessed** (Anthropic from claude-api reference; OpenAI/Gemini from official pricing pages).
- Preserve existing analysis behavior except: pricing accuracy, `by_model` top-10 truncation, `analyze-real` stdout cleanliness, deduped CLI error handling.
- TDD: failing test → verify fail → minimal impl → verify pass → commit. Frequent commits.
- Work on branch `harden-to-production`. Never commit to `main`.

---

## File Structure

- `pyproject.toml` (create) — metadata, deps, entry point, ruff/pytest config.
- `LICENSE` (create) — MIT.
- `src/tokenleak/__init__.py` (create) — `__version__ = "0.1.0"`.
- `src/tokenleak/pricing.py` (create) — load/merge pricing, `get_cost`.
- `src/tokenleak/data/pricing.json` (create) — 2026 rates, per-1M, dated.
- `src/tokenleak/analyzer.py` (move from root `analyzer.py`) — pure logic; delegates cost to `pricing`.
- `src/tokenleak/report.py` (create) — `print_report` extracted from `cli.py`.
- `src/tokenleak/cli.py` (move from root `cli.py`) — Click commands, `--pricing`, deduped errors.
- `tests/conftest.py`, `tests/fixtures/*.csv`, `tests/test_pricing.py`, `tests/test_analyzer.py`, `tests/test_cli.py` (create).
- `examples/*.csv` (curate 3 representative CSVs).
- `.github/workflows/ci.yml`, `.github/workflows/publish.yml` (create).
- `README.md` (rewrite), `CHANGELOG.md` (create), `.gitignore` (extend).
- **Delete:** root `analyzer.py`, `cli.py`, `tokenleak` (shell script), `QUICKSTART.md`, `requirements.txt`, all root `*.csv`, `test_out1/`, `test_out2/`, `test_reports/`.

---

### Task 1: Package scaffolding + entry point

Make the code an installable package that runs from any directory. This is the foundation; do it first so tests import the installed package.

**Files:**
- Create: `pyproject.toml`, `LICENSE`, `src/tokenleak/__init__.py`
- Move: root `analyzer.py` → `src/tokenleak/analyzer.py`, root `cli.py` → `src/tokenleak/cli.py`
- Delete: root `tokenleak` (shell script), `requirements.txt`

**Interfaces:**
- Produces: importable package `tokenleak` with `tokenleak.__version__`; console script `tokenleak` → `tokenleak.cli:cli`; `tokenleak.analyzer` and `tokenleak.cli` modules.

- [ ] **Step 1: Move source files into the package**

```bash
mkdir -p src/tokenleak/data
git mv analyzer.py src/tokenleak/analyzer.py
git mv cli.py src/tokenleak/cli.py
git rm tokenleak requirements.txt
```

- [ ] **Step 2: Fix the intra-package import in cli.py**

In `src/tokenleak/cli.py`, change the top import from implicit-relative to package-relative:

```python
# OLD:
from analyzer import load_csv, analyze, compare as compare_analysis, get_recommendations, normalize_csv
# NEW:
from tokenleak.analyzer import load_csv, analyze, compare as compare_analysis, get_recommendations, normalize_csv
```

- [ ] **Step 3: Create the package `__init__.py`**

```python
# src/tokenleak/__init__.py
__version__ = "0.1.0"
```

- [ ] **Step 4: Create `pyproject.toml`**

```toml
[build-system]
requires = ["hatchling"]
build-backend = "hatchling.build"

[project]
name = "tokenleak"
version = "0.1.0"
description = "Find the bugs behind your LLM bill spikes."
readme = "README.md"
requires-python = ">=3.10"
license = { text = "MIT" }
authors = [{ name = "Ruthvik" }]
keywords = ["llm", "cost", "observability", "tokens", "cli"]
classifiers = [
    "Programming Language :: Python :: 3",
    "License :: OSI Approved :: MIT License",
    "Environment :: Console",
]
dependencies = ["click>=8.1"]

[project.optional-dependencies]
dev = ["pytest>=8.0", "ruff>=0.5"]

[project.scripts]
tokenleak = "tokenleak.cli:cli"

[project.urls]
Homepage = "https://github.com/Ruthwik-Data/tokenleak"

[tool.hatch.build.targets.wheel]
packages = ["src/tokenleak"]

[tool.ruff]
line-length = 100

[tool.pytest.ini_options]
testpaths = ["tests"]
```

- [ ] **Step 5: Create `LICENSE` (MIT)**

Write the standard MIT License text with `Copyright (c) 2026 Ruthvik`.

- [ ] **Step 6: Install editable and verify the entry point runs from any directory**

Run:
```bash
pip install -e .
cd /tmp && tokenleak --help && cd -
```
Expected: help text listing `analyze` and `analyze-real`, with no import error (proves it no longer depends on CWD).

- [ ] **Step 7: Commit**

```bash
git add -A
git commit -m "build: package tokenleak with src layout, pyproject, and console entry point"
```

---

### Task 2: Repo cleanup + test fixtures + examples

Remove scratch files from the repo root; preserve a few representative CSVs as test fixtures and examples.

**Files:**
- Create: `tests/fixtures/openai_usage.csv`, `tests/fixtures/app_logs.csv`, `tests/fixtures/native_usage.csv`, `tests/fixtures/previous_usage.csv`, `examples/` (3 CSVs)
- Modify: `.gitignore`
- Delete: all root `*.csv`, `test_out1/`, `test_out2/`, `test_reports/`, `QUICKSTART.md`

- [ ] **Step 1: Preserve representative CSVs as fixtures and examples**

```bash
mkdir -p tests/fixtures
git mv examples/raw_openai_usage.csv tests/fixtures/openai_usage.csv
git mv examples/raw_app_logs.csv tests/fixtures/app_logs.csv
git mv examples/raw_previous_openai_usage.csv tests/fixtures/previous_usage.csv
git mv sample_usage.csv tests/fixtures/native_usage.csv
```

- [ ] **Step 2: Curate `examples/` down to 3 clear files**

Keep `examples/` with exactly three copies for users (native, openai-style, app-logs). Copy from fixtures:
```bash
cp tests/fixtures/native_usage.csv examples/native_usage.csv
cp tests/fixtures/openai_usage.csv examples/openai_usage.csv
cp tests/fixtures/app_logs.csv examples/app_logs.csv
```

- [ ] **Step 3: Delete all remaining root scratch files**

```bash
git rm bad.csv bad2.csv bad3.csv good_alt.csv previous_usage.csv real_usage.csv \
       sample_agent_waste.csv sample_normal_compare.csv sample_previous.csv \
       test_full.csv test_leak.csv QUICKSTART.md
git rm -r test_out1 test_out2 test_reports
```

- [ ] **Step 4: Extend `.gitignore`**

Append to `.gitignore`:
```
# build artifacts
build/
dist/
*.egg-info/
.pytest_cache/
.ruff_cache/
```

- [ ] **Step 5: Verify a clean root**

Run: `ls`
Expected: no stray `*.csv`, no `test_out*`/`test_reports`; `src/`, `tests/`, `examples/`, `docs/`, `pyproject.toml`, `LICENSE`, `.gitignore` present.

- [ ] **Step 6: Commit**

```bash
git add -A
git commit -m "chore: remove scratch CSVs/output dirs; keep fixtures + examples"
```

---

### Task 3: `pricing.py` + 2026 `pricing.json` (TDD)

Externalize pricing to a dated, per-1M JSON with real 2026 rates, plus a `get_cost` that flags unknown models.

**Files:**
- Create: `src/tokenleak/data/pricing.json`, `src/tokenleak/pricing.py`, `tests/test_pricing.py`

**Interfaces:**
- Produces:
  - `load_pricing(path: str | None = None) -> dict` — returns `{"models": {name: {"input": float, "output": float}}, "fallback": {"input": float, "output": float}, "_meta": {...}}`. With `path`, deep-merges the user file's `models` over the bundled ones.
  - `get_cost(model: str, tokens_in: int, tokens_out: int, pricing: dict) -> tuple[float, bool]` — prices per-1M; prefix-matches `key in model.lower()`; returns `(cost_usd, is_estimated)` where `is_estimated=True` when no model key matched (fallback rate used).

- [ ] **Step 1: Source current OpenAI + Gemini rates**

Anthropic rates are already verified (claude-api reference). Use WebSearch/WebFetch to confirm **current 2026 per-1M input/output USD** for: `gpt-4o`, `gpt-4o-mini`, `gpt-4.1`, `o3`/`o4-mini` (as published), `gpt-5`-tier if published; `gemini-2.5-pro`, `gemini-2.5-flash`. Record the source URL + date. Do not write a rate you could not source — omit that model instead.

- [ ] **Step 2: Create `src/tokenleak/data/pricing.json`**

Per-1M USD. Anthropic values are locked; fill OpenAI/Gemini from Step 1. Structure:

```json
{
  "_meta": {
    "unit": "usd_per_1m_tokens",
    "last_updated": "2026-07-01",
    "sources": {
      "anthropic": "claude-api reference (cached 2026-06-24)",
      "openai": "<official pricing URL + date>",
      "google": "<official pricing URL + date>"
    }
  },
  "fallback": { "input": 5.0, "output": 15.0 },
  "models": {
    "claude-opus-4-8": { "input": 5.0, "output": 25.0 },
    "claude-opus-4-7": { "input": 5.0, "output": 25.0 },
    "claude-opus-4-6": { "input": 5.0, "output": 25.0 },
    "claude-sonnet-5": { "input": 3.0, "output": 15.0 },
    "claude-sonnet-4-6": { "input": 3.0, "output": 15.0 },
    "claude-haiku-4-5": { "input": 1.0, "output": 5.0 },
    "claude-fable-5": { "input": 10.0, "output": 50.0 }
  }
}
```
Add the sourced `gpt-*` and `gemini-*` entries to `models`. Legacy aliases (`gpt-4`, `gpt-3.5`, `claude-3-*`) may be added if still needed for old CSVs, but with current rates or clearly marked.

- [ ] **Step 3: Write failing tests**

```python
# tests/test_pricing.py
import json
import pytest
from tokenleak.pricing import load_pricing, get_cost


def test_bundled_pricing_has_meta_and_models():
    p = load_pricing()
    assert p["_meta"]["unit"] == "usd_per_1m_tokens"
    assert "claude-opus-4-8" in p["models"]


def test_known_model_cost_per_million():
    p = load_pricing()
    cost, estimated = get_cost("claude-opus-4-8", 1_000_000, 1_000_000, p)
    assert cost == pytest.approx(30.0)  # 5 in + 25 out
    assert estimated is False


def test_prefix_match_on_model_string():
    p = load_pricing()
    cost, estimated = get_cost("claude-opus-4-8-20260101", 1_000_000, 0, p)
    assert cost == pytest.approx(5.0)
    assert estimated is False


def test_unknown_model_flags_estimated():
    p = load_pricing()
    cost, estimated = get_cost("totally-made-up-model", 1_000_000, 0, p)
    assert estimated is True
    assert cost == pytest.approx(p["fallback"]["input"])


def test_user_override_merges(tmp_path):
    override = tmp_path / "custom.json"
    override.write_text(json.dumps({"models": {"my-model": {"input": 1.0, "output": 2.0}}}))
    p = load_pricing(str(override))
    assert "my-model" in p["models"]
    assert "claude-opus-4-8" in p["models"]  # bundled still present
    cost, estimated = get_cost("my-model", 1_000_000, 1_000_000, p)
    assert cost == pytest.approx(3.0)
    assert estimated is False


def test_malformed_pricing_file_raises(tmp_path):
    bad = tmp_path / "bad.json"
    bad.write_text("{ not json")
    with pytest.raises(ValueError):
        load_pricing(str(bad))
```

- [ ] **Step 4: Run tests to verify they fail**

Run: `pytest tests/test_pricing.py -v`
Expected: FAIL (`ModuleNotFoundError: tokenleak.pricing`).

- [ ] **Step 5: Implement `src/tokenleak/pricing.py`**

```python
import json
from importlib import resources


def load_pricing(path: str | None = None) -> dict:
    """Load bundled pricing; if path given, deep-merge its models over the defaults."""
    with resources.files("tokenleak.data").joinpath("pricing.json").open("r") as f:
        pricing = json.load(f)

    if path:
        try:
            with open(path, "r") as f:
                user = json.load(f)
        except (json.JSONDecodeError, OSError) as e:
            raise ValueError(f"Could not read pricing file '{path}': {e}")
        pricing.setdefault("models", {}).update(user.get("models", {}))
        if "fallback" in user:
            pricing["fallback"] = user["fallback"]

    return pricing


def get_cost(model: str, tokens_in: int, tokens_out: int, pricing: dict) -> tuple[float, bool]:
    """Return (cost_usd, is_estimated). Rates are per 1M tokens; prefix-match model."""
    model_lower = (model or "").lower()
    for key, rates in pricing["models"].items():
        if key in model_lower:
            cost = (tokens_in * rates["input"] + tokens_out * rates["output"]) / 1_000_000
            return cost, False
    fb = pricing["fallback"]
    cost = (tokens_in * fb["input"] + tokens_out * fb["output"]) / 1_000_000
    return cost, True
```

- [ ] **Step 6: Run tests to verify they pass**

Run: `pytest tests/test_pricing.py -v`
Expected: PASS (6 passed).

- [ ] **Step 7: Commit**

```bash
git add src/tokenleak/pricing.py src/tokenleak/data/pricing.json tests/test_pricing.py
git commit -m "feat: externalized per-1M pricing with 2026 rates and unknown-model flag"
```

---

### Task 4: Wire `analyzer.py` to `pricing` + track estimated models (TDD)

Replace the hardcoded `PRICING`/`get_cost` in `analyzer.py` with calls into `pricing`, track which models were estimated, and truncate `by_model` to top-10.

**Files:**
- Modify: `src/tokenleak/analyzer.py`
- Create/extend: `tests/test_analyzer.py`, `tests/conftest.py`

**Interfaces:**
- Consumes: `tokenleak.pricing.load_pricing`, `tokenleak.pricing.get_cost`.
- Produces:
  - `load_csv(filepath: str, pricing: dict | None = None) -> list[dict]` — same as today but computes missing costs via `pricing.get_cost`; when `pricing` is `None`, calls `load_pricing()` internally.
  - `analyze(records: list[dict]) -> dict` — same keys as today, plus `"estimated_models": list[str]` (unknown models seen), and `by_model` truncated to top 10.

- [ ] **Step 1: Add a conftest fixture for the loaded pricing**

```python
# tests/conftest.py
import pytest
from tokenleak.pricing import load_pricing


@pytest.fixture
def pricing():
    return load_pricing()
```

- [ ] **Step 2: Write failing tests**

```python
# tests/test_analyzer.py
from tokenleak.analyzer import load_csv, analyze


def _write(tmp_path, rows, header):
    p = tmp_path / "u.csv"
    p.write_text(header + "\n" + "\n".join(rows))
    return str(p)


def test_missing_cost_computed_from_pricing(tmp_path, pricing):
    # native format, no cost column -> cost derived from tokens
    csv = _write(
        tmp_path,
        ["2026-06-01T00:00:00Z,claude-opus-4-8,/v1/chat,sess_1,1000000,0"],
        "timestamp,model,endpoint,session_id,tokens_in,tokens_out",
    )
    records = load_csv(csv, pricing)
    assert float(records[0]["cost"]) > 0


def test_analyze_flags_estimated_models(tmp_path, pricing):
    csv = _write(
        tmp_path,
        ["2026-06-01T00:00:00Z,made-up-model,/v1/chat,sess_1,1000,10"],
        "timestamp,model,endpoint,session_id,tokens_in,tokens_out",
    )
    result = analyze(load_csv(csv, pricing))
    assert "made-up-model" in result["estimated_models"]


def test_by_model_truncated_to_ten(tmp_path, pricing):
    rows = [
        f"2026-06-01T00:00:00Z,claude-opus-4-8,/v1/chat,sess_{i},{100*(i+1)},10"
        for i in range(15)
    ]
    # 15 distinct models to force truncation
    rows = [
        f"2026-06-01T00:00:00Z,model-{i},/v1/chat,sess_{i},{100*(i+1)},10"
        for i in range(15)
    ]
    csv = _write(tmp_path, rows, "timestamp,model,endpoint,session_id,tokens_in,tokens_out")
    result = analyze(load_csv(csv, pricing))
    assert len(result["by_model"]) == 10
```

- [ ] **Step 3: Run tests to verify they fail**

Run: `pytest tests/test_analyzer.py -v`
Expected: FAIL (`load_csv()` takes 1 arg / `estimated_models` KeyError).

- [ ] **Step 4: Modify `analyzer.py`**

At top of `src/tokenleak/analyzer.py`, remove the hardcoded `PRICING` dict and the local `get_cost`, and import from pricing:

```python
from tokenleak.pricing import load_pricing, get_cost
```

Change `load_csv` signature and the cost-fill branch:

```python
def load_csv(filepath: str, pricing: dict | None = None) -> list[dict]:
    if pricing is None:
        pricing = load_pricing()
    records = []
    with open(filepath, "r") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames:
            raise ValueError("CSV file is empty")
        missing = validate_csv_columns(reader.fieldnames)
        if missing:
            raise ValueError(
                "Missing required columns: model, endpoint, "
                "prompt_tokens/tokens_in, completion_tokens/tokens_out, "
                "session_id/trace_id"
            )
        for row in reader:
            row = normalize_columns(row)
            if "session_id" not in row or not row.get("session_id"):
                raise ValueError("session_id or trace_id is required for every row")
            if "cost" not in row or not row.get("cost"):
                tokens_in = int(row.get("tokens_in", 0) or 0)
                tokens_out = int(row.get("tokens_out", 0) or 0)
                model = row.get("model", "unknown")
                cost, estimated = get_cost(model, tokens_in, tokens_out, pricing)
                row["cost"] = str(cost)
                row["_cost_estimated"] = estimated
            else:
                row["cost"] = str(float(row["cost"]))
                row["_cost_estimated"] = False
            records.append(row)
    return records
```

In `analyze`, collect estimated models and truncate `by_model`. Add inside the record loop:

```python
        if record.get("_cost_estimated"):
            estimated_models.add(model)
```

Initialize `estimated_models = set()` before the loop, truncate `by_model` to 10 in the return dict, and add the key:

```python
        "by_model": dict(sorted(by_model.items(), key=lambda x: x[1], reverse=True)[:10]),
        ...
        "estimated_models": sorted(estimated_models),
```

- [ ] **Step 5: Run tests to verify they pass**

Run: `pytest tests/test_analyzer.py -v`
Expected: PASS (3 passed).

- [ ] **Step 6: Commit**

```bash
git add src/tokenleak/analyzer.py tests/test_analyzer.py tests/conftest.py
git commit -m "feat: delegate cost to pricing module; flag estimated models; cap by_model at 10"
```

---

### Task 5: Extract `report.py` from `cli.py` + estimated-models section

Move `print_report` into its own module and add a section that lists any estimated (unknown) models.

**Files:**
- Create: `src/tokenleak/report.py`
- Modify: `src/tokenleak/cli.py` (remove `print_report` + helpers, import from report)

**Interfaces:**
- Consumes: analyze result dict (with `estimated_models`), comparison dict.
- Produces: `print_report(current: dict, comparison: dict | None = None, output_path: str | None = None) -> None` (same signature and output-path semantics as today), now also rendering an "⚠️ ESTIMATED (UNKNOWN) MODELS" section when `current["estimated_models"]` is non-empty.

- [ ] **Step 1: Create `src/tokenleak/report.py`**

Move the `format_currency`, `format_percent`, `format_thousands`, and `print_report` functions verbatim from `cli.py` into `report.py`, adding `import os` and `import click` at the top. Then insert this block into `print_report` immediately before the RECOMMENDATIONS section:

```python
    estimated = current.get("estimated_models", [])
    if estimated:
        lines.append("⚠️  ESTIMATED (UNKNOWN) MODELS")
        lines.append("-" * 70)
        lines.append("  These models are not in the pricing table; cost is a fallback estimate:")
        for m in estimated[:10]:
            lines.append(f"    - {m}")
        lines.append("  Pass --pricing <file> with real rates for accuracy.")
        lines.append("")
```

- [ ] **Step 2: Write a failing test for the estimated section**

```python
# tests/test_cli.py  (create with this first test)
from click.testing import CliRunner
from tokenleak.cli import cli


def test_analyze_reports_estimated_models(tmp_path):
    csv = tmp_path / "u.csv"
    csv.write_text(
        "timestamp,model,endpoint,session_id,tokens_in,tokens_out\n"
        "2026-06-01T00:00:00Z,made-up-model,/v1/chat,sess_1,1000,10\n"
    )
    result = CliRunner().invoke(cli, ["analyze", str(csv)])
    assert result.exit_code == 0
    assert "ESTIMATED (UNKNOWN) MODELS" in result.output
    assert "made-up-model" in result.output
```

- [ ] **Step 3: Run to verify it fails**

Run: `pytest tests/test_cli.py::test_analyze_reports_estimated_models -v`
Expected: FAIL (section not rendered yet, or import error).

- [ ] **Step 4: Update `cli.py` to import from `report`**

In `src/tokenleak/cli.py`, delete the moved functions and add:

```python
from tokenleak.report import print_report
```

- [ ] **Step 5: Run to verify it passes**

Run: `pytest tests/test_cli.py::test_analyze_reports_estimated_models -v`
Expected: PASS.

- [ ] **Step 6: Commit**

```bash
git add src/tokenleak/report.py src/tokenleak/cli.py tests/test_cli.py
git commit -m "refactor: extract report.py; add estimated-models section to report"
```

---

### Task 6: `cli.py` — `--pricing` option, deduped errors, clean `analyze-real` stdout (TDD)

Add the shared `--pricing` option, collapse the duplicated try/except, and stop `analyze-real` from writing normalized files when only stdout is requested.

**Files:**
- Modify: `src/tokenleak/cli.py`
- Extend: `tests/test_cli.py`

**Interfaces:**
- Consumes: `tokenleak.analyzer.load_csv(path, pricing)`, `tokenleak.pricing.load_pricing`.
- Produces: `analyze` and `analyze-real` each accept `--pricing <file>`; `analyze-real` without `--out` prints to stdout and writes no `normalized_*.csv`.

- [ ] **Step 1: Write failing tests**

Append to `tests/test_cli.py`:

```python
import os


def test_analyze_real_stdout_writes_no_files(tmp_path):
    raw = tmp_path / "raw.csv"
    raw.write_text(
        "timestamp,model,input_tokens,output_tokens,num_requests,cost_usd\n"
        "2026-06-01T00:00:00Z,claude-opus-4-8,8000,3000,3,0.33\n"
    )
    result = CliRunner().invoke(cli, ["analyze-real", str(raw)])
    assert result.exit_code == 0
    # no normalized files leaked into the CWD/tmp dir
    assert not (tmp_path / "normalized_current.csv").exists()


def test_pricing_override_option(tmp_path):
    csv = tmp_path / "u.csv"
    csv.write_text(
        "timestamp,model,endpoint,session_id,tokens_in,tokens_out\n"
        "2026-06-01T00:00:00Z,my-model,/v1/chat,sess_1,1000000,0\n"
    )
    override = tmp_path / "p.json"
    override.write_text('{"models": {"my-model": {"input": 2.0, "output": 4.0}}}')
    result = CliRunner().invoke(cli, ["analyze", str(csv), "--pricing", str(override)])
    assert result.exit_code == 0
    assert "ESTIMATED (UNKNOWN) MODELS" not in result.output  # now known
```

- [ ] **Step 2: Run to verify they fail**

Run: `pytest tests/test_cli.py -k "stdout or override" -v`
Expected: FAIL (no `--pricing` option; `analyze-real` writes files).

- [ ] **Step 3: Refactor `cli.py`**

Add a shared error-handling helper and pricing option. Replace the two duplicated try/except bodies with:

```python
import click
from tokenleak.analyzer import load_csv, analyze, compare as compare_analysis, normalize_csv
from tokenleak.pricing import load_pricing
from tokenleak.report import print_report


def _run(fn):
    try:
        fn()
    except FileNotFoundError as e:
        click.echo(f"Error: File not found - {e}", err=True)
        raise SystemExit(1)
    except ValueError as e:
        click.echo(f"Error: {e}", err=True)
        raise SystemExit(1)
```

Add `--pricing` to both commands and load it once per invocation:

```python
@click.option("--pricing", "pricing_path", type=click.Path(exists=True), default=None,
              help="Custom pricing JSON (overrides bundled rates)")
```

In `analyze_command`, wrap the body in `_run(...)` and pass `pricing`:

```python
def analyze_command(input_csv, compare, out, pricing_path):
    def body():
        pricing = load_pricing(pricing_path)
        current = analyze(load_csv(input_csv, pricing))
        comparison = None
        if compare:
            comparison = compare_analysis(current, analyze(load_csv(compare, pricing)))
        print_report(current, comparison, out)
    _run(body)
```

In `analyze_real_command`, only create `output_dir`/normalized paths when `out` is set; when `out` is `None`, normalize into a `tempfile.TemporaryDirectory()` and print to stdout:

```python
def analyze_real_command(input_csv, compare, out, pricing_path):
    def body():
        import tempfile
        pricing = load_pricing(pricing_path)
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = out or tmp
            if out:
                os.makedirs(out_dir, exist_ok=True)
            norm_cur = os.path.join(out_dir, "normalized_current.csv")
            normalize_csv(input_csv, norm_cur)
            norm_prev = None
            if compare:
                norm_prev = os.path.join(out_dir, "normalized_previous.csv")
                normalize_csv(compare, norm_prev)
            current = analyze(load_csv(norm_cur, pricing))
            comparison = None
            if norm_prev:
                comparison = compare_analysis(current, analyze(load_csv(norm_prev, pricing)))
            report_path = os.path.join(out_dir, "analysis.txt") if out else None
            print_report(current, comparison, report_path)
    _run(body)
```

- [ ] **Step 4: Run to verify they pass**

Run: `pytest tests/test_cli.py -v`
Expected: PASS (all cli tests).

- [ ] **Step 5: Run the whole suite**

Run: `pytest -v`
Expected: PASS (all tests across pricing/analyzer/cli).

- [ ] **Step 6: Commit**

```bash
git add src/tokenleak/cli.py tests/test_cli.py
git commit -m "feat: add --pricing option; dedupe CLI error handling; clean analyze-real stdout"
```

---

### Task 7: CI workflow (ruff + pytest matrix)

Add GitHub Actions running lint + tests on push/PR across 3.10/3.11/3.12.

**Files:**
- Create: `.github/workflows/ci.yml`

- [ ] **Step 1: Run ruff and pytest locally first (fix any findings)**

Run:
```bash
pip install -e ".[dev]"
ruff check .
pytest -v
```
Expected: `ruff check` clean (fix reported issues), all tests pass.

- [ ] **Step 2: Create `.github/workflows/ci.yml`**

```yaml
name: CI
on:
  push:
    branches: ["**"]
  pull_request:

jobs:
  test:
    runs-on: ubuntu-latest
    strategy:
      matrix:
        python-version: ["3.10", "3.11", "3.12"]
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with:
          python-version: ${{ matrix.python-version }}
      - run: pip install -e ".[dev]"
      - run: ruff check .
      - run: pytest -v
```

- [ ] **Step 3: Commit**

```bash
git add .github/workflows/ci.yml
git commit -m "ci: lint + test matrix on 3.10/3.11/3.12"
```

---

### Task 8: PyPI publish workflow + README/CHANGELOG + build validation

Add a tag-triggered Trusted-Publishing workflow, rewrite the README, add a CHANGELOG, and validate the built artifacts locally.

**Files:**
- Create: `.github/workflows/publish.yml`, `CHANGELOG.md`
- Rewrite: `README.md`

- [ ] **Step 1: Create `.github/workflows/publish.yml`**

```yaml
name: Publish
on:
  push:
    tags: ["v*"]

jobs:
  publish:
    runs-on: ubuntu-latest
    environment: pypi
    permissions:
      id-token: write   # OIDC for Trusted Publishing
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with:
          python-version: "3.12"
      - run: pip install build
      - run: python -m build
      - uses: pypa/gh-action-pypi-publish@release/v1
```

- [ ] **Step 2: Rewrite `README.md`**

Include: one-line pitch; a CI badge (`![CI](https://github.com/Ruthwik-Data/tokenleak/actions/workflows/ci.yml/badge.svg)`); **Install** (`pip install tokenleak`); **Usage** (`tokenleak analyze <csv>`, `--compare`, `analyze-real`, `--out`, `--pricing`); supported CSV formats; example output; a short **Pricing** note (per-1M, 2026 rates, `--pricing` override, unknown-model warning); **Architecture** (analyzer/pricing/report/cli); **Development** (`pip install -e ".[dev]"`, `pytest`, `ruff check .`); License: MIT.

- [ ] **Step 3: Create `CHANGELOG.md`**

```markdown
# Changelog

## 0.1.0 — 2026-07-01
- First packaged release: pip-installable CLI with `tokenleak` entry point.
- Externalized per-1M pricing (2026 rates) with `--pricing` override and unknown-model warnings.
- Test suite (pytest), CI (GitHub Actions, 3.10–3.12), and PyPI publish workflow.
```

- [ ] **Step 4: Build and validate the artifacts locally**

Run:
```bash
pip install build twine
python -m build
twine check dist/*
```
Expected: builds an sdist + wheel; `twine check` reports `PASSED` for both.

- [ ] **Step 5: Verify the wheel installs and runs in a clean venv**

Run:
```bash
python -m venv /tmp/tlverify && /tmp/tlverify/bin/pip install dist/*.whl
/tmp/tlverify/bin/tokenleak analyze examples/native_usage.csv
```
Expected: report prints; no import/CWD errors.

- [ ] **Step 6: Commit**

```bash
git add README.md CHANGELOG.md .github/workflows/publish.yml
git commit -m "docs+ci: rewrite README, add CHANGELOG and PyPI publish workflow"
```

- [ ] **Step 7: Hand off first publish to the user**

Do **not** tag/publish. Tell the user: on PyPI, configure a Trusted Publisher for `tokenleak` (repo `Ruthwik-Data/tokenleak`, workflow `publish.yml`, environment `pypi`), then `git push` the branch, merge, and `git tag v0.1.0 && git push --tags` to trigger the first publish.

---

## Self-Review

- **Spec coverage:** packaging+entry point (T1), repo cleanup/fixtures (T2), externalized 2026 pricing + unknown-model warning (T3), analyzer delegation + by_model top-10 (T4), report extraction + estimated section (T5), `--pricing` + deduped errors + analyze-real stdout fix (T6), CI matrix (T7), PyPI publish + README + CHANGELOG + build validation (T8). All spec success criteria map to a task.
- **Placeholder scan:** pricing.json OpenAI/Gemini values are intentionally sourced at implementation (T3 Step 1) — a documented action with a concrete method, not a vague TODO; Anthropic values are concrete. No other placeholders.
- **Type consistency:** `load_csv(path, pricing=None)`, `get_cost(...) -> (cost, is_estimated)`, `load_pricing(path=None)`, `analyze(...) -> {... "estimated_models": [...]}`, `print_report(current, comparison=None, output_path=None)` used consistently across tasks.
