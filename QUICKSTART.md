# TokenLeak Quick Start

## Installation

```bash
git clone https://github.com/ruthvik/tokenleak.git
cd tokenleak
pip install -r requirements.txt
chmod +x tokenleak
```

## One-Command Real Data Analysis ⭐

```bash
./tokenleak analyze-real raw_openai_usage.csv --compare raw_previous_usage.csv --out reports/
```

This command auto-detects your CSV format, normalizes it, runs analysis, and saves:
- `reports/analysis.txt` — Human-readable report
- `reports/normalized_current.csv` — Normalized current data
- `reports/normalized_previous.csv` — Normalized previous data

## Basic Commands

### Analyze current usage
```bash
./tokenleak analyze usage.csv
```

### Compare current vs. previous
```bash
./tokenleak analyze usage.csv --compare previous.csv
```

### Auto-detect and normalize (any format)
```bash
./tokenleak analyze-real raw_data.csv --out reports/
```

### Save report to file
```bash
./tokenleak analyze usage.csv --out report.txt
```

### Save to directory
```bash
./tokenleak analyze usage.csv --out reports/
# Creates: reports/analysis.txt
```

## Supported CSV Formats

TokenLeak auto-detects these formats:

**OpenAI Export** (from OpenAI billing)
```csv
timestamp,model,input_tokens,output_tokens,num_requests,cost_usd
2026-06-03T10:00:00Z,gpt-4,8000,3000,3,0.3300
```

**Generic App Logs** (from your application)
```csv
timestamp,model,route,user,session,prompt_tokens,completion_tokens,cost
2026-06-03T10:00:00Z,gpt-4,/api/chat,user_001,sess_001,1500,500,0.0585
```

**TokenLeak Native** (already normalized)
```csv
timestamp,model,endpoint,session_id,tokens_in,tokens_out,cost
2026-06-03T10:00:00Z,gpt-4,/v1/chat/completions,sess_001,1500,500,0.0585
```

## Example Output

```
TOTAL COST
----------------------------------------------------------------------
  Current:      $2.42
  Previous:     $0.11
  Change:       🔴 SPIKE $2.31 (2135.9%)
  Requests:     7
  Tokens (in):  82,000
  Tokens (out): 9,200

TOP EXPENSIVE MODELS
----------------------------------------------------------------------
  1. gpt-4                                           $2.41 ( 99.7%)
  2. gpt-3.5-turbo                                   $0.01 (  0.3%)

⚠️  LONG PROMPT WARNING
----------------------------------------------------------------------
  Average input tokens: 11,714
  Consider chunking or summarizing inputs
```

## Test with Examples

```bash
# Test with OpenAI-style data
./tokenleak analyze-real examples/raw_openai_usage.csv \
  --compare examples/raw_previous_openai_usage.csv \
  --out reports/

# Test with generic app logs
./tokenleak analyze-real examples/raw_app_logs.csv --out reports/
```

## Features

✅ **Auto-detect CSV format** — Works with OpenAI, generic logs, or native  
✅ **Compare periods** — Spot cost spikes  
✅ **Detect agent loops** — Find runaway AI sessions  
✅ **Top expenses** — By model, endpoint, session  
✅ **Smart warnings** — Long prompts, cost alerts, recommendations  
✅ **No auth needed** — Local-first, zero cloud dependency  

## Next Steps

See [README.md](README.md) for detailed documentation and architecture.
