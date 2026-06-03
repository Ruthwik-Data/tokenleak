# TokenLeak

Find the bugs behind your LLM bill spikes.

TokenLeak is a local CLI tool that analyzes LLM usage logs and shows where your token budget leaked — expensive models, costly endpoints, runaway sessions, repeated agent loops, long prompts, and sudden cost spikes.

No dashboard. No SaaS. No API key required for local CSV analysis. Logs in, leak report out.

## Why TokenLeak?

LLM costs can spike fast.

An AI agent loops too many times.  
A prompt starts sending huge context.  
A model silently changes from a cheap model to GPT-4.  
One endpoint becomes the source of most of your bill.

TokenLeak helps developers answer one question:

> Where did my token budget go?

## Features

- Analyze LLM usage CSV files
- Compare current usage against a previous period
- Detect cost spikes
- Show top expensive models
- Show top expensive endpoints
- Show top expensive sessions or traces
- Flag possible agent loops
- Warn about long prompts
- Generate plain-text reports
- Export findings locally

## Quickstart

```bash
./tokenleak sample_usage.csv
