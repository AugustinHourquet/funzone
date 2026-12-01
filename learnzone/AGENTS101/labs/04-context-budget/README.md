# Lab 04: a toy harness with a context budget

About 15 minutes. One long extraction task, one toy harness. You shrink the context budget, turn compaction on, give the agent a notes file, and watch it lose or keep the thread.

## Setup

Needs `uv` and Python 3.11 or later. Standard library only: nothing to install, no account, no network.

```
cd labs/04-context-budget
uv run lab.py
```

## The task

Extract 12 KPIs from a 20-section annual report of a fictional company (`fixtures/report.json`). The agent reads one section per step with `read_section`, 20 steps, then gives its answer in one final call.

- 8 KPIs are amounts the report prints in EUR thousands (revenue, EBITDA, EBIT, net income, operating cash flow, net debt, capex, total assets). The answer wants EUR.
- 1 KPI is derived from amounts: revenue growth.
- 3 KPIs do not depend on the units: headcount, EBITDA margin %, EPS (printed in EUR).

Two facts carry the thread:

- **Units.** Section 2 says "All amounts in EUR thousands". Without it, every amount comes out 1,000x too small.
- **Restatement.** Section 7 says 2025 revenue was restated from 812,400 to 798,100. Without it, revenue growth is computed on the old figure: 4.01% instead of 5.88%.

## The toy harness

All of it is in `lab.py`, class `Harness`:

- **Context assembler.** Each call sends fixed slots (system prompt 1,500 + tool definitions 2,500 + task 1,000 = 5,000 tokens), then `notes.json` if it is on, then the history. An output reserve of 2,000 tokens must also fit.
- **Budget check.** `prompt + output reserve <= --budget`.
- **Sliding window.** When over budget, the oldest step leaves the window. Always on, as a last resort.
- **Compaction hook** (`--compaction on`). Above 80% of the budget, every step except the last 2 is replaced by one summary of 1,500 tokens. Each compaction is one extra model call. This is the TODO.
- **Notes file** (`--notes on`). The agent gets a `write_note` tool. The harness keeps `notes.json` outside the history, capped at 1,000 tokens, and re-injects it on every call.
- **max_steps.** 30 agent calls (`MAX_MODEL_CALLS`).

Flags: `--budget N` (or a comma list such as `128000,32000`), `--compaction off|on|off,on`, `--notes off|on|off,on`, `--trace`. With a comma list the runs print side by side (at most 4). A single run also prints its trace: one line per model call, plus the steps that left the window and the compactions.

Knobs at the top of `lab.py`: `COMPACT_AT` (0.8), `KEEP_RAW` (2), `NOTES_CAP_TOKENS` (1,000), `MAX_MODEL_CALLS` (30).

## What the numbers are

- **Offline by default, everything simulated.** A fake model client follows a fixed script, keyed by call index: call k reads section k+1, and the last call answers. If it has `write_note`, it saves the units and the restatement right after reading them. Its final answer is computed only from what is still in its context window: raw sections, summaries and `notes.json`.
- **Every token count is a design value** from `fixtures/model.json`: 4,000 tokens per section, 200 per model output, 1,500 per summary. None of them is a measurement of a real model.
- **The summary is deliberately lossy.** The fake summariser keeps the units and the running KPI table but drops the restatement (`summary_policy` in `fixtures/model.json`). This shows that compaction can lose facts. It does not claim that a given model summarises this way.
- **The thresholds are design values too**: 80% trigger, last 2 steps kept, 1,000-token notes cap. No source gives them.
- **Latency is simulated**: 400 ms plus 20 ms per output token per model call, 10 ms per tool call. Nothing sleeps.
- **Cost** is tokens times the Mistral Large 4 list price: 0.7 per million input tokens and 2.1 per million output tokens, recorded from https://docs.mistral.ai/inference/pricing on 2026-11-12. The page shows "$" and has a USD/EUR toggle: confirm the currency by eye. Prices change. The constants are at the top of `lab.py`.
- `peak_context` is the largest prompt sent in one call. `facts_lost` says whether "EUR thousands" and "798,100" are still in the final call's context, and how many KPIs came back null.

## Experiment 1: shrink the budget, no compaction

Change:

```
uv run lab.py --budget 128000,32000
```

Predict first: at which step does the 32k run first drop a step from its window? Which KPIs will be wrong, and how?

Look for:
- `turns_dropped` and `fields_correct` in the two columns. Run `uv run lab.py --budget 32000` for the trace.
- The first drop comes right after step 6: 5,000 + 2,000 + 6 x 4,200 = 32,200 > 32,000. From there, each new step pushes the oldest one out.
- At the final call only steps 16 to 20 are left. The KPI table: 7 KPIs null, 3 amounts `x1000 off` because "EUR thousands" left the window with section 2, and only the 2 KPIs that do not need units are right.
- The 128k run: peak 89,000 and 987,000 input tokens in total, because every call re-sends the whole history.

## Experiment 2: turn compaction on

First write the TODO (see below). Then:

```
uv run lab.py --budget 32000 --compaction off,on
```

Predict first: how many KPIs come back? Does compaction cost or save tokens compared with the 128k run of experiment 1?

Look for:
- `fields_correct` and `facts_lost`. Read the printed "last compaction summary": it keeps the units and the KPI table, not the restatement. Revenue growth is wrong.
- `compactions` and `model_calls`: each compaction is one more model call, with 1,500 output tokens. Compare `total_output_tokens` and `latency_ms` with the compaction-off run.
- `total_input_tokens` against 987,000 for the 128k run. The trace (`--trace`) shows where each compaction happened.

## Experiment 3: add the notes file

```
uv run lab.py --budget 32000 --compaction on --notes off,on
```

Predict first: does the restatement survive the next compaction? What does the notes file cost per call?

Look for:
- `fields_correct` and `facts_lost`, and the printed `notes.json`: it holds the units and the restatement, outside the history.
- `peak_context` and `total_input_tokens` rise a little: the notes are re-sent on every call. Total input is still far below the 128k run.
- Before you write the TODO, try the same command: the notes still rescue the units on the 3 amounts left in the window, but the sliding window has already thrown away 7 KPIs.

## The TODO

One TODO, in `Harness.maybe_compact()`. Before you fill it, `--compaction on` does nothing: the harness falls back to the sliding window and prints a note under the table. Experiment 1 does not need it. `uv run check.py` confirms it: for `--budget 32000 --compaction on`, no call exceeds the budget, at least one compaction happens, the final context contains "EUR thousands", and 11/12 fields are correct. It also checks the fixture arithmetic. It exits 1 until the TODO is done.

## Optional: run against a real model

Not needed for the lab. Results will differ from the fixtures and from one run to the next. The live path has not been tested against a real model, and the default endpoint in `lab.py` is unverified (`TODO(source)`): confirm it in the Mistral API docs first.

Put your key in a `.env` file at the repo root (git ignores it). The lab finds it on its own by searching up from its folder:

```
MISTRAL_API_KEY=...
```

```
uv run lab.py --live --budget 32000 --compaction on --notes on
```

- `--live` uses `mistral-small-latest` by default. Override it with `--model <model-id>`. The cost constants describe Mistral Large 4: change them if you want the cost column to match your model.
- A `MISTRAL_API_KEY` already exported in your shell takes precedence over `.env`.
- `--base-url` points the lab at any OpenAI-compatible endpoint, for example a local vLLM server: `--base-url http://localhost:8000/v1`. No API key is needed in that case, and `MISTRAL_API_KEY` is never sent to that endpoint.
- The budget logic still counts the design sizes (4,000 tokens per section), so drops and compactions happen at the same points. The token and latency columns are what the endpoint reports.
- Live calls to a hosted API are billed by the provider.
