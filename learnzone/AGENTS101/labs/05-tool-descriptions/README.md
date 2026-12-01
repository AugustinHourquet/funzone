# Lab 05: vague vs precise tool definitions

About 15 minutes. One extraction agent, 20 questions, three tools. You swap the tool definitions the model sees, then tighten the parameters, then make the errors actionable, and you read what happens to tool-call accuracy, task success and tokens.

## Setup

Needs `uv` and Python 3.11 or later. Standard library only: nothing to install, no account, no network.

```
cd labs/05-tool-descriptions
uv run lab.py
```

## The task

An extraction agent answers 20 questions about four fictional companies, for example "ACME SA FY2024 net debt, in EUR millions?". It has three tools:

- `filings_get_line_item`: one reported figure (revenue, ebitda, net_income, net_debt, total_assets, cash).
- `filings_search_report`: search the report text, for anything that is not a line item (headcount, backlog, dividend, leases).
- `fx_get_closing_rate`: a closing exchange rate on one date.

Only what the model is told about the tools changes. The tool code stays the same in every run. Open the definitions and diff them:

| Flag | File | What it is |
|---|---|---|
| `--tools vague` | `tools/vague.json` | "Gets data.", "Searches documents.", "Converts currency." Free-text parameters with no description. |
| `--tools precise` | `tools/precise.json` | What each tool returns, when to use it and when not, units and scale, an example call. Parameters still plain strings (`--schema loose`). |
| `--schema strict` | `tools/precise-strict.json` | Same descriptions. Typed and constrained parameters: `fiscal_year` integer, `line_item` and `company` enums, ISO patterns, all required, `additionalProperties: false`. |

`diff tools/precise.json tools/precise-strict.json` shows exactly what experiment 2 changes.

Like many internal APIs, the tools are tolerant: a year they cannot parse ("FY24", "latest", "last year") quietly becomes the latest year, and a bare year as a rate date quietly becomes 31 December. A vague call can therefore return wrong data with no error.

Flags: `--tools`, `--schema`, `--errors` each take one value or two comma-separated values, and the lab runs every combination side by side. `--trace t14` prints one task step by step instead of the task list. `--max-steps N` sets the model calls allowed per task (default 6).

## What the numbers are

- **Offline by default.** A fake model client replays `fixtures/model_turns/<tools>-<schema>.json`: **scripted design fixtures**, not recordings of a real model.
- **The fake client reacts to one thing only:** a tool error that lists valid values (`Available: ...`) triggers the turn's recovery branch (`on_actionable_error`); an opaque `Error 404` never does.
- **Accuracy is computed, not recorded.** Tasks in `fixtures/tasks.json` have gold calls and answers; the tools really run on `fixtures/filings.json`. Per call:
  - `tool_selection_acc`: share of calls that name the tool of the current gold step.
  - `arg_acc`: of those, the share whose graded arguments match gold after normalisation ("2024" equals 2024; for search only company and year are graded).
  - `task_success`: final value within 0.1% and the right unit.
  - `recovered`: tool errors whose next call is fully correct.
- **Every token count is simulated**: 4 characters per token for prompts, definitions, calls and results, plus a design size of 2,500 tokens for each whole report page that a "detailed" search returns. The whole context window is re-sent on every model call, so `total_tokens` counts the definitions (`def_tokens`) once per call.
- **No cost column.** No price is used in this lab; compare tokens.
- Companies, figures and FX rates are fictional.

## Experiment 1: swap the description

Change:

```
uv run lab.py --tools vague,precise
```

Predict first: which metric moves most, tool selection or arguments? The precise definitions are about 4 times longer. Do `total_tokens` go up or down?

Look for:
- `tool_selection_acc` 61% to 87%, `task_success` 10 to 16 of 20.
- `def_tokens` 210 to 830 per call, yet `total_tokens` fall about 31% (76,160 to 52,198). The wrong calls that returned whole pages are gone.
- The task list: which tasks flip from FAIL to pass, and why (scale, currency, wrong tool).
- A vague task that reads a known figure through search: `uv run lab.py --tools vague --trace t01`. The 5,000-token result is re-sent with the next call. Then `--trace t13` to watch a vague run spend its whole budget.
- `arg_acc` barely moves (59% to 73%). Better descriptions fix which tool is called more than how.

## Experiment 2: tighten the parameters (poka-yoke)

Poka-yoke: design the parameters so that a wrong call is impossible or rejected.

Change:

```
uv run lab.py --tools precise --schema loose,strict
```

Predict first: does selection accuracy change? Which tasks flip, and in which direction?

Look for:
- `tool_selection_acc` unchanged (26 of 30), `arg_acc` 73% to 85%, `task_success` 16 to 17.
- t10 ("last year") and t12 (a 31 March year end) flip to pass: an integer year and an ISO date leave no room for "last year" or a bare "2024". Compare `--trace t12` in both runs.
- t06 flips the other way. On the loose schema "latest" was quietly accepted and happened to be right. On the strict schema the model must pick a number, picks 2025, and gets `Error 404`. `tool_errors` rises from 4 to 5: the strict schema turns a lucky silent call into a visible error.
- `def_tokens` 830 to 871: constraints cost tokens too.

## Experiment 3: make the errors actionable

Write the TODO first (see below). Then:

```
uv run lab.py --tools precise --schema strict --errors opaque,actionable
```

Predict first: of the 5 tool errors, how many will the model recover from when the error is `Error 400` or `Error 404`? How many when the error lists the valid values?

Look for:
- `recovered` 1 to 4, `task_success` 17 to 19 of 20, for about 3,800 more tokens.
- `--trace t06` and `--trace t13` with `--errors actionable`: the error names the field, the value and what is available, and the next call is right.
- The one error that is not recovered (t14). It is a rate date, which `validate_args()` does not check. What would you add?
- t20 still fails with no error at all: "EUR 2.1 billion" read as 2.1 EUR millions. Tool design does not catch every mistake.

Before the TODO is written, `--errors actionable` falls back to opaque errors, marks the column with `*` and prints a hint.

## The TODO

One TODO, `validate_args()` in `tools.py` (10 lines or fewer). It checks `fiscal_year` and `line_item` against what the fictional filings hold and returns an MCP-style tool execution error, `{"isError": True, "content": "fiscal_year 2025 not available for ACME SA. Available: 2022, 2023, 2024."}`, or `None`. Experiments 1 and 2 do not need it.

```
uv run check.py
```

`check.py` exits 1 while the TODO is unwritten and 0 once it passes. It also checks the fixtures: gold calls pass the strict schema and give the gold answers, and the three shipped runs match their expected metrics.

## Optional: run against a real model

Not needed for the lab. Results will differ from the fixtures and from one run to the next, and nobody has checked how a real model does on these 20 questions. The live path has not been tested against a real model, and the default endpoint in `lab.py` is unverified (`TODO(source)`): confirm it in the Mistral API docs first.

Put your key in a `.env` file at the repo root (git ignores it). The lab finds it on its own by searching up from its folder:

```
MISTRAL_API_KEY=...
```

```
uv run lab.py --live --tools vague,precise
uv run lab.py --live --tools precise --trace t14     # one task only
```

- `--live` uses `mistral-small-latest` by default. Override it with `--model <model-id>`.
- **Any `--live` run calls the API whenever a key is found**, in your shell or in a `.env` up the tree. One run of all 20 tasks makes 20 to 120 model calls per tool set. Live calls to a hosted API are billed by the provider.
- A `MISTRAL_API_KEY` already exported in your shell takes precedence over `.env`.
- `--base-url` points the lab at any OpenAI-compatible endpoint, for example a local vLLM server: `--base-url http://localhost:8000/v1`. No API key is needed in that case, and `MISTRAL_API_KEY` is never sent to that endpoint.
- The live client sends `tool_choice: "auto"` and `temperature: 0`, with `urllib` only. Any tool set, schema and error mode combination works live, with or without fixtures. `total_tokens` is the usage the endpoint reports; `def_tokens` stays an estimate. Accuracy is graded against the same gold calls.
