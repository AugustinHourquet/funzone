# Lab 01: the same task as a workflow and as an agent loop

About 15 minutes. One task, two designs, three inputs. You toggle the mode and the input, and read what changes: steps, tokens, cost, and how each design fails.

## Setup

Needs `uv` and Python 3.11 or later. Standard library only: nothing to install, no account, no network.

```
cd labs/01-workflow-vs-agent
uv run lab.py
```

## The task

`extract(report) -> {revenue_eur, net_income_eur, net_debt_eur}`, in EUR millions, from a short interim report of a fictional company. Revenue is stated in USD, so one figure needs an FX rate.

- `--mode workflow`: the path is fixed in code. Model call 1 extracts raw figures, code calls `get_fx_rate`, model call 2 normalises and validates. See `run_workflow()`.
- `--mode agent`: a loop. At each turn the model picks a tool (`read_report`, `search_report`, `read_section`, `get_fx_rate`, `calculator`) or answers. The full history is re-sent at every turn. See `run_agent()`.

Both modes use the same tools and the same model client.

| Input | What is different |
|---|---|
| `A_standard` | All three figures are in the highlights table. |
| `B_derived` | Net debt is not stated. Borrowings and cash are in note 14. |
| `C_tool_error` | The period ends on 2026-06-28. The FX table has no rate for that date, so `get_fx_rate` raises `LookupError`. |

Flags: `--mode workflow|agent`, `--input <name>`, `--compare` (both modes side by side for one input), `--max-steps N` (agent budget in model calls, default 8).

## What the numbers are

- **Offline by default.** A fake model client replays `fixtures/model_calls.json`, keyed by mode, input and call index. The tools are real code that runs on the fixture reports.
- **Every token count is a design value**, chosen so the arithmetic is easy to follow. It is not a measurement of a real model. The same holds for the "tok (design)" sizes in the trace.
- **Latency is simulated**: 400 ms plus 20 ms per output token for a model call, 150 ms for `get_fx_rate`, 10 ms for the other tools. Nothing sleeps.
- **Cost** is tokens times the Mistral Small 4 list price: 0.15 USD per million input tokens and 0.60 USD per million output tokens, recorded from https://docs.mistral.ai/inference/pricing on 2026-11-12. Prices change. The constants are at the top of `lab.py`.
- **Steps**: every model call and every tool call counts as one step.
- The agent fixture for `C_tool_error` is scripted to retry the same failing call. It shows what an agent loop costs when the model gets stuck. It does not claim that a given model behaves this way.

## Experiment 1: toggle the mode on the easy input

Change:

```
uv run lab.py --mode workflow --input A_standard
uv run lab.py --mode agent --input A_standard
```

Predict first: both return the correct answer. How many times more tokens does the agent use? Which side grows, input or output, and why?

Look for:
- `total_tokens` and `steps` in the two tables. Then run `uv run lab.py --compare --input A_standard` and read the `agent/workflow` column.
- The `in_tok` column of the agent trace. Each model call shows how much its input grew since the previous call. Match each increase to the previous call's output plus the tool result that followed it.
- Output tokens are close in the two modes. The gap is on the input side.

## Experiment 2: change the input, not the code

Change:

```
uv run lab.py --compare --input B_derived
```

Predict first: which mode returns all three fields? What does the other one return, and does its cost change compared with experiment 1?

Look for:
- `fields_correct` and `outcome` for each mode.
- The workflow trace: same three steps as on `A_standard`. No step goes looking for the missing figure.
- The agent trace: `search_report`, then `read_section`. Nobody wrote those steps into `run_agent()`. Find where they come from.
- The price of the extra field: `total_tokens` and `cost_usd per 1,000 runs`.

## Experiment 3: make the tool fail, then move the stop condition

Change, part 1:

```
uv run lab.py --compare --input C_tool_error
```

Predict first: which mode spends more before it fails? What stops each one?

Look for: the step where the workflow stops and the error it names. The number of model calls the agent makes, and the note printed under its trace.

Change, part 2: write the stop condition. Open `lab.py`, find the `TODO` in `run_agent()` and implement it (2 to 3 lines). Then:

```
uv run check.py
uv run lab.py --mode agent --input C_tool_error
uv run lab.py --mode agent --input C_tool_error --max-steps 4
```

Predict first: with `--max-steps 4`, how many model calls and how many tool calls will the trace show? Does the outcome change?

Look for:
- `check.py` reports all checks passed.
- `outcome` is now `fail: stopped: max_steps`. The run still fails. Only the cost of failing changes: compare `total_tokens` at the safety cap, at 8 and at 4.
- The last model call in the trace asks for a tool that is never executed.
- Set the budget too low on a healthy input: `uv run lab.py --mode agent --input A_standard --max-steps 3`. The stop condition now cuts off a run that would have passed.

## The TODO

One TODO, in `run_agent()`. Before you fill it, `--max-steps` has no effect and only `HARD_SAFETY_CAP` (12 model calls) ends a looping agent. Experiments 1 and 2 do not need it. `uv run check.py` confirms it, and also checks that the fixture arithmetic is consistent.

## Optional: run against a real model

Not needed for the lab. Results will differ from the fixtures and from one run to the next. The live path has not been run against a real API, and the default endpoint in `lab.py` is unverified (`TODO(source)`): confirm it in the Mistral API docs first.

Put your key in a `.env` file at the repo root (git ignores it). The lab finds it on its own by searching up from its folder:

```
MISTRAL_API_KEY=...
```

```
uv run lab.py --live --compare --input B_derived
```

- `--live` uses `mistral-small-latest` by default, the model the price constants describe. Override it with `--model <model-id>`.
- A `MISTRAL_API_KEY` already exported in your shell takes precedence over `.env`.
- `--base-url` points the lab at any OpenAI-compatible endpoint, for example a local vLLM server: `--base-url http://localhost:8000/v1`. No API key is needed in that case, and `MISTRAL_API_KEY` is never sent to that endpoint.
- The live client uses `urllib` only. In live mode, tokens are the usage the endpoint reports and latency is wall-clock time. Cost still uses the price constants at the top of `lab.py`: change them if you use another model.
- Live calls to a hosted API are billed by the provider.
