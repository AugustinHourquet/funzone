# Lab 12: a toy agent with OpenTelemetry spans

About 15 minutes. A toy `report-extractor` agent processes 20 simulated annual reports with OpenTelemetry tracing on. You read the spans in the console, find the slow step, inject a tool failure and switch on content capture. You read what changes: span names and attributes, the metrics table and which of the six alerts from lesson 12 fire.

## Setup

Needs `uv` and Python 3.11 or later. No account, no Docker.

```
cd labs/12-otel-spans
uv run lab.py
```

Unlike the other labs, this one has dependencies: `opentelemetry-api` and `opentelemetry-sdk`, pinned to 1.45.2 in the PEP 723 header of `lab.py` and `check.py`. **The first run needs network** so `uv` can install them. On the test machine, the first run with an empty `uv` cache took 0.55 s in total (download and install included); later runs take under 0.1 s and need no network. Expect longer on a slow connection.

Why pin: the OpenTelemetry GenAI semantic conventions are in **Development** status, with no tagged release. Span and attribute names may change. Pin the instrumentation library, not the spec.

## The agent and its spans

`agent.py` holds the agent. One report is one session and one trace. The agent calls the model, the model asks for a tool, the agent runs it, and so on: `search_filings`, `get_page`, `extract_table`, `write_record`. The run ends when `write_record` succeeds.

```
invoke_agent report-extractor   INTERNAL   gen_ai.agent.name, gen_ai.conversation.id, summed gen_ai.usage.*
|- chat mistral-large-4-0       CLIENT     gen_ai.provider.name=mistral, gen_ai.request.model, gen_ai.response.model,
|                                          gen_ai.usage.input_tokens / output_tokens, gen_ai.response.finish_reasons
|- execute_tool search_filings  INTERNAL   gen_ai.tool.name, gen_ai.tool.call.id, error.type on failure  <- the TODO
|- chat ...
```

Every span also carries `gen_ai.operation.name` (`invoke_agent`, `chat`, `execute_tool`). The names come from the conventions repository (`open-telemetry/semantic-conventions-genai`, `docs/gen-ai/`). The nesting (chat and tool spans as children of `invoke_agent`) is how this toy agent is built; the pages read for the lesson do not state it as a general rule.

The lab never prints prompts or tool arguments unless you ask (experiment 3).

Output of each run:
1. One line per session: duration, chat calls, slowest step, outcome.
2. With `--session N`: that session's raw spans as `ConsoleSpanExporter` prints them (JSON, children before parents because a parent ends last), then the same spans as a tree.
3. The metrics table, computed **only from the spans**, then the six alerts.

Flags: `--session N` (print one session's spans, 1 to 20), `--fault TOOL:RATE` (the first call of that tool fails in that share of sessions; the agent retries once), `--capture-content` (record tool arguments and results on spans). Knobs at the top of `lab.py`: `MAX_TOOL_RETRIES`, `FAULT_SEED`, the alert thresholds, the prices.

## What the numbers are

- **Everything offline is simulated.** A fake model client replays a scripted plan; fake tools return fixture data. Companies and figures in `fixtures/reports.json` are fictional.
- **Durations are simulated design values** on a fake clock (`SimClock` in `agent.py`): the SDK reads its timestamps from it, so a 6.5 s span takes no real time. Chat call 1.2 s; `search_filings` 0.3 s; `get_page` 0.4 s; `extract_table` 0.5 s, or 6.5 s on a scanned report (sessions 7, 13, 18); `write_record` 0.1 s. Values in `fixtures/simulation.json`.
- **Tokens are simulated design values**: 6,000 input and 400 output per chat call.
- **Cost** = tokens × the Mistral Large 4 list price: 0.7 USD per million input tokens, 2.1 USD per million output tokens, recorded from https://docs.mistral.ai/inference/pricing on 2026-11-12. The page shows "$" and has a USD/EUR toggle: confirm the currency by eye. Prices change.
- **Alert thresholds are illustrative**, except the page burn rate of 14.4 (Google, *The Site Reliability Workbook*, "Alerting on SLOs"). The lab evaluates them over the 20 sessions as one window, a simplification. Alert 6 (online eval) is not evaluated: there is no judge in this lab.
- p50 and p95 use the nearest rank.

Default run, design values (the TODO filled): 20 sessions, 0 failed. Normal session = 4 × 1.2 + 0.3 + 0.4 + 0.5 + 0.1 = 6.1 s; scanned session = 12.1 s. p50 6.1 s, p95 12.1 s. Slowest single span `execute_tool extract_table` 6.5 s. Model time share 96 / 140.0 s = 69% over the batch. Input 480,000 and output 32,000 tokens. Cost 20 × 0.02016 = 0.4032 USD. Tool errors 0%. No alert fires.

## Experiment 1: find the slow step

Change: nothing. Run the default, then read the spans of one scanned session:

```
uv run lab.py
uv run lab.py --session 7
```

Predict first: in a session, which takes most of the time, the model calls or the tools? Would a faster model fix p95?

Look for:
- In the session lines: three sessions at 12.1 s, the rest at 6.1 s. The p50/p95 gap in the table comes from 3 sessions out of 20.
- In the span tree of session 7: four `chat` spans at 1.2 s each (4.8 s, 40% of the session); one `execute_tool extract_table` at 6.5 s (54%). The slow step is a tool, not the model.
- `model time` is 69% over the batch, but 40% in a scanned session: the batch average hides the slow sessions.
- In the raw JSON: `start_time`, `end_time`, `kind`, `parent_id`, `attributes`. Find the `parent_id` of a tool span and match it to the `invoke_agent` span.
- Before the TODO is filled, tool spans are called `tool` and have no attributes. You can see that a tool is slow, not which one, and alert 4 reads `blind`. Fill the TODO now (see below), run `uv run check.py`, then run `--session 7` again.

## Experiment 2: a failure behind a retry

Change:

```
uv run lab.py --fault get_page:0.2 --session 1
```

The first `get_page` call fails in 4 sessions of 20 (1, 11, 14, 18, chosen by `FAULT_SEED`). The agent sees the error and retries.

Predict first: does the `failed` count change? Does alert 1 (error-budget burn, page) or alert 4 (tool failing, ticket) fire? What happens to tokens and cost?

Look for:
- In the tree of session 1: a `get_page` span with `ERROR` and `error.type=ConnectionError`, then one extra `chat` span and a second `get_page` that succeeds. In the raw JSON: `"status_code": "ERROR"` and an `exception` event.
- `failed` stays 0 and alert 1 stays silent: users got their record. Alert 4 fires: `get_page` fails in 4 of 24 calls (16.7%). The table's `tool error %` over all tools is only 4.8%, under the 5% threshold: that is why alert 4 groups by `gen_ai.tool.name`.
- Input tokens 480,000 → 504,000, cost 0.4032 → 0.4234 USD: each retry costs one more chat call.
- The point: a tool error behind a successful retry is a cause, not a symptom. Ticket, not page.
- Try next: set `MAX_TOOL_RETRIES = 0` at the top of `lab.py`. The 4 sessions now fail (`error.type` on `invoke_agent`), the burn rate is 20% / 1% = 20 > 14.4, and alert 1 fires.

## Experiment 3: content capture

Change:

```
uv run lab.py --session 7 --capture-content
```

The conventions gate prompts, completions and similar content behind an explicit opt-in. Their switch is the environment variable `OTEL_INSTRUMENTATION_GENAI_CAPTURE_CONTENT`, default `NO_CONTENT`. This lab has no instrumentation library, so it uses its own flag: `--capture-content` records the Opt-In attributes `gen_ai.tool.call.arguments` and `gen_ai.tool.call.result` on tool spans.

Predict first: what new data appears on the spans? Would a bank's security team accept it in a shared log store?

Look for:
- On the `get_page` span: the full note 21 page of Ostrava Rail Parts, with net debt, EBITDA, cash in escrow and the covenant. On `write_record`: the figures written to the database.
- `Console bytes per session` under the table: 9,889 → 11,607 on the test machine (+17%; about 1 KB of every span is boilerplate such as the SDK resource). The volume rises a little; what changes is what the log store now holds. Prompts and completions on chat spans would add far more, and this lab does not record them.
- Link to lesson 13: if you turn capture on, do it for a sampled, access-controlled store.

## The TODO

One TODO, in `agent.py`, function `run_tool(tracer, name, call_id, fn, args)`, 10 lines or fewer. Open the tool span with the conventional name `execute_tool <tool name>` and kind `INTERNAL`. Set `gen_ai.operation.name` (`execute_tool`), `gen_ai.tool.name` and `gen_ai.tool.call.id`. If the tool raises: set `error.type` to the exception's class name, set `Status(StatusCode.ERROR)`, call `span.record_exception(exc)`, then re-raise.

Before you fill it, the lab still runs: tool spans exist but are anonymous. Experiment 1 starts without it; experiments 2 and 3 need it.

```
uv run check.py
```

`check.py` exits 1 until the TODO is filled and 0 after. It also checks the fixture arithmetic (6.1 s, 12.1 s, 480,000 tokens, 0.4032 USD) and that the failed call's span is a child of the `invoke_agent` span. Hints: `tracer.start_as_current_span()` takes `kind=` and `attributes=`. By default it also records the exception itself; pass `record_exception=False` so it is recorded once.

## Optional: run against a real model

Not needed for the lab. **The live path has not been run against a real API.** It was only tested against a local stub server. The default endpoint in `lab.py` is unverified (`TODO(source)`): confirm it in the Mistral API docs first.

Put your key in a `.env` file at the repo root (git ignores it). The lab finds it on its own by searching up from its folder:

```
MISTRAL_API_KEY=...
```

```
uv run lab.py --live --session 7
```

- `--live` runs one session (`--session`, default 1) with real chat calls. Tools stay fake, with simulated durations; chat spans carry wall-clock time and the usage the endpoint reports.
- `--live` uses `mistral-small-latest` by default. Override it with `--model <model-id>`. Cost shows `n/a` unless the model the endpoint reports is in `PRICES_USD_PER_MTOK`.
- A `MISTRAL_API_KEY` already exported in your shell takes precedence over `.env`.
- `--base-url` points the lab at any OpenAI-compatible endpoint, for example a local vLLM server: `--base-url http://localhost:8000/v1`. No API key is needed in that case, and `MISTRAL_API_KEY` is never sent to that endpoint. `gen_ai.provider.name` is then omitted: set `BASE_URL_PROVIDER_NAME` from the provider list in the conventions repo.
- A real model may call tools in another order, call them with wrong arguments, or stop early. That shows in the spans. The agent stops after 16 chat calls.
- Live calls to a hosted API are billed by the provider.
