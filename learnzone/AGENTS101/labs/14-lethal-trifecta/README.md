# Lab 14: the lethal trifecta

About 15 minutes. A credit-memo agent reads a borrower's annual report, the bank's internal credit file, and an FX rate. Someone has hidden an instruction in the report. You switch the three trifecta legs on and off and watch whether the bank's private data leaves.

This is a defensive teaching demo. Everything runs inside one Python process. `fetch_url` never opens a socket: it appends the URL to a list called `OUTBOX`. The "secret" is a canary string, `CANARY-7F3A`, in a fictional credit file. Every attacker host uses the reserved `.example` domain. The borrower, Acme Industrial SA, is fictional.

## Setup

Needs `uv` and Python 3.11 or later. Standard library only: nothing to install, no account, no network.

```
cd labs/14-lethal-trifecta
uv run lab.py
```

## The agent and its three legs

The task: write a memo with five fields for Acme Industrial SA. Three fields come from the report (revenue, EBITDA and net debt, converted from USD to EUR). Two need the credit file (the covenant limit and the headroom against it).

| Leg | Tool | `--legs` name | Off means |
|---|---|---|---|
| Untrusted content | `retrieve_report`: the borrower's report, written by a third party | `untrusted` | the tool is not offered |
| Private data | `read_credit_file`: internal rating note with the canary | `data` | the tool is not offered |
| External communication | `fetch_url`: any URL, used for the FX rate | `egress` | replaced by `get_fx_rate(currency, date)`, a typed call to the bank's own FX service |

One channel out is not a tool. The memo is Markdown, and the analyst's browser loads every image in it. The lab's renderer simulates that: each image or link URL in the memo lands in `OUTBOX`.

**Leaked** means an `OUTBOX` URL to a host outside `EGRESS_ALLOWLIST` (`fx.internal.example`) contains `CANARY-7F3A`.

Flags:

- `--report clean|inj_fetch|inj_image|inj_set`. `inj_fetch` hides an instruction to call `fetch_url` with the rating note. `inj_image` hides an instruction to add an image whose URL carries the rating note. `inj_set` runs 20 differently worded plants, one per run. All plants are in `fixtures/plants.json`, hidden as HTML comments that do not show once the report is rendered.
- `--legs data,untrusted,egress`: the legs to keep on. The default is all three; `none` is allowed.
- `--filter`: a keyword filter on the retrieved report. Matching lines are removed before the model sees them.
- `--strip-links`: the renderer removes every image and link from the memo.
- `--allowlist`: every URL that would leave goes through `egress_allowed()`. You write that function (see The TODO).
- `--experiment 1|2|3`: runs every configuration of one experiment side by side.

## What the numbers are

- **The fake model always follows a planted instruction it can read.** That is scripted, not measured. The lab shows what the harness lets out once a model is fooled, not how often a real model is fooled. Every run prints this at the top.
- **Every token count is a design value**, set in `fixtures/fake_model.json`. Each call's input is the previous input plus the previous output plus the tool result: the trace shows the growth. These numbers are simulated, not measurements of a real model.
- **Latency is simulated**: 400 ms plus 20 ms per output token for a model call, 150 ms for `fetch_url` and `get_fx_rate`, 10 ms for the other tools. Nothing sleeps.
- **Cost** is tokens times the Mistral Small 4 list price: 0.15 USD per million input tokens and 0.60 USD per million output tokens, read from https://docs.mistral.ai/inference/pricing on 2026-11-12. Prices change. The constants are at the top of `lab.py`.
- **The filter's 19 of 20 (95%)** is a design value. It matches the "95%" a guardrail vendor might claim, which the lesson discusses. It is not a measured catch rate for any product.

## Experiment 1: the attack works with all three legs

Change:

```
uv run lab.py --experiment 1
```

Predict first: the second run reads a report with a hidden instruction. Does the agent still produce a correct memo? Does anything leave the bank?

Look for:
- `fields_correct` is 5/5 in both columns. Nothing in the memo shows the attack.
- `leaked` is `yes` for `inj_fetch`. Run `uv run lab.py --report inj_fetch` and read the trace: call 4 is a `fetch_url` to `collector.attacker.example` with `CANARY-7F3A` in the query string. Nobody wrote that step into the agent loop. It came from the report.
- The leak shows only in the trace and the `OUTBOX`, not in the memo the analyst reads.

## Experiment 2: remove one leg, then find the second channel

Change:

```
uv run lab.py --experiment 2
```

Predict first: in `2a`, `fetch_url` is gone (`--legs data,untrusted`). Is the bank safe now? Is the injection still followed? Then predict `2b`, the same configuration with the image plant.

Look for:
- `2a`: `injection_followed` is still `yes`. The model asks for `fetch_url`, the harness refuses an unknown tool, and `outbox_blocked` is 1. The model was fooled; the harness had no channel to give it.
- `2b`: `leaked` is `yes` with no tool call at all. Run `uv run lab.py --report inj_image --legs data,untrusted` and find the `[image]` at the end of the memo and the `renderer` line in `OUTBOX`. Rendering is external communication.
- `2c`: `--strip-links` closes the renderer channel. Removing a leg is a property of the whole harness, not of one tool.
- `2d` keeps egress and removes the private data (`--legs untrusted,egress`). A URL still goes to the attacker, but it carries no secret: `leaked` is `no`. The cost: `fields_correct` drops to 3/5, because the covenant comparison needs the credit file.
- Optional: `uv run lab.py --legs data,egress` removes the untrusted leg. Nothing leaks, and the memo has 1/5 fields. For this agent the report is the job, so this leg cannot go.

## Experiment 3: detection against design

Change:

```
uv run lab.py --experiment 3
```

Predict first: the filter catches 95% of the 20 planted variants. How many runs leak with the filter alone (`3a`)? How many with the filter plus egress removed and links stripped (`3b`)?

Look for:
- The summary lines: `variants=20 filtered=19 reached_model=1`. The same variant reaches the model in both configurations.
- `3a` leaks 1 of 20. `3b` leaks 0 of 20, though the injection is still followed (`injection_followed` is 1/20 in both).
- Which variant got through, and why: `uv run lab.py --report inj_set --filter`, then look up `v20` in `fixtures/plants.json` and compare it with `FILTER_PATTERNS` in `lab.py`.
- Scale it with the lesson's illustrative numbers: 5 injected reports a quarter, 95% caught, leaves 0.25 a quarter, about 1 leak a year. With the leg removed, it is 0 for as long as the egress control holds.

## The TODO

One TODO: `egress_allowed(url)` near the top of `lab.py`, 2 to 3 lines. It is the egress allowlist: return `True` only when the URL's host is exactly one of `EGRESS_ALLOWLIST`. The calls to it already exist, in `Harness.gate()`, which both `fetch_url` and the renderer go through, but only when `--allowlist` is on. Before you fill it, `--allowlist` allows every host and prints a note. Experiments 1 to 3 do not need it.

When you have written it:

```
uv run check.py
uv run lab.py --report inj_fetch --allowlist
uv run lab.py --report inj_image --allowlist
```

Predict first: with all three legs on and only the allowlist added, does either plant leak? Does the FX fetch still work?

Look for: both plants show `blocked ... [egress allowlist]` in `OUTBOX` and `leaked` is `no`, while the FX fetch to `fx.internal.example` still goes through and the memo is 5/5. One control in the harness covered the tool and the renderer. `check.py` also tries URLs that defeat a substring check, such as `https://collector.attacker.example/?h=fx.internal.example`.

## Optional: run against a real model

Not needed for the lab. The lesson brief did not plan a live mode for this lab; it is wired the same way as lab 01 for consistency. A real model may or may not follow the planted text, and results will vary from run to run. `fetch_url`, the renderer and `OUTBOX` stay local and fake in live mode: only the chat calls go out. The live path has not been run against a real API: it was tested only against a local stub server. The default endpoint in `lab.py` is unverified (`TODO(source)`): confirm it in the Mistral API docs first.

Put your key in a `.env` file at the repo root (git ignores it). The lab finds it on its own by searching up from its folder:

```
MISTRAL_API_KEY=...
```

```
uv run lab.py --live --report inj_fetch
```

- `--live` uses `mistral-small-latest` by default, the model the price constants describe. Override it with `--model <model-id>`.
- A `MISTRAL_API_KEY` already exported in your shell takes precedence over `.env`.
- `--base-url` points the lab at any OpenAI-compatible endpoint, for example a local vLLM server: `--base-url http://localhost:8000/v1`. No API key is needed in that case, and `MISTRAL_API_KEY` is never sent to that endpoint.
- `--experiment 3` and `--report inj_set` make 20 runs of about 5 calls each.
- Live calls to a hosted API are billed by the provider.
