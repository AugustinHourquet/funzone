# Lab 18: cost knobs (caching, output cap, routing)

About 15 minutes. One extraction task, three knobs. You turn on prefix caching (Mistral: prompt caching), cap the output, then route simple sections to a small model, and watch cost per task, fields correct and latency after each change.

## Setup

Needs `uv` and Python 3.11 or later. Standard library only: nothing to install, no account, no network.

```
cd labs/18-cost-knobs
uv run lab.py
```

The default run is the baseline: every call on Mistral Large 4, no cache, verbose output.

## The task

Extract 6 fields from each of the 10 sections of one annual report (60 fields) for Kestrel Components SA, a fictional company. One model call per section, in sequence. Seven sections are simple tables (income statement, balance sheet (two parts), cash flow, per-share data, quarterly revenue, employees). Three are hard: H1 note 14 on borrowings, H2 segment reporting, H3 the auditor's opinion. Texts are in `fixtures/sections.json`.

Every reply is checked against the section's schema (`validate()` in `lab.py`): parseable JSON, exactly the 6 fields, each of the right type. An invalid reply scores 0 of 6.

| Flag | What it does |
|---|---|
| `--cache on\|off` | Prefix caching. On: 5,400 of the 6,000 prefix tokens per call are billed at the cached price. |
| `--cap N` | 0 = off: verbose prompt (fields plus explanations), no `max_tokens`. N > 0: JSON-only prompt and `max_tokens` = N. A reply longer than N is cut and its JSON breaks. |
| `--route on\|off` | Simple sections go to Mistral Small 4; hard ones stay on Large 4. The rule is in `router.py`. |
| `--escalate on\|off` | A small-model reply that fails validation is re-run on Large 4. Needs the TODO. |

A comma list on any flag runs every combination, one table row each: `--cache off,on` prints two rows. Rows are labelled by their flags: the flag combinations from the lesson's table get R0 to R3b. Until the TODO is filled, the `--escalate on` row is labelled R3b but equals R3.

## What the numbers are

- **Offline by default.** A fake client replays `fixtures/model_calls.json`, keyed by model, prompt variant and section.
- **Every number in the fixtures is simulated**: a design value chosen so the arithmetic is easy to follow, not a measurement of a real model. That covers the token sizes (6,000 prefix + 4,000 section text per call), the 90% cache hit share, output lengths (verbose 1,500 per section; JSON-only 600 per simple section, 800 for H1 and H2, 200 for H3), the small model's one failure (the cash-flow table, amounts returned as strings) and latency.
- **Latency is simulated**: per call, TTFT + output tokens × TPOT. Large 4: TTFT 0.8 s (0.5 s with a cache hit), TPOT 10 ms. Small 4: TTFT 0.4 s (0.25 s), TPOT 5 ms. Calls run in sequence. Nothing sleeps.
- **Cost** is computed from tokens with Mistral list prices, USD per 1M tokens, recorded 2026-11-12 from https://docs.mistral.ai/inference/pricing: Large 4 0.7 input / 0.07 cached / 2.1 output; Small 4 0.15 / 0.015 / 0.6. The page has a USD/EUR toggle: confirm the currency by eye. Prices change. The constants are at the top of `lab.py`.
- **Cost of one call** = (cached tokens × cached price + uncached input × input price + output × output price) / 1e6. With a 6,000-token prefix S, hit share h and section text V, that is the lesson's formula: [S × (h × p_cached + (1 − h) × p_in) + V × p_in + O × p_out] / 1e6. The lab prints it with the run's numbers for one Large call and one Small call.

## Experiment 1: turn on caching

Change:

```
uv run lab.py --cache off,on
```

Predict first: Mistral bills cached tokens at 10% of the input price. What share of cost per task goes when you turn caching on? How much faster does the report come back?

Look for:
- `vs_baseline` on R1: −33.5%, not −90%. Only the prefix is discounted, and only 90% of it hits. The section text and the output are billed in full.
- `cached_tok`: 54,000 per task (5,400 × 10 calls).
- `latency_s`: 158 → 155 s. Caching shortens prefill, not decode, and decode dominates here.
- The maths line: which of the three terms shrank?

## Experiment 2: cap the output

Change:

```
uv run lab.py --cache on --cap 1200,600
```

Predict first: a cap of 1,200 switches to the JSON-only prompt. How far does cost per task fall from R1? Then halving the cap to 600: how much more does it save, and which sections break?

Look for:
- R2: −52.1% and 65 s, 60/60. The 50% target is met here. Latency fell most with this knob: output tokens drive it.
- R2b: only 0.9 more points saved, but `truncated` = 2 and 48/60. "Where it broke" names H1 and H2 (s08, s09): their natural output is 800 tokens. The cap must sit above the longest legitimate output.

## Experiment 3: route simple sections to Small 4

Change, part 1:

```
uv run lab.py --cache on --cap 1200 --route on
```

Predict first: Small 4 is about 4.7× cheaper on input and 3.5× on output. What is the cost cut? How many fields does the small model get wrong?

Look for: R3 at −77.8% but 54/60. "Where it broke" names the cash-flow table (s04, small). A cheaper row with wrong fields is not a saving.

Change, part 2: write the escalation. Open `router.py`, find the `TODO` in `escalate()` and implement it (2 lines). Then:

```
uv run check.py
uv run lab.py --cache on --cap 1200 --route on --escalate off,on
```

Predict first: what does one escalation cost, and how many calls does the task make now?

Look for:
- `check.py` reports all checks passed.
- R3b: −73.1%, 60/60, 11 calls, 1 escalation. The maths line for the Large call on s04 is the price of the escalation: $0.004858.
- The 4.8-point gap between R3 and R3b (77.8% vs 73.1%) is the price of quality. The failed small call is still paid.

## The TODO

One TODO, in `escalate()` in `router.py`. Before you fill it, `--escalate on` prints "escalation not implemented: running without it" and behaves like `--escalate off`. Experiments 1 and 2 do not need it. `uv run check.py` confirms it, and also checks the fixture arithmetic, the price constants and the rows R0 to R3 from the lesson.

## Optional: run against real models

Not needed for the lab. Results will differ from the fixtures and from one run to the next. **The live path has not been run against a real model or the real Mistral API**; it was only exercised against a local stub server. The default endpoint in `lab.py` is unverified (`TODO(source)`): confirm it in the Mistral API docs first.

Put your key in a `.env` file at the repo root (git ignores it). The lab finds it on its own by searching up from its folder:

```
MISTRAL_API_KEY=...
```

```
uv run lab.py --live --cache off,on --cap 0,1200
```

- `--live` uses `mistral-small-latest` by default for both tiers, so both tiers call the same model until you override the large tier with `--model <model-id>`: no API identifier for Mistral Large 4 is confirmed in the lesson sources, so check the Mistral API reference.
- `--small-model` overrides the small tier.
- A `MISTRAL_API_KEY` already exported in your shell takes precedence over `.env`.
- `--cache on` keeps the system prompt identical across calls and, on the Mistral endpoint only, sends `prompt_cache_key`, which raises the chance of a hit but does not guarantee one. `--cache off` puts a unique request ID on the first line of the system prompt, so no prefix can match. Cached tokens are read from `usage.prompt_tokens_details.cached_tokens`.
- The live prompts are short, so the prefix is far below 6,000 tokens and the savings will not match the offline table.
- A reply that uses the whole `max_tokens` counts as truncated. The lab does not rely on any `finish_reason` value.
- `vs_baseline` is shown only when the same command includes a `--cache off --cap 0 --route off` row.
- `--base-url` points the lab at any OpenAI-compatible endpoint, for example a local vLLM server: `--base-url http://localhost:8000/v1`. No API key is needed in that case, and `MISTRAL_API_KEY` is never sent to that endpoint.
- Cost still uses the Mistral Large 4 and Small 4 price constants: change them if you use other models. Live calls to a hosted API are billed by the provider.
