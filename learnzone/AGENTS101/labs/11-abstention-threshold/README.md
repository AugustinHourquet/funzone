# Lab 11: confidence threshold, error rate against abstention rate

About 15 minutes. 1,000 fields extracted from simulated annual reports, each with a confidence score. You move the threshold τ, change the penalty for a wrong answer, and swap the confidence signal. You read what changes: how many fields ship wrong, how many go to review, and which τ wins.

## Setup

Needs `uv` and Python 3.11 or later. Standard library only: nothing to install, no account, no network.

```
cd labs/11-abstention-threshold
uv run lab.py
```

## The task

Each field has a gold value, a predicted value and two confidence scores. The rule, in `decide()`:

- confidence ≥ τ: answer. The field is correct or wrong.
- confidence < τ: abstain. The field returns `null` and goes to human review.

Every rate is over **all** fields, so accuracy + error rate + abstention rate = 100%.

Score, in `score_run()` (the TODO): correct +1, abstained 0, wrong −P. This is the rule from "Why Language Models Hallucinate" (Kalai et al., 2025, section 4.2): answer only if you are more than t confident, with a wrong answer costing t ÷ (1 − t). So P = t ÷ (1 − t), and t = P ÷ (1 + P). P = 0 is accuracy-only grading.

Two confidence signals (`--signal`):

| Signal | What it is | Calls per field |
|---|---|---|
| `consistency` (default) | Ask 5 times; confidence = agreement of the 5 samples with the majority value. An identical sample counts 1, a sample within 1% of it (a rounding variant) counts 0.5. Steps of 0.1. | 5 |
| `stated` | The confidence the model writes next to its answer. | 1 |

Flags: `--signal consistency|stated`, `--tau 0.85` (0 to 1), `--penalty 0` (P, 0 or more), `--sweep` (one row per τ in 0, 0.5, 0.7, 0.85, 0.95; `--tau` is then ignored).

## What the numbers are

- **Everything offline is simulated.** `fixtures/fields.json` holds 1,000 records of fictional companies. Confidences and correctness are design values, chosen so the histograms match the worked example of brief 11: 862 correct and 138 wrong under both signals. The consistency signal is calibrated on purpose (accuracy in each bucket sits inside the bucket's confidence range). The stated signal is overconfident on purpose. Nothing was measured on a real model.
- The overconfident stated signal is modelled on a finding of SimpleQA (Wei et al., 2024): the models it tested "consistently overstate their confidence", and the frequency of the most common answer over repeated samples tracked accuracy better. Those were 2024 models. The exact numbers here are not from that paper.
- **Tokens are simulated**: 1,200 input + 40 output per call. A field costs 1 call with `stated` and 5 with `consistency`. `total_tokens` is for all 1,000 fields.
- **Latency is simulated**: 600 ms per call, calls for one field run one after another. `latency_ms` is per field. Nothing sleeps.
- **Cost** (footer) is tokens times the Mistral Small 4 list price: 0.15 USD per million input tokens and 0.60 USD per million output tokens, read 2026-11-12 from https://docs.mistral.ai/inference/pricing. Prices change. The constants are at the top of `lab.py`.
- Tokens, latency and cost do not depend on τ: you pay for the confidence signal on every field, before you decide.

## Experiment 1: move the threshold

Change:

```
uv run lab.py --signal consistency --sweep
```

Predict first: as τ goes from 0 to 0.95, which way do the error rate and the abstention rate move? Does accuracy, over all fields, go up or down?

Look for:
- `error_rate` falls from 13.8% to 1.0%. `abstention_rate` rises from 0% to 50%.
- `accuracy` falls from 86.2% to 49.0%. Every abstention removes a field from the correct count too.
- With P = 0 the score is the number of correct fields. Once the TODO is filled, `best tau` is 0: accuracy-only grading picks "answer everything" and ships 138 wrong fields. Nothing in that score rewards abstaining.

## Experiment 2: change the penalty

First fill the TODO in `score_run()` (see "The TODO" below) and run `uv run check.py`. Then change:

```
uv run lab.py --sweep --penalty 1
uv run lab.py --sweep --penalty 2
uv run lab.py --sweep --penalty 9
```

Predict first: which τ wins at each penalty? Hint: t = P ÷ (1 + P). Compare t with the accuracy of each confidence bucket (98%, 90%, 78%, 60%, 30%; the worked example in lesson 11).

Look for:
- `best tau`: 0.50 (score 744) at P = 1, 0.70 (661) at P = 2, 0.85 tied with 0.95 (400) at P = 9.
- The winner keeps exactly the buckets whose accuracy is above t. At P = 9, t = 0.90 and the 0.85 to 0.95 bucket is exactly 90% accurate: 180 correct − 9 × 20 wrong = 0. Adding it changes nothing, hence the tie.
- The trade-off at the P = 9 winner: error rate 3.0%, abstention rate 30%. Those 300 fields now need a person.

## Experiment 3: swap the confidence signal

Change:

```
uv run lab.py --signal stated --sweep --penalty 9
```

Compare with the P = 9 run of experiment 2.

Predict first: at roughly the same abstention rate (25 to 30%), which signal ships fewer wrong fields? What does the better one cost?

Look for:
- `stated` at τ 0.95: abstention 25%, error rate 6.0%, best score 150.
- `consistency` at τ 0.85: abstention 30%, error rate 3.0%, score 400. Half the wrong fields for 5 more points of review.
- The price: `total_tokens` 6,200,000 against 1,240,000 (5×), `latency_ms` 3,000 against 600 per field (5×), and the cost line in the footer.
- Same threshold, different meaning: at τ 0.85 the stated signal abstains on only 10% and ships 9.0% wrong. A threshold is only as good as the calibration of the signal behind it. Check it on a labelled set before you trust it.

## The TODO

One TODO, in `score_run()`: the abstention-aware score. Before you fill it, the `score` column shows `TODO` and `--sweep` prints no best τ. Experiment 1's rates work without it. `uv run check.py` confirms it, and also checks the fixture histograms, the shipped counts, the token and latency totals and the agreement rule. Expect about 2 lines.

## Optional: run against a real model

Not needed for the lab. `--live` asks a real model for 6 fields in `fixtures/live_fields.json` (short passages of fictional reports, one with no answer in it). Six fields are far too few to choose a threshold: it shows the mechanics, not a calibration. Results differ from the fixtures and from one run to the next. The live path has not been tested against a real model, and the default endpoint in `lab.py` is unverified (`TODO(source)`): confirm it in the Mistral API docs first.

Put your key in a `.env` file at the repo root (git ignores it). The lab finds it on its own by searching up from its folder:

```
MISTRAL_API_KEY=...
```

```
uv run lab.py --live --signal consistency --sweep --penalty 9
uv run lab.py --live --signal stated --sweep --penalty 9
```

- `--live` uses `mistral-small-latest` by default, the model the price constants describe. Override it with `--model <model-id>`.
- A `MISTRAL_API_KEY` already exported in your shell takes precedence over `.env`.
- `--base-url` points the lab at any OpenAI-compatible endpoint, for example a local vLLM server: `--base-url http://localhost:8000/v1`. No API key is needed in that case, and `MISTRAL_API_KEY` is never sent to that endpoint.
- `consistency` makes 5 calls per field at temperature 1.0 (SimpleQA sampled at temperature 1); `stated` makes 1 call at temperature 0 and asks for a confidence between 0 and 1. Both ask for JSON (`response_format: json_object`).
- In live mode, tokens are the usage the endpoint reports and latency is wall-clock time. Cost still uses the price constants at the top of `lab.py`.
- Live calls to a hosted API are billed by the provider: about 36 calls for the two commands above.
