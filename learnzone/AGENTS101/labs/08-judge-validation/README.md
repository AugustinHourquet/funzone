# Lab 08: validate an LLM judge against human labels

About 15 minutes. One failure mode, four judge prompts, 200 traces labelled by an expert. You switch the judge prompt and the split, and read what changes: TPR, TNR, raw agreement, false alarms, and the corrected production pass rate.

## Setup

Needs `uv` and Python 3.11 or later. Standard library only: nothing to install, no account, no network.

```
cd labs/08-judge-validation
uv run lab.py
```

## The task

An extractor pulls one figure from a financial statement page and cites where it found it. Lesson 7's error analysis found the failure mode **wrong column**: the value comes from the prior-year column (`Group 2025`) or the parent-only column (`Parent 2026`) instead of the current-year consolidated one (`Group 2026`). Column order varies by page, and the citation can be wrong. A judge reads one trace and answers PASS or FAIL for this one criterion.

A senior credit analyst labelled 200 traces Pass or Fail, each with a critique. They are split as in the brief:

| Split | Traces | Human Pass / Fail | Used for |
|---|---|---|---|
| `train` | 30 | 15 / 15 | few-shot examples pasted into the v2 and v3 prompts |
| `dev` | 85 | 50 / 35 | comparing verdicts to labels while you edit the prompt |
| `test` | 85 | 50 / 35 | one final check, never used to edit the prompt |
| `prod` | 1,000 | no labels | "production" traffic; the lab knows a simulated truth (950 / 50) |

Judge prompts (`--prompt`, one or several side by side):

| Prompt | File | What it is |
|---|---|---|
| `v0` | none | Always answers PASS. No model call. |
| `v1` | `prompts/v1_generic.txt` | "Is this extraction correct? Answer PASS or FAIL." |
| `v2` | `prompts/v2_criterion.txt` | The criterion in one paragraph, the 30 train examples with critiques, critique before verdict. |
| `v3` | `prompts/v3_leaky.txt` | v2 plus the first 20 dev examples pasted in. |

Flags: `--prompt v0 v1 v2 v3` (default `v2`), `--split train|dev|test|prod` (default `dev`), `--rates dev|test` (with `--split prod`: where TPR and TNR come from, default `test`).

Rates use the course glossary, positive = Pass: **TPR** is the share of human Passes the judge passes, **TNR** the share of human Fails the judge fails. A **flag** is a judge FAIL; a **false alarm** is a human Pass judged FAIL. Careful: the evals FAQ counts an error as the positive class, so its "TPR" is this lab's TNR.

## What the numbers are

- **Offline by default.** A fake judge client replays `fixtures/verdicts.json`, keyed by (prompt hash, trace id). It never reads the trace.
- **Every verdict is simulated**: a design value chosen so the counts match the lesson brief. It is not the output of a real model. Traces, companies and figures in `fixtures/traces.json` are fictional.
- **Edit a prompt file and the hash no longer matches**: the lab prints "no fixture for this prompt" and exits. To judge an edited prompt, use `--live` (below).
- **Production truth is simulated.** It exists only so you can check whether a correction works. A real system has only the judge's verdicts.
- **No cost or latency columns**: no judge price is sourced for this lab. `judge_calls` is the number of judge calls on the split shown (0 for v0).
- **95% CI** (production only): percentile bootstrap, 2,000 resamples of the labelled split and of the production verdicts, fixed seed. The method follows the `judgy` README (which defaults to 20,000 resamples); it is not the method of the ICML 2026 paper cited in the lesson.

## Experiment 1: generic vs specific prompt, and the always-PASS trap

Change:

```
uv run lab.py --prompt v0 v1 v2 --split dev
```

Predict first: rank v0, v1 and v2 by raw agreement. Then rank them by how many of the 35 wrong-column extractions they catch. Is it the same ranking?

Look for:
- `agreement`: v0 scores 58.8% without catching a single failure. On a batch with 5% failures it would score 95%.
- The confusion matrices: how many human Fails each judge lets through (`human Fail` / `judge PASS`).
- Now fill the TODO (see below, 3 to 5 lines) and run the same command. Read `TPR` and `TNR`: v1 at 81.2% agreement has TNR 60.0% (14 of 35 failures pass); v2 lifts TNR to 88.6% for a 2-point TPR loss. v0: TPR 100%, TNR 0%.
- The `disagrees:` lines under each matrix are the first three traces where judge and expert differ, with the expert's critique. That is where you would start debugging a judge.

## Experiment 2: leak dev examples into the prompt

Change:

```
uv run lab.py --prompt v3 --split dev
uv run lab.py --prompt v3 v2 --split test
```

Predict first: v3 is v2 plus 20 more expert examples. Will it beat v2 on test?

Look for:
- v3 on dev: 97.6% agreement, TNR 97.1%. It looks like the best judge so far.
- v3 on test: TNR 77.1%, a 20-point drop from dev. v2's dev-to-test gap is under 3 points on both rates.
- Why: 20 of the 85 dev traces sit inside v3's prompt, and dev guided the edits. Dev no longer measures anything new. Only the untouched test set shows it.

## Experiment 3: correct the production pass rate

Change:

```
uv run lab.py --prompt v1 v2 v3 v0 --split prod
uv run lab.py --prompt v3 --split prod --rates dev
```

Predict first: the true pass rate is 95%. Which judge's `observed_pass` is closest? What happens to v0? What changes for v3 when its rates come from dev instead of test?

Look for:
- `observed_pass` 95.2%, 88.1% and 86.6% for v1, v2 and v3. With test rates, `corrected_pass` brings each to about 95%. v0 cannot be corrected: TPR + TNR - 1 = 0.
- v3 corrected with its dev rates: 88.0%, and its interval excludes 95%. Overfit rates give a confident, wrong correction.
- The `95% CI` width with only 85 labelled traces. The upper bound is clipped at 100%.
- `flags` and `false_alarms`: v2 flags 119 traces, 76 of them false alarms. That is the reviewers' queue. v1's corrected rate is right, yet it lets 21 of 50 failures through: the correction fixes the rate, not the per-trace flags.

## The TODO

One TODO, `rates(human, judge)` in `lab.py`: return `(tpr, tnr)` with positive = Pass, and `None` for a rate whose class is missing. Before you fill it, the table prints `TODO` for TPR and TNR and `--split prod` shows only the naive `observed_pass`. Everything else runs. `uv run check.py` confirms it, and also checks that the fixtures match the brief's counts.

## Optional: run against a real model

Not needed for the lab. Results will differ from the fixtures. This is the only way to judge a prompt you edited. The live path was tested against a local stub server. It also ran once against the Mistral API by accident during the build (v2 on dev, 85 calls); the run completed, but its output was not recorded or checked, so treat live mode as untested. The default endpoint in `lab.py` is not in the lesson sources (`TODO(source)`): confirm it in the Mistral API docs first.

Put your key in a `.env` file at the repo root (git ignores it). The lab finds it on its own by searching up from its folder:

```
MISTRAL_API_KEY=...
```

```
uv run lab.py --live --prompt v2 --split dev
```

- **Billed, and not small.** Each trace is one call. The v2 prompt is about 20 KB and v3 about 32 KB, so `--split dev` sends 85 calls of several thousand input tokens each. `--split prod` sends 1,000 calls plus the labelled split for the rates. Start with `--split dev`.
- `--live` uses `mistral-small-latest` by default. Override it with `--model <model-id>`. The lesson's sources favour the strongest judge model your cost and latency budget allows.
- A `MISTRAL_API_KEY` already exported in your shell takes precedence over `.env`.
- `--base-url` points the lab at any OpenAI-compatible endpoint, for example a local vLLM server: `--base-url http://localhost:8000/v1`. No API key is needed in that case, and `MISTRAL_API_KEY` is never sent to that endpoint.
- The verdict is the last `PASS` or `FAIL` in the reply. A reply with neither counts as FAIL, and the count is printed under the table.
- Human labels and the production truth still come from the fixtures. The prompt's `{{TRACE}}` placeholder is replaced by the trace text.
