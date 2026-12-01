# Lab 06: RAG knobs (chunk size, top-k, reranker)

About 15 minutes. One small RAG system over 8 pages of a fictional annual report, and 10 questions. You turn three knobs and see what happens to recall@k (did the gold passage reach the model?) and faithfulness (is the answer backed by what it saw?). Each experiment takes one command.

## Setup

Needs `uv` and Python 3.11 or later. Standard library only: nothing to install, no account, no network.

```
cd labs/06-rag-knobs
uv run lab.py
```

## The system

`chunk -> retrieve top 20 (vector) -> optional reranker -> keep top k -> reader answers`

- **Corpus:** `fixtures/pages/`, 8 pages from Kestrel Components SA's 2024 annual report (the company is invented): highlights, income statement, balance sheet, note 14 (borrowings), note 21 (leases), segment table, MD&A, risk factors. EUR millions.
- **Eval set:** `fixtures/eval.json`, 10 questions. Nine can be answered from the pages and have 11 gold passages between them, because q04 (net debt = borrowings minus cash) and q07 (revenue change needs 2023 revenue too) each need two. q10 asks for 2025 dividend guidance, which the report does not give. It is left out of recall and counts as correct only if the system abstains.
- **Chunk ids:** `<page>#<index>`. A passage at token offset t sits in chunk `t // chunk_size`. See `gold_chunk_ids()`.

Flags: `--chunk-size 100|300|1000` (tokens), `--k 1|3|10` (chunks that reach the context window), `--rerank off|on` (rerank the first-stage top 20, keep the top k), `--sweep chunk-size|k|rerank` (one experiment's settings side by side). Default: `--chunk-size 300 --k 3 --rerank off`.

Each run prints the failing questions (`qid | gold in top-k | failure point | answer`), then one table row per setting: `chunk_size | k | rerank | recall@k | faithfulness | correct | context_tokens | latency_ms | usd/1k q | failing_ids`.

## What the numbers are

- **Every number is simulated.** Offline, a fake retriever replays `fixtures/rankings.json` and a fake reader replays `fixtures/answers.json`. Rankings, answers, the supported/unsupported label on each answer statement, latencies and token counts are all design values from the lesson brief. None of them was measured on a real retriever or model.
- **Page lengths are simulated too.** The `.md` pages are abridged (about 100 words each). Offline, the lab cuts chunks from the simulated page lengths in `fixtures/corpus.json` (6,400 tokens in total).
- **recall@k** = gold passages found in the k chunks the model sees / all 11 gold passages. You compute it: see the TODO below.
- **Faithfulness** = for each answer, supported statements / all statements (the Ragas definition), then the mean over the 10 answers. Offline, the statement labels come from the fixtures.
- **correct** = the expected figure appears in the answer. For q10, the answer must say "Not in the documents".
- **Failure point** = the label from the Seven Failure Points paper, stored in the fixture: FP1 missing content, FP2 missed the top-ranked documents, FP4 not extracted, FP7 incomplete. `check.py` confirms each label matches recall.
- **context_tokens** = k x chunk size. **latency_ms** is per question, simulated. The reranker adds 350 ms. Nothing sleeps.
- **usd/1k q** = cost per 1,000 questions: tokens times the Mistral Small 4 list price, 0.15 USD per million input tokens and 0.60 USD per million output tokens, recorded from https://docs.mistral.ai/inference/pricing on 2026-11-12. The constants are at the top of `lab.py`. Each call adds 150 prompt tokens and 20 output tokens per answer statement (design values). The reranker and the embeddings are not priced. Prices change.
- The sharp drop in correct answers in the middle of a long context (k = 10) is a design assumption based on 2023 "Lost in the Middle" results. It does not claim that a current model behaves this way.

Offline fixtures cover six settings: the three in each experiment. Any other combination is refused with a list of the six.

## Experiment 1: chunk size

Change:

```
uv run lab.py --sweep chunk-size
```

(the same as `--chunk-size 100`, `300` and `1000`, at `--k 3 --rerank off`)

Predict first: which chunk size gives the best recall@3? Does the best recall also give the most correct answers?

Look for:
- recall@k climbs from 100 to 1,000 tokens, but `correct` peaks at 300 and drops at 1,000 as faithfulness falls.
- The failure points move. At 100 tokens they are FP2 and FP7: the gold passage is not in the top 3, or only half of it is. At 1,000 tokens they are FP4: q02 and q07 have every gold passage in context (`1/1`, `2/2`) and still read the wrong figure. A 1,000-token chunk of the segment table puts the 2023 column next to the 2024 one.
- `context_tokens` and `usd/1k q`. Bigger chunks cost more on every question.

## Experiment 2: top-k

Change:

```
uv run lab.py --sweep k
```

(the same as `--k 1`, `3` and `10`, at `--chunk-size 300 --rerank off`)

Predict first: does k = 10 beat k = 3 on correct answers? How many more context tokens does it send?

Look for:
- k = 1: q07 needs two passages and gets one (FP7). q04 gets neither of its two (FP2). The answers are mostly "Not in the documents": wrong, but faithful. That is why faithfulness is highest here.
- k = 10: recall@k reaches its maximum, yet `correct` stays where it was at k = 3. q04 now has both gold passages (`2/2`) in context, at ranks 6 and 8, and the answer is still wrong (FP4). `context_tokens` more than triples (900 to 3,000).
- Recall is not the goal. The goal is correct, faithful answers per token.

## Experiment 3: reranker

Change:

```
uv run lab.py --sweep rerank
```

(the same as `--rerank off` and `on`, at `--chunk-size 300 --k 3`)

Predict first: can recall@3 change when the context still holds only 3 chunks? What does the reranker cost?

Look for:
- recall@k and `correct` rise at the same 900 context tokens. q03's lease note ranked 14th by vector similarity ("IFRS 16 obligations" never says "lease liabilities"). The reranker looks at the first-stage top 20 and moves it up to second.
- The price: `latency_ms` rises by 350 ms per question.
- q10 fails at every setting in all three experiments. It is FP1 (missing content): the report has no 2025 guidance, and the fixture reader invents a 40% payout ratio. No retrieval knob fixes that. Abstention does.

## The TODO

One TODO, in `recall_at_k()` at the top of `lab.py` (2 to 3 lines): return the share of `gold_ids` found in `retrieved_ids[:k]`, or `None` when `gold_ids` is empty. Until you write it, the table prints `recall@k = TODO`, the `gold in top-k` column prints `TODO`, and everything else runs. You can do the three experiments first and the TODO after.

```
uv run check.py
```

`check.py` exits 1 while the TODO is open and 0 once it passes. It tests your function on small cases, checks that the chunk 300 / k 3 run reports 8/11, compares recall for all six settings with the brief, and checks that every failure-point label in the fixtures agrees with recall. It also checks the fixture arithmetic.

## Optional: run against a real model

Not needed for the lab. **The live path has not been run against a real API.** It was only tested against a local stub server, and the default endpoint in `lab.py` is unverified (`TODO(source)`): confirm it in the Mistral API docs first. Results will differ from the fixtures and from one run to the next.

Put your key in a `.env` file at the repo root (git ignores it). The lab finds it on its own by searching up from its folder:

```
MISTRAL_API_KEY=...
```

```
uv run lab.py --live --sweep chunk-size
```

- `--live` embeds chunks and questions with `mistral-embed` (`--embed-model` to change it), ranks by cosine similarity and answers with `mistral-small-latest`, the model the price constants describe. Override that with `--model <model-id>`.
- Live chunks are cut by **words**, not tokens, from the abridged pages. Each page is about 100 words, so 300 and 1,000 both give one chunk per page.
- Live, `--rerank on` is refused because the lab has no reranker for live runs. Faithfulness prints `n/a` because it needs an LLM judge, which is lesson 8. The failure point prints `-`.
- `--base-url` points the lab at any OpenAI-compatible endpoint that serves `/embeddings` and `/chat/completions`, for example a local vLLM server: `--base-url http://localhost:8000/v1`. No API key is needed in that case, and `MISTRAL_API_KEY` is never sent to that endpoint.
- A `MISTRAL_API_KEY` already exported in your shell takes precedence over `.env`. The provider bills hosted API calls.
