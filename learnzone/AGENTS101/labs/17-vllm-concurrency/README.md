# Lab 17: vLLM on one L4, concurrency 1 to 64

About 15 minutes. One model on one GPU. You raise the number of requests in flight and watch three numbers: time to first token (TTFT), time per output token (TPOT) and throughput. Then you turn the sweep into a GPU count.

## Setup

Needs `uv` and Python 3.11 or later. Standard library only: nothing to install, no account, no network, no GPU.

```
cd labs/17-vllm-concurrency
uv run lab.py
```

## The scenario

An ARES-like extraction service: `mistralai/Mistral-7B-Instruct-v0.3` (BF16, about 14.5 GB of weights) on vLLM, one NVIDIA L4 (24 GB). SLO: p90 TTFT at most 2,000 ms and p90 TPOT at most 100 ms. Peak load to size for: 2 requests per second, with 30% headroom. Request shapes, SLO, peak and headroom are illustrative (lesson 17 brief).

The lesson's memory arithmetic puts the KV-cache ceiling at about 16 sequences of 2,800 tokens on this GPU. Keep that number in mind.

| Workload | Request shape |
|---|---|
| `random` | 2,500 unique input tokens, 300 output tokens |
| `kpi12` | each 2,000-token report page asked 12 KPI questions: 2,450 shared input tokens, 50 unique, 300 out |
| `mixed` | like `random`, but 1 request in 4 carries a 3,500-token prompt |

Flags: `--workload`, `--concurrency C [C ...]`, `--prefix-caching off|on [...]`, `--max-num-batched-tokens N [...]`. Sizing knobs: `--slo-ttft-ms`, `--slo-tpot-ms`, `--peak-rps`, `--headroom` (defaults at the top of `lab.py`).

## What the numbers are

- **Offline by default.** A fake benchmark replays `fixtures/sweeps.json`, keyed by workload, prefix caching, `max_num_batched_tokens` and concurrency. Every table is headed `SIMULATED: design values, not measurements`.
- **Every number is simulated**: a design value consistent with the lesson's arithmetic, not a measurement of vLLM, Mistral 7B or an L4. The rules are in the `_note` of the fixture file, and `check.py` verifies them: below the ceiling, req/s = C ÷ (TTFT + TPOT × 299); above it, req/s is capped and TTFT follows Little's Law.
- **Columns.** `running`, `waiting`, `kv_%`, `hit_%` and `preempt` are what vLLM's `/metrics` page would show. TPOT is (end-to-end − TTFT) ÷ (output tokens − 1) per request. `in_slo_%` is the share of requests that meet both p90 targets, and `goodput` is those requests per second.
- **No cost column.** This lab stops at a GPU count. Lesson 18 turns GPUs into cost per task.

## Experiment 1: raise concurrency from 1 to 64

Change:

```
uv run lab.py --concurrency 1 4 8 16 32 64
```

Predict first: at which concurrency does `out_tok_s` stop rising? What happens to TTFT after that point? Use the KV ceiling of about 16 sequences.

Look for:
- `out_tok_s` climbs from 16 to 180 up to C = 16, then stays flat.
- TPOT drifts from 60 to 92 ms. Each user gets slower tokens as the batch grows, but only by about 1.5×, while throughput grows about 11×.
- Above 16, `running` stays at 16 and `waiting` fills. TTFT jumps from 1.2 s to 26 s, then 79 s. `preempt` turns non-zero. `in_slo_%` falls to 8%.
- `goodput` peaks at C = 16 (0.601 req/s) and collapses above it, even though `out_tok_s` does not move. Size from goodput, not from tokens per second.

## Experiment 2: prefix caching on the 12-KPI workload

Change:

```
uv run lab.py --workload kpi12 --prefix-caching off on
```

Predict first: which moves more, TTFT or TPOT? Does the ceiling of 16 running requests still hold when the requests share 2,450 tokens?

Look for:
- `hit_%` goes from 0 to about 90%. The shared prefix is computed once and its KV blocks are stored once, so all 32 requests run (`running` 32, `waiting` 0, `kv_%` 40).
- TTFT falls from 26.3 s to 0.50 s. TPOT stays at 90 ms: prefix caching skips prefill work, it does not speed up decoding.
- `req_s` nearly doubles (0.601 to 1.167), and `in_slo_%` goes from 8 to 100. Once the TODO is written, the sizing line goes from no answer (the "off" run misses the p90 TTFT target; 5 GPUs in Experiment 1) to 3. You saved two GPUs by reshaping the workload, not by buying hardware.

## Experiment 3: the chunked-prefill budget on a mixed workload

Change:

```
uv run lab.py --workload mixed --max-num-batched-tokens 2048 8192
```

Predict first: which setting gives the better TTFT, and which the better ITL p99? Why can one GPU not have both?

Look for:
- 2,048: TTFT p50 1.60 s, ITL p99 110 ms. Smaller prefill chunks interrupt decodes less, so the tail of the gaps between tokens stays short. TTFT pays, and p90 TTFT (2.40 s) breaks the SLO.
- 8,192: TTFT p50 0.90 s, ITL p99 240 ms. Long prompts get through faster, and the streams of everyone else stall while they do.
- TPOT p50 and `out_tok_s` barely move. The knob decides which latency you protect, not how much work the GPU does.
- The sizing line picks 8,192, because the SLO here has no ITL target. A user watching a stream that freezes for a quarter of a second is invisible to that number. Decide which tail you promise before you size.
- Disaggregated prefill moves prefill and decode onto separate GPU pools. It targets tail ITL and separate tuning, not throughput, and needs at least two GPUs, so this lab cannot try it.

## The TODO

One TODO, in `size_gpus()` in `lab.py`. Keep the rows whose p90 TTFT and p90 TPOT both meet the SLO, take the one with the highest concurrency, read its `req_s` as per-GPU goodput, and return `(concurrency, goodput, ceil(peak_rps / (goodput × (1 − headroom))))`. If no row meets the SLO, return `(0, 0.0, None)`. About five lines.

Before you write it, every run prints `TODO: size_gpus` instead of a GPU count. The experiments still run. Then:

```
uv run check.py
uv run lab.py --concurrency 1 4 8 16 32 64 --peak-rps 5
```

`check.py` first checks the fixture arithmetic, then expects 5 GPUs on Experiment 1, 12 GPUs at a 5 req/s peak, 3 GPUs with prefix caching on, and no answer for the 2,048 setting of Experiment 3. It exits 1 until the TODO is written and 0 after.

## Optional: run it for real on a GCP VM

Not needed for the lab. **The real serving path is untested**: nobody has run this `vllm serve` command or `lab.py --live` against vLLM on an L4. Results will differ from the fixtures.

VM assumptions: one NVIDIA L4 (24 GB), a model of 8B parameters or less, vLLM installed with GPU drivers working. Start the server on the VM (command assembled from the vLLM and Mistral docs in the lesson 17 brief, read 2026-11-12):

```
vllm serve mistralai/Mistral-7B-Instruct-v0.3 \
  --tokenizer_mode mistral --config_format mistral --load_format mistral \
  --max-model-len 4096 \
  --gpu-memory-utilization 0.92 \
  --max-num-seqs 64 \
  --enable-prefix-caching
```

- `--max-num-seqs 64` lets the server admit up to 64 sequences, so KV memory, not this flag, becomes the limit near 16.
- Prefix caching is set explicitly because the docs read for the brief do not state its default. For Experiment 2 "off", restart with `--disable-prefix-caching`. For Experiment 3, restart with `--max-num-batched-tokens 2048`, then `8192`.
- Host and port: TODO(source). The brief did not verify `vllm serve`'s `--host`/`--port` flags or its default port. Check `vllm serve --help`, then reach that port from your laptop (an SSH tunnel or a firewall rule).
- Watch the server log at start-up for the KV-cache capacity it reports, and compare it with the lesson's estimate of about 46,000 tokens.

Then, from your laptop, point the lab at the server. `--model` is required with `--base-url`: use the name the server serves.

```
uv run lab.py --live --base-url http://<vm>:<port>/v1 --model mistralai/Mistral-7B-Instruct-v0.3
uv run lab.py --live --base-url http://<vm>:<port>/v1 --model mistralai/Mistral-7B-Instruct-v0.3 --workload kpi12 --prefix-caching on
```

- `--live` is a small load generator in `lab.py`, like `vllm bench serve --max-concurrency C --request-rate inf`. For each concurrency it sends `max(10, 4 × C)` streaming `/chat/completions` requests (`--num-prompts` to change), keeps exactly C in flight, and times every streamed chunk. It also polls `<server>/metrics` for `vllm:num_requests_running`, `vllm:num_requests_waiting`, `vllm:kv_cache_usage_perc`, `vllm:num_preemptions`, `vllm:prefix_cache_hits` and `vllm:prefix_cache_queries`.
- In live mode, `--prefix-caching` and `--max-num-batched-tokens` are labels for the table. The server's start-up flags decide what actually runs, so pass one value and restart vLLM to change it.
- Prompts are random words, about one token each: lengths are approximate. Output tokens come from the server's usage report when it sends one, otherwise from the count of streamed chunks. The model may stop before `max_tokens`. The scale of `vllm:kv_cache_usage_perc` (fraction or percent) is assumed to be a fraction; check one value by hand.
- At C = 1 with 300 output tokens, one request takes about 18 s in the simulation, so a full sweep takes several minutes.
- To cross-check against vLLM's own tool, run on the VM, for each C in 1 4 8 16 32 64:

```
vllm bench serve \
  --backend vllm \
  --model mistralai/Mistral-7B-Instruct-v0.3 \
  --endpoint /v1/completions \
  --dataset-name random --random-input-len 2500 --random-output-len 300 \
  --num-prompts 200 --max-concurrency $C --request-rate inf \
  --ignore-eos --seed 42 \
  --goodput ttft:2000 tpot:100 \
  --percentile-metrics ttft,tpot,itl --metric-percentiles 50,90,99
```

### Rehearse the live path without a GPU

`stub_server.py` is a fake streaming server: no model, no GPU, numbers meaningless. It lets 16 requests run at once and makes the rest wait, so the shape of Experiment 1 shows up in seconds.

```
uv run stub_server.py --port 8077
# in a second terminal:
uv run lab.py --live --base-url http://127.0.0.1:8077/v1 --model stub --input-len 50 --output-len 20
```

### Against the hosted Mistral API

`uv run lab.py --live` without `--base-url` sends the sweep to the Mistral API (default endpoint unverified, marked `TODO(source)` in `lab.py`), with `MISTRAL_API_KEY` read from the nearest `.env` above the lab folder and `mistral-small-latest` unless you pass `--model`. Those calls are billed and rate-limited, and the server columns stay empty: you are measuring Mistral's fleet and your network, not a GPU you control. The footer estimates the bill from the tokens used and the Mistral Small 4 list price (0.15 / 0.60 USD per million input / output tokens, recorded 2026-11-12 from https://docs.mistral.ai/inference/pricing). Prices change: check the page before you trust the estimate, and confirm the currency (USD or EUR) by eye. Never tested.
