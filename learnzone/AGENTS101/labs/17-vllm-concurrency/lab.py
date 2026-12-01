# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""AGENTS101 lab 17: vLLM on one NVIDIA L4. Raise concurrency, watch TTFT, TPOT and throughput.

    uv run lab.py --concurrency 1 4 8 16 32 64                          # Experiment 1
    uv run lab.py --workload kpi12 --prefix-caching off on              # Experiment 2
    uv run lab.py --workload mixed --max-num-batched-tokens 2048 8192   # Experiment 3
    uv run lab.py --live --base-url http://localhost:8000/v1 --model mistralai/Mistral-7B-Instruct-v0.3

Offline by default: a fake benchmark replays fixtures/sweeps.json.
Every number in those fixtures is a simulated design value, not a measurement.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

# ----------------------------------------------------------------------------
# Knobs
# ----------------------------------------------------------------------------
SLO_TTFT_MS = 2000   # p90 TTFT target, illustrative (--slo-ttft-ms)
SLO_TPOT_MS = 100    # p90 TPOT target, illustrative (--slo-tpot-ms)
PEAK_RPS = 2.0       # peak requests per second to size for, illustrative (--peak-rps)
HEADROOM = 0.30      # spare capacity kept free, illustrative (--headroom)

# Live mode request shape (brief 17: 2,500 in, 300 out). Prompt length is
# approximate: the lab writes words, the server's tokenizer counts tokens.
INPUT_LEN = 2500
OUTPUT_LEN = 300
LIVE_TIMEOUT_S = 600     # per request
METRICS_POLL_S = 0.5     # how often live mode samples the server's /metrics

# Mistral Small 4 list prices, as recorded from
# https://docs.mistral.ai/inference/pricing on 2026-11-12. Prices change:
# re-check the page before you reuse these numbers. Used only to estimate the
# bill of a --live sweep against the hosted Mistral API.
PRICE_INPUT_USD_PER_MTOK = 0.15
PRICE_OUTPUT_USD_PER_MTOK = 0.60

# TODO(source): endpoint not in the lesson brief; confirm it in the Mistral API
# docs before a --live run. Override with --base-url (e.g. your vLLM server).
DEFAULT_BASE_URL = "https://api.mistral.ai/v1"
DEFAULT_MODEL = "mistral-small-latest"  # Mistral Small; matches the prices above

FIXTURES = Path(__file__).parent / "fixtures"
WORKLOADS = {
    "random": "2,500 unique input tokens, 300 output tokens per request",
    "kpi12": "each 2,000-token page asked 12 KPI questions: 2,450 shared input tokens, 50 unique, 300 out",
    "mixed": "like random, but 1 request in 4 carries a 3,500-token prompt",
}
DEFAULT_CONCURRENCY = {"random": [1, 4, 8, 16, 32, 64], "kpi12": [32], "mixed": [16]}
METRIC_NAMES = {  # vLLM Prometheus metrics read in live mode (brief 17, claim 14)
    "running": "vllm:num_requests_running",
    "waiting": "vllm:num_requests_waiting",
    "kv": "vllm:kv_cache_usage_perc",
    "preemptions": "vllm:num_preemptions",
    "hits": "vllm:prefix_cache_hits",
    "queries": "vllm:prefix_cache_queries",
}


# ----------------------------------------------------------------------------
# The sizing rule: the one TODO
# ----------------------------------------------------------------------------
def size_gpus(rows: list[dict], slo: tuple[float, float], peak_rps: float, headroom: float):
    """Turn one concurrency sweep into a GPU count.

    rows: one dict per concurrency, with "concurrency", "req_s", "ttft_p90_s", "tpot_p90_ms".
    slo:  (p90 TTFT target in ms, p90 TPOT target in ms).
    Returns (concurrency, goodput_req_s_per_gpu, gpus), or (0, 0.0, None) when no row meets
    the SLO. Returns None while the TODO is not written.
    """
    # TODO (the only one, 10 lines or fewer): keep the rows whose p90 TTFT (convert
    # seconds to ms) and p90 TPOT both meet `slo`. If none does, return (0, 0.0, None).
    # Otherwise take the row with the highest concurrency: its req_s is the per-GPU
    # goodput. Return (its concurrency, its req_s,
    # math.ceil(peak_rps / (req_s * (1 - headroom)))). Confirm: uv run check.py
    return None


# ----------------------------------------------------------------------------
# Benchmarks: fake (fixtures) and live (streaming load generator over urllib)
# ----------------------------------------------------------------------------
class FakeBench:
    """Replays fixtures keyed by (workload, prefix caching, max_num_batched_tokens, concurrency)."""
    live = False

    def __init__(self):
        self.rows = json.loads((FIXTURES / "sweeps.json").read_text())["rows"]

    def settings(self, workload: str) -> list[str]:
        return [f"--prefix-caching {r['prefix_caching']} --max-num-batched-tokens "
                f"{r['max_num_batched_tokens']} --concurrency {r['concurrency']}"
                for r in self.rows if r["workload"] == workload]

    def run(self, workload: str, prefix_caching: str, max_batched: int, concurrency: int) -> dict:
        for r in self.rows:
            if (r["workload"], r["prefix_caching"], r["max_num_batched_tokens"], r["concurrency"]) == (
                    workload, prefix_caching, max_batched, concurrency):
                return dict(r)
        raise LookupError(
            f"no simulated result for --workload {workload} --prefix-caching {prefix_caching} "
            f"--max-num-batched-tokens {max_batched} --concurrency {concurrency}.\n"
            f"Simulated settings for {workload}:\n  " + "\n  ".join(self.settings(workload)))


WORDS = ("revenue margin cash debt equity asset liability interest income expense segment growth "
         "quarter guidance dividend capital ratio lease goodwill impairment provision tax credit "
         "risk market customer contract backlog volume price cost reserve loan deposit fee").split()


def _words(rng: random.Random, n: int) -> str:
    return " ".join(rng.choice(WORDS) for _ in range(n))


def make_prompts(workload: str, n: int, input_len: int, seed: int = 42) -> list[str]:
    """Deterministic prompts of roughly `input_len` tokens (one word is about one token)."""
    rng = random.Random(seed)
    if workload == "kpi12":
        instructions = "Extract the KPI asked below from the report page. " + _words(rng, input_len * 450 // 2500)
        page_len = input_len * 2000 // 2500
        pages = [_words(random.Random(seed + 1000 + p), page_len) for p in range(n // 12 + 1)]
        return [f"{instructions}\n\nPAGE {i // 12}:\n{pages[i // 12]}\n\nKPI {i % 12 + 1}: "
                f"{_words(rng, input_len * 50 // 2500)}" for i in range(n)]
    if workload == "mixed":
        return [_words(rng, input_len + 1000 if i % 4 == 3 else input_len) for i in range(n)]
    return [_words(rng, input_len) for _ in range(n)]


def scrape_metrics(url: str | None) -> dict[str, float] | None:
    """Read a Prometheus text page into {metric name: value summed over label sets}."""
    if not url:
        return None
    try:
        with urllib.request.urlopen(url, timeout=5) as response:
            text = response.read().decode(errors="replace")
    except (urllib.error.URLError, OSError):
        return None
    values: dict[str, float] = {}
    for line in text.splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        name_part, _, value = line.rpartition(" ")
        name = name_part.split("{", 1)[0].strip().removesuffix("_total")
        try:
            values[name] = values.get(name, 0.0) + float(value)
        except ValueError:
            continue
    return values


def percentile(values: list[float], p: float) -> float | None:
    if not values:
        return None
    s = sorted(values)
    k = (len(s) - 1) * p / 100
    lo, hi = math.floor(k), math.ceil(k)
    return s[lo] + (s[hi] - s[lo]) * (k - lo)


class LiveBench:
    """Closed-loop load generator, like `vllm bench serve --max-concurrency C --request-rate inf`.

    Streams /chat/completions; TTFT = time to first content chunk; TPOT per request =
    (end-to-end - TTFT) / (output tokens - 1); ITL = gaps between content chunks.
    """
    live = True

    def __init__(self, base_url: str, model: str, api_key: str | None, slo: tuple[float, float],
                 input_len: int = INPUT_LEN, output_len: int = OUTPUT_LEN, num_prompts: int | None = None,
                 metrics_url: str | None = None):
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.model, self.api_key, self.slo = model, api_key, slo
        self.input_len, self.output_len, self.num_prompts = input_len, output_len, num_prompts
        self.metrics_url = metrics_url
        self.input_tokens = self.output_tokens = 0

    def _one(self, prompt: str) -> dict:
        payload = {"model": self.model, "messages": [{"role": "user", "content": prompt}],
                   "max_tokens": self.output_len, "temperature": 0, "stream": True}
        headers = {"Content-Type": "application/json", "Accept": "text/event-stream"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        request = urllib.request.Request(self.url, json.dumps(payload).encode(), headers, method="POST")
        start = time.perf_counter()
        first = last = None
        chunks, gaps, usage = 0, [], None
        try:
            with urllib.request.urlopen(request, timeout=LIVE_TIMEOUT_S) as response:
                for raw in response:
                    line = raw.decode(errors="replace").strip()
                    if not line.startswith("data:"):
                        continue
                    data = line[5:].strip()
                    if data == "[DONE]":
                        break
                    chunk = json.loads(data)
                    usage = chunk.get("usage") or usage
                    choices = chunk.get("choices") or []
                    if choices and (choices[0].get("delta") or {}).get("content"):
                        now = time.perf_counter()
                        if first is None:
                            first = now
                        else:
                            gaps.append(now - last)
                        last = now
                        chunks += 1
        except urllib.error.HTTPError as e:
            return {"ok": False, "error": f"HTTP {e.code}: {e.read().decode(errors='replace')[:200]}"}
        except (urllib.error.URLError, OSError, ValueError) as e:
            return {"ok": False, "error": f"{type(e).__name__}: {e}"}
        end = time.perf_counter()
        if first is None:
            return {"ok": False, "error": "stream ended with no content"}
        out = (usage or {}).get("completion_tokens") or chunks
        return {"ok": True, "ttft": first - start, "e2e": end - start, "out": out, "itl": gaps,
                "tpot": (end - first) / (out - 1) if out > 1 else None,
                "in": (usage or {}).get("prompt_tokens") or len(prompt.split())}

    def run(self, workload: str, prefix_caching: str, max_batched: int, concurrency: int) -> dict:
        n = self.num_prompts or max(10, 4 * concurrency)
        prompts = make_prompts(workload, n, self.input_len)
        before = scrape_metrics(self.metrics_url)
        peak = {"running": None, "waiting": None, "kv": None}
        stop = threading.Event()

        def sample():
            while not stop.is_set():
                m = scrape_metrics(self.metrics_url)
                for key in peak:
                    if m and METRIC_NAMES[key] in m:
                        peak[key] = max(peak[key] or 0.0, m[METRIC_NAMES[key]])
                stop.wait(METRICS_POLL_S)

        sampler = threading.Thread(target=sample, daemon=True)
        if before is not None:
            sampler.start()
        start = time.perf_counter()
        with ThreadPoolExecutor(max_workers=concurrency) as pool:
            results = list(pool.map(self._one, prompts))
        wall = time.perf_counter() - start
        stop.set()
        if before is not None:
            sampler.join()
        after = scrape_metrics(self.metrics_url)

        ok = [r for r in results if r["ok"]]
        failed = [r for r in results if not r["ok"]]
        if failed:
            print(f"  C={concurrency}: {len(failed)} of {n} requests failed, first: {failed[0]['error']}",
                  file=sys.stderr)
        self.input_tokens += sum(r["in"] for r in ok)
        self.output_tokens += sum(r["out"] for r in ok)
        tpots = [r["tpot"] * 1000 for r in ok if r["tpot"] is not None]
        ttfts = [r["ttft"] for r in ok]
        in_slo = sum(1 for r in ok if r["ttft"] * 1000 <= self.slo[0]
                     and r["tpot"] is not None and r["tpot"] * 1000 <= self.slo[1])

        def delta(key):
            if before is None or after is None or METRIC_NAMES[key] not in after:
                return None
            return after[METRIC_NAMES[key]] - before.get(METRIC_NAMES[key], 0.0)

        kv = peak["kv"]
        if kv is not None and kv <= 1.0:  # assumed to be a 0-1 fraction; scale not confirmed
            kv *= 100
        hits, queries = delta("hits"), delta("queries")
        return {
            "workload": workload, "prefix_caching": prefix_caching, "max_num_batched_tokens": max_batched,
            "concurrency": concurrency, "num_prompts": n, "failed": len(failed),
            "running": peak["running"], "waiting": peak["waiting"], "kv_cache_pct": kv,
            "prefix_hit_pct": 100 * hits / queries if hits is not None and queries else None,
            "ttft_p50_s": percentile(ttfts, 50), "ttft_p90_s": percentile(ttfts, 90),
            "tpot_p50_ms": percentile(tpots, 50), "tpot_p90_ms": percentile(tpots, 90),
            "itl_p99_ms": (lambda v: v * 1000 if v is not None else None)(
                percentile([g for r in ok for g in r["itl"]], 99)),
            "out_tok_s": sum(r["out"] for r in ok) / wall, "req_s": len(ok) / wall,
            "in_slo_pct": 100 * in_slo / n, "goodput_req_s": in_slo / wall,
            "preemptions": delta("preemptions"),
        }


# ----------------------------------------------------------------------------
# Sweep, size, print
# ----------------------------------------------------------------------------
def sweep(bench, workload: str, prefix_settings: list[str], batched_settings: list[int],
          concurrencies: list[int]) -> list[dict]:
    rows = []
    for prefix in prefix_settings:
        for batched in batched_settings:
            for c in concurrencies:
                if bench.live:
                    print(f"  running C={c} ...", file=sys.stderr, flush=True)
                rows.append(bench.run(workload, prefix, batched, c))
    return rows


COLUMNS = {  # key: (header, format)
    "prefix_caching": ("prefix_cache", "{}"),
    "max_num_batched_tokens": ("batched_tok", "{:,}"),
    "concurrency": ("C", "{}"),
    "running": ("running", "{:.0f}"),
    "waiting": ("waiting", "{:.0f}"),
    "kv_cache_pct": ("kv_%", "{:.0f}"),
    "prefix_hit_pct": ("hit_%", "{:.0f}"),
    "ttft_p50_s": ("ttft_p50_s", "{:.2f}"),
    "ttft_p90_s": ("ttft_p90_s", "{:.2f}"),
    "tpot_p50_ms": ("tpot_p50_ms", "{:.1f}"),
    "tpot_p90_ms": ("tpot_p90_ms", "{:.1f}"),
    "itl_p99_ms": ("itl_p99_ms", "{:.0f}"),
    "out_tok_s": ("out_tok_s", "{:.0f}"),
    "req_s": ("req_s", "{:.3f}"),
    "in_slo_pct": ("in_slo_%", "{:.0f}"),
    "goodput_req_s": ("goodput", "{:.3f}"),
    "preemptions": ("preempt", "{:.0f}"),
    "failed": ("failed", "{}"),
}
VIEWS = {
    "random": ["concurrency", "running", "waiting", "kv_cache_pct", "ttft_p50_s", "ttft_p90_s",
               "tpot_p50_ms", "tpot_p90_ms", "out_tok_s", "req_s", "in_slo_pct", "goodput_req_s",
               "preemptions"],
    "kpi12": ["prefix_caching", "concurrency", "running", "waiting", "kv_cache_pct", "prefix_hit_pct",
              "ttft_p50_s", "ttft_p90_s", "tpot_p50_ms", "tpot_p90_ms", "out_tok_s", "req_s",
              "in_slo_pct"],
    "mixed": ["max_num_batched_tokens", "concurrency", "ttft_p50_s", "ttft_p90_s", "tpot_p50_ms",
              "tpot_p90_ms", "itl_p99_ms", "out_tok_s", "req_s", "in_slo_pct"],
}


def _cell(row: dict, key: str) -> str:
    value = row.get(key)
    return "-" if value is None else COLUMNS[key][1].format(value)


def print_table(rows: list[dict], live: bool, where: str = "", shape: str = "") -> None:
    keys = VIEWS[rows[0]["workload"]] + (["failed"] if live and any(r.get("failed") for r in rows) else [])
    widths = [max(len(COLUMNS[k][0]), *(len(_cell(r, k)) for r in rows)) for k in keys]
    print()
    print(f"MEASURED: live run against {where}" if live else "SIMULATED: design values, not measurements")
    print(f"workload {rows[0]['workload']}: {shape or WORKLOADS[rows[0]['workload']]}")
    print("  ".join(f"{COLUMNS[k][0]:>{w}}" for k, w in zip(keys, widths)))
    for r in rows:
        print("  ".join(f"{_cell(r, k):>{w}}" for k, w in zip(keys, widths)))


def print_sizing(rows: list[dict], slo: tuple[float, float], peak_rps: float, headroom: float) -> None:
    print(f"\nGPU sizing: p90 TTFT <= {slo[0]:,.0f} ms and p90 TPOT <= {slo[1]:,.0f} ms, "
          f"peak {peak_rps:g} req/s, headroom {headroom:.0%}")
    groups: dict[tuple, list[dict]] = {}
    for r in rows:
        groups.setdefault((r["prefix_caching"], r["max_num_batched_tokens"]), []).append(r)
    for (prefix, batched), group in groups.items():
        label = f"  prefix_caching={prefix}, max_num_batched_tokens={batched}: "
        result = size_gpus(group, slo, peak_rps, headroom)
        if result is None:
            print(label + "TODO: size_gpus (write it in lab.py, then run uv run check.py)")
        elif result[2] is None:
            print(label + "no concurrency in this sweep meets both p90 targets")
        else:
            c, goodput, gpus = result
            print(label + f"highest C within SLO = {c}, goodput {goodput:.3f} req/s per GPU -> {gpus} GPU(s)")


def print_footer(rows: list[dict], bench) -> None:
    print()
    if bench.live:
        print("Live run: wall-clock timings from this machine, so network time is included.")
        print("Output tokens = server-reported usage when present, else streamed chunks. Server columns")
        print("(running, waiting, kv_%, hit_%, preempt) come from /metrics: '-' when not readable.")
        if bench.url.startswith(DEFAULT_BASE_URL):
            cost = (bench.input_tokens * PRICE_INPUT_USD_PER_MTOK
                    + bench.output_tokens * PRICE_OUTPUT_USD_PER_MTOK) / 1_000_000
            print(f"Estimated bill: {bench.input_tokens:,} input + {bench.output_tokens:,} output tokens x "
                  f"Mistral Small 4 list price ({PRICE_INPUT_USD_PER_MTOK:.2f} / {PRICE_OUTPUT_USD_PER_MTOK:.2f}")
            print(f"USD per 1M tokens, recorded 2026-11-12 from docs.mistral.ai/inference/pricing) = {cost:.4f} USD.")
    else:
        print("Offline run. Every number above is a simulated design value for Mistral-7B-Instruct-v0.3")
        print("(BF16) under vLLM on one NVIDIA L4 (24 GB), not a measurement. 200 prompts per setting.")
    print("TTFT = time to first token. TPOT = (end-to-end - TTFT) / (output tokens - 1), per request.")
    print("in_slo_% = requests meeting both targets. goodput = those requests per second.")
    if rows[0]["workload"] == "mixed":
        print("\nOne GPU can trade TTFT for ITL with max_num_batched_tokens, not get both. Disaggregated")
        print("prefill puts prefill and decode on separate GPU pools: it targets tail ITL and separate")
        print("tuning, not throughput, and needs two or more GPUs. It cannot be tried on one L4.")


def load_dotenv() -> Path | None:
    """Load KEY=VALUE lines from the nearest .env, searching up from this lab's folder.

    Variables already set in the environment win. Standard library only.
    """
    for folder in [Path(__file__).resolve().parent, *Path(__file__).resolve().parents]:
        env_file = folder / ".env"
        if env_file.is_file():
            for raw in env_file.read_text().splitlines():
                line = raw.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                key, value = line.removeprefix("export ").split("=", 1)
                os.environ.setdefault(key.strip(), value.strip().strip("'\""))
            return env_file
    return None


def main() -> None:
    p = argparse.ArgumentParser(description="Lab 17: vLLM on one L4. Concurrency vs TTFT, TPOT, throughput.")
    p.add_argument("--workload", choices=list(WORKLOADS), default="random")
    p.add_argument("--concurrency", type=int, nargs="+",
                   help="requests in flight at once, 1 to 64 (default: 1 4 8 16 32 64 for random, "
                        "32 for kpi12, 16 for mixed)")
    p.add_argument("--prefix-caching", choices=["off", "on"], nargs="+", default=["off"],
                   help="server setting; offline it picks the fixture (default off)")
    p.add_argument("--max-num-batched-tokens", type=int, nargs="+", default=[8192],
                   help="server setting, chunked-prefill budget per step (default 8192)")
    p.add_argument("--slo-ttft-ms", type=float, default=SLO_TTFT_MS)
    p.add_argument("--slo-tpot-ms", type=float, default=SLO_TPOT_MS)
    p.add_argument("--peak-rps", type=float, default=PEAK_RPS)
    p.add_argument("--headroom", type=float, default=HEADROOM)
    p.add_argument("--live", action="store_true", help="send real requests instead of replaying fixtures")
    p.add_argument("--model", help=f"model name for --live (required with --base-url; "
                                   f"default {DEFAULT_MODEL} on the Mistral API)")
    p.add_argument("--base-url", help=f"OpenAI-compatible endpoint ending in /v1, e.g. your vLLM server "
                                      f"(default {DEFAULT_BASE_URL})")
    p.add_argument("--num-prompts", type=int, help="live: requests per concurrency (default max(10, 4 x C))")
    p.add_argument("--input-len", type=int, default=None, help=f"live: prompt words (default {INPUT_LEN})")
    p.add_argument("--output-len", type=int, default=None, help=f"live: max_tokens (default {OUTPUT_LEN})")
    args = p.parse_args()

    concurrencies = args.concurrency or DEFAULT_CONCURRENCY[args.workload]
    if not all(1 <= c <= 64 for c in concurrencies):
        p.error("--concurrency values must be between 1 and 64")
    if not 0 <= args.headroom < 1:
        p.error("--headroom must be at least 0 and below 1")
    slo = (args.slo_ttft_ms, args.slo_tpot_ms)

    if args.live:
        if len(args.prefix_caching) > 1 or len(args.max_num_batched_tokens) > 1:
            p.error("--live measures the server as it runs: restart vLLM with the setting you want "
                    "and pass one value for --prefix-caching and --max-num-batched-tokens")
        load_dotenv()
        api_key = os.environ.get("MISTRAL_API_KEY")
        metrics_url = None
        if args.base_url:
            if not args.model:
                p.error("--model is required with --base-url: the name your server serves, "
                        "e.g. mistralai/Mistral-7B-Instruct-v0.3")
            api_key = None  # MISTRAL_API_KEY goes to the default endpoint only
            metrics_url = args.base_url.rstrip("/").removesuffix("/v1") + "/metrics"
        elif not api_key:
            p.error("--live needs MISTRAL_API_KEY (put it in a .env file at the repo root), "
                    "or --base-url for your vLLM server")
        base_url = args.base_url or DEFAULT_BASE_URL
        model = args.model or DEFAULT_MODEL
        bench = LiveBench(base_url, model, api_key, slo, args.input_len or INPUT_LEN,
                          args.output_len or OUTPUT_LEN, args.num_prompts, metrics_url)
        total = sum(args.num_prompts or max(10, 4 * c) for c in concurrencies)
        print(f"Live sweep: {total} requests to {bench.url} ({model}). "
              f"Server settings are whatever vLLM was started with.", file=sys.stderr)
        if not args.base_url:
            print("Hosted API: these calls are billed, rate limits apply, and the server columns stay "
                  "empty.", file=sys.stderr)
        where = f"{base_url} ({model})"
        shape = (f"{bench.input_len:,} prompt words (about as many tokens), max_tokens {bench.output_len:,}"
                 + {"random": "", "kpi12": ", groups of 12 share a prefix",
                    "mixed": ", 1 in 4 prompts 1,000 words longer"}[args.workload])
    else:
        if args.model or args.base_url or args.num_prompts or args.input_len or args.output_len:
            p.error("--model, --base-url, --num-prompts, --input-len and --output-len only apply with --live")
        bench = FakeBench()
        where = shape = ""

    try:
        rows = sweep(bench, args.workload, args.prefix_caching, args.max_num_batched_tokens, concurrencies)
    except LookupError as e:
        sys.exit(str(e))
    print_table(rows, bench.live, where, shape)
    print_sizing(rows, slo, args.peak_rps, args.headroom)
    print_footer(rows, bench)


if __name__ == "__main__":
    main()
