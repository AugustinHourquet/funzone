# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""Checks the lab: fixture arithmetic first, then the size_gpus TODO.

    uv run check.py

Exit code 0 when everything passes, 1 otherwise. Offline only.
"""
from __future__ import annotations

import sys

import lab

failures = 0


def report(ok: bool, label: str, detail: str = "") -> None:
    global failures
    failures += not ok
    print(f"[{'ok' if ok else 'FAIL'}] {label}" + (f"\n       {detail}" if detail and not ok else ""))


bench = lab.FakeBench()
rows = bench.rows
OUT = 300  # output tokens per request in every fixture


def close(a: float, b: float, tol: float) -> bool:
    return abs(a - b) <= tol


print("Fixtures (simulated design values)")
bad = [r for r in rows if r["waiting"] == 0 and not close(
    r["req_s"], r["concurrency"] / (r["ttft_p50_s"] + r["tpot_p50_ms"] / 1000 * (OUT - 1)), 0.0015)]
report(not bad, "no queue: req_s = C / (TTFT + TPOT x 299)", f"rows off: {[r['concurrency'] for r in bad]}")
bad = [r for r in rows if r["waiting"] > 0 and not close(
    r["ttft_p50_s"], r["concurrency"] / r["req_s"] - r["tpot_p50_ms"] / 1000 * (OUT - 1), 0.1)]
report(not bad, "queue: TTFT = C / req_s - TPOT x 299 (Little's Law)", f"rows off: {bad}")
report(all(close(r["out_tok_s"], r["req_s"] * OUT, 1.0) for r in rows), "out_tok_s = req_s x 300")
report(all(close(r["goodput_req_s"], r["req_s"] * r["in_slo_pct"] / 100, 0.001) for r in rows),
       "goodput = req_s x in-SLO share")
report(all(close(r["ttft_p90_s"], 1.5 * r["ttft_p50_s"], 0.06) and close(r["tpot_p90_ms"], 1.1 * r["tpot_p50_ms"], 0.05)
           for r in rows), "p90 = 1.5 x p50 for TTFT, 1.1 x p50 for TPOT (design rule)")

exp1 = lab.sweep(bench, "random", ["off"], [8192], lab.DEFAULT_CONCURRENCY["random"])
by_c = {r["concurrency"]: r for r in exp1}
report(by_c[16]["out_tok_s"] == by_c[32]["out_tok_s"] == by_c[64]["out_tok_s"]
       and by_c[8]["out_tok_s"] < by_c[16]["out_tok_s"], "Experiment 1: throughput plateaus from C = 16")
report(by_c[32]["ttft_p50_s"] > 10 * by_c[16]["ttft_p50_s"] and by_c[64]["ttft_p50_s"] > by_c[32]["ttft_p50_s"],
       "Experiment 1: TTFT explodes above C = 16")
off, on = lab.sweep(bench, "kpi12", ["off", "on"], [8192], [32])
report(on["tpot_p50_ms"] == off["tpot_p50_ms"] and on["ttft_p50_s"] < off["ttft_p50_s"],
       "Experiment 2: prefix caching cuts TTFT, leaves TPOT unchanged")
small, large = lab.sweep(bench, "mixed", ["off"], [2048, 8192], [16])
report(small["ttft_p50_s"] > large["ttft_p50_s"] and small["itl_p99_ms"] < large["itl_p99_ms"],
       "Experiment 3: 2048 gives better ITL p99, 8192 better TTFT")

print("\nTODO: size_gpus()")
slo = (2000, 100)
cases = [
    ("Experiment 1, peak 2 req/s", exp1, 2, (16, 0.601, 5)),
    ("Experiment 1, peak 5 req/s", exp1, 5, (16, 0.601, 12)),
    ("Experiment 2, prefix caching on, peak 2 req/s", [on], 2, (32, 1.167, 3)),
    ("Experiment 3, max_num_batched_tokens 2048 (p90 TTFT 2.4 s)", [small], 2, (0, 0.0, None)),
]
for label, sweep_rows, peak, want in cases:
    got = lab.size_gpus(sweep_rows, slo, peak, 0.3)
    hint = " size_gpus still returns None: the TODO is not written." if got is None else ""
    report(got is not None and tuple(got) == want, f"{label} -> {want}", f"expected {want}, got {got}.{hint}")

print(f"\n{'All checks passed.' if not failures else f'{failures} check(s) failed.'}")
sys.exit(1 if failures else 0)
