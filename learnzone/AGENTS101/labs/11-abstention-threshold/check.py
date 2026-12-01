# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""Checks the lab: fixture histograms and shipped counts first, then the score TODO.

    uv run check.py

Exit code 0 when everything passes, 1 otherwise. Offline only.
"""
from __future__ import annotations

import json
import sys

import lab

# Design histograms from brief 11 (Worked example): bucket lower bound -> (correct, wrong).
HISTOGRAMS = {
    "consistency": {0.95: (490, 10), 0.85: (180, 20), 0.70: (117, 33), 0.50: (60, 40), 0.0: (15, 35)},
    "stated": {0.95: (690, 60), 0.85: (120, 30), 0.70: (42, 28), 0.50: (10, 10), 0.0: (0, 10)},
}
# (signal, tau) -> (answered, correct, wrong, abstained). Shipped: must hold with or without the TODO.
COUNTS = {
    ("consistency", 0.0): (1000, 862, 138, 0), ("consistency", 0.5): (950, 847, 103, 50),
    ("consistency", 0.7): (850, 787, 63, 150), ("consistency", 0.85): (700, 670, 30, 300),
    ("consistency", 0.95): (500, 490, 10, 500),
    ("stated", 0.0): (1000, 862, 138, 0), ("stated", 0.5): (990, 862, 128, 10),
    ("stated", 0.7): (970, 852, 118, 30), ("stated", 0.85): (900, 810, 90, 100),
    ("stated", 0.95): (750, 690, 60, 250),
}
# (signal, tau, penalty) -> score. Needs the TODO.
SCORES = {
    ("consistency", 0.85, 9): 400, ("stated", 0.95, 9): 150, ("consistency", 0.0, 0): 862,
    ("consistency", 0.5, 1): 744, ("consistency", 0.7, 2): 661, ("consistency", 0.0, 9): -380,
}
# penalty -> best tau over the sweep (ties go to the lower tau). Needs the TODO.
BEST = {("consistency", 0): 0.0, ("consistency", 1): 0.5, ("consistency", 2): 0.7,
        ("consistency", 9): 0.85, ("stated", 9): 0.95}

failures = 0


def report(ok: bool, label: str, detail: str = "") -> None:
    global failures
    failures += not ok
    print(f"[{'ok' if ok else 'FAIL'}] {label}" + (f"\n       {detail}" if detail and not ok else ""))


def bucket(conf: float) -> float:
    return max(b for b in (0.95, 0.85, 0.70, 0.50, 0.0) if conf >= b)


print("Fixtures")
rows = json.loads((lab.FIXTURES / "fields.json").read_text())["records"]
report(len(rows) == 1000 and len({r["field_id"] for r in rows}) == 1000, "1,000 records with unique field ids")
for signal, want in HISTOGRAMS.items():
    got = {b: [0, 0] for b in want}
    for r in rows:
        got[bucket(r[f"conf_{signal}"])][r["predicted_value"] != r["gold_value"]] += 1
    got = {b: tuple(v) for b, v in got.items()}
    report(got == want, f"{signal}: bucket histogram matches the brief (862 correct, 138 wrong)",
           f"expected {want}, got {got}")
grid = all(round(r["conf_consistency"] * 10, 6).is_integer() and 0.2 <= r["conf_consistency"] <= 1
           for r in rows)
report(grid, "conf_consistency is on the 5-sample agreement grid (0.2 to 1.0, steps of 0.1)")
report(all(r["tokens_in"] == 1200 and r["tokens_out"] == 40 for r in rows),
       "every call is 1,200 input + 40 output tokens (design value)")

print("\nShipped behaviour (must pass with or without the TODO)")
for (signal, tau), want in COUNTS.items():
    t = lab.tally(lab.load_offline(signal), tau)
    got = (t["answered"], t["correct"], t["wrong"], t["abstained"])
    report(got == want, f"{signal}, tau {tau}: answered/correct/wrong/abstained = {want}", f"got {got}")
c, s = lab.tally(lab.load_offline("consistency"), 0), lab.tally(lab.load_offline("stated"), 0)
report(c["total_tokens"] == 6_200_000 and s["total_tokens"] == 1_240_000,
       "tokens for 1,000 fields: consistency 6,200,000, stated 1,240,000",
       f"got {c['total_tokens']:,} and {s['total_tokens']:,}")
report(c["latency_ms_per_field"] == 3000 and s["latency_ms_per_field"] == 600,
       "latency per field: consistency 3,000 ms, stated 600 ms",
       f"got {c['latency_ms_per_field']} and {s['latency_ms_per_field']}")
near = lab.agreement([100.0, 100.0, 100.0, 100.0, 100.4])
report(near == (100.0, 0.9), "agreement(): 4 identical samples + 1 rounding variant -> 0.9", f"got {near}")

print("\nTODO: score_run() in lab.py")
for (signal, tau, penalty), want in SCORES.items():
    got = lab.score_run(lab.load_offline(signal), tau, penalty)["score"]
    hint = " score_run() still returns None: the TODO is not filled." if got is None else ""
    report(got == want, f"{signal}, tau {tau}, penalty {penalty}: score {want}", f"got {got}.{hint}")
for (signal, penalty), want in BEST.items():
    records = lab.load_offline(signal)
    best = lab.best_row([lab.score_run(records, tau, penalty) for tau in lab.SWEEP_TAUS])
    got = None if best is None else best["tau"]
    report(got == want, f"{signal}, penalty {penalty}: best tau {want}", f"got {got}")

print(f"\n{'All checks passed.' if not failures else f'{failures} check(s) failed.'}")
sys.exit(1 if failures else 0)
