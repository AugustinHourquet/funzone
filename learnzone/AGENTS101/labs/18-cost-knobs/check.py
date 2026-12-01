# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""Checks the lab: fixture arithmetic, the shipped runs, then the escalation TODO.

    uv run check.py

Exit code 0 when everything passes, 1 otherwise. Offline only.
"""
from __future__ import annotations

import contextlib
import io
import json
import sys

import lab

C = lab.Config
# config -> (calls, fields_correct, truncated, escalations, cost_usd_per_task, latency_s)
# Expected outcomes from the lesson brief (Lab spec). All are simulated design values.
EXPECTED = {
    C(False, 0, False, False): (10, 60, 0, 0, 0.101500, 158.0),     # R0
    C(True, 0, False, False): (10, 60, 0, 0, 0.067480, 155.0),      # R1
    C(True, 1200, False, False): (10, 60, 0, 0, 0.048580, 65.0),    # R2
    C(True, 600, False, False): (10, 48, 2, 0, 0.047740, 61.0),     # R2b
    C(True, 1200, True, False): (10, 54, 0, 0, 0.022491, 42.25),    # R3
    C(True, 1200, True, True): (11, 60, 0, 1, 0.027349, 48.75),     # R3b, needs the TODO
}
NEEDS_TODO = {C(True, 1200, True, True)}

failures = 0


def report(ok: bool, label: str, detail: str = "") -> None:
    global failures
    failures += not ok
    print(f"[{'ok' if ok else 'FAIL'}] {label}" + (f"\n       {detail}" if detail and not ok else ""))


def quiet_execute(cfg: lab.Config) -> lab.Run:
    with contextlib.redirect_stdout(io.StringIO()):  # hide the "not implemented" notice
        return lab.execute(cfg)


def observed(run: lab.Run) -> tuple:
    return (len(run.calls), run.fields_correct, run.total("truncated"), run.escalations,
            round(run.total("cost_usd"), 6), round(run.total("latency_s"), 2))


def matches(got: tuple, want: tuple) -> bool:
    return got[:4] == want[:4] and abs(got[4] - want[4]) < 1e-6 and abs(got[5] - want[5]) < 1e-6


print("Fixtures and prices")
data = json.loads((lab.FIXTURES / "model_calls.json").read_text())
sections = lab.load_sections()
d = data["_design"]
report(round(d["prefix_tokens"] * d["cache_hit_share"]) == 5400, "cached tokens per call = 90% of a 6,000 prefix = 5,400")
json_large = sum(data[f"large/json/{s['id']}"]["output_tokens"] for s in sections)
report(json_large == 6000, "Large JSON-only outputs total 6,000 tokens (average 600)", f"got {json_large}")
report(all(data[f"{t}/verbose/{s['id']}"]["output_tokens"] == 1500 for s in sections for t in ("large", "small")
           if f"{t}/verbose/{s['id']}" in data), "every verbose output is 1,500 tokens")
report(sorted(s["id"] for s in sections if s["kind"] == "hard") == ["s08", "s09", "s10"]
       and len(sections) == 10 and all(len(s["fields"]) == 6 for s in sections),
       "10 sections of 6 fields; s08 to s10 are the hard ones")
prices = {k: (p.input, p.cached, p.output) for k, p in lab.PRICES.items()}
report(prices == {"large": (0.7, 0.07, 2.1), "small": (0.15, 0.015, 0.6)},
       "price constants match the recorded Mistral list prices", f"got {prices}")
invalid = sorted(k for k in data if not k.startswith("_")
                 for s in sections if k.endswith("/" + s["id"])
                 if not lab.validate(lab.Response(data[k]["content"], 0, 0, 0, False, 0), s))
report(invalid == ["small/json/s04", "small/verbose/s04"],
       "only the small model's cash-flow replies are schema-invalid", f"invalid: {invalid}")

print("\nShipped behaviour (must pass with or without the TODO)")
for cfg, want in EXPECTED.items():
    if cfg not in NEEDS_TODO:
        got = observed(lab.execute(cfg))
        report(matches(got, want), f"{lab.KNOWN_RUNS[cfg]}: ${want[4]:.6f}, {want[1]}/60, {want[5]} s",
               f"expected {want}, got {got}")

print("\nTODO: escalation in router.escalate()")
cfg = C(True, 1200, True, True)
run = quiet_execute(cfg)
got = observed(run)
want = EXPECTED[cfg]
report(run.fields_correct == 60, "R3b fields_correct == 60", f"got {run.fields_correct}")
report(run.escalations == 1, "R3b escalations == 1", f"got {run.escalations}")
report(len(run.calls) == 11, "R3b calls == 11 (the failed small call is still counted)", f"got {len(run.calls)}")
report(abs(run.total("cost_usd") - 0.027349) < 1e-6, "R3b cost_usd_per_task == 0.027349",
       f"got {run.total('cost_usd'):.6f}")
report(matches(got, want), "R3b full row matches the brief (latency 48.75 s)", f"expected {want}, got {got}")
escalated = [c for c in run.calls if c.section == "s04"]
report([c.tier for c in escalated] == ["small", "large"], "s04 runs on small, then once on large",
       f"got {[c.tier for c in escalated]}")
if run.escalations == 0 and len(run.calls) == 10:
    print("       hint: escalate() still raises NotImplementedError.")

print(f"\n{'All checks passed.' if not failures else f'{failures} check(s) failed.'}")
sys.exit(1 if failures else 0)
