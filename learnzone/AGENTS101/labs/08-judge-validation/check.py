# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""Checks the lab: fixture counts first, then the rates() TODO.

    uv run check.py

Exit code 0 when everything passes, 1 otherwise. Offline only.
"""
from __future__ import annotations

import json
import sys

import lab

# (prompt, split) -> (Pass->PASS, Pass->FAIL, Fail->FAIL, Fail->PASS). Simulated design values
# from the lesson brief's lab spec. Must hold with or without the TODO.
EXPECTED = {
    ("v0", "dev"): (50, 0, 0, 35), ("v0", "test"): (50, 0, 0, 35),
    ("v1", "dev"): (48, 2, 21, 14), ("v1", "test"): (49, 1, 20, 15),
    ("v2", "dev"): (47, 3, 31, 4), ("v2", "test"): (46, 4, 30, 5),
    ("v3", "dev"): (49, 1, 34, 1), ("v3", "test"): (45, 5, 27, 8),
    ("v0", "prod"): (950, 0, 0, 50), ("v1", "prod"): (931, 19, 29, 21),
    ("v2", "prod"): (874, 76, 43, 7), ("v3", "prod"): (855, 95, 39, 11),
}
# (prompt, rates split) -> corrected production pass rate, from the brief. Needs the TODO.
CORRECTED = {("v1", "test"): 0.949, ("v2", "test"): 0.950, ("v3", "test"): 0.949, ("v3", "dev"): 0.880}

failures = 0
traces = lab.load_traces()


def report(ok: bool, label: str, detail: str = "") -> None:
    global failures
    failures += not ok
    print(f"[{'ok' if ok else 'FAIL'}] {label}" + (f"\n       {detail}" if detail and not ok else ""))


def confusion(run: lab.Run) -> tuple:
    pairs = list(zip(run.human, run.judge))
    return (sum(h and j for h, j in pairs), sum(h and not j for h, j in pairs),
            sum(not h and not j for h, j in pairs), sum(not h and j for h, j in pairs))


print("Fixtures")
sizes = {s: sum(t["split"] == s for t in traces) for s in lab.SPLITS}
report(sizes == {"train": 30, "dev": 85, "test": 85, "prod": 1000}, "split sizes 30 / 85 / 85 / 1,000", str(sizes))
table = json.loads((lab.FIXTURES / "verdicts.json").read_text())
for name, path in lab.PROMPTS.items():
    if path is not None:
        key = lab.prompt_hash(path.read_text())
        report(key in table and table[key]["prompt"] == path.name,
               f"{path.name}: hash {key} has recorded verdicts",
               "the prompt file was edited; restore it to run the offline checks")
leaked = [t for t in traces if t["split"] == "dev"][:20]
v3_text = lab.PROMPTS["v3"].read_text()
report(all(t["critique"] in v3_text for t in leaked), "v3_leaky.txt contains the first 20 dev examples")

print("\nShipped behaviour (must pass with or without the TODO)")
for (prompt, split), want in EXPECTED.items():
    try:
        got = confusion(lab.execute(prompt, split, traces=traces))
    except lab.NoFixture:
        got = "no fixture"
    report(got == want, f"{prompt} on {split}: confusion {want}", f"got {got}")

print("\nTODO: rates() in lab.py")
try:
    run = lab.execute("v2", "test", traces=traces)
    got = lab.rates(run.human, run.judge)
    report(tuple(round(x, 3) for x in got) == (0.92, 0.857), "v2 on test gives (TPR, TNR) = (0.920, 0.857)",
           f"got {got}")
    run = lab.execute("v0", "test", traces=traces)
    got = lab.rates(run.human, run.judge)
    report(got == (1.0, 0.0), "v0 (always PASS) on test gives (1.0, 0.0)", f"got {got}")
    try:
        got = lab.rates([True] * 10, [True] * 8 + [False] * 2)
        report(got[1] is None and round(got[0], 3) == 0.8,
               "all human labels Pass: TPR 0.8, TNR None (undefined), no crash", f"got {got}")
    except ZeroDivisionError:
        report(False, "all human labels Pass: TPR 0.8, TNR None (undefined), no crash",
               "ZeroDivisionError: return None when a class is missing")
    for (prompt, rates_from), want in CORRECTED.items():
        got = lab.execute(prompt, "prod", rates_from, traces=traces).corrected
        report(got is not None and round(got, 3) == want,
               f"{prompt} on prod, {rates_from} rates: corrected pass rate {want:.3f}", f"got {got}")
    got = lab.execute("v0", "prod", traces=traces).corrected
    report(got is None, "v0 on prod: corrected pass rate undefined (TPR + TNR - 1 = 0)", f"got {got}")
except NotImplementedError:
    report(False, "rates() is implemented", "rates() still raises NotImplementedError: the TODO is not filled.")

print(f"\n{'All checks passed.' if not failures else f'{failures} check(s) failed.'}")
sys.exit(1 if failures else 0)
