# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""Checks the lab: fixture arithmetic first, then the compaction TODO.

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


print("Fixtures")
report(lab.FIXED_TOKENS == 5000 and lab.OUTPUT_RESERVE == 2000, "fixed slots 5,000 (1,500 + 2,500 + 1,000), reserve 2,000")
report(len(lab.SECTIONS) == 20 and all(s["tokens"] == 4000 for s in lab.SECTIONS.values()),
       "20 sections of 4,000 design tokens each")
report(len(lab.KPIS) == 12, "12 KPIs expected")
marks = [(i, m) for i, s in lab.SECTIONS.items() for m in (lab.UNITS_MARK, lab.RESTATED_MARK) if m in s["text"]]
report(marks == [(2, lab.UNITS_MARK), (7, lab.RESTATED_MARK)],
       "the thread facts appear once each: units in section 2, restatement in section 7", f"found {marks}")
late = [f for i in range(16, 21) for f in lab.SECTIONS[i]["facts"] if f["kind"] == "kpi"]
report(len(late) == 5 and sum(f["scaled"] for f in late) == 3, "sections 16-20 hold 5 KPIs, 3 of them in EUR thousands")

print("\nShipped behaviour (must pass with or without the TODO)")
e1a = lab.execute(128_000, False, False)
got = (e1a.model_calls, e1a.peak_context, e1a.input_tokens, e1a.fields_correct, e1a.facts_lost)
want = (21, 89_000, 987_000, 12, "none")  # 21 x 5,000 + 4,200 x (0 + ... + 20) = 987,000
report(got == want, "E1a 128k, compaction off: 21 calls, peak 89,000, 987,000 input tokens, 12/12",
       f"expected {want}, got {got}")
e1b = lab.execute(32_000, False, False)
got = (e1b.turns_dropped, e1b.fields_correct, e1b.max_used <= 32_000, e1b.facts_lost)
want = (15, 2, True, "units, restatement, 7 KPIs null")
report(got == want, "E1b 32k, compaction off: 15 steps dropped, 2/12, units and restatement lost",
       f"expected {want}, got {got}")
first_drop = next(i for i, line in enumerate(e1b.trace) if "dropped" in line)
report("   6  model" in e1b.trace[first_drop - 1], "E1b: first drop comes after step 6 is in history (7,000 + 6 x 4,200 > 32,000)")
big = lab.execute(128_000, True, False)
report(big.compactions == 0 and big.fields_correct == 12,
       "128k with compaction on: never reaches 80%, so nothing to compact", f"{big.compactions} compactions")

print("\nTODO: compaction hook in Harness.maybe_compact()")
e2 = lab.execute(32_000, True, False)
hint = " Nothing was compacted: the hook is not implemented." if e2.compactions == 0 else ""
report(e2.max_used <= 32_000, "E2 32k, compaction on: no call exceeds the budget", f"max used {e2.max_used:,}")
report(e2.compactions >= 1, "E2: at least one compaction", f"got {e2.compactions}.{hint}")
report(lab.UNITS_MARK in e2.final_context, "E2: the final context still contains 'EUR thousands'", hint.strip())
report(e2.fields_correct == 11, "E2: 11/12 fields correct (revenue growth wrong: the summary dropped the restatement)",
       f"got {e2.fields_correct}/12.{hint}")
report(e2.turns_dropped == 0 and e2.model_calls == 21 + e2.compactions,
       "E2: no sliding-window drops; one extra model call per compaction",
       f"dropped {e2.turns_dropped}, model calls {e2.model_calls}, compactions {e2.compactions}")
e3 = lab.execute(32_000, True, True)
report(e3.fields_correct == 12 and e3.compactions >= 1 and e3.facts_lost == "none",
       "E3 32k, compaction on, notes on: 12/12, nothing lost",
       f"got {e3.fields_correct}/12, {e3.compactions} compactions, lost: {e3.facts_lost}")
report(e2.input_tokens < e1a.input_tokens and e3.input_tokens < e1a.input_tokens,
       "E2 and E3 send fewer input tokens than E1a")

print(f"\n{'All checks passed.' if not failures else f'{failures} check(s) failed.'}")
sys.exit(1 if failures else 0)
