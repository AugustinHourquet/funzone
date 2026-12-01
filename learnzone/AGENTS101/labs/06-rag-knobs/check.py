# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""Checks the lab: fixture consistency first, then the recall@k TODO.

    uv run check.py

Exit code 0 when everything passes, 1 otherwise. Offline only.
"""
from __future__ import annotations

import sys

import lab

# (chunk_size, k, rerank) -> (recall found/total, faithfulness 2dp, correct, context tokens, latency ms)
# Design values from brief 06, Lab spec.
EXPECTED = {
    (100, 3, "off"): ((6, 11), 0.83, 5, 300, 900),
    (300, 3, "off"): ((8, 11), 0.92, 7, 900, 1100),
    (1000, 3, "off"): ((10, 11), 0.81, 6, 3000, 1600),
    (300, 1, "off"): ((5, 11), 0.95, 4, 300, 900),
    (300, 10, "off"): ((10, 11), 0.85, 7, 3000, 1600),
    (300, 3, "on"): ((10, 11), 0.93, 8, 900, 1450),
}

failures = 0


def report(ok: bool, label: str, detail: str = "") -> None:
    global failures
    failures += not ok
    print(f"[{'ok' if ok else 'FAIL'}] {label}" + (f"\n       {detail}" if detail and not ok else ""))


print("Fixtures")
rankings = lab.load_json("rankings.json")
first, reranked = rankings["300/off"], rankings["300/on"]
report(all(sorted(first[q]) == sorted(reranked[q]) for q in first),
       "the reranker only reorders the first-stage top 20 (300/on is a permutation of 300/off)")
report(set(lab.OFFLINE_RUNS) == set(EXPECTED), "one answer fixture per offline run",
       f"runs {lab.OFFLINE_RUNS}")
missing = [f"{q['id']}: {g['marker']!r} not in {g['page']}"
           for q in lab.QUESTIONS for g in q["gold"] if g["marker"] not in lab.page_text(g["page"])]
report(not missing, "every gold marker appears in its page text (used by --live)", "; ".join(missing))

print("\nShipped behaviour (must pass with or without the TODO)")
runs = {cfg: lab.execute(*cfg) for cfg in EXPECTED}
for cfg, (_, faith, correct, ctx, lat) in EXPECTED.items():
    run = runs[cfg]
    got = (round(run.faithfulness, 2), run.correct, run.mean("input_tokens") - lab.PROMPT_OVERHEAD_TOK,
           run.mean("latency_ms"))
    report(got == (faith, correct, ctx, lat),
           f"chunk {cfg[0]}, k {cfg[1]}, rerank {cfg[2]}: faithfulness {faith}, correct {correct}/10, "
           f"{ctx} context tokens, {lat} ms", f"got {got}")
report(all(not next(r for r in run.results if r.question["id"] == "q10").correct for run in runs.values()),
       "q10 (unanswerable) fails in every run: no retrieval knob fixes FP1")

print("\nTODO: recall_at_k() in lab.py")
try:
    r1 = lab.recall_at_k(["a", "b", "c"], {"b", "x"}, 2)
    r2 = lab.recall_at_k(["a", "b", "c"], set(), 3)
    r3 = lab.recall_at_k(["a", "b", "c"], {"c"}, 2)
except NotImplementedError:
    report(False, "recall_at_k is implemented", "still raises NotImplementedError: fill the TODO in lab.py")
else:
    report(r1 == 0.5, 'recall_at_k(["a","b","c"], {"b","x"}, 2) == 0.5', f"got {r1!r}")
    report(r2 is None, 'recall_at_k([...], set(), 3) is None (unanswerable question)', f"got {r2!r}")
    report(r3 == 0.0, 'recall_at_k(["a","b","c"], {"c"}, 2) == 0.0 (only the first k count)', f"got {r3!r}")
    if r1 == 0.5 and r2 is None:
        runs = {cfg: lab.execute(*cfg) for cfg in EXPECTED}
        e1b = runs[(300, 3, "off")]
        report((e1b.gold_found, e1b.gold_total) == (8, 11), "run E1b (chunk 300, k 3, rerank off) reports 8/11",
               f"got {e1b.gold_found}/{e1b.gold_total}")
        for cfg, (want, *_) in EXPECTED.items():
            run = runs[cfg]
            report((run.gold_found, run.gold_total) == want,
                   f"chunk {cfg[0]}, k {cfg[1]}, rerank {cfg[2]}: recall@k {want[0]}/{want[1]}",
                   f"got {run.gold_found}/{run.gold_total}")
        # Failure-point labels in the fixtures must agree with recall: none found -> FP2,
        # some found -> FP7, all found but wrong -> FP4, no gold -> FP1.
        bad = []
        for cfg, run in runs.items():
            for r in run.failing:
                found = round(r.recall * len(r.gold)) if r.gold else None
                label = ("FP1" if found is None else "FP2" if found == 0
                         else "FP7" if found < len(r.gold) else "FP4")
                if r.answer.failure_point != label:
                    bad.append(f"{cfg} {r.question['id']}: {r.answer.failure_point} vs {label}")
        report(not bad, "failure-point labels match recall (FP1 / FP2 / FP7 / FP4)", "; ".join(bad))

print(f"\n{'All checks passed.' if not failures else f'{failures} check(s) failed.'}")
sys.exit(1 if failures else 0)
