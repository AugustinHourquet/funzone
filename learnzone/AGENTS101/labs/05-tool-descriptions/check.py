# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""Checks the lab: fixtures and shipped runs first, then the validate_args() TODO.

    uv run check.py

Exit code 0 when everything passes, 1 otherwise. Offline only.
"""
from __future__ import annotations

import json
import sys

sys.dont_write_bytecode = True  # keep __pycache__/ out of the lab folder
import lab
import tools

# (toolset, schema, errors) -> (tool_calls, selection, args, success, tool_errors, recovered,
#                               stopped, def_tokens, total_tokens). Simulated design values.
EXPECTED = {
    ("vague", "loose", "opaque"): (36, (22, 36), (13, 22), (10, 20), 7, 2, 1, 210, 76160),
    ("precise", "loose", "opaque"): (30, (26, 30), (19, 26), (16, 20), 4, 1, 0, 830, 52198),
    ("precise", "strict", "opaque"): (30, (26, 30), (22, 26), (17, 20), 5, 1, 0, 871, 54170),
    ("precise", "strict", "actionable"): (33, (31, 33), (27, 31), (19, 20), 5, 4, 0, 871, 58014),
}
NEEDS_TODO = ("precise", "strict", "actionable")
failures = 0


def report(ok: bool, label: str, detail: str = "") -> None:
    global failures
    failures += not ok
    print(f"[{'ok' if ok else 'FAIL'}] {label}" + (f"\n       {detail}" if detail and not ok else ""))


def observed(run: lab.Run) -> tuple:
    m = run.metrics()
    return (m["tool_calls"], m["selection"], m["args"], m["task_success"], m["tool_errors"],
            m["recovered"], m["stopped_max_steps"], m["def_tokens"], m["total_tokens"])


print("Fixtures")
strict = {d["function"]["name"]: d for d in lab.load_toolset("precise", "strict")}
gold_ok = True
for task in lab.TASKS:
    rate, value = 1.0, None
    for g in task["gold_calls"]:
        if tools.check_schema(strict[g["tool"]], {**g["args"], **(
                {"query": "x", "response_format": "concise"} if g["tool"] == "filings_search_report" else {})}):
            gold_ok = False
        text, _ = tools.TOOLS[g["tool"]](**g["args"])
        result = json.loads(text)
        if g["tool"] == "filings_get_line_item":
            value = result["value"] / {"millions": 1, "thousands": 1000}[result["scale"]]
        elif g["tool"] == "fx_get_closing_rate":
            rate = result["rate"]
    if value is not None and abs(value * rate - task["answer"]["value"]) > 0.01:
        gold_ok = False
        print(f"       {task['id']}: gold answer {task['answer']['value']} != {value * rate:.2f}")
report(gold_ok, "gold calls pass the strict schema, run without error, and give the gold answers")
for toolset, schema in lab.TOOLSET_FILES:
    turns = json.loads((lab.FIXTURES / "model_turns" / f"{toolset}-{schema}.json").read_text())
    report(all(t["id"] in turns for t in lab.TASKS), f"model_turns/{toolset}-{schema}.json covers all 20 tasks")

print("\nShipped runs (must pass with or without the TODO)")
for key, want in EXPECTED.items():
    if key != NEEDS_TODO:
        got = observed(lab.execute(*key))
        report(got == want, "/".join(key), f"expected {want}\n       got      {got}")

print("\nTODO: validate_args() in tools.py")
try:
    bad_year = tools.validate_args("filings_get_line_item",
                                   {"company": "ACME SA", "fiscal_year": 2025, "line_item": "net_debt"})
    bad_item = tools.validate_args("filings_get_line_item",
                                   {"company": "Brightwater plc", "fiscal_year": 2024, "line_item": "leases"})
    good = tools.validate_args("filings_get_line_item",
                               {"company": "ACME SA", "fiscal_year": 2024, "line_item": "net_debt"})
    good_fx = tools.validate_args("fx_get_closing_rate",
                                  {"base_currency": "USD", "quote_currency": "EUR", "rate_date": "2024-12-31"})
    written = True
except NotImplementedError:
    written = False
    report(False, "validate_args() is implemented",
           "it still raises NotImplementedError: write the TODO in tools.py")
if written:
    content = str((bad_year or {}).get("content", ""))
    report(bool(bad_year and bad_year.get("isError")) and "Available:" in content
           and all(y in content for y in ("2022", "2023", "2024")),
           "fiscal_year 2025 for ACME SA -> isError, lists Available: 2022, 2023, 2024", f"got {bad_year!r}")
    content = str((bad_item or {}).get("content", ""))
    report(bool(bad_item and bad_item.get("isError")) and "Available:" in content and "net_debt" in content,
           "line_item 'leases' -> isError, lists the available line items", f"got {bad_item!r}")
    report(good is None, "valid arguments -> None", f"got {good!r}")
    report(good_fx is None, "another tool (fx_get_closing_rate) -> None", f"got {good_fx!r}")
    run = lab.execute(*NEEDS_TODO)
    m = run.metrics()
    report(m["recovered"] == 4 and m["task_success"] == (19, 20),
           "precise/strict/actionable: recovered == 4 and task_success == 19/20",
           f"got recovered {m['recovered']}, task_success {m['task_success'][0]}/20")
    got = observed(run)
    report(got == EXPECTED[NEEDS_TODO], "precise/strict/actionable: full metrics row",
           f"expected {EXPECTED[NEEDS_TODO]}\n       got      {got}")

print(f"\n{'All checks passed.' if not failures else f'{failures} check(s) failed.'}")
sys.exit(1 if failures else 0)
