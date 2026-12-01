# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""Checks the lab: fixture arithmetic first, then the stop-condition TODO.

    uv run check.py

Exit code 0 when everything passes, 1 otherwise. Offline only.
"""
from __future__ import annotations

import json
import sys

import lab

# (mode, input, max_steps) -> (model calls, tool calls, steps, input tok, output tok, fields, stop reason)
# Design values from the lesson brief. Agent rows on C_tool_error need the TODO.
EXPECTED = {
    ("workflow", "A_standard", 8): (2, 1, 3, 1450, 210, 3, "answered"),
    ("agent", "A_standard", 8): (4, 3, 7, 5070, 280, 3, "answered"),
    ("workflow", "B_derived", 8): (2, 1, 3, 1450, 210, 2, "answered"),
    ("agent", "B_derived", 8): (6, 5, 11, 9670, 410, 3, "answered"),
    ("workflow", "C_tool_error", 8): (1, 1, 2, 1150, 120, 0, "error"),
    ("agent", "C_tool_error", 8): (8, 7, 15, 12470, 460, 0, "stopped: max_steps"),
    ("agent", "C_tool_error", 4): (4, 3, 7, 5090, 220, 0, "stopped: max_steps"),
}
NEEDS_TODO = {("agent", "C_tool_error", 8), ("agent", "C_tool_error", 4)}

failures = 0


def report(ok: bool, label: str, detail: str = "") -> None:
    global failures
    failures += not ok
    print(f"[{'ok' if ok else 'FAIL'}] {label}" + (f"\n       {detail}" if detail and not ok else ""))


def observed(run: lab.Run) -> tuple:
    return (run.model_calls, run.tool_calls, len(run.steps), run.input_tokens,
            run.output_tokens, run.fields_correct, run.stop_reason)


print("Fixtures")
calls = json.loads((lab.FIXTURES / "model_calls.json").read_text())
for key, sequence in calls.items():
    if not key.startswith("agent/"):
        continue
    # An agent re-sends everything: next input = input + its own output + the tool result.
    grows = all(b["usage"]["input_tokens"] == a["usage"]["input_tokens"] + a["usage"]["output_tokens"]
                + a["tool_result_tokens"] for a, b in zip(sequence, sequence[1:]))
    report(grows, f"{key}: each call's input = previous input + previous output + tool result")
latency_rule = all(c["latency_ms"] == 400 + 20 * c["usage"]["output_tokens"]
                   for key, seq in calls.items() if not key.startswith("_") for c in seq)
report(latency_rule, "simulated latency follows 400 ms + 20 ms per output token")

print("\nShipped behaviour (must pass with or without the TODO)")
for key, want in EXPECTED.items():
    if key not in NEEDS_TODO:
        got = observed(lab.execute(*key))
        report(got == want, f"{key[0]} on {key[1]}", f"expected {want}, got {got}")

print("\nTODO: stop condition in run_agent()")
for key in sorted(NEEDS_TODO, key=lambda k: -k[2]):
    got = observed(lab.execute(*key))
    hint = ""
    if got[6] == "stopped: safety cap":
        hint = " The loop ran to HARD_SAFETY_CAP: the stop condition is not implemented."
    elif got[1] == got[0]:
        hint = " The tool call of the last turn was executed: stop before running it."
    report(got == EXPECTED[key], f"agent on C_tool_error, max_steps={key[2]}: "
           f"{EXPECTED[key][0]} model calls, then 'stopped: max_steps'",
           f"expected {EXPECTED[key]}, got {got}.{hint}")
short = lab.execute("agent", "A_standard", 2)
report(short.stop_reason == "stopped: max_steps" and short.model_calls == 2,
       "agent on A_standard, max_steps=2: budget ends the run before the answer",
       f"got {short.model_calls} model calls, stop reason {short.stop_reason!r}")
full = lab.execute("agent", "A_standard", 8)
report(full.stop_reason == "answered" and full.model_calls == 4 and full.fields_correct == 3,
       "agent on A_standard, max_steps=8: still answers 3/3 in 4 model calls",
       f"got {full.model_calls} model calls, {full.fields_correct}/3, stop reason {full.stop_reason!r}")

print(f"\n{'All checks passed.' if not failures else f'{failures} check(s) failed.'}")
sys.exit(1 if failures else 0)
