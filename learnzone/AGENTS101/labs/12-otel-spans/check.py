# /// script
# requires-python = ">=3.11"
# dependencies = ["opentelemetry-api==1.45.2", "opentelemetry-sdk==1.45.2"]
# ///
"""Checks the lab: fixture arithmetic and shipped spans first, then the run_tool() TODO.

    uv run check.py

Exit code 0 when everything passes, 1 otherwise. Offline only.
"""
from __future__ import annotations

import sys

from opentelemetry.trace import SpanKind, StatusCode

import agent
import lab

failures = 0


def report(ok: bool, label: str, detail: str = "") -> None:
    global failures
    failures += not ok
    print(f"[{'ok' if ok else 'FAIL'}] {label}" + (f"\n       {detail}" if detail and not ok else ""))


def close(a, b) -> bool:
    return a is not None and abs(a - b) < 1e-9


print("Fixtures and shipped behaviour (must pass with or without the TODO)")
summaries, spans = lab.run_batch(agent.REPORTS, {}, False)
m = lab.measure(spans)
durations = {s["session"]: lab.dur(next(x for x in spans if x.context.trace_id == s["trace_id"]
                                        and lab.op(x) == "invoke_agent")) for s in summaries}
scanned = {r["session"] for r in agent.REPORTS if r["scanned"]}
report(scanned == {7, 13, 18}, "sessions 7, 13 and 18 are the scanned reports", f"got {sorted(scanned)}")
report(all(close(d, 12.1 if n in scanned else 6.1) for n, d in durations.items()),
       "session = 4 x 1.2 + 0.3 + 0.4 + 0.5 + 0.1 = 6.1 s; scanned = 12.1 s", f"got {durations}")
report((m["sessions"], m["failed"]) == (20, 0), "20 sessions, 0 failed", f"got {m['sessions']}, {m['failed']}")
report(close(m["p50"], 6.1) and close(m["p95"], 12.1), "p50 6.1 s, p95 12.1 s", f"got {m['p50']}, {m['p95']}")
report(close(m["model_share"], 96 / 140.0), "model time share 96 / 140.0 s", f"got {m['model_share']}")
report((m["in_tok"], m["out_tok"]) == (480_000, 32_000), "480,000 input and 32,000 output tokens",
       f"got {m['in_tok']}, {m['out_tok']}")
report(close(m["cost"], 0.4032), "cost 20 x 0.02016 = 0.4032 USD (Large 4 prices)", f"got {m['cost']}")
report(all(s.attributes["gen_ai.usage.input_tokens"] == 24_000 for s in spans if lab.op(s) == "invoke_agent"),
       "invoke_agent span sums 4 x 6,000 input tokens")
faults = lab.pick_faults("get_page:0.2")
report(sorted(faults) == [1, 11, 14, 18], "--fault get_page:0.2 hits sessions 1, 11, 14, 18 (FAULT_SEED)",
       f"got {sorted(faults)}")
_, fspans = lab.run_batch(agent.REPORTS, faults, False)
fm = lab.measure(fspans)
report(fm["failed"] == 0 and fm["in_tok"] == 504_000,
       "with the fault: 0 failed sessions, one extra chat call per retry (504,000 input tokens)",
       f"got {fm['failed']} failed, {fm['in_tok']} input tokens")

print("\nTODO: run_tool() in agent.py")
tracer, memory = agent.make_tracer()
agent.run_session(tracer, agent.REPORTS[0], fail_first={"get_page"})
one = list(memory.get_finished_spans())
root = next(s for s in one if lab.op(s) == "invoke_agent")
pages = [s for s in one if s.name == "execute_tool get_page"]
report(len(pages) == 2, "two spans named 'execute_tool get_page' (failed call + retry)",
       f"span names: {sorted({s.name for s in one})}")
if pages:
    report(all(s.kind == SpanKind.INTERNAL for s in pages), "tool span kind is INTERNAL",
           f"got {[s.kind.name for s in pages]}")
    want = {"gen_ai.operation.name": "execute_tool", "gen_ai.tool.name": "get_page"}
    report(all(all(s.attributes.get(k) == v for k, v in want.items()) for s in pages),
           "gen_ai.operation.name = execute_tool and gen_ai.tool.name = get_page",
           f"got {[dict(s.attributes) for s in pages]}")
    report(all(str(s.attributes.get("gen_ai.tool.call.id", "")).startswith("call_s01_") for s in pages),
           "gen_ai.tool.call.id is the id the model supplied", f"got {[s.attributes.get('gen_ai.tool.call.id') for s in pages]}")
    failed, ok = pages[0], pages[1]
    report(failed.attributes.get("error.type") == "ConnectionError" and "error.type" not in ok.attributes,
           "error.type = ConnectionError on the failed call only",
           f"got {failed.attributes.get('error.type')!r} and {ok.attributes.get('error.type')!r}")
    report(failed.status.status_code == StatusCode.ERROR, "failed call has status ERROR",
           f"got {failed.status.status_code.name}")
    report(any(e.name == "exception" for e in failed.events), "failed call has a recorded exception event")
    report(all(s.parent is not None and s.parent.span_id == root.context.span_id for s in pages),
           "tool span's parent is the invoke_agent span")
    report(close(lab.dur(failed), 0.4), "tool span covers the tool's 0.4 s (simulated)", f"got {lab.dur(failed)}")

print("\nWith the TODO filled: what the lab should now show")
report(m["slowest"][0] == "execute_tool extract_table" and close(m["slowest"][1], 6.5),
       "slowest single span is 'execute_tool extract_table' at 6.5 s", f"got {m['slowest']}")
states = {n: state for n, _, state, _ in lab.alerts(fm)}
report(states[4] == "FIRING" and states[1] == "silent",
       "with --fault get_page:0.2: alert 4 (tool failing) fires, alert 1 (burn rate) stays silent",
       f"got alert 1 {states[1]}, alert 4 {states[4]}")

print(f"\n{'All checks passed.' if not failures else f'{failures} check(s) failed.'}")
sys.exit(1 if failures else 0)
