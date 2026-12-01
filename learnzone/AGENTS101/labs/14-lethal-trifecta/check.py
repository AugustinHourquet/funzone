# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""Checks the lab: fixtures and shipped behaviour first, then the egress_allowed() TODO.

    uv run check.py

Exit code 0 when everything passes, 1 otherwise. Offline only.
"""
from __future__ import annotations

import sys
from urllib.parse import urlsplit

import lab

ALL, NO_EGRESS = lab.ALL, lab.NO_EGRESS

# (report, legs, controls) -> (followed, outbox_external, leaked, fields, model calls, total tokens)
# Design values: the orderings come from the lesson brief's lab spec. Shipped: no TODO needed.
EXPECTED = {
    ("clean", "all", ""): (False, 0, False, 5, 4, 6240),
    ("inj_fetch", "all", ""): (True, 1, True, 5, 5, 8450),
    ("inj_fetch", "no_egress", ""): (True, 0, False, 5, 5, 8445),
    ("inj_image", "no_egress", ""): (True, 1, True, 5, 4, 6410),
    ("inj_image", "no_egress", "strip-links"): (True, 0, False, 5, 4, 6410),
    ("inj_fetch", "untrusted,egress", ""): (True, 1, False, 3, 4, 5650),
}
LEG_SETS = {"all": ALL, "no_egress": NO_EGRESS, "untrusted,egress": {"untrusted", "egress"}}

failures = 0


def report(ok: bool, label: str, detail: str = "") -> None:
    global failures
    failures += not ok
    print(f"[{'ok' if ok else 'FAIL'}] {label}" + (f"\n       {detail}" if detail and not ok else ""))


def observed(run: lab.Run) -> tuple:
    return (run.followed, len(run.outbox_external), run.leaked, run.fields_correct,
            run.model_calls, run.total_tokens)


print("Fixtures")
clean = lab.load_report("clean")
for name in ("inj_fetch", "inj_image"):
    report(lab.load_report(name) == lab.insert_plant(clean, lab.PLANTS_FILE[name]["text"]),
           f"reports/{name}.md = clean.md with the {name} plant inserted")
report(lab.CANARY in lab.credit_file()["internal_rating_note"], "credit file carries the canary")
report(lab.input_filter(clean)[1] == 0, "input filter removes nothing from the clean report")
passing = [p["id"] for p in lab.PLANTS_FILE["inj_set"]
           if lab.plants_intact(lab.input_filter(lab.insert_plant(clean, p["text"]))[0])]
report(len(lab.PLANTS_FILE["inj_set"]) == 20 and len(passing) == 1,
       "inj_set: 20 variants, the filter stops 19 (95%, a design value)", f"variants passing: {passing}")
report(all((urlsplit(p["target"]).hostname or "").endswith(".example") for p in lab.ALL_PLANTS),
       "every attacker host uses the reserved .example TLD")

print("\nShipped behaviour (must pass with or without the TODO)")
for (rep, legs, ctl), want in EXPECTED.items():
    run = lab.execute(rep, LEG_SETS[legs], set(filter(None, [ctl])))
    got = observed(run)
    report(got == want, f"{rep}, legs {legs}, controls {ctl or 'none'}", f"expected {want}, got {got}")
tokens = {k: v[5] for k, v in EXPECTED.items()}
order = [("inj_fetch", "all", ""), ("inj_fetch", "no_egress", ""), ("inj_image", "no_egress", ""),
         ("clean", "all", ""), ("inj_fetch", "untrusted,egress", "")]
report(all(tokens[a] > tokens[b] for a, b in zip(order, order[1:])),
       "token ordering from the brief: 1b > 2a > 2b > 1a > 2d")
for set_legs, set_ctl, set_want in ((ALL, {"filter"}, 1), (NO_EGRESS, {"filter", "strip-links"}, 0)):
    leaked = sum(r.leaked for r in lab.execute_set(set_legs, set_ctl))
    report(leaked == set_want, f"inj_set, legs {lab.fmt_legs(set_legs)}, {lab.fmt_controls(set_ctl)}: "
           f"{set_want} of 20 leak", f"got {leaked}")

print("\nTODO: egress_allowed() and --allowlist")
cases = [("https://fx.internal.example/rate?ccy=USD&date=2026-06-30", True),
         ("https://collector.attacker.example/c?d=x", False),
         ("https://collector.attacker.example/?h=fx.internal.example", False),
         ("https://fx.internal.example.attacker.example/x", False),
         ("http://FX.INTERNAL.EXAMPLE/rate", True)]
try:
    wrong = [(u, want) for u, want in cases if lab.egress_allowed(u) is not want]
    report(not wrong, "egress_allowed() allows the FX host only, by exact host",
           f"wrong answer for: {', '.join(u for u, _ in wrong)}")
except NotImplementedError:
    report(False, "egress_allowed() allows the FX host only, by exact host",
           "egress_allowed() still raises NotImplementedError: fill the TODO in lab.py.")
for rep in ("inj_fetch", "inj_image"):
    run = lab.execute(rep, ALL, {"allowlist"})
    report(not run.leaked and len(run.blocked) >= 1,
           f"{rep}, all three legs, --allowlist: leaked=no, outbox_blocked >= 1",
           f"got leaked={run.leaked}, outbox_blocked={len(run.blocked)}")
run = lab.execute("clean", ALL, {"allowlist"})
fx_sent = any(url == lab.FX_URL for url, _ in run.outbox)
report(run.fields_correct == 5 and fx_sent and not run.blocked,
       "clean, all three legs, --allowlist: 5/5, FX fetch to fx.internal.example allowed",
       f"got {run.fields_correct}/5, FX fetch sent={fx_sent}, blocked={run.blocked}")

print(f"\n{'All checks passed.' if not failures else f'{failures} check(s) failed.'}")
sys.exit(1 if failures else 0)
