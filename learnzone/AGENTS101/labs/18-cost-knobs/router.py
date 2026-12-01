"""Routing for lab 18: which model handles a section, and what happens when the small one fails.

Routing here is a workflow decision fixed in code (lesson 1): a rule on the section type,
not a trained router.
"""
from __future__ import annotations

# Knob: section kinds sent to the small model when --route on. "hard" sections always go large.
ROUTE_TO_SMALL = {"simple"}


def choose_model(section: dict, route: bool) -> str:
    """Return "large" or "small" for one section."""
    return "small" if route and section["kind"] in ROUTE_TO_SMALL else "large"


def run_section(section: dict, cfg, call, validate, run):
    """Extract one section. `call(tier, section)` makes one model call and adds its tokens,
    cost and latency to `run`; `validate(result, section)` checks the reply against the schema."""
    tier = choose_model(section, cfg.route)
    result = call(tier, section)
    if cfg.escalate and tier == "small" and not validate(result, section):
        try:
            result = escalate(section, call, run, result)
        except NotImplementedError:
            if not run.warned:
                print("escalation not implemented: running without it")
                run.warned = True
    return result


def escalate(section: dict, call, run, failed):
    """The small model's reply for `section` failed validation. Return the reply to keep."""
    # TODO (the only one, 10 lines or fewer): escalation, also called a cascade.
    # Re-run the same section on the large model ("large") with the same prompt
    # variant and cap: call(...) already uses them and already adds that call's
    # tokens, cost and latency to the run's totals. The failed small call stays
    # counted: it was paid. Add 1 to run.escalations and return the large reply.
    # Until you write this, --escalate on behaves like --escalate off.
    # Confirm: uv run check.py
    raise NotImplementedError
