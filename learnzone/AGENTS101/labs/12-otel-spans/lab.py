# /// script
# requires-python = ">=3.11"
# dependencies = ["opentelemetry-api==1.45.2", "opentelemetry-sdk==1.45.2"]
# ///
"""AGENTS101 lab 12: a toy extraction agent with OpenTelemetry GenAI spans.

    uv run lab.py                              # 20 sessions, summary + metrics table
    uv run lab.py --session 7                  # also print session 7's raw spans
    uv run lab.py --fault get_page:0.2         # inject a tool failure, agent retries
    uv run lab.py --session 7 --capture-content
    uv run lab.py --live --session 1           # one session against a real model

Offline by default: a fake model client and fake tools replay fixtures on a
simulated clock. Every duration, token count and error rate is a design value,
not a measurement.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

from opentelemetry.sdk.trace.export import ConsoleSpanExporter

import agent

# ----------------------------------------------------------------------------
# Knobs
# ----------------------------------------------------------------------------
FAULT_SEED = 21         # picks which sessions get the injected fault (--fault); 0.2 -> sessions 1, 11, 14, 18
MAX_TOOL_RETRIES = 1    # retries per tool per session; 0 turns a tool fault into a failed session
MAX_CHAT_CALLS = 16     # backstop for a looping agent

# Mistral list prices, USD per 1M tokens (input, output), recorded 2026-11-12 from
# https://docs.mistral.ai/inference/pricing ("$" shown; the page has a USD/EUR
# toggle). Prices change: re-check the page before you reuse these numbers.
PRICES_USD_PER_MTOK = {
    "mistral-large-4-0": (0.7, 2.1),          # Mistral Large 4
    "mistral-small-4-0-26-03": (0.15, 0.6),   # Mistral Small 4
}

# Alerts: the six from lesson 12's worked example. Thresholds are illustrative,
# except the 14.4 page burn rate (Google SRE Workbook, "Alerting on SLOs").
SLO = 0.99                       # share of sessions that must succeed
PAGE_BURN_RATE = 14.4            # alert 1
P95_LATENCY_LIMIT_S = 60.0       # alert 2, successful sessions only
TRAFFIC_BASELINE_SESSIONS = 20   # alert 3: "same hour last week" (simulated)
TRAFFIC_DROP_SHARE = 0.30        # alert 3
TOOL_ERROR_LIMIT = 0.05          # alert 4, per gen_ai.tool.name
TOKENS_BASELINE_PER_SESSION = 25_600  # alert 5: 7-day baseline (simulated)
MAX_CHAT_SPANS_PER_SESSION = 12  # alert 5

# TODO(source): endpoint not in the lesson brief; confirm it in the Mistral API
# docs before a --live run. Override with --base-url (e.g. a local vLLM server).
DEFAULT_BASE_URL = "https://api.mistral.ai/v1"
DEFAULT_MODEL = "mistral-small-latest"  # Mistral Small
BASE_URL_PROVIDER_NAME = None  # gen_ai.provider.name for a --base-url endpoint; None omits it


# ----------------------------------------------------------------------------
# Live client (OpenAI-compatible /chat/completions, standard library only)
# ----------------------------------------------------------------------------
class LiveClient:
    def __init__(self, base_url: str, model: str, api_key: str | None, provider_name: str | None):
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.request_model = model
        self.api_key = api_key
        self.provider_name = provider_name

    @staticmethod
    def _wire(messages: list[dict]) -> list[dict]:
        out = []
        for m in messages:
            if m["role"] == "assistant" and m.get("tool_calls"):
                out.append({"role": "assistant", "content": m["content"] or "", "tool_calls": [
                    {"id": c["id"], "type": "function",
                     "function": {"name": c["name"], "arguments": json.dumps(c["arguments"])}}
                    for c in m["tool_calls"]]})
            else:
                out.append(m)
        return out

    def complete(self, messages: list[dict]) -> agent.ChatResult:
        payload = {"model": self.request_model, "messages": self._wire(messages), "temperature": 0,
                   "tools": agent.TOOL_SCHEMAS, "tool_choice": "auto"}
        headers = {"Content-Type": "application/json", "Accept": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        request = urllib.request.Request(self.url, json.dumps(payload).encode(), headers, method="POST")
        start = time.perf_counter()
        try:
            with urllib.request.urlopen(request, timeout=120) as response:
                data = json.loads(response.read())
        except urllib.error.HTTPError as e:
            sys.exit(f"live call failed: HTTP {e.code} from {self.url}\n{e.read().decode(errors='replace')[:800]}")
        except urllib.error.URLError as e:
            sys.exit(f"live call failed: cannot reach {self.url}: {e.reason}")
        agent.CLOCK.advance(time.perf_counter() - start)  # live chat spans carry wall-clock time
        choice = data["choices"][0]
        message = choice["message"]
        content = message.get("content") or ""
        if not isinstance(content, str):
            content = "".join(c.get("text", "") for c in content if isinstance(c, dict))
        calls = []
        for tc in message.get("tool_calls") or []:
            arguments = tc["function"].get("arguments") or {}
            if isinstance(arguments, str):
                arguments = json.loads(arguments or "{}")
            calls.append({"id": tc.get("id", ""), "name": tc["function"]["name"], "arguments": arguments})
        usage = data.get("usage") or {}
        return agent.ChatResult(calls, content, usage.get("prompt_tokens", 0), usage.get("completion_tokens", 0),
                                data.get("model", self.request_model), data.get("id", ""),
                                [choice.get("finish_reason") or "unknown"])


# ----------------------------------------------------------------------------
# Run, then read everything back from the spans
# ----------------------------------------------------------------------------
def pick_faults(spec: str | None) -> dict[int, set[str]]:
    """--fault tool:rate -> {session: {tool}}: that tool's first call fails in those sessions."""
    if not spec:
        return {}
    tool, rate = spec.split(":")
    rng = random.Random(FAULT_SEED)
    return {r["session"]: {tool} for r in agent.REPORTS if rng.random() < float(rate)}


def run_batch(reports: list[dict], faults: dict[int, set[str]], capture_content: bool, client_factory=None):
    tracer, memory = agent.make_tracer()
    summaries = [agent.run_session(tracer, r, client_factory() if client_factory else None,
                                   faults.get(r["session"], set()), MAX_TOOL_RETRIES, capture_content,
                                   MAX_CHAT_CALLS) for r in reports]
    return summaries, list(memory.get_finished_spans())


def op(span) -> str | None:
    return span.attributes.get("gen_ai.operation.name")


def dur(span) -> float:
    return (span.end_time - span.start_time) / 1e9


def p(values: list[float], q: float) -> float | None:
    """Nearest-rank percentile."""
    if not values:
        return None
    ordered = sorted(values)
    return ordered[max(0, math.ceil(q * len(ordered)) - 1)]


def price_for(span) -> tuple[float, float] | None:
    for key in ("gen_ai.response.model", "gen_ai.request.model"):
        if span.attributes.get(key) in PRICES_USD_PER_MTOK:
            return PRICES_USD_PER_MTOK[span.attributes[key]]
    return None


def measure(spans: list) -> dict:
    agents = [s for s in spans if op(s) == "invoke_agent"]
    chats = [s for s in spans if op(s) == "chat"]
    tools = [s for s in spans if op(s) == "execute_tool"]
    steps = [s for s in spans if op(s) != "invoke_agent"]
    failed = [s for s in agents if "error.type" in s.attributes]
    slowest = max(steps, key=dur)
    in_tok = sum(s.attributes.get("gen_ai.usage.input_tokens", 0) for s in chats)
    out_tok = sum(s.attributes.get("gen_ai.usage.output_tokens", 0) for s in chats)
    prices = [price_for(s) for s in chats]
    cost = None if None in prices else sum(
        (s.attributes["gen_ai.usage.input_tokens"] * pi + s.attributes["gen_ai.usage.output_tokens"] * po) / 1e6
        for s, (pi, po) in zip(chats, prices))
    per_tool: dict[str, list[int]] = {}
    for s in tools:
        t = per_tool.setdefault(s.attributes.get("gen_ai.tool.name", "?"), [0, 0])
        t[0] += 1
        t[1] += "error.type" in s.attributes
    chats_per_trace: dict[int, int] = {}
    for s in chats:
        chats_per_trace[s.context.trace_id] = chats_per_trace.get(s.context.trace_id, 0) + 1
    bytes_per_trace: dict[int, int] = {}
    for s in spans:
        bytes_per_trace[s.context.trace_id] = bytes_per_trace.get(s.context.trace_id, 0) + len(s.to_json()) + 1
    return {
        "sessions": len(agents), "failed": len(failed),
        "p50": p([dur(s) for s in agents], 0.50), "p95": p([dur(s) for s in agents], 0.95),
        "p95_ok": p([dur(s) for s in agents if s not in failed], 0.95),
        "slowest": (slowest.name, dur(slowest)),
        "model_share": sum(map(dur, chats)) / sum(map(dur, agents)),
        "in_tok": in_tok, "out_tok": out_tok, "cost": cost,
        "tool_spans": len(tools), "tool_err": sum(e for _, e in per_tool.values()) / len(tools) if tools else None,
        "per_tool": per_tool,
        "unnamed_tool_spans": sum(1 for s in steps if op(s) is None),
        "p95_tokens": p([s.attributes["gen_ai.usage.input_tokens"] + s.attributes["gen_ai.usage.output_tokens"]
                         for s in agents], 0.95),
        "max_chats": max(chats_per_trace.values(), default=0),
        "bytes_per_session": sum(bytes_per_trace.values()) / max(1, len(bytes_per_trace)),
    }


def alerts(m: dict, live: bool = False) -> list[tuple[int, str, str, str]]:
    """(number, name, state, detail). state is FIRING, silent or n/a."""
    out = []
    burn = (m["failed"] / m["sessions"]) / (1 - SLO)
    out.append((1, "error-budget burn", "FIRING" if burn > PAGE_BURN_RATE else "silent",
                f"burn rate {burn:.1f} vs {PAGE_BURN_RATE} (page)"))
    if m["p95_ok"] is None:
        out.append((2, "slow sessions", "n/a", "no successful session"))
    else:
        out.append((2, "slow sessions", "FIRING" if m["p95_ok"] > P95_LATENCY_LIMIT_S else "silent",
                    f"p95 of successful sessions {m['p95_ok']:.1f} s vs {P95_LATENCY_LIMIT_S:.0f} s (page)"))
    low = m["sessions"] < TRAFFIC_DROP_SHARE * TRAFFIC_BASELINE_SESSIONS
    if live:
        out.append((3, "traffic drop", "n/a", "one live session: no traffic to compare"))
    else:
        out.append((3, "traffic drop", "FIRING" if low else "silent",
                    f"{m['sessions']} sessions vs {TRAFFIC_DROP_SHARE:.0%} of {TRAFFIC_BASELINE_SESSIONS} (ticket)"))
    if not m["per_tool"]:
        out.append((4, "tool failing", "n/a", "blind: no execute_tool spans (fill the TODO in agent.py)"))
    else:
        rates = {t: e / n for t, (n, e) in m["per_tool"].items()}
        worst = max(rates, key=rates.get)
        out.append((4, "tool failing", "FIRING" if rates[worst] > TOOL_ERROR_LIMIT else "silent",
                    f"worst tool {worst} {rates[worst]:.1%} vs {TOOL_ERROR_LIMIT:.0%} (ticket)"))
    hot = m["p95_tokens"] > 2 * TOKENS_BASELINE_PER_SESSION or m["max_chats"] > MAX_CHAT_SPANS_PER_SESSION
    out.append((5, "cost per session", "FIRING" if hot else "silent",
                f"p95 tokens {m['p95_tokens']:,} vs 2 x {TOKENS_BASELINE_PER_SESSION:,}; "
                f"max chat spans {m['max_chats']} vs {MAX_CHAT_SPANS_PER_SESSION} (ticket)"))
    out.append((6, "quality (online eval)", "n/a", "not evaluated: no judge in this lab (lesson 9)"))
    return out


# ----------------------------------------------------------------------------
# Printing
# ----------------------------------------------------------------------------
def print_session_lines(summaries: list[dict], spans: list) -> None:
    by_trace: dict[int, list] = {}
    for s in spans:
        by_trace.setdefault(s.context.trace_id, []).append(s)
    print("session     company                        duration s  chat  slowest step (span, s)               outcome")
    for row in summaries:
        trace_spans = by_trace[row["trace_id"]]
        root = next(s for s in trace_spans if op(s) == "invoke_agent")
        step = max((s for s in trace_spans if s is not root), key=dur, default=None)
        slow = f"{step.name} {dur(step):.1f}" if step else "-"
        print(f"session-{row['session']:02d}  {row['company'][:29]:<29}  {dur(root):>10.1f}  {row['chat_calls']:>4}  "
              f"{slow:<37}  {row['outcome']}")


def print_tree(spans: list) -> None:
    children: dict[int | None, list] = {}
    for s in spans:
        children.setdefault(s.parent.span_id if s.parent else None, []).append(s)

    def walk(span, prefix: str, last: bool, depth: int) -> None:
        branch = "" if depth == 0 else ("`- " if last else "|- ")
        a = span.attributes
        extra = []
        for key in ("gen_ai.usage.input_tokens", "gen_ai.usage.output_tokens", "error.type"):
            if key in a:
                extra.append(f"{key if key == 'error.type' else key.split('.')[-1]}={a[key]}")
        status = " ERROR" if span.status.status_code.name == "ERROR" else ""
        label = f"{prefix}{branch}{span.name}"
        print(f"{label:<40} {span.kind.name:<9} {dur(span):>5.1f} s{status}  {' '.join(extra)}")
        kids = sorted(children.get(span.context.span_id, []), key=lambda k: k.start_time)
        for i, k in enumerate(kids):
            walk(k, prefix + ("" if depth == 0 else ("   " if last else "|  ")), i == len(kids) - 1, depth + 1)

    for root in children.get(None, []):
        walk(root, "", True, 0)


def print_table(m: dict, live: bool) -> None:
    kind = "chat measured, tools simulated" if live else "simulated"
    cost = "n/a" if m["cost"] is None else f"{m['cost']:.4f}"
    tool_err = "n/a" if m["tool_err"] is None else f"{m['tool_err']:.1%}"
    firing = [f"#{n}" for n, _, state, _ in alerts(m, live) if state == "FIRING"]
    slow = f"{m['slowest'][0]} {m['slowest'][1]:.1f}"
    cols = [("sessions", f"{m['sessions']}"), ("failed", f"{m['failed']}"), ("p50 s", f"{m['p50']:.1f}"),
            ("p95 s", f"{m['p95']:.1f}"), ("slowest single span (name, s)", slow),
            ("model time", f"{m['model_share']:.0%}"), ("input tok", f"{m['in_tok']:,}"),
            ("output tok", f"{m['out_tok']:,}"), ("cost USD", cost), ("tool error %", tool_err),
            ("alerts firing", " ".join(firing) or "none")]
    widths = [max(len(h), len(v)) for h, v in cols]
    print()
    print(f"Metrics, read back from the spans ({kind}):")
    print("  ".join(h.rjust(w) if i != 4 else h.ljust(w) for i, ((h, _), w) in enumerate(zip(cols, widths))))
    print("  ".join(v.rjust(w) if i != 4 else v.ljust(w) for i, ((_, v), w) in enumerate(zip(cols, widths))))
    print()
    for n, name, state, detail in alerts(m, live):
        print(f"  alert {n} {name:<22} {state:<7} {detail}")
    print()
    if live:
        print("Live run: chat spans carry wall-clock time and the token usage the endpoint reported.")
        print("Tool spans are still the fake fixture tools with simulated durations.")
    else:
        print("Offline run. Every duration, token count and error rate above is a simulated design value")
        print("from fixtures/: none is a measurement of a real model or a real tool.")
    print("p50/p95: nearest rank over sessions. Model time = chat span time / session time, over the batch.")
    print("Alerts read the whole batch as one window (a simplification); burn rate against a 99% session SLO.")
    if m["cost"] is None:
        print("Cost n/a: the model is not in PRICES_USD_PER_MTOK at the top of lab.py.")
    else:
        print("Cost = tokens x Mistral list price (Large 4: 0.7 USD per 1M input, 2.1 USD per 1M output tokens),")
        print("recorded 2026-11-12 from docs.mistral.ai/inference/pricing; the page has a USD/EUR toggle. Prices change.")
    print(f"Console bytes per session (spans as ConsoleSpanExporter prints them): {m['bytes_per_session']:,.0f}")
    if m["unnamed_tool_spans"]:
        print(f"\n{m['unnamed_tool_spans']} tool spans have no gen_ai attributes: the TODO in agent.py run_tool() "
              "is not filled yet.")


def load_dotenv() -> Path | None:
    """Load KEY=VALUE lines from the nearest .env, searching up from this lab's folder.

    Variables already set in the environment win. Standard library only.
    """
    for folder in [Path(__file__).resolve().parent, *Path(__file__).resolve().parents]:
        env_file = folder / ".env"
        if env_file.is_file():
            for raw in env_file.read_text().splitlines():
                line = raw.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                key, value = line.removeprefix("export ").split("=", 1)
                os.environ.setdefault(key.strip(), value.strip().strip("'\""))
            return env_file
    return None


def main() -> None:
    p_ = argparse.ArgumentParser(description="Lab 12: a toy agent with OpenTelemetry GenAI spans.")
    p_.add_argument("--session", type=int, help="also print this session's raw spans (1 to 20)")
    p_.add_argument("--fault", metavar="TOOL:RATE",
                    help="first call of TOOL fails in that share of sessions, e.g. get_page:0.2")
    p_.add_argument("--capture-content", action="store_true",
                    help="record the Opt-In gen_ai.tool.call.arguments / .result attributes")
    p_.add_argument("--live", action="store_true", help="run one session (--session, default 1) against a real model")
    p_.add_argument("--model", help=f"model identifier for --live (default {DEFAULT_MODEL})")
    p_.add_argument("--base-url", help=f"OpenAI-compatible endpoint (default {DEFAULT_BASE_URL})")
    args = p_.parse_args()

    if args.session is not None and not 1 <= args.session <= len(agent.REPORTS):
        p_.error(f"--session must be between 1 and {len(agent.REPORTS)}")
    if args.fault:
        tool, _, rate = args.fault.partition(":")
        if tool not in agent.SIM["plan"] or not rate.replace(".", "", 1).isdigit() or not 0 <= float(rate) <= 1:
            p_.error(f"--fault must look like get_page:0.2 (tools: {', '.join(agent.SIM['plan'])})")

    reports, client_factory = agent.REPORTS, None
    if args.live:
        load_dotenv()
        model = args.model or DEFAULT_MODEL
        api_key = os.environ.get("MISTRAL_API_KEY")
        if not args.base_url and not api_key:
            p_.error("--live needs MISTRAL_API_KEY (put it in a .env file at the repo root), "
                     "or --base-url for a local OpenAI-compatible server")
        if args.base_url:
            api_key = None  # MISTRAL_API_KEY goes to the default endpoint only
        provider = BASE_URL_PROVIDER_NAME if args.base_url else agent.PROVIDER_NAME
        reports = [agent.REPORTS[(args.session or 1) - 1]]
        client_factory = lambda: LiveClient(args.base_url or DEFAULT_BASE_URL, model, api_key, provider)
    elif args.model or args.base_url:
        p_.error("--model and --base-url only apply with --live")

    print("Span names and gen_ai.* attributes follow the OpenTelemetry GenAI semantic conventions, status")
    print("Development: names may change. Pin the SDK version (this lab pins 1.45.2).")
    print("Offline: all durations, token counts and error rates are simulated." if not args.live else
          "Live: chat calls go to a real endpoint; tools are still fake.")
    print()

    summaries, spans = run_batch(reports, pick_faults(args.fault), args.capture_content, client_factory)
    print_session_lines(summaries, spans)
    if args.session is not None or args.live:
        n = args.session or 1
        row = next(r for r in summaries if r["session"] == n)
        mine = [s for s in spans if s.context.trace_id == row["trace_id"]]
        print(f"\nRaw spans of session-{n:02d}, as ConsoleSpanExporter prints them (children end first):\n")
        ConsoleSpanExporter(out=sys.stdout).export(mine)
        print(f"\nSpan tree of session-{n:02d} ({'wall-clock chat time' if args.live else 'simulated seconds'}):\n")
        print_tree(mine)
    print_table(measure(spans), args.live)


if __name__ == "__main__":
    main()
