"""The toy `report-extractor` agent, instrumented with OpenTelemetry GenAI spans.

Imported by lab.py and check.py (run those, not this file). Span names and
attributes follow the OpenTelemetry GenAI semantic conventions, which are in
Development status: names may change, so the SDK version is pinned in lab.py.

Span tree for one session (the nesting is how this toy agent is built):

    invoke_agent report-extractor   INTERNAL
    |- chat mistral-large-4-0       CLIENT
    |- execute_tool search_filings  INTERNAL   <- run_tool(), the TODO
    |- chat ...                     ...
"""
from __future__ import annotations

import json
import random
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import opentelemetry.sdk.trace as sdk_trace
from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import SpanKind, Status, StatusCode

FIXTURES = Path(__file__).parent / "fixtures"
SIM = json.loads((FIXTURES / "simulation.json").read_text())
REPORTS = json.loads((FIXTURES / "reports.json").read_text())["reports"]
PROVIDER_NAME = "mistral"  # well-known gen_ai.provider.name value for Mistral


# ----------------------------------------------------------------------------
# Simulated clock. The SDK reads span timestamps from it, so a 6.5 s tool call
# shows as 6.5 s on its span without the lab sleeping for 6.5 s.
# ----------------------------------------------------------------------------
class SimClock:
    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.ns = int(datetime.fromisoformat(SIM["clock_start_utc"]).timestamp() * 1e9)

    def now_ns(self) -> int:
        return self.ns

    def advance(self, seconds: float) -> None:
        self.ns += round(seconds * 1e9)


CLOCK = SimClock()
if not hasattr(sdk_trace, "time_ns"):
    raise SystemExit("This opentelemetry-sdk version has no sdk.trace.time_ns: "
                     "run with the version pinned in lab.py.")
sdk_trace.time_ns = CLOCK.now_ns  # simulated time for span start/end and events


def make_tracer(seed: int = 12) -> tuple[trace.Tracer, InMemorySpanExporter]:
    """A fresh provider whose finished spans land in memory, in end order.

    lab.py prints them with ConsoleSpanExporter after the run. Seeding `random`
    makes trace and span ids repeat from run to run.
    """
    random.seed(seed)
    CLOCK.reset()
    memory = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(memory))
    return provider.get_tracer("agents101.lab12"), memory


# ----------------------------------------------------------------------------
# Fake tools: fixture results, simulated duration, optional injected fault
# ----------------------------------------------------------------------------
class Tools:
    def __init__(self, report: dict, fail_first: set[str]):
        self.r = report
        self.fail_first = set(fail_first)  # tools whose first call in this session fails

    def _spend(self, name: str) -> None:
        d = SIM["tool_duration_s"][name]
        if isinstance(d, dict):
            d = d["scanned" if self.r["scanned"] else "text"]
        CLOCK.advance(d)
        if name in self.fail_first:
            self.fail_first.discard(name)
            raise ConnectionError(f"{name}: upstream refused the call (injected fault)")

    def search_filings(self, query: str) -> dict:
        self._spend("search_filings")
        return {"company": self.r["company"], "pages": self.r["search_hit_pages"]}

    def get_page(self, page: int) -> str:
        self._spend("get_page")
        return self.r["page_text"]

    def extract_table(self, page: int) -> dict:
        self._spend("extract_table")
        return dict(self.r["table"], page=page)

    def write_record(self, net_debt_eur_m: float, ebitda_eur_m: float, page: int) -> str:
        self._spend("write_record")
        return f"ok: {self.r['company']} FY{self.r['fiscal_year']} written"


TOOL_SCHEMAS = [
    {"type": "function", "function": {"name": "search_filings", "description": "Find the pages of the annual report that mention a query.",
     "parameters": {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]}}},
    {"type": "function", "function": {"name": "get_page", "description": "Return the text of one page of the annual report.",
     "parameters": {"type": "object", "properties": {"page": {"type": "integer"}}, "required": ["page"]}}},
    {"type": "function", "function": {"name": "extract_table", "description": "Extract net debt and EBITDA (EUR m) from the table on a page.",
     "parameters": {"type": "object", "properties": {"page": {"type": "integer"}}, "required": ["page"]}}},
    {"type": "function", "function": {"name": "write_record", "description": "Write net debt, EBITDA and the source page to the database. Call once, last.",
     "parameters": {"type": "object", "properties": {"net_debt_eur_m": {"type": "number"}, "ebitda_eur_m": {"type": "number"},
                                                     "page": {"type": "integer"}},
                    "required": ["net_debt_eur_m", "ebitda_eur_m", "page"]}}},
]


# ----------------------------------------------------------------------------
# Model clients. Both return the same dict; the chat span is opened by chat().
# ----------------------------------------------------------------------------
@dataclass
class ChatResult:
    tool_calls: list[dict]          # [{"id", "name", "arguments"}]
    content: str
    input_tokens: int
    output_tokens: int
    response_model: str
    response_id: str
    finish_reasons: list[str]


class FakeClient:
    """Replays the scripted plan: one tool per turn; repeats a tool whose last call failed."""
    request_model = SIM["chat"]["request_model"]

    def __init__(self, report: dict):
        self.r = report
        self.done: list[str] = []
        self.n = 0

    def complete(self, messages: list[dict]) -> ChatResult:
        c = SIM["chat"]
        CLOCK.advance(c["duration_s"])
        self.n += 1
        last = messages[-1] if messages[-1]["role"] == "tool" else None
        if last and not last["content"].startswith("ERROR"):
            self.done.append(last["name"])
        step = SIM["plan"][len(self.done)]
        r, t = self.r, self.r["table"]
        args = {"search_filings": {"query": "net debt EBITDA"},
                "get_page": {"page": r["table_page"]},
                "extract_table": {"page": r["table_page"]},
                "write_record": {"net_debt_eur_m": t["net_debt_eur_m"], "ebitda_eur_m": t["ebitda_eur_m"],
                                 "page": r["table_page"]}}[step]
        call_id = f"call_s{r['session']:02d}_{self.n}"
        return ChatResult([{"id": call_id, "name": step, "arguments": args}], "",
                          c["input_tokens"], c["output_tokens"], c["response_model"],
                          f"resp_s{r['session']:02d}_{self.n}", list(c["finish_reasons"]))


def chat(tracer: trace.Tracer, client, messages: list[dict]) -> ChatResult:
    with tracer.start_as_current_span(f"chat {client.request_model}", kind=SpanKind.CLIENT) as span:
        span.set_attribute("gen_ai.operation.name", "chat")
        provider = getattr(client, "provider_name", PROVIDER_NAME)
        if provider:  # None for a --base-url endpoint unless BASE_URL_PROVIDER_NAME is set in lab.py
            span.set_attribute("gen_ai.provider.name", provider)
        span.set_attribute("gen_ai.request.model", client.request_model)
        res = client.complete(messages)
        span.set_attribute("gen_ai.response.model", res.response_model)
        span.set_attribute("gen_ai.response.id", res.response_id)
        span.set_attribute("gen_ai.response.finish_reasons", res.finish_reasons)
        span.set_attribute("gen_ai.usage.input_tokens", res.input_tokens)
        span.set_attribute("gen_ai.usage.output_tokens", res.output_tokens)
        return res


# ----------------------------------------------------------------------------
# The tool span
# ----------------------------------------------------------------------------
def run_tool(tracer: trace.Tracer, name: str, call_id: str, fn, args: dict):
    """Run one tool call inside its own span and return its result."""
    # TODO (the only one, 10 lines or fewer): instrument the tool call.
    # Replace the two lines below. Open the span with the conventional name
    # "execute_tool <tool name>" and kind INTERNAL. Set the attributes
    # gen_ai.operation.name ("execute_tool"), gen_ai.tool.name and
    # gen_ai.tool.call.id. If fn raises: set error.type to the exception's
    # class name, set the status to Status(StatusCode.ERROR), call
    # span.record_exception(exc), then re-raise. Check with `uv run check.py`.
    with tracer.start_as_current_span("tool"):
        return fn(**args)


# ----------------------------------------------------------------------------
# The agent loop
# ----------------------------------------------------------------------------
def capture(fn):
    """--capture-content: record the Opt-In arguments/result attributes on the current span."""
    def wrapped(**args):
        span = trace.get_current_span()
        span.set_attribute("gen_ai.tool.call.arguments", json.dumps(args))
        result = fn(**args)
        span.set_attribute("gen_ai.tool.call.result", json.dumps(result))
        return result
    return wrapped


def run_session(tracer: trace.Tracer, report: dict, client=None, fail_first: set[str] | None = None,
                max_retries: int = 1, capture_content: bool = False, max_chat_calls: int = 12) -> dict:
    """One report = one session = one trace. Returns a small summary dict."""
    client = client or FakeClient(report)
    tools = Tools(report, fail_first or set())
    messages: list[dict] = [{"role": "system", "content": "You extract net debt and EBITDA (EUR m) with their page from "
                 "one annual report, using the tools, then call write_record once."},
                {"role": "user", "content": f"Report: {report['company']}, FY{report['fiscal_year']}."}]
    in_tok = out_tok = chats = 0
    failures: dict[str, int] = {}
    with tracer.start_as_current_span(f"invoke_agent {SIM['agent_name']}", kind=SpanKind.INTERNAL,
                                      record_exception=False) as agent_span:
        agent_span.set_attribute("gen_ai.operation.name", "invoke_agent")
        agent_span.set_attribute("gen_ai.agent.name", SIM["agent_name"])
        agent_span.set_attribute("gen_ai.conversation.id", f"session-{report['session']:02d}")
        outcome = "max chat calls"
        try:
            while chats < max_chat_calls:
                res = chat(tracer, client, messages)
                chats += 1
                in_tok, out_tok = in_tok + res.input_tokens, out_tok + res.output_tokens
                if not res.tool_calls:
                    outcome = "answered without write_record"
                    break
                messages.append({"role": "assistant", "content": res.content, "tool_calls": res.tool_calls})
                finished = False
                for call in res.tool_calls:
                    fn = getattr(tools, call["name"], None)
                    if fn is None:
                        content = f"ERROR: unknown tool {call['name']}"
                    else:
                        fn = capture(fn) if capture_content else fn
                        try:
                            content = json.dumps(run_tool(tracer, call["name"], call["id"], fn, call["arguments"]))
                            finished = finished or call["name"] == "write_record"
                        except (ConnectionError, TypeError, ValueError, KeyError) as exc:
                            failures[call["name"]] = failures.get(call["name"], 0) + 1
                            if failures[call["name"]] > max_retries:
                                raise
                            content = f"ERROR: {type(exc).__name__}: {exc}"
                    messages.append({"role": "tool", "name": call["name"], "tool_call_id": call["id"],
                                     "content": content})
                if finished:
                    outcome = "ok"
                    break
            if outcome != "ok":
                raise RuntimeError(outcome)
        except Exception as exc:
            outcome = f"failed: {type(exc).__name__}"
            agent_span.set_attribute("error.type", type(exc).__name__)
            agent_span.set_status(Status(StatusCode.ERROR))
        agent_span.set_attribute("gen_ai.usage.input_tokens", in_tok)
        agent_span.set_attribute("gen_ai.usage.output_tokens", out_tok)
    return {"session": report["session"], "company": report["company"], "outcome": outcome,
            "chat_calls": chats, "trace_id": agent_span.get_span_context().trace_id}
