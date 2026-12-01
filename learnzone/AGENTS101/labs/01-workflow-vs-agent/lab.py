# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""AGENTS101 lab 01: the same extraction task as a workflow and as an agent loop.

    uv run lab.py --mode workflow --input A_standard
    uv run lab.py --mode agent    --input A_standard
    uv run lab.py --compare       --input B_derived
    uv run lab.py --compare       --input B_derived --live   # real Mistral Small calls

Offline by default: a fake model client replays fixtures/model_calls.json.
Every token count in those fixtures is a design value, not a measurement.
"""
from __future__ import annotations

import argparse
import ast
import json
import operator
import os
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

# ----------------------------------------------------------------------------
# Knobs
# ----------------------------------------------------------------------------
DEFAULT_MAX_STEPS = 8   # agent budget: model calls allowed per run (--max-steps)
HARD_SAFETY_CAP = 12    # shipped backstop so a looping agent always ends

# Mistral Small 4 list prices, as recorded from
# https://docs.mistral.ai/inference/pricing on 2026-11-12. Prices change:
# re-check the page before you reuse these numbers.
PRICE_INPUT_USD_PER_MTOK = 0.15
PRICE_OUTPUT_USD_PER_MTOK = 0.60

# Simulated tool latency for offline runs (design values, not measurements).
SIM_TOOL_LATENCY_MS = {"get_fx_rate": 150}  # pretend this one is a network call
SIM_LOCAL_TOOL_LATENCY_MS = 10              # every other tool

# TODO(source): endpoint not in the lesson brief; confirm it in the Mistral API
# docs before a --live run. Override with --base-url (e.g. a local vLLM server).
DEFAULT_BASE_URL = "https://api.mistral.ai/v1"
DEFAULT_MODEL = "mistral-small-latest"  # Mistral Small; matches the prices above

INPUTS = ["A_standard", "B_derived", "C_tool_error"]
FIELDS = ["revenue_eur", "net_income_eur", "net_debt_eur"]
FIXTURES = Path(__file__).parent / "fixtures"


# ----------------------------------------------------------------------------
# Task and tools (identical in both modes)
# ----------------------------------------------------------------------------
@dataclass
class Task:
    name: str
    sections: dict[str, str]
    expected: dict[str, float]
    fx_rates: dict[str, dict[str, float]]


def load_task(name: str) -> Task:
    folder = FIXTURES / "reports" / name
    sections = {p.stem: p.read_text() for p in sorted(folder.glob("*.txt"))}
    expected = json.loads((FIXTURES / "expected.json").read_text())[name]
    fx_rates = json.loads((FIXTURES / "fx_rates.json").read_text())
    return Task(name, sections, expected, fx_rates)


_OPS = {ast.Add: operator.add, ast.Sub: operator.sub,
        ast.Mult: operator.mul, ast.Div: operator.truediv}


def _eval_arithmetic(node: ast.AST) -> float:
    if isinstance(node, ast.Expression):
        return _eval_arithmetic(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return float(node.value)
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_eval_arithmetic(node.left), _eval_arithmetic(node.right))
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        return -_eval_arithmetic(node.operand)
    raise ValueError("calculator accepts numbers and + - * / ( ) only")


class Tools:
    def __init__(self, task: Task):
        self.task = task

    def read_report(self) -> str:
        return self.task.sections["front"]

    def search_report(self, query: str) -> str:
        hits = [f"{name}: {line.strip()}"
                for name, text in self.task.sections.items()
                for line in text.splitlines() if query.lower() in line.lower()]
        if not hits:
            return f"0 matches for {query!r}. Sections: {', '.join(self.task.sections)}"
        return "\n".join(hits[:5])

    def read_section(self, section: str) -> str:
        if section not in self.task.sections:
            raise KeyError(f"no section {section!r}; sections: {', '.join(self.task.sections)}")
        return self.task.sections[section]

    def get_fx_rate(self, currency: str, date: str) -> float:
        """EUR per one unit of `currency` on `date` (YYYY-MM-DD)."""
        try:
            return self.task.fx_rates[currency][date]
        except KeyError:
            raise LookupError(f"no {currency}/EUR rate for {date}") from None

    def calculator(self, expressions: list[str]) -> list[float]:
        return [round(_eval_arithmetic(ast.parse(e, mode="eval")), 6) for e in expressions]

    def call(self, name: str, arguments: dict) -> str:
        """Dispatch a model-requested tool call. Returns text for the context window."""
        if name not in TOOL_NAMES:
            raise KeyError(f"unknown tool {name!r}")
        result = getattr(self, name)(**arguments)
        return result if isinstance(result, str) else json.dumps(result)


def _spec(name: str, description: str, properties: dict, required: list[str]) -> dict:
    return {"type": "function", "function": {
        "name": name, "description": description,
        "parameters": {"type": "object", "properties": properties, "required": required}}}


TOOL_SPECS = [
    _spec("read_report", "Return the front section of the report: highlights, commentary, index of notes.", {}, []),
    _spec("search_report", "Case-insensitive text search over every section. Returns matching lines.",
          {"query": {"type": "string"}}, ["query"]),
    _spec("read_section", "Return one section of the report by name, e.g. note_14.",
          {"section": {"type": "string"}}, ["section"]),
    _spec("get_fx_rate", "EUR per one unit of a currency on a date.",
          {"currency": {"type": "string", "description": "ISO code, e.g. USD"},
           "date": {"type": "string", "description": "YYYY-MM-DD"}}, ["currency", "date"]),
    _spec("calculator", "Evaluate arithmetic expressions (+ - * /). Returns one number per expression.",
          {"expressions": {"type": "array", "items": {"type": "string"}}}, ["expressions"]),
]
TOOL_NAMES = [s["function"]["name"] for s in TOOL_SPECS]

ANSWER_FORMAT = ('a JSON object with exactly the keys "revenue_eur", "net_income_eur", "net_debt_eur". '
                 "Values are numbers in EUR millions, or null when the figure cannot be found.")
EXTRACT_PROMPT = ('Extract raw figures from the interim report. Do not convert currencies. Reply with a JSON '
                  'object with the keys "revenue_amount" (number, millions), "revenue_currency" (ISO code), '
                  '"period_end" (YYYY-MM-DD), "net_income_eur", "net_debt_eur" (numbers in EUR millions, or '
                  "null when the figure is not stated).")
NORMALISE_PROMPT = ("You get raw figures and an FX rate (EUR per unit of the revenue currency). Convert revenue "
                    "to EUR, check the figures are plausible, and reply with " + ANSWER_FORMAT)
AGENT_PROMPT = ("You extract three figures from a company interim report: revenue, net income and net debt, "
                "all in EUR millions. Net debt is borrowings minus cash. Use the tools to read the report, "
                "get FX rates and do arithmetic; never compute in your head. When you are done, reply with "
                "only " + ANSWER_FORMAT)


# ----------------------------------------------------------------------------
# Model clients: fake (fixtures) and live (chat completions over urllib)
# ----------------------------------------------------------------------------
@dataclass
class ModelResponse:
    content: str
    tool_calls: list[dict]            # [{"id", "name", "arguments"}]
    input_tokens: int
    output_tokens: int
    latency_ms: float
    tool_result_tokens: int | None = None  # fixture design value, offline only


class FakeClient:
    """Replays fixtures keyed by (mode, input, call index). Ignores the messages."""
    live = False

    def __init__(self, mode: str, input_name: str):
        self.key = f"{mode}/{input_name}"
        self.calls = json.loads((FIXTURES / "model_calls.json").read_text())[self.key]
        self.index = 0

    def complete(self, messages: list[dict], tools: list[dict] | None = None,
                 json_mode: bool = False) -> ModelResponse:
        if self.index >= len(self.calls):
            raise RuntimeError(f"no fixture for {self.key} call {self.index + 1}")
        rec = self.calls[self.index]
        self.index += 1
        tool_calls = []
        if "tool_call" in rec:
            tool_calls = [{"id": f"call{self.index:05d}", **rec["tool_call"]}]
        content = json.dumps(rec["content"]) if "content" in rec else ""
        return ModelResponse(content, tool_calls, rec["usage"]["input_tokens"],
                             rec["usage"]["output_tokens"], rec["latency_ms"],
                             rec.get("tool_result_tokens"))


class LiveClient:
    """OpenAI-compatible /chat/completions client. Standard library only."""
    live = True

    def __init__(self, base_url: str, model: str, api_key: str | None):
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.model = model
        self.api_key = api_key

    def complete(self, messages: list[dict], tools: list[dict] | None = None,
                 json_mode: bool = False) -> ModelResponse:
        payload: dict = {"model": self.model, "messages": messages, "temperature": 0}
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"
        if json_mode:
            payload["response_format"] = {"type": "json_object"}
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
        latency_ms = (time.perf_counter() - start) * 1000
        message = data["choices"][0]["message"]
        content = message.get("content") or ""
        if not isinstance(content, str):  # some servers return a list of text chunks
            content = "".join(c.get("text", "") for c in content if isinstance(c, dict))
        tool_calls = []
        for tc in message.get("tool_calls") or []:
            arguments = tc["function"].get("arguments") or {}
            if isinstance(arguments, str):
                arguments = json.loads(arguments or "{}")
            tool_calls.append({"id": tc.get("id", ""), "name": tc["function"]["name"], "arguments": arguments})
        usage = data.get("usage") or {}
        return ModelResponse(content, tool_calls, usage.get("prompt_tokens", 0),
                             usage.get("completion_tokens", 0), latency_ms)


# ----------------------------------------------------------------------------
# Trace: every model call and every tool call is one step
# ----------------------------------------------------------------------------
@dataclass
class Step:
    kind: str       # "model" or "tool"
    detail: str
    input_tokens: int = 0
    output_tokens: int = 0
    latency_ms: float = 0.0


@dataclass
class Run:
    mode: str
    input_name: str
    live: bool
    steps: list[Step] = field(default_factory=list)
    answer: dict | None = None
    stop_reason: str = ""    # "answered", "stopped: max_steps", "stopped: safety cap", "error"
    error: str = ""
    fields_correct: int = 0
    outcome: str = ""

    def of(self, kind: str) -> list[Step]:
        return [s for s in self.steps if s.kind == kind]

    @property
    def model_calls(self) -> int: return len(self.of("model"))
    @property
    def tool_calls(self) -> int: return len(self.of("tool"))
    @property
    def input_tokens(self) -> int: return sum(s.input_tokens for s in self.steps)
    @property
    def output_tokens(self) -> int: return sum(s.output_tokens for s in self.steps)
    @property
    def total_tokens(self) -> int: return self.input_tokens + self.output_tokens
    @property
    def latency_ms(self) -> float: return sum(s.latency_ms for s in self.steps)
    @property
    def cost_usd(self) -> float:
        return (self.input_tokens * PRICE_INPUT_USD_PER_MTOK
                + self.output_tokens * PRICE_OUTPUT_USD_PER_MTOK) / 1_000_000

    def add_model(self, response: ModelResponse, purpose: str = "") -> None:
        if response.tool_calls:
            what = ", ".join(f"{c['name']}({_short_args(c['arguments'])})" for c in response.tool_calls)
        else:
            what = purpose or "final answer"
        self.steps.append(Step("model", f"call {self.model_calls + 1} -> {what}", response.input_tokens,
                               response.output_tokens, response.latency_ms))

    def run_tool(self, name: str, thunk, design_tokens: int | None = None) -> str:
        """Record the tool step, then execute. A failing tool stays in the trace."""
        step = Step("tool", name)
        self.steps.append(step)
        start = time.perf_counter()
        try:
            result = thunk()
        except Exception as e:
            step.detail = f"{name} -> {type(e).__name__}: {_clean(e)}"
            raise
        finally:
            step.latency_ms = ((time.perf_counter() - start) * 1000 if self.live
                               else SIM_TOOL_LATENCY_MS.get(name, SIM_LOCAL_TOOL_LATENCY_MS))
        size = f"{design_tokens:,} tok (design)" if design_tokens is not None else f"{len(str(result))} chars"
        step.detail = f"{name} -> {size}: {_preview(str(result))}"
        return result


def _clean(e: Exception) -> str:
    return str(e).strip("'\"")


def _short_args(arguments: dict) -> str:
    return ", ".join(f"{k}={json.dumps(v)}" for k, v in arguments.items())


def _preview(text: str, width: int = 44) -> str:
    flat = " ".join(text.split())
    return flat if len(flat) <= width else flat[: width - 3] + "..."


def parse_json(text: str) -> dict:
    """Parse the first JSON object in a model reply (tolerates code fences)."""
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end < start:
        raise ValueError("model reply is not a JSON object")
    return json.loads(text[start:end + 1])


# ----------------------------------------------------------------------------
# Mode 1: workflow. The path is fixed here, in code.
# ----------------------------------------------------------------------------
def run_workflow(client, task: Task, tools: Tools, run: Run) -> None:
    # Step 1: model call, extract raw figures from the front section.
    r1 = client.complete([{"role": "system", "content": EXTRACT_PROMPT},
                          {"role": "user", "content": tools.read_report()}], json_mode=True)
    run.add_model(r1, "raw figures (JSON)")
    raw = parse_json(r1.content)

    # Step 2: code, not the model, decides to fetch the FX rate.
    rate = 1.0
    if raw.get("revenue_currency") != "EUR":
        rate = run.run_tool("get_fx_rate",
                            lambda: tools.get_fx_rate(raw["revenue_currency"], raw["period_end"]))

    # Step 3: model call, normalise to EUR and validate.
    r2 = client.complete([{"role": "system", "content": NORMALISE_PROMPT},
                          {"role": "user", "content": json.dumps({"raw": raw, "eur_per_unit": rate})}],
                         json_mode=True)
    run.add_model(r2, "normalised figures (JSON)")
    run.answer = parse_json(r2.content)
    run.stop_reason = "answered"


# ----------------------------------------------------------------------------
# Mode 2: agent. The model picks the next step; this loop only executes it.
# ----------------------------------------------------------------------------
def run_agent(client, task: Task, tools: Tools, run: Run, max_steps: int) -> None:
    messages = [{"role": "system", "content": AGENT_PROMPT},
                {"role": "user", "content": "Extract the three figures from the report."}]
    turn = 0  # one turn = one model call, plus the tool call(s) it asks for
    while True:
        turn += 1
        response = client.complete(messages, tools=TOOL_SPECS)  # full history, every turn
        run.add_model(response)
        messages.append({"role": "assistant", "content": response.content, "tool_calls": [
            {"id": c["id"], "type": "function",
             "function": {"name": c["name"], "arguments": json.dumps(c["arguments"])}}
            for c in response.tool_calls]} if response.tool_calls
            else {"role": "assistant", "content": response.content})

        if not response.tool_calls:  # the model answered: normal exit
            run.answer = parse_json(response.content)
            run.stop_reason = "answered"
            return

        # TODO (the only one, 10 lines or fewer): the stop condition.
        # The model wants another tool call. If this was turn number `max_steps`,
        # the budget is spent: set run.stop_reason = "stopped: max_steps" and
        # return. Do not execute the pending tool call. The partial trace is
        # already in `run`. Until you write this, --max-steps does nothing and
        # only HARD_SAFETY_CAP below ends a looping agent. Confirm: uv run check.py

        if turn >= HARD_SAFETY_CAP:  # shipped backstop; leave it in place
            run.stop_reason = "stopped: safety cap"
            return

        for call in response.tool_calls:
            try:
                result = run.run_tool(call["name"], lambda: tools.call(call["name"], call["arguments"]),
                                      response.tool_result_tokens)
            except Exception as e:  # the agent sees the error and decides what to do next
                result = f"ERROR {type(e).__name__}: {_clean(e)}"
            messages.append({"role": "tool", "tool_call_id": call["id"], "name": call["name"],
                             "content": result})


# ----------------------------------------------------------------------------
# Run, grade, print
# ----------------------------------------------------------------------------
def grade(run: Run, expected: dict) -> None:
    answer = run.answer or {}
    problems = []
    for name in FIELDS:
        value = answer.get(name)
        if isinstance(value, (int, float)) and not isinstance(value, bool) and abs(value - expected[name]) <= 0.05:
            run.fields_correct += 1
        elif run.answer is not None:
            problems.append(f"{name} {'null' if value is None else 'wrong'}")
    if run.stop_reason == "error":
        run.outcome = f"fail fast: {run.error}"
    elif run.stop_reason != "answered":
        run.outcome = f"fail: {run.stop_reason}"
    else:
        run.outcome = "pass" if run.fields_correct == len(FIELDS) else "fail: " + ", ".join(problems)


def execute(mode: str, input_name: str, max_steps: int = DEFAULT_MAX_STEPS, client=None) -> Run:
    task = load_task(input_name)
    client = client or FakeClient(mode, input_name)
    run = Run(mode, input_name, client.live)
    tools = Tools(task)
    try:
        if mode == "workflow":
            run_workflow(client, task, tools, run)
        else:
            run_agent(client, task, tools, run, max_steps)
    except (LookupError, ValueError, TypeError) as e:  # a workflow has no one to ask: it stops here
        run.stop_reason = "error"
        run.error = f"{type(e).__name__} at step {len(run.steps)} ({_clean(e)})"
    grade(run, task.expected)
    return run


def print_trace(run: Run) -> None:
    print(f"\nTrace: {run.mode} on {run.input_name}")
    print(f"{'step':>4}  {'kind':<5}  {'in_tok':>14}  {'out_tok':>7}  detail")
    previous = None
    for n, step in enumerate(run.steps, 1):
        if step.kind == "model":
            grew = f" (+{step.input_tokens - previous:,})" if previous is not None and run.mode == "agent" else ""
            previous = step.input_tokens
            print(f"{n:>4}  model  {f'{step.input_tokens:,}{grew}':>14}  {step.output_tokens:>7,}  {step.detail}")
        else:
            print(f"{n:>4}  tool   {'-':>14}  {'-':>7}  {step.detail}")
    if run.answer is not None:
        print(f"answer: {json.dumps(run.answer)}")
    if run.stop_reason == "stopped: safety cap":
        print(f"note: stopped by HARD_SAFETY_CAP ({HARD_SAFETY_CAP}), not by --max-steps. "
              "The stop-condition TODO in run_agent() is not implemented yet.")


def print_table(runs: list[Run]) -> None:
    kind = "measured" if runs[0].live else "simulated"
    rows = [
        ("mode", lambda r: r.mode, None),
        ("input", lambda r: r.input_name, None),
        ("steps", lambda r: f"{len(r.steps):,}", lambda r: len(r.steps)),
        ("model_calls", lambda r: f"{r.model_calls:,}", lambda r: r.model_calls),
        ("tool_calls", lambda r: f"{r.tool_calls:,}", lambda r: r.tool_calls),
        ("input_tokens", lambda r: f"{r.input_tokens:,}", lambda r: r.input_tokens),
        ("output_tokens", lambda r: f"{r.output_tokens:,}", lambda r: r.output_tokens),
        ("total_tokens", lambda r: f"{r.total_tokens:,}", lambda r: r.total_tokens),
        (f"latency_ms ({kind})", lambda r: f"{r.latency_ms:,.0f}", lambda r: r.latency_ms),
        ("cost_usd", lambda r: f"{r.cost_usd:.6f}", lambda r: r.cost_usd),
        ("cost_usd per 1,000 runs", lambda r: f"{r.cost_usd * 1000:.2f}", None),
        ("fields_correct", lambda r: f"{r.fields_correct}/{len(FIELDS)}", None),
        ("outcome", lambda r: r.outcome, None),
    ]
    compare = len(runs) == 2
    width = max(14, *(len(text(r)) for _, text, _ in rows[:-1] for r in runs))
    print()
    if compare:
        print(f"{'metric':<24}  {'workflow':>{width}}  {'agent':>{width}}  agent/workflow")
    for label, text, number in rows:
        if label == "outcome" and compare:
            for r in runs:
                print(f"{'outcome (' + r.mode + ')':<24}  {text(r)}")
            continue
        line = f"{label:<24}  " + "  ".join(f"{text(r):>{width}}" for r in runs)
        if compare and number and number(runs[0]):
            line += f"  {number(runs[1]) / number(runs[0]):>13.1f}x"
        print(line.rstrip())
    print()
    if runs[0].live:
        print("Live run: tokens are the usage reported by the endpoint; latency is wall-clock time.")
    else:
        print("Offline run. Token counts are fixture design values and latency is simulated:")
        print("neither is a measurement of a real model.")
    print(f"Cost = tokens x Mistral Small 4 list price ({PRICE_INPUT_USD_PER_MTOK:.2f} USD per 1M input "
          f"tokens, {PRICE_OUTPUT_USD_PER_MTOK:.2f} USD per 1M")
    print("output tokens, recorded 2026-11-12 from docs.mistral.ai/inference/pricing). Prices change.")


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
    p = argparse.ArgumentParser(description="Lab 01: the same task as a workflow and as an agent loop.")
    p.add_argument("--mode", choices=["workflow", "agent"], default="workflow")
    p.add_argument("--input", choices=INPUTS, default="A_standard")
    p.add_argument("--compare", action="store_true", help="run both modes on --input, side by side")
    p.add_argument("--max-steps", type=int, default=DEFAULT_MAX_STEPS,
                   help=f"agent budget in model calls (1 to {HARD_SAFETY_CAP}; needs the TODO)")
    p.add_argument("--live", action="store_true", help="call a real model instead of the fixtures")
    p.add_argument("--model", help=f"model identifier for --live (default {DEFAULT_MODEL})")
    p.add_argument("--base-url", help=f"OpenAI-compatible endpoint (default {DEFAULT_BASE_URL})")
    args = p.parse_args()

    if not 1 <= args.max_steps <= HARD_SAFETY_CAP:
        p.error(f"--max-steps must be between 1 and {HARD_SAFETY_CAP}")
    make_client = None
    if args.live:
        load_dotenv()
        args.model = args.model or DEFAULT_MODEL
        api_key = os.environ.get("MISTRAL_API_KEY")
        if not args.base_url and not api_key:
            p.error("--live needs MISTRAL_API_KEY (put it in a .env file at the repo root), "
                    "or --base-url for a local OpenAI-compatible server")
        if args.base_url:
            api_key = None  # MISTRAL_API_KEY goes to the default endpoint only
        make_client = lambda: LiveClient(args.base_url or DEFAULT_BASE_URL, args.model, api_key)
    elif args.model or args.base_url:
        p.error("--model and --base-url only apply with --live")

    modes = ["workflow", "agent"] if args.compare else [args.mode]
    runs = [execute(m, args.input, args.max_steps, make_client() if make_client else None) for m in modes]
    for run in runs:
        print_trace(run)
    print_table(runs)


if __name__ == "__main__":
    main()
