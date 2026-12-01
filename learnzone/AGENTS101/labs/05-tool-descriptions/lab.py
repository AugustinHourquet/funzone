# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""AGENTS101 lab 05: vague vs precise tool definitions, and what they do to tool-call accuracy.

    uv run lab.py                                                # vague tools, the starting point
    uv run lab.py --tools vague,precise                          # experiment 1
    uv run lab.py --tools precise --schema loose,strict          # experiment 2
    uv run lab.py --tools precise --schema strict --errors opaque,actionable   # experiment 3
    uv run lab.py --tools vague,precise --trace t14              # one task, step by step
    uv run lab.py --tools precise --live                         # real Mistral Small calls

Offline by default: a fake model client replays fixtures/model_turns/*.json. Those turns are
scripted design fixtures, not recordings of a real model. The tools are real code.
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

sys.dont_write_bytecode = True  # keep __pycache__/ out of the lab folder
import tools

# ----------------------------------------------------------------------------
# Knobs
# ----------------------------------------------------------------------------
DEFAULT_MAX_STEPS = 6     # model calls allowed per task (--max-steps)
OUTPUT_TOKENS_FLOOR = 10  # simulated output size of a model turn: this + its JSON length / 4

# TODO(source): endpoint not in the lesson brief; confirm it in the Mistral API
# docs before a --live run. Override with --base-url (e.g. a local vLLM server).
DEFAULT_BASE_URL = "https://api.mistral.ai/v1"
DEFAULT_MODEL = "mistral-small-latest"  # Mistral Small

LAB = Path(__file__).parent
FIXTURES = LAB / "fixtures"
TOOLSET_FILES = {("vague", "loose"): "vague.json", ("precise", "loose"): "precise.json",
                 ("precise", "strict"): "precise-strict.json"}
OFFLINE_RUNS = {("vague", "loose", "opaque"), ("precise", "loose", "opaque"),
                ("precise", "strict", "opaque"), ("precise", "strict", "actionable")}
TASKS = json.loads((FIXTURES / "tasks.json").read_text())["tasks"]

SYSTEM_PROMPT = ("You answer questions about companies' annual reports. Use the tools to get figures and "
                 "exchange rates; never guess a figure. When you are done, reply with only a JSON object "
                 '{"value": <number or null>, "unit": "<unit>"}. Use the unit the question asks for, written '
                 'as in the question: "EUR millions", "GBP millions", "EUR per share" or "employees". '
                 "Use null if the figure cannot be found.")


def load_toolset(toolset: str, schema: str) -> list[dict]:
    name = TOOLSET_FILES.get((toolset, schema))
    if name is None:
        sys.exit(f"no tool definitions for --tools {toolset} --schema {schema}: "
                 "the strict schema exists for the precise set only (tools/precise-strict.json)")
    return json.loads((LAB / "tools" / name).read_text())


def actionable_errors_ready() -> bool:
    try:
        tools.validate_args("filings_get_line_item", {})
        return True
    except NotImplementedError:
        return False


# ----------------------------------------------------------------------------
# Model clients: fake (fixtures) and live (chat completions over urllib)
# ----------------------------------------------------------------------------
@dataclass
class ModelResponse:
    content: str
    tool_calls: list[dict]     # [{"id", "name", "arguments"}]
    input_tokens: int
    output_tokens: int
    note: str = ""             # fixture note, offline only


class FakeClient:
    """Replays scripted turns keyed by (tool set, schema, task). Reacts to one thing only:
    if the last tool result lists valid values ("Available:"), it takes the recovery branch."""
    live = False

    def __init__(self, toolset: str, schema: str):
        self.turns_by_task = json.loads((FIXTURES / "model_turns" / f"{toolset}-{schema}.json").read_text())

    def start(self, task_id: str) -> None:
        self.task_id, self.turns, self.index, self.branch = task_id, self.turns_by_task[task_id], 0, None

    def complete(self, messages: list[dict], tool_defs: list[dict]) -> ModelResponse:
        last = messages[-1]
        if self.branch is not None and last["role"] == "tool" and "Available:" in last["content"]:
            self.turns, self.index = self.branch, 0
        if self.index >= len(self.turns):
            raise RuntimeError(f"no fixture for {self.task_id} turn {self.index + 1}")
        turn = self.turns[self.index]
        self.index += 1
        self.branch = turn.get("on_actionable_error")
        # Simulated token counts: everything in the context window, re-sent on every call.
        input_tokens = def_tokens(tool_defs) + sum(m["_tokens"] for m in messages)
        if "call" in turn:
            c = turn["call"]
            out = OUTPUT_TOKENS_FLOOR + tools.estimate_tokens(json.dumps(c))
            return ModelResponse("", [{"id": f"call{self.index}", "name": c["name"], "arguments": c["arguments"]}],
                                 input_tokens, out, turn.get("note", ""))
        content = json.dumps(turn["answer"])
        return ModelResponse(content, [], input_tokens, OUTPUT_TOKENS_FLOOR + tools.estimate_tokens(content),
                             turn.get("note", ""))


class LiveClient:
    """OpenAI-compatible /chat/completions client. Standard library only."""
    live = True

    def __init__(self, base_url: str, model: str, api_key: str | None):
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.model = model
        self.api_key = api_key

    def start(self, task_id: str) -> None:
        pass

    def complete(self, messages: list[dict], tool_defs: list[dict]) -> ModelResponse:
        clean = [{k: v for k, v in m.items() if not k.startswith("_")} for m in messages]
        payload = {"model": self.model, "messages": clean, "temperature": 0,
                   "tools": tool_defs, "tool_choice": "auto"}
        headers = {"Content-Type": "application/json", "Accept": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        request = urllib.request.Request(self.url, json.dumps(payload).encode(), headers, method="POST")
        try:
            with urllib.request.urlopen(request, timeout=120) as response:
                data = json.loads(response.read())
        except urllib.error.HTTPError as e:
            sys.exit(f"live call failed: HTTP {e.code} from {self.url}\n{e.read().decode(errors='replace')[:800]}")
        except urllib.error.URLError as e:
            sys.exit(f"live call failed: cannot reach {self.url}: {e.reason}")
        message = data["choices"][0]["message"]
        content = message.get("content") or ""
        if not isinstance(content, str):  # some servers return a list of text chunks
            content = "".join(c.get("text", "") for c in content if isinstance(c, dict))
        tool_calls = []
        for tc in message.get("tool_calls") or []:
            arguments = tc["function"].get("arguments") or {}
            if isinstance(arguments, str):
                try:
                    arguments = json.loads(arguments or "{}")
                except json.JSONDecodeError:
                    arguments = {"_unparseable": arguments}
            tool_calls.append({"id": tc.get("id", ""), "name": tc["function"]["name"], "arguments": arguments})
        usage = data.get("usage") or {}
        return ModelResponse(content, tool_calls, usage.get("prompt_tokens", 0), usage.get("completion_tokens", 0))


def def_tokens(tool_defs: list[dict]) -> int:
    """Estimated size of the tool definitions, sent with every model call."""
    return tools.estimate_tokens(json.dumps(tool_defs))


# ----------------------------------------------------------------------------
# The harness: runs one tool call and turns failures into tool results
# ----------------------------------------------------------------------------
def run_tool(name: str, args: dict, defs_by_name: dict, errors: str) -> tuple[str, int, bool]:
    """Return (content for the model, its size in tokens, is_error)."""
    def fail(code: int, detail: str) -> tuple[str, int, bool]:
        text = f"Error {code}" if errors == "opaque" else detail
        return text, tools.estimate_tokens(text), True

    if name not in defs_by_name:
        return fail(404, f"unknown tool {name!r}. Tools: {', '.join(defs_by_name)}.")
    if errors == "actionable":
        verdict = tools.validate_args(name, args)
        if verdict and verdict.get("isError"):
            return verdict["content"], tools.estimate_tokens(verdict["content"]), True
    problems = tools.check_schema(defs_by_name[name], args)
    if problems:
        return fail(400, "Invalid arguments: " + "; ".join(problems) + ".")
    try:
        text, size = tools.TOOLS[name](**args)
    except tools.ToolError as e:
        return fail(e.code, e.message + ".")
    except TypeError as e:  # wrong argument names on a loose schema
        return fail(400, f"bad arguments: {e}.")
    return text, size, False


# ----------------------------------------------------------------------------
# One task, one run
# ----------------------------------------------------------------------------
@dataclass
class ToolStep:
    name: str
    arguments: dict
    result: str
    result_tokens: int
    is_error: bool
    selected_ok: bool = False   # right tool for the current gold step
    args_ok: bool = False       # and right arguments


@dataclass
class TaskRun:
    task: dict
    model_steps: list[tuple[ModelResponse, list[ToolStep]]] = field(default_factory=list)
    answer: dict | None = None
    stop_reason: str = ""
    success: bool = False

    @property
    def tool_steps(self) -> list[ToolStep]:
        return [s for _, steps in self.model_steps for s in steps]

    @property
    def total_tokens(self) -> int:
        return sum(r.input_tokens + r.output_tokens for r, _ in self.model_steps)


def normalise(value):
    if isinstance(value, str):
        v = value.strip()
        return int(v) if v.isdigit() else v.lower()
    return value


def grade(run: TaskRun) -> None:
    """Accuracy is computed against the gold calls, never read from the fixtures."""
    gold, pointer = run.task["gold_calls"], 0
    for step in run.tool_steps:
        want = gold[pointer] if pointer < len(gold) else None
        step.selected_ok = want is not None and step.name == want["tool"]
        step.args_ok = step.selected_ok and all(
            normalise(step.arguments.get(k)) == normalise(v) for k, v in want["args"].items())
        if step.selected_ok and not step.is_error:  # the call went through: next gold step
            pointer += 1
    expected, got = run.task["answer"], run.answer or {}
    value = got.get("value")
    run.success = (isinstance(value, (int, float)) and not isinstance(value, bool)
                   and abs(value - expected["value"]) <= max(0.05, 0.001 * abs(expected["value"]))
                   and str(got.get("unit", "")).strip().lower() == expected["unit"].lower())


def run_task(client, task: dict, tool_defs: list[dict], errors: str, max_steps: int) -> TaskRun:
    defs_by_name = {d["function"]["name"]: d for d in tool_defs}
    run = TaskRun(task)
    client.start(task["id"])
    messages = [{"role": "system", "content": SYSTEM_PROMPT, "_tokens": tools.estimate_tokens(SYSTEM_PROMPT)},
                {"role": "user", "content": task["question"], "_tokens": tools.estimate_tokens(task["question"])}]
    for turn in range(1, max_steps + 1):
        response = client.complete(messages, tool_defs)
        steps: list[ToolStep] = []
        run.model_steps.append((response, steps))
        if not response.tool_calls:
            try:
                run.answer = json.loads(response.content[response.content.find("{"):response.content.rfind("}") + 1])
            except ValueError:
                run.answer = None
            run.stop_reason = "answered"
            break
        if turn == max_steps:  # budget spent: do not run the pending call
            run.stop_reason = "stopped: max_steps"
            break
        messages.append({"role": "assistant", "content": response.content, "_tokens": response.output_tokens,
                         "tool_calls": [{"id": c["id"], "type": "function", "function": {
                             "name": c["name"], "arguments": json.dumps(c["arguments"])}}
                             for c in response.tool_calls]})
        for c in response.tool_calls:
            text, size, is_error = run_tool(c["name"], c["arguments"], defs_by_name, errors)
            steps.append(ToolStep(c["name"], c["arguments"], text, size, is_error))
            messages.append({"role": "tool", "tool_call_id": c["id"], "name": c["name"],
                             "content": text, "_tokens": size})
    grade(run)
    return run


# ----------------------------------------------------------------------------
# A run over all tasks, and its metrics
# ----------------------------------------------------------------------------
@dataclass
class Run:
    toolset: str
    schema: str
    errors: str            # as requested
    effective_errors: str  # opaque if the TODO is not written yet
    live: bool
    def_tokens: int
    tasks: list[TaskRun]

    @property
    def label(self) -> str:
        return f"{self.toolset}/{self.schema}/{self.errors}"

    def metrics(self) -> dict:
        steps = [s for t in self.tasks for s in t.tool_steps]
        selected = [s for s in steps if s.selected_ok]
        recovered = 0
        for t in self.tasks:
            ts = t.tool_steps
            recovered += sum(1 for a, b in zip(ts, ts[1:]) if a.is_error and b.args_ok and not b.is_error)
        return {"tasks": len(self.tasks), "tool_calls": len(steps),
                "selection": (len(selected), len(steps)),
                "args": (sum(s.args_ok for s in selected), len(selected)),
                "task_success": (sum(t.success for t in self.tasks), len(self.tasks)),
                "tool_errors": sum(s.is_error for s in steps), "recovered": recovered,
                "stopped_max_steps": sum(t.stop_reason == "stopped: max_steps" for t in self.tasks),
                "def_tokens": self.def_tokens,
                "total_tokens": sum(t.total_tokens for t in self.tasks)}


def execute(toolset: str, schema: str, errors: str, max_steps: int = DEFAULT_MAX_STEPS,
            client=None, task_ids: list[str] | None = None) -> Run:
    tool_defs = load_toolset(toolset, schema)
    effective = errors if errors == "opaque" or actionable_errors_ready() else "opaque"
    client = client or FakeClient(toolset, schema)
    tasks = [t for t in TASKS if task_ids is None or t["id"] in task_ids]
    return Run(toolset, schema, errors, effective, client.live, def_tokens(tool_defs),
               [run_task(client, t, tool_defs, effective, max_steps) for t in tasks])


# ----------------------------------------------------------------------------
# Printing
# ----------------------------------------------------------------------------
def pct(pair: tuple[int, int]) -> str:
    n, d = pair
    return f"{n}/{d} ({100 * n / d:.0f}%)" if d else "0/0"


def print_tasks(runs: list[Run]) -> None:
    width = max(18, *(len(r.label) for r in runs))
    print(f"\n{'task':<5}" + "".join(f"  {r.label:<{width}}" for r in runs) + "  question")
    for i, task in enumerate(TASKS):
        if i >= len(runs[0].tasks):
            break
        cells = []
        for r in runs:
            t = r.tasks[i]
            errs = sum(s.is_error for s in t.tool_steps)
            verdict = "pass" if t.success else ("STOP" if t.stop_reason.startswith("stopped") else "FAIL")
            cells.append(f"{verdict} {len(t.tool_steps)} call{'s' if len(t.tool_steps) != 1 else ''}"
                         + (f", {errs} err" if errs else ""))
        q = task["question"]
        print(f"{task['id']:<5}" + "".join(f"  {c:<{width}}" for c in cells) + f"  {q[:52] + '...' if len(q) > 55 else q}")


def print_trace(run: Run, task_id: str) -> None:
    t = next(t for t in run.tasks if t.task["id"] == task_id)
    print(f"\nTrace: {task_id} with {run.label}: {t.task['question']}")
    gold = ", ".join(f"{g['tool']}({', '.join(f'{k}={json.dumps(v)}' for k, v in g['args'].items())})"
                     for g in t.task["gold_calls"])
    print(f"gold calls: {gold}")
    print(f"gold answer: {json.dumps(t.task['answer'])}")
    for n, (response, steps) in enumerate(t.model_steps, 1):
        note = f"   [fixture note: {response.note}]" if response.note else ""
        if not response.tool_calls:
            print(f"{n:>2} model  in {response.input_tokens:>6,} tok  -> answer {response.content}{note}")
            continue
        for c in response.tool_calls:
            print(f"{n:>2} model  in {response.input_tokens:>6,} tok  -> {c['name']}({json.dumps(c['arguments'])}){note}")
        if not steps:
            print("   (not executed: max_steps reached)")
        for s in steps:
            tag = ("right tool, right args" if s.args_ok else "right tool, wrong args" if s.selected_ok
                   else "wrong tool for this step")
            shown = s.result if len(s.result) <= 150 else s.result[:147] + "..."
            print(f"   tool   {s.result_tokens:>6,} tok  {'ERROR ' if s.is_error else ''}{shown}")
            print(f"          graded: {tag}")
    print(f"outcome: {'pass' if t.success else 'fail'} ({t.stop_reason})")


def print_table(runs: list[Run]) -> None:
    kind = "measured" if runs[0].live else "simulated"
    ms = [r.metrics() for r in runs]
    rows = [
        ("toolset", lambda r, m: r.toolset), ("schema", lambda r, m: r.schema),
        ("errors", lambda r, m: r.errors + ("*" if r.effective_errors != r.errors else "")),
        ("tasks", lambda r, m: str(m["tasks"])), ("tool_calls", lambda r, m: str(m["tool_calls"])),
        ("tool_selection_acc", lambda r, m: pct(m["selection"])),
        ("arg_acc", lambda r, m: pct(m["args"])),
        ("task_success", lambda r, m: pct(m["task_success"])),
        ("tool_errors", lambda r, m: str(m["tool_errors"])), ("recovered", lambda r, m: str(m["recovered"])),
        ("stopped (max_steps)", lambda r, m: str(m["stopped_max_steps"])),
        ("def_tokens (per call)", lambda r, m: f"{m['def_tokens']:,}"),
        ("total_tokens", lambda r, m: f"{m['total_tokens']:,}"),
    ]
    width = max(16, *(len(text(r, m)) for _, text in rows for r, m in zip(runs, ms)))
    print(f"\nResults ({kind})")
    for label, text in rows:
        print(f"{label:<22}" + "".join(f"  {text(r, m):>{width}}" for r, m in zip(runs, ms)))
    print()
    if any(r.effective_errors != r.errors for r in runs):
        print("* --errors actionable fell back to opaque errors: validate_args() in tools.py is still a TODO.")
        print("  Write it, then run: uv run check.py")
    if runs[0].live:
        print("Live run: total_tokens is the usage reported by the endpoint. def_tokens is an estimate")
        print("(4 characters per token). Accuracy is graded against the same gold calls as offline.")
    else:
        print("Offline run: the model's turns are scripted fixtures and every token count is simulated")
        print("(4 characters per token, plus a design size of 2,500 tokens per whole report page).")
        print("Accuracy is computed from the calls against gold calls; none of it measures a real model.")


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
    p = argparse.ArgumentParser(description="Lab 05: vague vs precise tool definitions.")
    p.add_argument("--tools", default="vague", help="vague, precise, or both comma-separated (default vague)")
    p.add_argument("--schema", default="loose", help="loose, strict, or both (strict needs --tools precise)")
    p.add_argument("--errors", default="opaque", help="opaque, actionable, or both (actionable needs the TODO)")
    p.add_argument("--trace", metavar="TASK", help="print the step-by-step trace of one task, e.g. t14")
    p.add_argument("--max-steps", type=int, default=DEFAULT_MAX_STEPS, help="model calls allowed per task")
    p.add_argument("--live", action="store_true", help="call a real model instead of the fixtures")
    p.add_argument("--model", help=f"model identifier for --live (default {DEFAULT_MODEL})")
    p.add_argument("--base-url", help=f"OpenAI-compatible endpoint (default {DEFAULT_BASE_URL})")
    args = p.parse_args()

    choices = {"tools": ["vague", "precise"], "schema": ["loose", "strict"], "errors": ["opaque", "actionable"]}
    picked = {}
    for knob, allowed in choices.items():
        picked[knob] = [v.strip() for v in getattr(args, knob).split(",") if v.strip()]
        bad = [v for v in picked[knob] if v not in allowed]
        if bad or not picked[knob]:
            p.error(f"--{knob} takes {' or '.join(allowed)} (comma-separated for both), not {', '.join(bad)}")
    combos = [c for c in itertools.product(picked["tools"], picked["schema"], picked["errors"])
              if (c[0], c[1]) in TOOLSET_FILES]
    if not combos:
        p.error("the strict schema exists for the precise tools only: use --tools precise --schema strict")
    if args.trace and args.trace not in {t["id"] for t in TASKS}:
        p.error(f"--trace takes a task id, t01 to t{len(TASKS):02d}")
    if not 1 <= args.max_steps <= 20:
        p.error("--max-steps must be between 1 and 20")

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
    else:
        if args.model or args.base_url:
            p.error("--model and --base-url only apply with --live")
        missing = [c for c in combos if c not in OFFLINE_RUNS]
        if missing:
            p.error("no offline fixtures for " + ", ".join("/".join(c) for c in missing)
                    + ". Offline runs: vague/loose/opaque, precise/loose/opaque, precise/strict/opaque, "
                    "precise/strict/actionable (or use --live)")

    task_ids = [args.trace] if args.live and args.trace else None  # live: trace runs one task only
    runs = []
    for toolset, schema, errors in combos:
        start = time.perf_counter()
        runs.append(execute(toolset, schema, errors, args.max_steps,
                            make_client() if make_client else None, task_ids))
        if args.live:
            print(f"{runs[-1].label}: {time.perf_counter() - start:.1f} s wall clock", file=sys.stderr)
    if args.trace:
        for run in runs:
            print_trace(run, args.trace)
    else:
        print_tasks(runs)
    print_table(runs)


if __name__ == "__main__":
    main()
