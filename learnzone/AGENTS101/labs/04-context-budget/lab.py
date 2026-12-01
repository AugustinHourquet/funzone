# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""AGENTS101 lab 04: a toy harness with a context budget.

    uv run lab.py                                                  # 128,000-token budget, no compaction
    uv run lab.py --budget 128000,32000                            # experiment 1
    uv run lab.py --budget 32000 --compaction off,on               # experiment 2 (needs the TODO)
    uv run lab.py --budget 32000 --compaction on --notes off,on    # experiment 3
    uv run lab.py --budget 32000 --compaction on --live            # real model calls

Offline by default: a fake model client follows a fixed script (read sections 1 to 20,
then answer) and computes its final answer only from what is left in its context window.
Every token count and latency is a design value, not a measurement.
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

# ----------------------------------------------------------------------------
# Knobs
# ----------------------------------------------------------------------------
DEFAULT_BUDGET = 128_000  # tokens the harness allows per call (--budget), input + output reserve
COMPACT_AT = 0.8          # compaction triggers above this share of the budget (design value)
KEEP_RAW = 2              # compaction keeps the last N steps raw (design value)
NOTES_CAP_TOKENS = 1_000  # notes.json size cap (design value)
MAX_MODEL_CALLS = 30      # max_steps: agent calls allowed per run (summaries not counted)

# Mistral Large 4 list prices, as recorded from
# https://docs.mistral.ai/inference/pricing on 2026-11-12 (shown with "$"; the page
# has a USD/EUR toggle, so confirm the currency by eye). Prices change.
PRICE_INPUT_USD_PER_MTOK = 0.7
PRICE_OUTPUT_USD_PER_MTOK = 2.1

# TODO(source): endpoint not in the lesson brief; confirm it in the Mistral API
# docs before a --live run. Override with --base-url (e.g. a local vLLM server).
DEFAULT_BASE_URL = "https://api.mistral.ai/v1"
DEFAULT_MODEL = "mistral-small-latest"  # Mistral Small; the cost constants above describe Large 4

FIXTURES = Path(__file__).parent / "fixtures"
REPORT = json.loads((FIXTURES / "report.json").read_text())
SECTIONS = {s["id"]: s for s in REPORT["sections"]}
EXPECTED = {k: v for k, v in json.loads((FIXTURES / "expected.json").read_text()).items() if not k.startswith("_")}
SIZES = json.loads((FIXTURES / "model.json").read_text())
FIXED_TOKENS = sum(SIZES["fixed_slots"].values())   # 5,000
OUTPUT_RESERVE = SIZES["output_reserve"]            # 2,000
KPIS = list(EXPECTED)
UNITS_MARK, RESTATED_MARK = "EUR thousands", "798,100"  # how the thread facts read in any text

SYSTEM_PROMPT = ("You extract KPIs from an annual report. Read sections with read_section, one per call, "
                 "from 1 to 20. Keep track of units and of restated comparatives.")
TASK_PROMPT = ("Extract these 12 KPIs: " + ", ".join(KPIS) + ". Reply at the end with only a JSON object with "
               "exactly those keys. Monetary values in EUR (not thousands), percentages as numbers "
               "(5.5 means 5.5%), null when not found. revenue_growth_pct compares 2026 revenue with 2025.")
SUMMARIZER_PROMPT = ("Summarise the conversation below for the agent that will continue it. "
                     "Keep units and the KPI values found so far. Be brief.")


def _spec(name: str, description: str, properties: dict, required: list[str]) -> dict:
    return {"type": "function", "function": {
        "name": name, "description": description,
        "parameters": {"type": "object", "properties": properties, "required": required}}}


READ_SECTION = _spec("read_section", "Return one section of the annual report, by number (1 to 20).",
                     {"section": {"type": "integer"}}, ["section"])
WRITE_NOTE = _spec("write_note", "Save a fact to notes.json. The harness re-injects notes.json on every call, "
                   "so notes survive compaction. Capped size: keep notes short.",
                   {"key": {"type": "string"}, "value": {"type": "string"}}, ["key", "value"])


# ----------------------------------------------------------------------------
# Model clients: fake (scripted) and live (chat completions over urllib)
# ----------------------------------------------------------------------------
@dataclass
class ModelResponse:
    content: str
    tool_calls: list[dict]            # [{"id", "name", "arguments"}]
    input_tokens: int
    output_tokens: int
    latency_ms: float
    facts: list[dict] = field(default_factory=list)  # fake summaries only: the facts they keep


def visible_facts(messages: list[dict]) -> list[dict]:
    return [f for m in messages for f in m.get("_facts", [])]


def sim_latency(output_tokens: int) -> float:
    lat = SIZES["latency"]
    return lat["model_base_ms"] + lat["model_per_output_token_ms"] * output_tokens


class FakeClient:
    """Scripted by call index. Reads its context only for the final answer and for summaries."""
    live = False

    def __init__(self):
        self.index = 0

    def complete(self, messages: list[dict], tools: list[dict]) -> ModelResponse:
        k, self.index = self.index, self.index + 1
        input_tokens = sum(m["_tokens"] for m in messages)
        if k < len(SECTIONS):
            calls = [{"id": f"call{k:05d}", "name": "read_section", "arguments": {"section": k + 1}}]
            note = SECTIONS.get(k, {}).get("note")  # the section read on the previous call
            if note and any(t["function"]["name"] == "write_note" for t in tools):
                calls.append({"id": f"note{k:05d}", "name": "write_note", "arguments": dict(note)})
            out = SIZES["step_output_tokens"]
            return ModelResponse("", calls, input_tokens, out, sim_latency(out))
        out = SIZES["final_output_tokens"]
        answer = self.answer_from(visible_facts(messages))
        return ModelResponse(json.dumps(answer), [], input_tokens, out, sim_latency(out))

    @staticmethod
    def answer_from(facts: list[dict]) -> dict:
        """What a careful reader concludes from these facts, and nothing else."""
        scale = 1000 if any(f["kind"] == "units" for f in facts) else 1  # without units, numbers stay as printed
        answer = dict.fromkeys(KPIS)
        for f in facts:
            if f["kind"] == "kpi":
                answer[f["key"]] = f["raw"] * scale if f["scaled"] else f["raw"]
        prior = next((f["raw"] for f in facts if f["kind"] == "comparative"), None)
        prior = next((f["to"] for f in facts if f["kind"] == "restatement"), prior)
        if answer["revenue_eur"] is not None and prior:
            answer["revenue_growth_pct"] = round((answer["revenue_eur"] / scale / prior - 1) * 100, 2)
        return answer

    def summarize(self, messages: list[dict]) -> ModelResponse:
        policy = SIZES["summary_policy"]
        kept = [f for f in visible_facts(messages) if f["kind"] in policy["keep"]]
        parts = ["Units: amounts in EUR thousands."] if any(f["kind"] == "units" for f in kept) else []
        table = {f["key"]: f["raw"] for f in kept if f["kind"] == "kpi"}
        prior = next((f["raw"] for f in kept if f["kind"] == "comparative"), None)
        if table:
            parts.append("KPI table so far (as printed): " + "; ".join(
                f"{key} {v:,}" + (f" (2025: {prior:,})" if key == "revenue_eur" and prior else "")
                for key, v in table.items()) + ".")
        parts.append("Sections read so far are done; continue with the next one.")
        out = SIZES["summary_tokens"]
        return ModelResponse(" ".join(parts), [], sum(m["_tokens"] for m in messages), out,
                             sim_latency(out), kept)


class LiveClient:
    """OpenAI-compatible /chat/completions client. Standard library only."""
    live = True

    def __init__(self, base_url: str, model: str, api_key: str | None):
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.model = model
        self.api_key = api_key

    def complete(self, messages: list[dict], tools: list[dict] | None = None) -> ModelResponse:
        clean = [{k: v for k, v in m.items() if not k.startswith("_")} for m in messages]
        payload: dict = {"model": self.model, "messages": clean, "temperature": 0}
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"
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

    def summarize(self, messages: list[dict]) -> ModelResponse:
        transcript = "\n".join(f"[{m['role']}] {m.get('content') or json.dumps(m.get('tool_calls', ''))}"
                               for m in messages)
        return self.complete([{"role": "system", "content": SUMMARIZER_PROMPT},
                              {"role": "user", "content": transcript}])


# ----------------------------------------------------------------------------
# The run record
# ----------------------------------------------------------------------------
@dataclass
class Run:
    budget: int
    compaction: bool
    notes: bool
    live: bool
    trace: list[str] = field(default_factory=list)
    model_calls: int = 0
    compactions: int = 0
    turns_dropped: int = 0
    peak_context: int = 0      # largest input (prompt) of any model call, design tokens
    max_used: int = 0          # largest prompt + output reserve, design tokens
    input_tokens: int = 0
    output_tokens: int = 0
    latency_ms: float = 0.0
    answer: dict | None = None
    stop_reason: str = ""
    final_context: str = ""
    last_summary: str = ""
    notes_file: dict = field(default_factory=dict)
    status: dict = field(default_factory=dict)
    fields_correct: int = 0
    facts_lost: str = ""

    def record(self, r: ModelResponse, prompt_tokens: int) -> None:
        self.model_calls += 1
        self.input_tokens += r.input_tokens
        self.output_tokens += r.output_tokens
        self.latency_ms += r.latency_ms
        self.peak_context = max(self.peak_context, prompt_tokens)

    @property
    def cost_usd(self) -> float:
        return (self.input_tokens * PRICE_INPUT_USD_PER_MTOK + self.output_tokens * PRICE_OUTPUT_USD_PER_MTOK) / 1e6


# ----------------------------------------------------------------------------
# The toy harness: fixed slots + notes + history, a budget, compaction, notes
# ----------------------------------------------------------------------------
@dataclass
class Turn:
    """One step (model output + its tool results) or one summary. Dropped or compacted as a unit."""
    label: str
    messages: list[dict]
    steps: tuple[int, int]   # first and last step this turn covers

    @property
    def tokens(self) -> int:
        return sum(m["_tokens"] for m in self.messages)


class BudgetError(Exception):
    pass


class Harness:
    def __init__(self, budget: int, compaction: bool, notes: bool):
        self.budget, self.compaction, self.use_notes = budget, compaction, notes
        self.history: list[Turn] = []
        self.notes: dict[str, str] = {}
        self.fixed = [{"role": "system", "content": SYSTEM_PROMPT, "_tokens": FIXED_TOKENS - SIZES["fixed_slots"]["task"]},
                      {"role": "user", "content": TASK_PROMPT, "_tokens": SIZES["fixed_slots"]["task"]}]

    def tools(self) -> list[dict]:
        return [READ_SECTION, WRITE_NOTE] if self.use_notes else [READ_SECTION]

    # -- sizes ---------------------------------------------------------------
    def notes_tokens(self) -> int:
        return len(self.notes) * SIZES["note_entry_tokens"]

    def prompt_tokens(self) -> int:
        return FIXED_TOKENS + self.notes_tokens() + sum(t.tokens for t in self.history)

    def used(self) -> int:
        return self.prompt_tokens() + OUTPUT_RESERVE

    # -- assembly ------------------------------------------------------------
    def messages(self) -> list[dict]:
        msgs = list(self.fixed)
        if self.notes:
            facts = [f for key in self.notes for f in NOTE_FACTS.get(key, [])]
            msgs.append({"role": "user", "content": "notes.json (re-injected by the harness every call):\n"
                         + json.dumps(self.notes, indent=1), "_tokens": self.notes_tokens(), "_facts": facts})
        return msgs + [m for t in self.history for m in t.messages]

    def summarize(self, client, old: list[Turn], run: Run) -> Turn:
        """One extra model call: turns `old` into a single summary turn."""
        msgs = [{"role": "system", "content": SUMMARIZER_PROMPT, "_tokens": SIZES["summarizer_prompt_tokens"]}]
        msgs += [m for t in old for m in t.messages]
        r = client.summarize(msgs)
        run.record(r, sum(m["_tokens"] for m in msgs))
        first, last = old[0].steps[0], old[-1].steps[1]
        run.last_summary = r.content
        run.trace.append(f"{'':>4}  {'summary':<8} {sum(m['_tokens'] for m in msgs):>8,}  {'':>5}  "
                         f"compacted steps {first}-{last} into {SIZES['summary_tokens']:,} tokens")
        text = f"Summary of steps {first}-{last} (written at compaction): {r.content}"
        return Turn(f"summary of steps {first}-{last}",
                    [{"role": "user", "content": text, "_tokens": SIZES["summary_tokens"], "_facts": r.facts}],
                    (first, last))

    def maybe_compact(self, client, run: Run) -> None:
        """Compaction hook, called before every model call when --compaction on."""
        # TODO (the only one, 10 lines or fewer): the compaction hook.
        # If self.used() is above COMPACT_AT * self.budget and the history has more
        # than KEEP_RAW turns: summarise every turn except the last KEEP_RAW with
        # self.summarize(client, old_turns, run), set self.history to
        # [summary] + the last KEEP_RAW turns, and add 1 to run.compactions.
        # Until you write this, compaction-on runs fall back to the sliding window
        # in assemble(), so the lab still runs. Confirm: uv run check.py
        return

    def assemble(self, client, run: Run) -> list[dict]:
        if self.compaction:
            self.maybe_compact(client, run)
        while self.used() > self.budget and self.history:  # sliding window: drop the oldest turn
            gone = self.history.pop(0)
            run.turns_dropped += 1
            run.trace.append(f"{'':>4}  {'dropped':<8} {'':>8}  {'':>5}  {gone.label} left the window")
        if self.used() > self.budget:
            raise BudgetError(f"fixed slots, notes and output reserve ({self.used():,}) exceed the budget")
        run.max_used = max(run.max_used, self.used())
        return self.messages()

    # -- tools ---------------------------------------------------------------
    def run_tool(self, call: dict) -> dict:
        name, args = call["name"], call["arguments"]
        msg = {"role": "tool", "tool_call_id": call["id"], "name": name}
        if name == "read_section" and int(args.get("section", 0)) in SECTIONS:
            s = SECTIONS[int(args["section"])]
            return msg | {"content": f"Section {s['id']}: {s['title']}. {s['text']}",
                          "_tokens": s["tokens"], "_facts": s["facts"]}
        if name == "write_note" and self.use_notes:
            if len(self.notes) * SIZES["note_entry_tokens"] + SIZES["note_entry_tokens"] > NOTES_CAP_TOKENS \
                    and args.get("key") not in self.notes:
                text = f"ERROR notes.json is full ({NOTES_CAP_TOKENS:,} tokens)"
            else:
                self.notes[str(args.get("key"))] = str(args.get("value"))
                text = "saved"
            return msg | {"content": text, "_tokens": SIZES["write_note_result_tokens"]}
        return msg | {"content": f"ERROR unknown tool or argument: {name}({json.dumps(args)})", "_tokens": 20}


NOTE_FACTS = {s["note"]["key"]: s["facts"] for s in SECTIONS.values() if "note" in s}


def execute(budget: int, compaction: bool, notes: bool, client=None) -> Run:
    client = client or FakeClient()
    run = Run(budget, compaction, notes, client.live)
    h = Harness(budget, compaction, notes)
    step = 0
    try:
        while run.model_calls - run.compactions < MAX_MODEL_CALLS:
            msgs = h.assemble(client, run)
            r = client.complete(msgs, h.tools())
            run.record(r, h.prompt_tokens())
            pct = 100 * h.used() / budget
            if not r.tool_calls:
                run.trace.append(f"{step + 1:>4}  {'model':<8} {h.prompt_tokens():>8,}  {pct:>4.0f}%  final answer")
                run.final_context = "\n".join(str(m.get("content") or "") for m in msgs)
                run.answer = parse_json(r.content)
                run.stop_reason = "answered"
                break
            step += 1
            what = ", ".join(f"{c['name']}({', '.join(f'{v}' for v in c['arguments'].values())})"
                             if c["name"] == "read_section" else f"{c['name']}({c['arguments'].get('key')})"
                             for c in r.tool_calls)
            run.trace.append(f"{step:>4}  {'model':<8} {h.prompt_tokens():>8,}  {pct:>4.0f}%  -> {what}")
            assistant = {"role": "assistant", "content": r.content, "_tokens": SIZES["step_output_tokens"],
                         "tool_calls": [{"id": c["id"], "type": "function", "function": {
                             "name": c["name"], "arguments": json.dumps(c["arguments"])}} for c in r.tool_calls]}
            results = [h.run_tool(c) for c in r.tool_calls]
            run.latency_ms += 0 if client.live else SIZES["latency"]["tool_ms"] * len(results)
            h.history.append(Turn(f"step {step}", [assistant, *results], (step, step)))
        else:
            run.stop_reason = "stopped: max_steps"
    except BudgetError as e:
        run.stop_reason = f"error: {e}"
    run.notes_file = dict(h.notes)
    grade(run)
    return run


def parse_json(text: str) -> dict:
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end < start:
        return {}
    try:
        return json.loads(text[start:end + 1])
    except json.JSONDecodeError:
        return {}


# ----------------------------------------------------------------------------
# Grade and print
# ----------------------------------------------------------------------------
def grade(run: Run) -> None:
    answer = run.answer or {}
    for key, want in EXPECTED.items():
        got = answer.get(key)
        if not isinstance(got, (int, float)) or isinstance(got, bool):
            run.status[key] = "null"
        elif abs(got - want) <= 0.005 * abs(want) + 0.01:
            run.status[key] = "ok"
            run.fields_correct += 1
        elif abs(got * 1000 - want) <= 0.005 * abs(want):
            run.status[key] = "x1000 off"
        else:
            run.status[key] = "wrong"
    lost = [] if UNITS_MARK in run.final_context else ["units"]
    lost += [] if RESTATED_MARK in run.final_context else ["restatement"]
    nulls = sum(s == "null" for s in run.status.values())
    lost += [f"{nulls} KPIs null"] if nulls else []
    run.facts_lost = ", ".join(lost) or "none"


def onoff(flag: bool) -> str:
    return "on" if flag else "off"


def print_trace(run: Run) -> None:
    print(f"\nTrace: budget {run.budget:,}, compaction {onoff(run.compaction)}, notes {onoff(run.notes)}")
    print(f"{'step':>4}  {'kind':<8} {'prompt':>8}  {'used':>5}  action")
    for line in run.trace:
        print(line)
    if run.stop_reason != "answered":
        print(f"stopped: {run.stop_reason}")


def kpi_text(key: str, value) -> str:
    if value is None:
        return "null"
    return f"{value:,.2f}" if isinstance(value, float) and not float(value).is_integer() else f"{value:,.0f}"


def print_table(runs: list[Run]) -> None:
    kind = "measured" if runs[0].live else "simulated"
    rows = [
        ("budget", lambda r: f"{r.budget:,}"),
        ("compaction", lambda r: onoff(r.compaction)),
        ("notes", lambda r: onoff(r.notes)),
        ("model_calls", lambda r: f"{r.model_calls}"),
        ("compactions", lambda r: f"{r.compactions}"),
        ("turns_dropped", lambda r: f"{r.turns_dropped}"),
        ("peak_context", lambda r: f"{r.peak_context:,}"),
        ("total_input_tokens", lambda r: f"{r.input_tokens:,}"),
        ("total_output_tokens", lambda r: f"{r.output_tokens:,}"),
        ("cost_usd", lambda r: f"{r.cost_usd:.4f}"),
        (f"latency_ms ({kind})", lambda r: f"{r.latency_ms:,.0f}"),
        ("fields_correct", lambda r: f"{r.fields_correct}/{len(KPIS)}"),
        ("facts_lost", lambda r: r.facts_lost),
    ]
    width = max(12, *(len(text(r)) for _, text in rows for r in runs))
    print()
    for label, text in rows:
        print(f"{label:<24}  " + "  ".join(f"{text(r):>{width}}" for r in runs))

    print(f"\n{'KPI':<24}  {'expected':>14}  " + "  ".join(f"{'run ' + str(i + 1):>{max(width, 22)}}"
                                                       for i in range(len(runs))))
    for key, want in EXPECTED.items():
        cells = ["null" if r.status[key] == "null" else
                 f"{kpi_text(key, (r.answer or {}).get(key))} {r.status[key]}" for r in runs]
        print(f"{key:<24}  {kpi_text(key, want):>14}  " + "  ".join(f"{c:>{max(width, 22)}}" for c in cells))

    for i, r in enumerate(runs, 1):
        if r.compaction and r.last_summary:
            print(f"\nrun {i}: last compaction summary (what survived):\n  {r.last_summary}")
        if r.notes and r.notes_file:
            print(f"\nrun {i}: notes.json at the end:\n  " + json.dumps(r.notes_file, indent=1).replace("\n", "\n  "))
        if r.compaction and r.compactions == 0 and r.turns_dropped:
            print(f"\nrun {i}: note: compaction is on but nothing was compacted. The TODO in "
                  "Harness.maybe_compact() is not implemented yet, so the harness fell back to the sliding window.")
    print()
    if runs[0].live:
        print("Live run: token and latency columns are what the endpoint reported and wall-clock time.")
        print("The budget logic (peak_context, drops, compaction trigger) still counts the fixture's design sizes.")
    else:
        print("Offline run, all numbers simulated. Token counts are fixture design values, latency is")
        print("simulated (400 ms + 20 ms per output token per model call, 10 ms per tool call). Neither is")
        print("a measurement of a real model.")
    print(f"Cost = tokens x Mistral Large 4 list price ({PRICE_INPUT_USD_PER_MTOK} per 1M input, "
          f"{PRICE_OUTPUT_USD_PER_MTOK} per 1M output tokens,")
    print("recorded 2026-11-12 from docs.mistral.ai/inference/pricing; shown as $, currency toggle unconfirmed). Prices change.")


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
    p = argparse.ArgumentParser(description="Lab 04: a toy harness with a context budget.")
    p.add_argument("--budget", default=str(DEFAULT_BUDGET),
                   help="tokens per call, input + output reserve; comma list to compare, e.g. 128000,32000")
    p.add_argument("--compaction", default="off", help="off, on, or off,on (on needs the TODO)")
    p.add_argument("--notes", default="off", help="off, on, or off,on: give the agent a write_note tool")
    p.add_argument("--trace", action="store_true", help="print the call trace even when comparing runs")
    p.add_argument("--live", action="store_true", help="call a real model instead of the fake client")
    p.add_argument("--model", help=f"model identifier for --live (default {DEFAULT_MODEL})")
    p.add_argument("--base-url", help=f"OpenAI-compatible endpoint (default {DEFAULT_BASE_URL})")
    args = p.parse_args()

    def toggles(text: str, name: str) -> list[bool]:
        values = [v.strip() for v in text.split(",")]
        if any(v not in ("on", "off") for v in values):
            p.error(f"--{name} takes on, off, or a comma list of them")
        return [v == "on" for v in values]

    try:
        budgets = [int(b.replace("_", "")) for b in args.budget.split(",")]
    except ValueError:
        p.error("--budget takes integers, e.g. 32000 or 128000,32000")
    configs = list(itertools.product(budgets, toggles(args.compaction, "compaction"), toggles(args.notes, "notes")))
    if len(configs) > 4:
        p.error("compare at most 4 runs at once")
    if min(budgets) <= FIXED_TOKENS + OUTPUT_RESERVE:
        p.error(f"--budget must exceed the fixed slots plus output reserve ({FIXED_TOKENS + OUTPUT_RESERVE:,})")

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

    runs = [execute(b, c, n, make_client() if make_client else None) for b, c, n in configs]
    if len(runs) == 1 or args.trace:
        for run in runs:
            print_trace(run)
    print_table(runs)


if __name__ == "__main__":
    main()
