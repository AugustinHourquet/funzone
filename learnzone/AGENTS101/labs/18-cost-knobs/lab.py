# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""AGENTS101 lab 18: three cost knobs on one extraction task. Watch cost per task.

    uv run lab.py                                                  # baseline: Large 4, no cache, verbose
    uv run lab.py --cache off,on                                   # experiment 1
    uv run lab.py --cache on --cap 1200,600                        # experiment 2
    uv run lab.py --cache on --cap 1200 --route on --escalate off,on   # experiment 3 (needs the TODO)
    uv run lab.py --live                                           # real calls, results will differ

Offline by default: a fake model client replays fixtures/model_calls.json. Every token
count, cache hit, truncation and latency in those fixtures is a design value, not a
measurement. A comma list on any knob runs every combination, one table row each.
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
import uuid
from dataclasses import dataclass, field
from pathlib import Path

import router

# ----------------------------------------------------------------------------
# Knobs and prices
# ----------------------------------------------------------------------------
@dataclass(frozen=True)
class Price:
    name: str
    input: float    # USD per 1M input tokens
    cached: float   # USD per 1M cached input tokens
    output: float   # USD per 1M output tokens


# Mistral list prices, USD per 1M tokens, recorded 2026-11-12 from
# https://docs.mistral.ai/inference/pricing (see .work/sources/mistral-wisdom.md, Pricing notes).
# The page has a USD/EUR toggle: currency to confirm by eye. Prices change: re-check before reuse.
PRICES = {
    "large": Price("Mistral Large 4", 0.7, 0.07, 2.1),
    "small": Price("Mistral Small 4", 0.15, 0.015, 0.6),
}
PRICE_NOTE = "Mistral list price, read 2026-11-12; currency to confirm"

# TODO(source): endpoint not in the lesson brief; confirm it in the Mistral API
# docs before a --live run. Override with --base-url (e.g. a local vLLM server).
DEFAULT_BASE_URL = "https://api.mistral.ai/v1"
DEFAULT_MODEL = "mistral-small-latest"  # Mistral Small; default for both tiers in --live
PROMPT_CACHE_KEY = "agents101-lab18-extract-v1"  # sent with --cache on, to the Mistral endpoint only

FIXTURES = Path(__file__).parent / "fixtures"


@dataclass(frozen=True)
class Config:
    cache: bool = False
    cap: int = 0          # 0 = off: verbose prompt, no max_tokens. N > 0: JSON-only prompt, max_tokens = N
    route: bool = False
    escalate: bool = False

    @property
    def variant(self) -> str:
        return "json" if self.cap > 0 else "verbose"


KNOWN_RUNS = {  # the rows of the lesson's table
    Config(False, 0, False, False): "R0", Config(True, 0, False, False): "R1",
    Config(True, 1200, False, False): "R2", Config(True, 600, False, False): "R2b",
    Config(True, 1200, True, False): "R3", Config(True, 1200, True, True): "R3b",
}
BASELINE = Config()


def load_sections() -> list[dict]:
    return json.loads((FIXTURES / "sections.json").read_text())["sections"]


# ----------------------------------------------------------------------------
# Prompts (used by --live; the fake client only needs the variant)
# ----------------------------------------------------------------------------
_RULES = ("You extract fields from one section of a company annual report. Reply with one JSON object "
          'whose key "fields" maps each requested field name to its value. Numbers are plain JSON numbers '
          "in the units of the section (EUR millions unless the field name says otherwise); amounts shown "
          "in parentheses are negative. Audit opinions are one of: unqualified, qualified, adverse, "
          "disclaimer. Dates are YYYY-MM-DD. Booleans are true or false.\n\n"
          'Example. Section: "Revenue 10.0 / Cost of sales (6.0)". Fields: revenue (number), '
          'cost_of_sales (number).\n')
SYSTEM_PROMPTS = {
    "verbose": _RULES + ('Reply: {"fields": {"revenue": 10.0, "cost_of_sales": 6.0}, "explanations": '
                         '{"revenue": "...", "cost_of_sales": "..."}}\n\nFor every field, also give under '
                         '"explanations" a short paragraph saying where you found it and how you read it.'),
    "json": _RULES + ('Reply: {"fields": {"revenue": 10.0, "cost_of_sales": 6.0}}\n\n'
                      "Reply with the JSON object only. No explanations, no other keys, no prose."),
}


def user_prompt(section: dict) -> str:
    wanted = ", ".join(f"{name} ({kind})" for name, (kind, _) in section["fields"].items())
    return f"Section: {section['title']}\n\n{section['text']}\n\nFields: {wanted}"


# ----------------------------------------------------------------------------
# Model clients: fake (fixtures) and live (chat completions over urllib)
# ----------------------------------------------------------------------------
@dataclass
class Response:
    content: str
    input_tokens: int
    cached_tokens: int
    output_tokens: int
    truncated: bool
    latency_s: float


class FakeClient:
    """Replays fixtures keyed by (model tier, prompt variant, section). Deterministic."""
    live = False

    def __init__(self):
        data = json.loads((FIXTURES / "model_calls.json").read_text())
        self.design = data["_design"]
        self.calls = data

    def complete(self, tier: str, variant: str, section: dict, max_tokens: int, cache: bool) -> Response:
        rec = self.calls[f"{tier}/{variant}/{section['id']}"]
        d = self.design
        prefix, text = d["prefix_tokens"], d["section_tokens"]
        cached = round(prefix * d["cache_hit_share"]) if cache else 0
        out, content, truncated = rec["output_tokens"], rec["content"], False
        if max_tokens and out > max_tokens:  # hard cap: generation stops mid-JSON
            content = content[: len(content) * max_tokens // out]
            out, truncated = max_tokens, True
        lat = d["latency_s"][tier]
        latency = (lat["ttft_cached"] if cached else lat["ttft"]) + out * lat["tpot"]
        return Response(content, prefix + text, cached, out, truncated, latency)


class LiveClient:
    """OpenAI-compatible /chat/completions client. Standard library only."""
    live = True

    def __init__(self, base_url: str, models: dict[str, str], api_key: str | None, send_cache_key: bool):
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.models = models
        self.api_key = api_key
        self.send_cache_key = send_cache_key

    def complete(self, tier: str, variant: str, section: dict, max_tokens: int, cache: bool) -> Response:
        system = SYSTEM_PROMPTS[variant]
        if not cache:  # a unique first line breaks the shared prefix, so nothing can hit the cache
            system = f"Request {uuid.uuid4()}.\n" + system
        payload: dict = {"model": self.models[tier], "temperature": 0,
                         "response_format": {"type": "json_object"},
                         "messages": [{"role": "system", "content": system},
                                      {"role": "user", "content": user_prompt(section)}]}
        if max_tokens:
            payload["max_tokens"] = max_tokens
        if cache and self.send_cache_key:
            payload["prompt_cache_key"] = PROMPT_CACHE_KEY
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
        latency = time.perf_counter() - start
        content = data["choices"][0]["message"].get("content") or ""
        if not isinstance(content, str):  # some servers return a list of text chunks
            content = "".join(c.get("text", "") for c in content if isinstance(c, dict))
        usage = data.get("usage") or {}
        out = usage.get("completion_tokens", 0)
        cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0
        # No finish_reason value is relied on: a reply that used the whole cap counts as truncated.
        truncated = bool(max_tokens) and out >= max_tokens
        return Response(content, usage.get("prompt_tokens", 0), cached, out, truncated, latency)


# ----------------------------------------------------------------------------
# Validation and grading
# ----------------------------------------------------------------------------
def parse_fields(content: str) -> dict | None:
    start, end = content.find("{"), content.rfind("}")
    if start < 0 or end < start:
        return None
    try:
        obj = json.loads(content[start:end + 1])
    except json.JSONDecodeError:
        return None
    fields = obj.get("fields") if isinstance(obj, dict) else None
    return fields if isinstance(fields, dict) else None


def _type_ok(kind: str, value) -> bool:
    if kind == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    return isinstance(value, {"string": str, "boolean": bool}[kind])


def validate(result: Response, section: dict) -> bool:
    """Schema check: parseable JSON, exactly the requested fields, each of the right type."""
    fields = parse_fields(result.content)
    schema = section["fields"]
    return (fields is not None and set(fields) == set(schema)
            and all(_type_ok(kind, fields[name]) for name, (kind, _) in schema.items()))


def _same(kind: str, got, want) -> bool:
    if kind == "number":
        return abs(got - want) <= max(0.005, 0.001 * abs(want))
    if kind == "string":
        return got.strip().casefold() == want.strip().casefold()
    return got == want


def fields_correct(result: Response, section: dict) -> int:
    """An invalid reply scores 0: its fields cannot be loaded."""
    if not validate(result, section):
        return 0
    fields = parse_fields(result.content)
    return sum(_same(kind, fields[name], want) for name, (kind, want) in section["fields"].items())


# ----------------------------------------------------------------------------
# One run = one report = 10 sections, sequential
# ----------------------------------------------------------------------------
def call_cost(tier: str, input_tokens: int, cached: int, output: int) -> float:
    p = PRICES[tier]
    return (cached * p.cached + (input_tokens - cached) * p.input + output * p.output) / 1_000_000


@dataclass
class Call:
    section: str
    tier: str
    input_tokens: int
    cached_tokens: int
    output_tokens: int
    truncated: bool
    valid: bool
    latency_s: float
    cost_usd: float


@dataclass
class Run:
    cfg: Config
    live: bool
    calls: list[Call] = field(default_factory=list)
    escalations: int = 0
    fields_correct: int = 0
    fields_total: int = 0
    warned: bool = False   # "escalation not implemented" printed once

    def total(self, attr: str):
        return sum(getattr(c, attr) for c in self.calls)

    @property
    def label(self) -> str:
        return KNOWN_RUNS.get(self.cfg, "custom")


def execute(cfg: Config, client=None) -> Run:
    client = client or FakeClient()
    run = Run(cfg, client.live)

    def call(tier: str, section: dict) -> Response:
        r = client.complete(tier, cfg.variant, section, cfg.cap, cfg.cache)
        run.calls.append(Call(section["id"], tier, r.input_tokens, r.cached_tokens, r.output_tokens,
                              r.truncated, validate(r, section), r.latency_s,
                              call_cost(tier, r.input_tokens, r.cached_tokens, r.output_tokens)))
        return r

    for section in load_sections():
        result = router.run_section(section, cfg, call, validate, run)
        run.fields_correct += fields_correct(result, section)
        run.fields_total += len(section["fields"])
    return run


# ----------------------------------------------------------------------------
# Print
# ----------------------------------------------------------------------------
def _n(x: float) -> str:
    """Format a number with separators and no trailing zeros: 5400.0 -> 5,400; 0.07 -> 0.07."""
    text = f"{x:,.4f}".rstrip("0").rstrip(".")
    return text if text != "-0" else "0"


def maths_line(run: Run, c: Call) -> str:
    p = PRICES[c.tier]
    fresh = c.input_tokens - c.cached_tokens
    a, b, o = c.cached_tokens * p.cached, fresh * p.input, c.output_tokens * p.output
    return (f"  {run.label:<6} {c.tier:<5} {c.section}: ({_n(c.cached_tokens)} x {_n(p.cached)} + {_n(fresh)} x "
            f"{_n(p.input)} + {_n(c.output_tokens)} x {_n(p.output)}) / 1e6 = ({_n(a)} + {_n(b)} + {_n(o)}) / 1e6"
            f" = ${c.cost_usd:.6f}")


def print_table(runs: list[Run], baseline_cost: float | None) -> None:
    kind = "measured" if runs[0].live else "simulated"
    headers = ["run", "cache", "cap", "route", "escalate", "calls", "input_tok", "cached_tok", "output_tok",
               "truncated", "escalations", "fields_correct", "cost_usd_per_task", "vs_baseline",
               f"latency_s ({kind})"]
    rows = []
    for r in runs:
        cost = r.total("cost_usd")
        if baseline_cost is None:
            vs = "n/a"
        elif r.cfg == BASELINE:
            vs = "-"
        else:
            vs = f"{(cost / baseline_cost - 1) * 100:+.1f}%"
        rows.append([r.label, "on" if r.cfg.cache else "off", str(r.cfg.cap), "on" if r.cfg.route else "off",
                     "on" if r.cfg.escalate else "off", str(len(r.calls)), f"{r.total('input_tokens'):,}",
                     f"{r.total('cached_tokens'):,}", f"{r.total('output_tokens'):,}",
                     str(r.total("truncated")), str(r.escalations), f"{r.fields_correct}/{r.fields_total}",
                     f"${cost:.6f}", vs, f"{r.total('latency_s'):.2f}"])
    widths = [max(len(h), *(len(row[i]) for row in rows)) for i, h in enumerate(headers)]
    print()
    print("  ".join(h.rjust(w) if i else h.ljust(w) for i, (h, w) in enumerate(zip(headers, widths))))
    for row in rows:
        print("  ".join(v.rjust(w) if i else v.ljust(w) for i, (v, w) in enumerate(zip(row, widths))))

    print("\nWhere it broke")
    for r in runs:
        notes = []
        trunc = [c.section for c in r.calls if c.truncated]
        if trunc:
            notes.append(f"truncated at cap {r.cfg.cap}: {', '.join(trunc)}")
        bad = [f"{c.section} ({c.tier})" for c in r.calls if not c.valid and not c.truncated]
        if bad:
            notes.append(f"schema-invalid: {', '.join(bad)}")
        if r.escalations:
            notes.append(f"escalations: {r.escalations} (the failed small call is still paid)")
        print(f"  {r.label:<6} " + ("; ".join(notes) if notes else "nothing: every reply passed validation"))

    print("\nShow the maths: cost of one call = (cached x cached price + uncached input x input price"
          " + output x output price) / 1e6")
    for r in runs:
        for tier in ("large", "small"):
            first = next((c for c in r.calls if c.tier == tier), None)
            if first:
                print(maths_line(r, first))

    print()
    if runs[0].live:
        print("Live run: tokens and cached tokens are the usage reported by the endpoint; latency is wall-clock.")
        print("A reply that used the whole cap is counted as truncated. vs_baseline needs a --cache off, cap 0,")
        print("route off row in the same command.")
    else:
        print("Offline run. Every number above is simulated: token counts (6,000 prefix + 4,000 section per call),")
        print("the 90% cache hit share, output lengths, truncations, the small model's one failure and latency")
        print("(TTFT + output x TPOT, calls in sequence). None is a measurement of a real model.")
    for p in PRICES.values():
        print(f"{p.name}: {p.input} / {p.cached} / {p.output} USD per 1M tokens (input / cached / output). {PRICE_NOTE}.")


# ----------------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------------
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


def _switch_list(text: str) -> list[bool]:
    values = [v.strip() for v in text.split(",")]
    if not values or any(v not in ("on", "off") for v in values):
        raise argparse.ArgumentTypeError("use on, off or a comma list such as off,on")
    return [v == "on" for v in values]


def _cap_list(text: str) -> list[int]:
    try:
        values = [int(v) for v in text.split(",")]
    except ValueError:
        raise argparse.ArgumentTypeError("use an integer or a comma list such as 1200,600") from None
    if any(v < 0 for v in values):
        raise argparse.ArgumentTypeError("caps must be 0 (off) or positive")
    return values


def main() -> None:
    p = argparse.ArgumentParser(description="Lab 18: cost knobs on one extraction task (cost per task).")
    p.add_argument("--cache", type=_switch_list, default=[False], help="prefix caching: on, off, or off,on")
    p.add_argument("--cap", type=_cap_list, default=[0],
                   help="0 = verbose prompt, no cap; N = JSON-only prompt and max_tokens N. Comma list allowed")
    p.add_argument("--route", type=_switch_list, default=[False], help="simple sections to the small model")
    p.add_argument("--escalate", type=_switch_list, default=[False],
                   help="re-run failed small calls on the large model (needs the TODO in router.py)")
    p.add_argument("--live", action="store_true", help="call real models instead of the fixtures")
    p.add_argument("--model", help=f"large-tier model identifier for --live (default {DEFAULT_MODEL})")
    p.add_argument("--small-model", help=f"small-tier model identifier for --live (default {DEFAULT_MODEL})")
    p.add_argument("--base-url", help=f"OpenAI-compatible endpoint (default {DEFAULT_BASE_URL})")
    args = p.parse_args()

    client = None
    if args.live:
        load_dotenv()
        args.model = args.model or DEFAULT_MODEL
        api_key = os.environ.get("MISTRAL_API_KEY")
        if not args.base_url and not api_key:
            p.error("--live needs MISTRAL_API_KEY (put it in a .env file at the repo root), "
                    "or --base-url for a local OpenAI-compatible server")
        if args.base_url:
            api_key = None  # MISTRAL_API_KEY goes to the default endpoint only
        client = LiveClient(args.base_url or DEFAULT_BASE_URL,
                            {"large": args.model, "small": args.small_model or DEFAULT_MODEL},
                            api_key, send_cache_key=not args.base_url)
    elif args.model or args.small_model or args.base_url:
        p.error("--model, --small-model and --base-url only apply with --live")

    configs = [Config(*combo) for combo in itertools.product(args.cache, args.cap, args.route, args.escalate)]
    runs = [execute(cfg, client) for cfg in configs]

    baseline_cost = next((r.total("cost_usd") for r in runs if r.cfg == BASELINE), None)
    if baseline_cost is None and client is None:
        baseline_cost = execute(BASELINE).total("cost_usd")
    print_table(runs, baseline_cost)


if __name__ == "__main__":
    main()
