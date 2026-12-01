# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""AGENTS101 lab 08: validate an LLM judge against human labels (TPR / TNR).

    uv run lab.py                                   # judge v2 on the dev split
    uv run lab.py --prompt v0 v1 v2 --split dev     # side by side
    uv run lab.py --prompt v3 --split test
    uv run lab.py --prompt v1 v2 v3 v0 --split prod # correct the production pass rate
    uv run lab.py --prompt v3 --split prod --rates dev
    uv run lab.py --prompt v2 --split dev --live    # real judge calls (billed, untested)

Offline by default: a fake judge client replays fixtures/verdicts.json, keyed by
(prompt hash, trace id). Every verdict in that file is a simulated design value,
not the output of a real model.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import sys
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path

# ----------------------------------------------------------------------------
# Knobs
# ----------------------------------------------------------------------------
BOOTSTRAP_ITERATIONS = 2_000  # judgy's README default is 20,000; fewer here so a run stays under a second
BOOTSTRAP_SEED = 8            # fixed seed: the same command prints the same interval
CONFIDENCE = 0.95

# TODO(source): endpoint not in the lesson brief; confirm it in the Mistral API
# docs before a --live run. Override with --base-url (e.g. a local vLLM server).
DEFAULT_BASE_URL = "https://api.mistral.ai/v1"
DEFAULT_MODEL = "mistral-small-latest"  # Mistral Small

LAB = Path(__file__).parent
FIXTURES = LAB / "fixtures"
PROMPTS = {"v0": None,  # always PASS: no prompt, no model call
           "v1": LAB / "prompts" / "v1_generic.txt",
           "v2": LAB / "prompts" / "v2_criterion.txt",
           "v3": LAB / "prompts" / "v3_leaky.txt"}
SPLITS = ["train", "dev", "test", "prod"]


# ----------------------------------------------------------------------------
# The one TODO
# ----------------------------------------------------------------------------
def rates(human: list[bool], judge: list[bool]) -> tuple[float | None, float | None]:
    """TPR and TNR of a judge against human labels. True = Pass, False = Fail.

    TPR = share of human Passes the judge passes. TNR = share of human Fails the judge fails.
    Return None for a rate whose denominator is zero (e.g. no human Fails at all).
    """
    # TODO (the only one, 10 lines or fewer): compute (tpr, tnr) as described
    # above, glossary orientation (positive = Pass). Count the pairs where the
    # human says Pass and the judge says PASS, and so on. Never divide by zero:
    # a missing class gives None for that rate. Until you write this, the table
    # prints TODO for TPR and TNR and --split prod shows only the naive rate.
    # Confirm: uv run check.py
    raise NotImplementedError


# ----------------------------------------------------------------------------
# Traces and prompts
# ----------------------------------------------------------------------------
def load_traces() -> list[dict]:
    return json.loads((FIXTURES / "traces.json").read_text())["traces"]


def truth(trace: dict) -> bool:
    """Human label (train/dev/test), or the simulated truth for prod. True = Pass."""
    return (trace.get("human") or trace["sim_truth"]) == "Pass"


def render(trace: dict) -> str:
    return (f"Company: {trace['company']}\nSource page excerpt:\n{trace['excerpt']}\n"
            f"Extracted field: {trace['field']}\nExtracted value: {trace['value']}\n"
            f"Cited location: {trace['cited']}")


def prompt_hash(template: str) -> str:
    return hashlib.sha256(template.replace("\r\n", "\n").encode()).hexdigest()[:12]


# ----------------------------------------------------------------------------
# Judge clients: fake (fixtures) and live (chat completions over urllib)
# ----------------------------------------------------------------------------
class NoFixture(Exception):
    pass


class FakeClient:
    """Replays verdicts keyed by (prompt hash, trace id). Never sees the trace text."""
    live = False

    def __init__(self):
        self.table = json.loads((FIXTURES / "verdicts.json").read_text())

    def judge(self, template: str, trace: dict) -> bool:
        key = prompt_hash(template)
        if key not in self.table:
            raise NoFixture(key)
        return self.table[key]["verdicts"][trace["id"]] == "PASS"


class LiveClient:
    """OpenAI-compatible /chat/completions client. Standard library only."""
    live = True

    def __init__(self, base_url: str, model: str, api_key: str | None):
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.model = model
        self.api_key = api_key
        self.unparsed = 0

    def judge(self, template: str, trace: dict) -> bool:
        prompt = template.replace("{{TRACE}}", render(trace))
        payload = {"model": self.model, "temperature": 0,
                   "messages": [{"role": "user", "content": prompt}]}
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
        content = data["choices"][0]["message"].get("content") or ""
        if not isinstance(content, str):  # some servers return a list of text chunks
            content = "".join(c.get("text", "") for c in content if isinstance(c, dict))
        found = re.findall(r"\b(PASS|FAIL)\b", content.upper())
        if not found:
            self.unparsed += 1
            return False  # no verdict: counted as FAIL, and reported under the table
        return found[-1] == "PASS"  # critique first, verdict last


# ----------------------------------------------------------------------------
# One run = one judge prompt on one split
# ----------------------------------------------------------------------------
@dataclass
class Run:
    prompt: str
    split: str
    human: list[bool]          # human labels, or simulated truth on prod
    judge: list[bool]
    judge_calls: int
    ids: list[str]
    tpr: float | None = None
    tnr: float | None = None
    todo: bool = False
    rates_from: str = ""
    corrected: float | None = None
    ci: tuple[float, float] | None = None
    note: str = ""

    @property
    def n(self) -> int: return len(self.judge)
    @property
    def agreement(self) -> float: return sum(h == j for h, j in zip(self.human, self.judge)) / self.n
    @property
    def flags(self) -> int: return self.judge.count(False)
    @property
    def false_alarms(self) -> int: return sum(h and not j for h, j in zip(self.human, self.judge))
    @property
    def observed_pass(self) -> float: return self.judge.count(True) / self.n


def judge_split(prompt: str, split: str, traces: list[dict], client) -> Run:
    ts = [t for t in traces if t["split"] == split]
    human = [truth(t) for t in ts]
    if prompt == "v0":
        verdicts, calls = [True] * len(ts), 0
    else:
        template = PROMPTS[prompt].read_text()  # type: ignore[union-attr]  (v0 has no file)
        verdicts, calls = [client.judge(template, t) for t in ts], len(ts)
    return Run(prompt, split, human, verdicts, calls, [t["id"] for t in ts])


def try_rates(human: list[bool], judge: list[bool]):
    try:
        return rates(human, judge), False
    except NotImplementedError:
        return (None, None), True


def correct(p_obs: float, tpr: float | None, tnr: float | None) -> float | None:
    """Bias-corrected pass rate (judgy README): (p_obs + TNR - 1) / (TPR + TNR - 1), clipped to [0, 1]."""
    if tpr is None or tnr is None or tpr + tnr - 1 <= 0:
        return None
    return min(1.0, max(0.0, (p_obs + tnr - 1) / (tpr + tnr - 1)))


def bootstrap_ci(calib: Run, prod: Run) -> tuple[float, float] | None:
    """Percentile bootstrap over the labelled calibration split and the production verdicts."""
    rng = random.Random(BOOTSTRAP_SEED)
    pairs = list(zip(calib.human, calib.judge))
    p_prod, n_prod = prod.observed_pass, prod.n
    estimates = []
    for _ in range(BOOTSTRAP_ITERATIONS):
        sample = rng.choices(pairs, k=len(pairs))
        tpr, tnr = rates([h for h, _ in sample], [j for _, j in sample])
        p_obs = sum(rng.random() < p_prod for _ in range(n_prod)) / n_prod
        theta = correct(p_obs, tpr, tnr)
        if theta is not None:
            estimates.append(theta)
    if len(estimates) < BOOTSTRAP_ITERATIONS / 2:
        return None
    estimates.sort()
    tail = (1 - CONFIDENCE) / 2
    return estimates[int(tail * len(estimates))], estimates[int((1 - tail) * len(estimates)) - 1]


def execute(prompt: str, split: str, rates_split: str = "test", client=None,
            traces: list[dict] | None = None) -> Run:
    traces = traces or load_traces()
    client = client or FakeClient()
    run = judge_split(prompt, split, traces, client)
    if split != "prod":
        (run.tpr, run.tnr), run.todo = try_rates(run.human, run.judge)
        return run
    # Production: no human labels. Rates come from a labelled split, then correct the naive rate.
    calib = judge_split(prompt, rates_split, traces, client)
    run.rates_from = rates_split
    (run.tpr, run.tnr), run.todo = try_rates(calib.human, calib.judge)
    if run.todo:
        return run
    run.corrected = correct(run.observed_pass, run.tpr, run.tnr)
    if run.corrected is None:
        run.note = "TPR + TNR - 1 <= 0: the judge carries no information, the rate cannot be corrected."
    else:
        run.ci = bootstrap_ci(calib, run)
    return run


# ----------------------------------------------------------------------------
# Print
# ----------------------------------------------------------------------------
def pct(x: float | None) -> str:
    return "undefined" if x is None else f"{100 * x:.1f}%"


def print_confusion(run: Run, traces_by_id: dict) -> None:
    who = "truth (simulated)" if run.split == "prod" else "human"
    pp = sum(h and j for h, j in zip(run.human, run.judge))
    ff = sum(not h and not j for h, j in zip(run.human, run.judge))
    hp = run.human.count(True)
    print(f"\nJudge {run.prompt} on {run.split} (n={run.n:,})")
    print(f"  {who:<22}{'judge PASS':>12}{'judge FAIL':>12}")
    print(f"  {who.split()[0] + ' Pass':<22}{pp:>12,}{hp - pp:>12,}")
    print(f"  {who.split()[0] + ' Fail':<22}{run.n - hp - ff:>12,}{ff:>12,}")
    if run.split == "prod":
        return
    wrong = [(i, h) for i, h, j in zip(run.ids, run.human, run.judge) if h != j]
    for i, h in wrong[:3]:
        print(f"  disagrees: {i} human {'Pass' if h else 'Fail'}, judge {'FAIL' if h else 'PASS'}. "
              f"Expert: {traces_by_id[i]['critique'][6:].split('. ')[0].rstrip('.')}.")


def print_table(runs: list[Run]) -> None:
    prod = runs[0].split == "prod"
    todo = runs[0].todo
    rate_label = f" ({runs[0].rates_from} rates)" if prod else ""
    rows = [
        ("prompt", lambda r: r.prompt),
        ("split", lambda r: r.split),
        ("n", lambda r: f"{r.n:,}"),
        ("TPR" + rate_label, lambda r: "TODO" if r.todo else pct(r.tpr)),
        ("TNR" + rate_label, lambda r: "TODO" if r.todo else pct(r.tnr)),
        ("agreement" + (" (sim. truth)" if prod else ""), lambda r: pct(r.agreement)),
        ("judge_calls", lambda r: f"{r.judge_calls:,}"),
        ("flags", lambda r: f"{r.flags:,}"),
        ("false_alarms" + (" (sim. truth)" if prod else ""), lambda r: f"{r.false_alarms:,}"),
        ("observed_pass", lambda r: pct(r.observed_pass)),
    ]
    if prod:
        rows += [
            ("corrected_pass", lambda r: "TODO" if r.todo else pct(r.corrected)),
            ("95% CI", lambda r: "TODO" if r.todo else (
                f"{100 * r.ci[0]:.1f}-{100 * r.ci[1]:.1f}%" if r.ci else "undefined")),
            ("true_pass (sim. truth)", lambda r: pct(r.human.count(True) / r.n)),
        ]
    width = max(10, *(len(text(r)) for _, text in rows for r in runs))
    label_width = max(len(label) for label, _ in rows)
    print()
    for label, text in rows:
        print(f"{label:<{label_width}}  " + "  ".join(f"{text(r):>{width}}" for r in runs))
    print()
    for r in runs:
        if r.note:
            print(f"{r.prompt}: {r.note}")
    if todo:
        print("TPR and TNR need the TODO in rates() (lab.py). Raw agreement works without it.")
    if prod and not todo:
        print(f"Corrected = (observed_pass + TNR - 1) / (TPR + TNR - 1), rates from the {runs[0].rates_from} "
              f"split. 95% CI: bootstrap,\n{BOOTSTRAP_ITERATIONS:,} resamples of the {runs[0].rates_from} labels "
              f"and the production verdicts, seed {BOOTSTRAP_SEED}.")
    if prod:
        print("Production truth (950 Pass / 50 Fail) is simulated so you can check the correction. "
              "A real\nsystem never has it: only observed_pass, flags and the corrected rate exist there.")


def print_footer(live: bool, unparsed: int = 0) -> None:
    if live:
        print("Live run: verdicts come from the endpoint; human labels are still the fixture labels.")
        if unparsed:
            print(f"{unparsed} replies had no PASS/FAIL and were counted as FAIL.")
    else:
        print("Offline run, simulated fixtures: every verdict is a design value replayed from "
              "fixtures/verdicts.json,\nnot a measurement of a real model. Traces and companies are fictional.")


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
    p = argparse.ArgumentParser(description="Lab 08: validate an LLM judge against human labels.")
    p.add_argument("--prompt", nargs="+", choices=list(PROMPTS), default=["v2"],
                   help="one or more judge prompts, shown side by side (v0 = always PASS)")
    p.add_argument("--split", choices=SPLITS, default="dev")
    p.add_argument("--rates", choices=["dev", "test"], default="test",
                   help="--split prod only: which labelled split supplies TPR and TNR")
    p.add_argument("--live", action="store_true", help="call a real judge model instead of the fixtures")
    p.add_argument("--model", help=f"model identifier for --live (default {DEFAULT_MODEL})")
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
        client = LiveClient(args.base_url or DEFAULT_BASE_URL, args.model, api_key)
    elif args.model or args.base_url:
        p.error("--model and --base-url only apply with --live")
    if args.rates != "test" and args.split != "prod":
        p.error("--rates only applies with --split prod")

    traces = load_traces()
    try:
        runs = [execute(pr, args.split, args.rates, client, traces) for pr in args.prompt]
    except NoFixture as e:
        sys.exit(f"no fixture for this prompt (hash {e}): the prompt file was edited, so there is no "
                 "recorded verdict to replay.\nRun with --live to judge it with a real model, or undo "
                 "your edit to run offline again.")
    by_id = {t["id"]: t for t in traces}
    for run in runs:
        print_confusion(run, by_id)
    print_table(runs)
    print_footer(bool(client), client.unparsed if client else 0)


if __name__ == "__main__":
    main()
