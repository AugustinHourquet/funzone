# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""AGENTS101 lab 11: move a confidence threshold, watch error rate against abstention rate.

    uv run lab.py                                            # consistency signal, tau 0.85, penalty 0
    uv run lab.py --signal consistency --sweep               # every tau in 0, 0.5, 0.7, 0.85, 0.95
    uv run lab.py --sweep --penalty 9                        # abstention-aware score (needs the TODO)
    uv run lab.py --signal stated --sweep --penalty 9        # the model's own confidence instead
    uv run lab.py --live --signal consistency --sweep        # 6 fields against a real model

Offline by default: 1,000 extracted fields replayed from fixtures/fields.json.
Every confidence, token count and latency in those fixtures is a design value, not a measurement.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.request
from collections import Counter
from pathlib import Path

# ----------------------------------------------------------------------------
# Knobs
# ----------------------------------------------------------------------------
SWEEP_TAUS = [0.0, 0.5, 0.7, 0.85, 0.95]  # thresholds printed by --sweep
SAMPLES = 5                  # model calls per field for the consistency signal
SIM_LATENCY_MS_PER_CALL = 600  # simulated; the calls for one field run one after another
LIVE_SAMPLE_TEMPERATURE = 1.0  # consistency samples must vary to disagree
NEAR_MATCH = 0.01            # a sample within 1% of the majority value counts half (rounding variant)
TOLERANCE_EUR_M = 0.05       # a value this close to the gold value counts as correct

# Mistral Small 4 list prices, as read from
# https://docs.mistral.ai/inference/pricing on 2026-11-12. Prices change:
# re-check the page before you reuse these numbers.
PRICE_INPUT_USD_PER_MTOK = 0.15
PRICE_OUTPUT_USD_PER_MTOK = 0.60

# TODO(source): endpoint not in the lesson brief; confirm it in the Mistral API
# docs before a --live run. Override with --base-url (e.g. a local vLLM server).
DEFAULT_BASE_URL = "https://api.mistral.ai/v1"
DEFAULT_MODEL = "mistral-small-latest"  # Mistral Small; matches the prices above

SIGNALS = ["consistency", "stated"]
FIXTURES = Path(__file__).parent / "fixtures"


# ----------------------------------------------------------------------------
# Records. One record = one extracted field, with the confidence of the chosen signal.
#   {"field_id", "gold", "predicted", "confidence", "tokens_in", "tokens_out", "latency_ms"}
# ----------------------------------------------------------------------------
def load_offline(signal: str) -> list[dict]:
    """Replay the fixtures. No model is called."""
    calls = SAMPLES if signal == "consistency" else 1
    rows = json.loads((FIXTURES / "fields.json").read_text())["records"]
    return [{"field_id": r["field_id"], "gold": r["gold_value"], "predicted": r["predicted_value"],
             "confidence": r[f"conf_{signal}"], "tokens_in": calls * r["tokens_in"],
             "tokens_out": calls * r["tokens_out"], "latency_ms": calls * SIM_LATENCY_MS_PER_CALL}
            for r in rows]


def matches(predicted, gold) -> bool:
    if predicted is None or gold is None:
        return predicted is None and gold is None
    return abs(predicted - gold) <= TOLERANCE_EUR_M


def decide(record: dict, tau: float) -> str:
    """The threshold rule: answer if confidence >= tau, else abstain (null, sent to review)."""
    if record["predicted"] is None or record["confidence"] < tau:
        return "abstained"
    return "correct" if matches(record["predicted"], record["gold"]) else "wrong"


def tally(records: list[dict], tau: float) -> dict:
    """Counts and the three rates. Every rate is over ALL fields, so the three sum to 100%."""
    counts = Counter(decide(r, tau) for r in records)
    n = len(records)
    tokens_in = sum(r["tokens_in"] for r in records)
    tokens_out = sum(r["tokens_out"] for r in records)
    return {
        "tau": tau, "fields": n,
        "answered": counts["correct"] + counts["wrong"], "correct": counts["correct"],
        "wrong": counts["wrong"], "abstained": counts["abstained"],
        "accuracy": counts["correct"] / n, "error_rate": counts["wrong"] / n,
        "abstention_rate": counts["abstained"] / n,
        "total_tokens": tokens_in + tokens_out,
        "cost_usd": (tokens_in * PRICE_INPUT_USD_PER_MTOK + tokens_out * PRICE_OUTPUT_USD_PER_MTOK) / 1_000_000,
        "latency_ms_per_field": sum(r["latency_ms"] for r in records) / n,
    }


def score_run(records: list[dict], tau: float, penalty: float) -> dict:
    """Abstention-aware score (WLMH 4.2): correct +1, abstained 0, wrong -penalty."""
    result = tally(records, tau)
    result["penalty"] = penalty
    # TODO (the only one, 10 lines or fewer): the score.
    # Replace the line below. For each record, use decide(record, tau): add 1 for
    # "correct", 0 for "abstained", subtract `penalty` for "wrong". Store the total
    # in result["score"]. With penalty 0 the score is the number of correct fields:
    # accuracy-only grading. Until you write this, the table shows TODO and --sweep
    # cannot pick a best tau. Confirm: uv run check.py
    result["score"] = None
    return result


def best_row(rows: list[dict]) -> dict | None:
    """Highest score; ties go to the lower tau (fewer fields sent to review)."""
    if any(r["score"] is None for r in rows):
        return None
    return max(rows, key=lambda r: (r["score"], -r["tau"]))


# ----------------------------------------------------------------------------
# Live mode: a small subset against a real model (chat completions over urllib)
# ----------------------------------------------------------------------------
class LiveClient:
    """OpenAI-compatible /chat/completions client. Standard library only."""

    def __init__(self, base_url: str, model: str, api_key: str | None):
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.model = model
        self.api_key = api_key

    def complete(self, messages: list[dict], temperature: float) -> tuple[str, int, int, float]:
        payload = {"model": self.model, "messages": messages, "temperature": temperature,
                   "response_format": {"type": "json_object"}}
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
        content = data["choices"][0]["message"].get("content") or ""
        if not isinstance(content, str):  # some servers return a list of text chunks
            content = "".join(c.get("text", "") for c in content if isinstance(c, dict))
        usage = data.get("usage") or {}
        return content, usage.get("prompt_tokens", 0), usage.get("completion_tokens", 0), latency_ms


SYSTEM_PROMPT = ("You extract one figure from a passage of a company annual report. Values are numbers in EUR "
                 "millions for the latest year in the passage. Use null when the passage does not state the "
                 "figure or let you compute it from stated items. Reply with only a JSON object.")
STATED_FORMAT = ('Reply {"value": <number or null>, "confidence": <number from 0 to 1, the probability that '
                 'your value is correct>}.')
SAMPLE_FORMAT = 'Reply {"value": <number or null>}.'


def parse_reply(text: str) -> dict:
    start, end = text.find("{"), text.rfind("}")
    try:
        return json.loads(text[start:end + 1]) if 0 <= start < end else {}
    except json.JSONDecodeError:
        return {}


def as_number(value):
    return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else None


def agreement(values: list) -> tuple[float | None, float]:
    """Majority value and agreement: 1 per sample equal to it, 0.5 per sample within NEAR_MATCH."""
    majority = Counter(None if v is None else round(v, 2) for v in values).most_common(1)[0][0]
    points = 0.0
    for v in values:
        if v is None or majority is None:
            points += v is None and majority is None
        elif round(v, 2) == majority:
            points += 1
        elif abs(v - majority) <= NEAR_MATCH * abs(majority):
            points += 0.5
    return majority, points / len(values)


def load_live(signal: str, client: LiveClient) -> list[dict]:
    rows = json.loads((FIXTURES / "live_fields.json").read_text())["records"]
    records = []
    for r in rows:
        ask = f"Field: {r['field']}\nPassage: {r['passage']}\n"
        tokens_in = tokens_out = 0
        latency = 0.0
        if signal == "stated":
            text, tin, tout, ms = client.complete(
                [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": ask + STATED_FORMAT}], 0.0)
            reply = parse_reply(text)
            predicted, confidence = as_number(reply.get("value")), as_number(reply.get("confidence")) or 0.0
            tokens_in, tokens_out, latency = tin, tout, ms
        else:
            values = []
            for _ in range(SAMPLES):
                text, tin, tout, ms = client.complete(
                    [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": ask + SAMPLE_FORMAT}],
                    LIVE_SAMPLE_TEMPERATURE)
                values.append(as_number(parse_reply(text).get("value")))
                tokens_in, tokens_out, latency = tokens_in + tin, tokens_out + tout, latency + ms
            predicted, confidence = agreement(values)
        print(f"  {r['field_id']:<28} gold={r['gold_value']!s:<8} predicted={predicted!s:<8} "
              f"confidence={confidence:.2f}")
        records.append({"field_id": r["field_id"], "gold": r["gold_value"], "predicted": predicted,
                        "confidence": confidence, "tokens_in": tokens_in, "tokens_out": tokens_out,
                        "latency_ms": latency})
    return records


# ----------------------------------------------------------------------------
# Print
# ----------------------------------------------------------------------------
def fmt_num(x: float) -> str:
    return f"{x:,.0f}" if float(x).is_integer() else f"{x:,.1f}"


def print_table(signal: str, rows: list[dict], live: bool) -> None:
    kind = "measured" if live else "simulated"
    n = rows[0]["fields"]
    print(f"\nThreshold results on {n:,} fields ({kind}). Rates are over all fields; "
          f"total_tokens is for all fields, latency_ms per field.")
    cols = [("signal", lambda r: signal), ("tau", lambda r: f"{r['tau']:.2f}"),
            ("penalty", lambda r: fmt_num(r["penalty"])),
            ("answered", lambda r: f"{r['answered']:,}"), ("correct", lambda r: f"{r['correct']:,}"),
            ("wrong", lambda r: f"{r['wrong']:,}"), ("abstained", lambda r: f"{r['abstained']:,}"),
            ("accuracy", lambda r: f"{r['accuracy']:.1%}"), ("error_rate", lambda r: f"{r['error_rate']:.1%}"),
            ("abstention_rate", lambda r: f"{r['abstention_rate']:.1%}"),
            ("score", lambda r: "TODO" if r["score"] is None else fmt_num(r["score"])),
            ("total_tokens", lambda r: f"{r['total_tokens']:,}"),
            ("latency_ms", lambda r: f"{r['latency_ms_per_field']:,.0f}")]
    widths = [max(len(h), *(len(f(r)) for r in rows)) for h, f in cols]
    print("  ".join(h.ljust(w) if i == 0 else h.rjust(w) for i, ((h, _), w) in enumerate(zip(cols, widths))))
    for r in rows:
        print("  ".join(f(r).ljust(w) if i == 0 else f(r).rjust(w)
                        for i, ((_, f), w) in enumerate(zip(cols, widths))))

    penalty = rows[0]["penalty"]
    t = penalty / (1 + penalty)
    print()
    if penalty == 0:
        print("penalty 0 = accuracy-only grading: a wrong answer and an abstention both score 0.")
    else:
        print(f"penalty {fmt_num(penalty)} matches confidence target t = P / (1 + P) = {t:.2f}: "
              "answering pays only above t.")
    if len(rows) > 1:
        best = best_row(rows)
        if best is None:
            print("best tau: TODO (fill score_run() in lab.py, then run uv run check.py)")
        else:
            ties = [f"{r['tau']:.2f}" for r in rows if r["score"] == best["score"] and r is not best]
            tie = f"; tie with tau {', '.join(ties)}" if ties else ""
            print(f"best tau: {best['tau']:.2f} (score {fmt_num(best['score'])}{tie}): "
                  f"error rate {best['error_rate']:.1%}, abstention rate {best['abstention_rate']:.1%}")

    print()
    if live:
        print("Live run: correctness, confidence and tokens come from the endpoint; latency is wall-clock time.")
        print("Six fields is far too few to pick a threshold. It shows the mechanics, not a calibration.")
    else:
        print("Offline run. Every number above is simulated: confidences, correctness, tokens")
        print(f"(1,200 in + 40 out per call; {SAMPLES} calls per field for consistency, 1 for stated) and latency")
        print(f"({SIM_LATENCY_MS_PER_CALL} ms per call, sequential). None is a measurement of a real model.")
    print(f"Cost of this run: {rows[0]['cost_usd']:.2f} USD = tokens x Mistral Small 4 list price "
          f"({PRICE_INPUT_USD_PER_MTOK:.2f} USD per 1M input,")
    print(f"{PRICE_OUTPUT_USD_PER_MTOK:.2f} USD per 1M output tokens, read 2026-11-12 from "
          "docs.mistral.ai/inference/pricing). Prices change.")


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
    p = argparse.ArgumentParser(description="Lab 11: confidence threshold, error rate vs abstention rate.")
    p.add_argument("--signal", choices=SIGNALS, default="consistency",
                   help="consistency = agreement of 5 samples; stated = the model's own confidence")
    p.add_argument("--tau", type=float, default=0.85, help="answer if confidence >= tau, else abstain")
    p.add_argument("--penalty", type=float, default=0.0,
                   help="points lost per wrong answer (correct +1, abstained 0); needs the TODO")
    p.add_argument("--sweep", action="store_true", help=f"one row per tau in {SWEEP_TAUS}")
    p.add_argument("--live", action="store_true", help="call a real model on 6 fields instead of the fixtures")
    p.add_argument("--model", help=f"model identifier for --live (default {DEFAULT_MODEL})")
    p.add_argument("--base-url", help=f"OpenAI-compatible endpoint (default {DEFAULT_BASE_URL})")
    args = p.parse_args()

    if not 0 <= args.tau <= 1:
        p.error("--tau must be between 0 and 1")
    if args.penalty < 0:
        p.error("--penalty must be 0 or more")
    if args.live:
        load_dotenv()
        args.model = args.model or DEFAULT_MODEL
        api_key = os.environ.get("MISTRAL_API_KEY")
        if not args.base_url and not api_key:
            p.error("--live needs MISTRAL_API_KEY (put it in a .env file at the repo root), "
                    "or --base-url for a local OpenAI-compatible server")
        if args.base_url:
            api_key = None  # MISTRAL_API_KEY goes to the default endpoint only
        print(f"Live run: {args.model}, signal {args.signal}")
        records = load_live(args.signal, LiveClient(args.base_url or DEFAULT_BASE_URL, args.model, api_key))
    else:
        if args.model or args.base_url:
            p.error("--model and --base-url only apply with --live")
        records = load_offline(args.signal)

    taus = SWEEP_TAUS if args.sweep else [args.tau]
    print_table(args.signal, [score_run(records, tau, args.penalty) for tau in taus], args.live)


if __name__ == "__main__":
    main()
