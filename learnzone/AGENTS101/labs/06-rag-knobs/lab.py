# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""AGENTS101 lab 06: RAG knobs. Chunk size, top-k and a reranker against recall@k and faithfulness.

    uv run lab.py                                   # chunk 300 tokens, k 3, reranker off
    uv run lab.py --chunk-size 1000 --k 3 --rerank off
    uv run lab.py --sweep chunk-size                # experiment 1 in one line (also: k, rerank)
    uv run lab.py --live --chunk-size 100 --k 3     # real Mistral calls (untested, see README)

Offline by default: a fake retriever and a fake reader replay fixtures/rankings.json and
fixtures/answers.json. Every ranking, answer, label, token count and latency there is a
design value, not a measurement of a real model.
"""
from __future__ import annotations

import argparse
import json
import math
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
CHUNK_SIZES = [100, 300, 1000]   # tokens (offline: simulated page lengths; live: words)
TOP_KS = [1, 3, 10]
FIRST_STAGE_K = 20               # with --rerank on: rerank the top 20, keep the top k
PROMPT_OVERHEAD_TOK = 150        # system prompt + question per call (design value)
OUTPUT_TOK_PER_STATEMENT = 20    # reader output size per answer statement (design value)

# Mistral Small 4 list prices, as recorded from
# https://docs.mistral.ai/inference/pricing on 2026-11-12. Prices change:
# re-check the page before you reuse these numbers. The reranker and the
# embedding of the question are not priced here.
PRICE_INPUT_USD_PER_MTOK = 0.15
PRICE_OUTPUT_USD_PER_MTOK = 0.60

# TODO(source): endpoint not in the lesson brief; confirm it in the Mistral API
# docs before a --live run. Override with --base-url (e.g. a local vLLM server).
DEFAULT_BASE_URL = "https://api.mistral.ai/v1"
DEFAULT_MODEL = "mistral-small-latest"  # Mistral Small; matches the prices above
DEFAULT_EMBED_MODEL = "mistral-embed"   # named in Mistral's RAG quickstart (brief 06, claim 25)

# Offline fixtures exist for these runs: (chunk_size, k, rerank)
SWEEPS = {
    "chunk-size": [(100, 3, "off"), (300, 3, "off"), (1000, 3, "off")],
    "k": [(300, 1, "off"), (300, 3, "off"), (300, 10, "off")],
    "rerank": [(300, 3, "off"), (300, 3, "on")],
}
OFFLINE_RUNS = sorted({run for runs in SWEEPS.values() for run in runs})
FIXTURES = Path(__file__).parent / "fixtures"
ABSTAIN = "Not in the documents"
READER_PROMPT = ("Answer the question from the context only. Figures are in EUR millions. Be brief. If the "
                 f"context does not contain the answer, reply exactly: {ABSTAIN}.")


# ----------------------------------------------------------------------------
# The metric (the one TODO)
# ----------------------------------------------------------------------------
def recall_at_k(retrieved_ids: list[str], gold_ids: set[str], k: int) -> float | None:
    """Share of `gold_ids` found in the first k of `retrieved_ids`.

    Returns None when `gold_ids` is empty (an unanswerable question): the caller
    leaves it out of recall. Example: (["a","b","c"], {"b","x"}, 2) -> 0.5.
    """
    # TODO (the only one, 10 lines or fewer): implement recall@k as described
    # above. Until you do, every run prints recall@k = TODO and still runs.
    # Confirm: uv run check.py
    raise NotImplementedError("recall_at_k is the lab's TODO")


# ----------------------------------------------------------------------------
# Corpus, eval set, chunking
# ----------------------------------------------------------------------------
def load_json(name: str) -> dict:
    return json.loads((FIXTURES / name).read_text())


CORPUS = load_json("corpus.json")["pages"]
QUESTIONS = load_json("eval.json")["questions"]


def page_text(page: str) -> str:
    return (FIXTURES / "pages" / CORPUS[page]["file"]).read_text()


def gold_chunk_ids(question: dict, chunk_size: int, live: bool = False) -> set[str]:
    """A chunk id is <page>#<index>; a passage at token offset t sits in chunk t // chunk_size."""
    ids = set()
    for g in question["gold"]:
        if live:  # live chunks are cut by words: locate the marker in the real text
            offset = len(page_text(g["page"]).split(g["marker"])[0].split())
        else:
            offset = g["offset_tok"]
        ids.add(f"{g['page']}#{offset // chunk_size}")
    return ids


def live_chunks(chunk_size: int) -> dict[str, str]:
    """Cut every page into chunks of `chunk_size` words (a rough stand-in for tokens)."""
    chunks = {}
    for page in CORPUS:
        words = page_text(page).split()
        for i in range(math.ceil(len(words) / chunk_size)):
            chunks[f"{page}#{i}"] = " ".join(words[i * chunk_size:(i + 1) * chunk_size])
    return chunks


# ----------------------------------------------------------------------------
# Clients: fake (fixtures) and live (Mistral or OpenAI-compatible, urllib only)
# ----------------------------------------------------------------------------
@dataclass
class Answer:
    statements: list[tuple[str, bool | None]]  # (text, supported by context?) None = not judged
    failure_point: str | None
    input_tokens: int
    output_tokens: int
    latency_ms: float

    @property
    def text(self) -> str:
        return " ".join(s for s, _ in self.statements)

    @property
    def faithfulness(self) -> float | None:  # supported statements / statements (Ragas)
        if any(ok is None for _, ok in self.statements):
            return None
        return sum(ok for _, ok in self.statements) / len(self.statements)


class FakeRAG:
    """Replays a fixed ranking per (chunk_size, rerank, question) and a fixed answer per run."""
    live = False

    def __init__(self, chunk_size: int, k: int, rerank: str):
        self.chunk_size, self.k = chunk_size, k
        self.rankings = load_json("rankings.json")[f"{chunk_size}/{rerank}"]
        self.run = load_json("answers.json")[f"{chunk_size}/{k}/{rerank}"]

    def retrieve(self, question: dict) -> list[str]:
        return self.rankings[question["id"]]  # top 20; after the reranker when it is on

    def answer(self, question: dict, context_ids: list[str]) -> Answer:
        rec = self.run["answers"][question["id"]]
        statements = [(text, ok) for text, ok in rec["statements"]]
        return Answer(statements, rec["failure_point"],
                      PROMPT_OVERHEAD_TOK + len(context_ids) * self.chunk_size,
                      OUTPUT_TOK_PER_STATEMENT * len(statements), self.run["latency_ms"])


class LiveRAG:
    """Embeds chunks and question with an embeddings endpoint, ranks by cosine, asks a chat model."""
    live = True

    def __init__(self, base_url: str, model: str, embed_model: str, api_key: str | None,
                 chunk_size: int, k: int):
        self.base_url, self.model, self.embed_model = base_url.rstrip("/"), model, embed_model
        self.api_key, self.k = api_key, k
        self.chunks = live_chunks(chunk_size)
        ids = list(self.chunks)
        self.vectors = dict(zip(ids, self._embed([self.chunks[i] for i in ids])))

    def _post(self, path: str, payload: dict) -> dict:
        headers = {"Content-Type": "application/json", "Accept": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        url = self.base_url + path
        request = urllib.request.Request(url, json.dumps(payload).encode(), headers, method="POST")
        try:
            with urllib.request.urlopen(request, timeout=120) as response:
                return json.loads(response.read())
        except urllib.error.HTTPError as e:
            sys.exit(f"live call failed: HTTP {e.code} from {url}\n{e.read().decode(errors='replace')[:800]}")
        except urllib.error.URLError as e:
            sys.exit(f"live call failed: cannot reach {url}: {e.reason}")

    def _embed(self, texts: list[str]) -> list[list[float]]:
        data = self._post("/embeddings", {"model": self.embed_model, "input": texts})["data"]
        return [d["embedding"] for d in sorted(data, key=lambda d: d.get("index", 0))]

    def retrieve(self, question: dict) -> list[str]:
        q = self._embed([question["question"]])[0]

        def cosine(v: list[float]) -> float:
            norm = math.sqrt(sum(a * a for a in v) * sum(b * b for b in q)) or 1.0
            return sum(a * b for a, b in zip(v, q)) / norm
        return sorted(self.vectors, key=lambda cid: -cosine(self.vectors[cid]))[:FIRST_STAGE_K]

    def answer(self, question: dict, context_ids: list[str]) -> Answer:
        context = "\n\n".join(f"[{cid}]\n{self.chunks[cid]}" for cid in context_ids)
        start = time.perf_counter()
        data = self._post("/chat/completions", {"model": self.model, "temperature": 0, "messages": [
            {"role": "system", "content": READER_PROMPT},
            {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question['question']}"}]})
        latency_ms = (time.perf_counter() - start) * 1000
        content = data["choices"][0]["message"].get("content") or ""
        if not isinstance(content, str):  # some servers return a list of text chunks
            content = "".join(c.get("text", "") for c in content if isinstance(c, dict))
        usage = data.get("usage") or {}
        return Answer([(" ".join(content.split()), None)], None, usage.get("prompt_tokens", 0),
                      usage.get("completion_tokens", 0), latency_ms)


# ----------------------------------------------------------------------------
# Run the eval set through one configuration
# ----------------------------------------------------------------------------
@dataclass
class Result:
    question: dict
    retrieved: list[str]       # what reached the context window (k chunk ids)
    gold: set[str]
    recall: float | None | str  # "TODO" until recall_at_k is implemented
    answer: Answer
    correct: bool


@dataclass
class Run:
    chunk_size: int
    k: int
    rerank: str
    live: bool
    results: list[Result] = field(default_factory=list)

    def _answerable(self) -> list[Result]:
        return [r for r in self.results if r.gold]

    @property
    def recall_todo(self) -> bool:
        return any(r.recall == "TODO" for r in self.results)

    @property
    def gold_found(self) -> int:  # total gold found / total gold, as in the brief
        return sum(round(r.recall * len(r.gold)) for r in self._answerable())

    @property
    def gold_total(self) -> int:
        return sum(len(r.gold) for r in self._answerable())

    @property
    def faithfulness(self) -> float | None:  # mean over answers
        scores = [r.answer.faithfulness for r in self.results]
        return None if None in scores else sum(scores) / len(scores)

    @property
    def correct(self) -> int:
        return sum(r.correct for r in self.results)

    def mean(self, attr: str) -> float:
        return sum(getattr(r.answer, attr) for r in self.results) / len(self.results)

    @property
    def cost_usd_per_1000(self) -> float:
        return 1000 * (self.mean("input_tokens") * PRICE_INPUT_USD_PER_MTOK
                       + self.mean("output_tokens") * PRICE_OUTPUT_USD_PER_MTOK) / 1_000_000

    @property
    def failing(self) -> list[Result]:
        return [r for r in self.results if not r.correct]


def grade(question: dict, answer: Answer) -> bool:
    return question["expect"].lower() in answer.text.lower()


def execute(chunk_size: int = 300, k: int = 3, rerank: str = "off", rag=None) -> Run:
    rag = rag or FakeRAG(chunk_size, k, rerank)
    run = Run(chunk_size, k, rerank, rag.live)
    for q in QUESTIONS:
        context_ids = rag.retrieve(q)[:k]  # vector top 20 (reranked when on), keep k
        gold = gold_chunk_ids(q, chunk_size, rag.live)
        try:
            recall = recall_at_k(context_ids, gold, k)
        except NotImplementedError:
            recall = "TODO"
        answer = rag.answer(q, context_ids)
        run.results.append(Result(q, context_ids, gold, recall, answer, grade(q, answer)))
    return run


# ----------------------------------------------------------------------------
# Print
# ----------------------------------------------------------------------------
def fmt_recall(run: Run) -> str:
    if run.recall_todo:
        return "TODO"
    return f"{run.gold_found}/{run.gold_total} = {run.gold_found / run.gold_total:.2f}"


def fmt_gold(r: Result) -> str:
    if not r.gold:
        return "no gold"
    if r.recall == "TODO":
        return "TODO"
    return f"{round(r.recall * len(r.gold))}/{len(r.gold)}"


def print_table(runs: list[Run]) -> None:
    kind = "measured" if runs[0].live else "simulated"
    cols = [("chunk_size", lambda r: f"{r.chunk_size:,}"), ("k", lambda r: str(r.k)),
            ("rerank", lambda r: r.rerank if r.rerank == "off" else f"on ({FIRST_STAGE_K}->{r.k})"),
            ("recall@k", fmt_recall),
            ("faithfulness", lambda r: "n/a" if r.faithfulness is None else f"{r.faithfulness:.2f}"),
            ("correct", lambda r: f"{r.correct}/{len(r.results)}"),
            ("context_tokens", lambda r: f"{r.mean('input_tokens') - PROMPT_OVERHEAD_TOK:,.0f}"
             if not r.live else f"{r.mean('input_tokens'):,.0f} (prompt)"),
            (f"latency_ms ({kind})", lambda r: f"{r.mean('latency_ms'):,.0f}"),
            ("usd/1k q", lambda r: f"{r.cost_usd_per_1000:.3f}"),
            ("failing_ids", lambda r: ",".join(x.question["id"] for x in r.failing) or "-")]
    widths = [max(len(name), *(len(fn(r)) for r in runs)) for name, fn in cols]
    print()
    print("  ".join(f"{name:>{w}}" for (name, _), w in zip(cols, widths)))
    for r in runs:
        print("  ".join(f"{fn(r):>{w}}" for (_, fn), w in zip(cols, widths)))
    print()
    if runs[0].live:
        print("Live run: chunks are cut by words, not tokens; tokens are the usage the endpoint reports and")
        print("latency is wall-clock per question. Faithfulness needs a judge (lesson 8): not scored live.")
    else:
        print("Offline run. Rankings, answers, statement labels, token counts and latency are fixture")
        print("design values (simulated), not measurements of a real retriever or model.")
    print(f"recall@k = gold passages in the k chunks the model sees / all gold passages (q10 has none).")
    print(f"usd/1k q = cost per 1,000 questions: tokens x Mistral Small 4 list price ({PRICE_INPUT_USD_PER_MTOK:.2f} USD "
          f"per 1M input,")
    print(f"{PRICE_OUTPUT_USD_PER_MTOK:.2f} USD per 1M output tokens, recorded 2026-11-12 from "
          "docs.mistral.ai/inference/pricing; prices change).")
    print("The reranker and the embeddings are not priced.")
    if runs[0].recall_todo:
        print("note: recall@k shows TODO until you implement recall_at_k() in lab.py. Confirm with uv run check.py.")


def print_failures(run: Run) -> None:
    rr = "off" if run.rerank == "off" else "on"
    print(f"\nFailing questions: chunk_size {run.chunk_size}, k {run.k}, rerank {rr}")
    rows = [(r.question["id"], fmt_gold(r), r.answer.failure_point or "-", r.answer.text) for r in run.failing]
    print(f"{'qid':<4}  {'gold in top-k':>13}  {'failure':<7}  answer")
    for qid, gold, fp, text in rows:
        text = text if len(text) <= 96 else text[:93] + "..."
        print(f"{qid:<4}  {gold:>13}  {fp:<7}  {text}")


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
    p = argparse.ArgumentParser(description="Lab 06: chunk size, top-k and a reranker vs recall@k and faithfulness.")
    p.add_argument("--chunk-size", type=int, choices=CHUNK_SIZES, default=300, help="chunk length in tokens")
    p.add_argument("--k", type=int, choices=TOP_KS, default=3, help="chunks that reach the context window")
    p.add_argument("--rerank", choices=["off", "on"], default="off",
                   help=f"rerank the first-stage top {FIRST_STAGE_K}, keep the top k")
    p.add_argument("--sweep", choices=list(SWEEPS), help="run one experiment's settings side by side")
    p.add_argument("--live", action="store_true", help="call real models instead of the fixtures")
    p.add_argument("--model", help=f"chat model for --live (default {DEFAULT_MODEL})")
    p.add_argument("--embed-model", help=f"embedding model for --live (default {DEFAULT_EMBED_MODEL})")
    p.add_argument("--base-url", help=f"OpenAI-compatible endpoint (default {DEFAULT_BASE_URL})")
    args = p.parse_args()

    configs = SWEEPS[args.sweep] if args.sweep else [(args.chunk_size, args.k, args.rerank)]
    make_rag = None
    if args.live:
        if any(rr == "on" for _, _, rr in configs):
            p.error("--rerank on is offline only: the lab has no live reranker (none is named in its sources)")
        load_dotenv()
        api_key = os.environ.get("MISTRAL_API_KEY")
        if not args.base_url and not api_key:
            p.error("--live needs MISTRAL_API_KEY (put it in a .env file at the repo root), "
                    "or --base-url for a local OpenAI-compatible server")
        if args.base_url:
            api_key = None  # MISTRAL_API_KEY goes to the default endpoint only
        make_rag = lambda size, k: LiveRAG(args.base_url or DEFAULT_BASE_URL, args.model or DEFAULT_MODEL,
                                           args.embed_model or DEFAULT_EMBED_MODEL, api_key, size, k)
    else:
        if args.model or args.base_url or args.embed_model:
            p.error("--model, --embed-model and --base-url only apply with --live")
        missing = [c for c in configs if c not in OFFLINE_RUNS]
        if missing:
            listed = ", ".join(f"--chunk-size {s} --k {k} --rerank {r}" for s, k, r in OFFLINE_RUNS)
            p.error(f"no offline fixture for that combination. Offline runs: {listed}")

    runs = [execute(s, k, r, make_rag(s, k) if make_rag else None) for s, k, r in configs]
    for run in runs:
        print_failures(run)
    print_table(runs)


if __name__ == "__main__":
    main()
