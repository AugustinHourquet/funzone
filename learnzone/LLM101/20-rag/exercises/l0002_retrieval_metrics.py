"""Lesson 0002 exercise: recall@k, MRR and reciprocal rank fusion.

Goal
----
Implement three small functions and check them against values worked out by hand
(the working is in the comments of `main`).

    recall_at_k  how many of the relevant documents appear in the top k?
    mrr          mean reciprocal rank of the first relevant document, over queries
    rrf          fuse several ranked lists into one (Cormack et al., 2009)

A "ranking" is a plain Python list of document ids, best first, e.g. ["d3", "d1", "d7"].
"Relevant" documents are a Python set of ids, e.g. {"d1", "d2"}.

Run it (from the repo root):
    uv run python learnzone/LLM101/20-rag/exercises/l0002_retrieval_metrics.py

You are done when every line prints OK.
Hints and a reference solution live in lessons/0002-making-rag-good.html.
"""

import math


# ---------------------------------------------------------------------------
# YOUR TURN, part 1: recall@k
# ---------------------------------------------------------------------------
def recall_at_k(ranking: list[str], relevant: set[str], k: int) -> float:
    """Fraction of the relevant documents that appear in the first k of `ranking`.

    ranking:  list of ids, best first (any length)
    relevant: set of ids that are truly relevant (assume it is not empty)
    k:        cut-off (k >= 1)

    Returns a float between 0.0 and 1.0.
    Example: ranking ["d3", "d1", "d7"], relevant {"d1", "d2"}, k=2 -> 1 of 2 found -> 0.5
    """
    raise NotImplementedError("Your code here")


# ---------------------------------------------------------------------------
# YOUR TURN, part 2: MRR
# ---------------------------------------------------------------------------
def mrr(runs: list[tuple[list[str], set[str]]]) -> float:
    """Mean reciprocal rank over several queries.

    runs: one (ranking, relevant) pair per query, same types as above.

    For each query: find the 1-based rank r of the FIRST relevant id in the ranking
    and score 1 / r. If no relevant id is in the ranking, score 0.
    Return the mean of those scores over all queries.
    Example: first relevant at rank 4 -> 0.25.
    """
    raise NotImplementedError("Your code here")


# ---------------------------------------------------------------------------
# YOUR TURN, part 3: reciprocal rank fusion
# ---------------------------------------------------------------------------
def rrf(rankings: list[list[str]], k: int = 60) -> list[tuple[str, float]]:
    """Fuse several rankings. score(d) = sum over rankings of 1 / (k + rank(d)).

    rankings: list of rankings (each a list of ids, best first). Ranks are 1-based:
              the first id in a list has rank 1. A document missing from a ranking
              adds nothing for that ranking.
    k:        the RRF constant (Cormack et al. fixed it at 60)

    Returns a list of (id, score) pairs sorted by score, highest first.
    Ties are broken by id in alphabetical order, so the result is deterministic.
    Hint: build a dict {id: score}, then sort with key=lambda p: (-p[1], p[0]).
    """
    raise NotImplementedError("Your code here")


# ---------------------------------------------------------------------------
# Checker. No need to edit below this line.
# ---------------------------------------------------------------------------
def near(got: float, want: float) -> bool:
    return math.isclose(got, want, rel_tol=1e-9, abs_tol=1e-12)


def report(label: str, ok: bool, got, want) -> bool:
    print(f"{'OK      ' if ok else 'MISMATCH'}  {label}")
    if not ok:
        print(f"          got:  {got}")
        print(f"          want: {want}")
    return ok


def main() -> None:
    all_ok = True

    # --- recall@k ---------------------------------------------------------
    # Ranking [d3, d1, d7, d2, d9]; relevant {d1, d2, d4}.
    #   top 1 = {d3}                  -> 0 of 3 relevant -> 0
    #   top 3 = {d3, d1, d7}          -> d1              -> 1/3
    #   top 5 = {d3, d1, d7, d2, d9}  -> d1, d2          -> 2/3   (d4 never retrieved)
    ranking = ["d3", "d1", "d7", "d2", "d9"]
    relevant = {"d1", "d2", "d4"}
    for k, want in [(1, 0.0), (3, 1 / 3), (5, 2 / 3)]:
        got = recall_at_k(ranking, relevant, k)
        all_ok &= report(f"recall@{k} = {want:.4f}", near(got, want), got, want)

    # --- MRR --------------------------------------------------------------
    #   q1: [a, b, c], relevant {b}  -> first hit at rank 2 -> 1/2
    #   q2: [x, y, z], relevant {x}  -> rank 1              -> 1
    #   q3: [m, n, o], relevant {q}  -> never found         -> 0
    #   MRR = (0.5 + 1 + 0) / 3 = 0.5
    runs = [(["a", "b", "c"], {"b"}), (["x", "y", "z"], {"x"}), (["m", "n", "o"], {"q"})]
    got = mrr(runs)
    all_ok &= report("MRR of three queries = 0.5", near(got, 0.5), got, 0.5)

    #   a single query whose first relevant doc is at rank 4 (a later one at rank 5 is ignored)
    got = mrr([(["a", "b", "c", "d", "e"], {"d", "e"})])
    all_ok &= report("MRR counts only the FIRST relevant rank = 0.25", near(got, 0.25), got, 0.25)

    # --- RRF --------------------------------------------------------------
    # bm25 = [A, B, C], dense = [B, C, D], k = 60
    #   A: 1/61               = 0.016393   (only in bm25, rank 1)
    #   B: 1/62 + 1/61        = 0.032522   (bm25 rank 2, dense rank 1)
    #   C: 1/63 + 1/62        = 0.032002   (bm25 rank 3, dense rank 2)
    #   D: 1/63               = 0.015873   (only in dense, rank 3)
    #   order: B, C, A, D
    fused = rrf([["A", "B", "C"], ["B", "C", "D"]], k=60)
    want = [("B", 1 / 61 + 1 / 62), ("C", 1 / 62 + 1 / 63), ("A", 1 / 61), ("D", 1 / 63)]
    ok = [d for d, _ in fused] == [d for d, _ in want] and all(
        near(g[1], w[1]) for g, w in zip(fused, want)
    )
    all_ok &= report("RRF order B, C, A, D with the hand-computed scores", ok, fused, want)

    # k = 1, rankings [A, B] and [B, A]:  A: 1/2 + 1/3 = 5/6, B: 1/3 + 1/2 = 5/6 -> tie -> A first
    fused = rrf([["A", "B"], ["B", "A"]], k=1)
    want = [("A", 5 / 6), ("B", 5 / 6)]
    ok = [d for d, _ in fused] == ["A", "B"] and all(near(g[1], w[1]) for g, w in zip(fused, want))
    all_ok &= report("RRF with k=1: both documents tie at 5/6, A before B", ok, fused, want)

    # a document ranked 1st by one list but absent from the other still scores
    fused = rrf([["X"], ["Y"]], k=60)
    ok = [d for d, _ in fused] == ["X", "Y"] and near(fused[0][1], 1 / 61)
    all_ok &= report("RRF: ids missing from a list simply add nothing (tie -> X, Y)", ok, fused, "[('X', 1/61), ('Y', 1/61)]")

    print()
    if all_ok:
        print("All values match your hand calculations. These three formulas are interview staples.")
    else:
        print("Some values differ. Re-do the hand calculation in the comments, then compare.")


if __name__ == "__main__":
    main()
