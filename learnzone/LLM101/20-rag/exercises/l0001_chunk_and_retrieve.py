"""Lesson 0001 exercise: chunk a text with overlap, then retrieve by cosine.

Goal
----
Implement the two core steps of a RAG index in NumPy:

1. `chunk_words`   split a list of words into overlapping chunks.
2. `top_k_cosine`  return the ids of the k vectors most cosine-similar to a query.

Run it (from the repo root):
    uv run python learnzone/LLM101/20-rag/exercises/l0001_chunk_and_retrieve.py

You are done when every line prints OK.
Hints and a reference solution live in lessons/0001-the-rag-pipeline.html.
"""

import numpy as np


# ---------------------------------------------------------------------------
# YOUR TURN, part 1: chunking with overlap.
# ---------------------------------------------------------------------------
def chunk_words(words: list[str], size: int, overlap: int) -> list[list[str]]:
    """Split `words` into chunks of at most `size` words; neighbours share `overlap` words.

    words:   list of n strings, e.g. ["w0", "w1", ...]
    size:    maximum words per chunk (size >= 1)
    overlap: words shared by consecutive chunks (0 <= overlap < size)

    Returns a list of chunks; each chunk is a list of words (a slice of `words`).

    Rules:
      - the stride between chunk starts is size - overlap
      - chunk i covers words[i * stride : i * stride + size]
      - stop right after the first chunk whose end reaches len(words)
        (so you never emit a chunk made only of words already covered)
      - an empty `words` gives []

    Example: 11 words, size=4, overlap=1  ->  stride 3  ->  chunks cover
             words[0:4], words[3:7], words[6:10], words[9:11]
    """
    raise NotImplementedError("Your code here")


# ---------------------------------------------------------------------------
# YOUR TURN, part 2: top-k cosine retrieval.
# ---------------------------------------------------------------------------
def top_k_cosine(
    query: np.ndarray, doc_vecs: np.ndarray, doc_ids: list[str], k: int
) -> list[str]:
    """Return the ids of the k documents most cosine-similar to the query, best first.

    query:    shape (D,)    the query embedding
    doc_vecs: shape (N, D)  one embedding per row (NOT normalised: lengths differ)
    doc_ids:  list of N ids, doc_ids[i] belongs to doc_vecs[i]
    k:        how many ids to return (k <= N)

    Returns a list of k ids (plain Python strings).

    Reminder: cosine(a, b) = (a . b) / (|a| |b|). Divide by the vector lengths, or
    plain dot product will favour long vectors. Useful: np.linalg.norm(x, axis=1),
    np.argsort (ascending, so negate the scores or reverse the result).
    """
    raise NotImplementedError("Your code here")


# ---------------------------------------------------------------------------
# Checker. No need to edit below this line.
# ---------------------------------------------------------------------------
def check(label: str, got, want) -> bool:
    ok = got == want
    print(f"{'OK      ' if ok else 'MISMATCH'}  {label}")
    if not ok:
        print(f"          got:  {got}")
        print(f"          want: {want}")
    return ok


def main() -> None:
    all_ok = True

    # --- chunking ---------------------------------------------------------
    words = [f"w{i}" for i in range(11)]
    got = chunk_words(words, size=4, overlap=1)
    want = [words[0:4], words[3:7], words[6:10], words[9:11]]
    all_ok &= check("chunk_words(11 words, size 4, overlap 1)", got, want)

    words10 = [f"w{i}" for i in range(10)]
    got = chunk_words(words10, size=5, overlap=0)
    want = [words10[0:5], words10[5:10]]
    all_ok &= check("chunk_words(10 words, size 5, overlap 0) -> 2 chunks", got, want)

    got = chunk_words(words10, size=4, overlap=2)
    want = [words10[0:4], words10[2:6], words10[4:8], words10[6:10]]
    all_ok &= check("chunk_words(10 words, size 4, overlap 2) -> no redundant tail", got, want)

    all_ok &= check("chunk_words(3 words, size 5) -> one short chunk",
                    chunk_words(["a", "b", "c"], size=5, overlap=1), [["a", "b", "c"]])
    all_ok &= check("chunk_words([]) -> []", chunk_words([], size=4, overlap=1), [])

    # --- retrieval --------------------------------------------------------
    # Toy 3-D embeddings. Axes: (pets, money, space). Note c4 is long and off-topic.
    ids = ["c0", "c1", "c2", "c3", "c4"]
    vecs = np.array([
        [4.0, 0.2, 0.0],    # c0: pets
        [0.1, 3.0, 0.5],    # c1: money
        [0.0, 0.3, 2.0],    # c2: space
        [1.0, 1.0, 0.0],    # c3: pets + money
        [10.0, 10.0, 50.0], # c4: long vector, mostly space
    ])
    q_pm = np.array([1.0, 0.8, 0.0])  # pets-and-money question
    q_sp = np.array([0.0, 0.2, 1.0])  # space question

    all_ok &= check("top-3 for the pets+money query", top_k_cosine(q_pm, vecs, ids, 3), ["c3", "c0", "c1"])
    all_ok &= check("top-2 for the space query", top_k_cosine(q_sp, vecs, ids, 2), ["c2", "c4"])
    all_ok &= check("full ranking, pets+money query", top_k_cosine(q_pm, vecs, ids, 5),
                    ["c3", "c0", "c1", "c4", "c2"])

    print()
    if all_ok:
        print("All checks passed. You just built the index-and-retrieve core of a RAG system.")
    else:
        print("Some checks failed. Hint: if c4 shows up first, you used a plain dot product.")


if __name__ == "__main__":
    main()
