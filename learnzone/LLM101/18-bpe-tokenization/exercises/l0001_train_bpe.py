"""Lesson 0001 exercise: train byte-level BPE from scratch.

Goal
----
Implement `get_stats` and `merge`, then let the provided `train` loop run N
merges on a text. The checker compares the learned merges and the compression
ratio against known answers.

Run it (from the repo root):
    uv run python learnzone/LLM101/18-bpe-tokenization/exercises/l0001_train_bpe.py

Data shapes (plain Python, no numpy needed)
-------------------------------------------
ids:    list[int]               token ids, e.g. [116, 104, 101, 32]
pair:   tuple[int, int]         two adjacent ids, e.g. (116, 104)
stats:  dict[tuple, int]        {(116, 104): 4, (104, 101): 4, ...}
merges: dict[tuple, int]        {(97, 116): 256, (101, 32): 257, ...}
                                pair -> the new token id it was merged into

Tie-breaking rule (so everyone gets the same answer): when several pairs have
the same top count, take the one that appears FIRST in the sequence. If
`get_stats` inserts pairs into its dict in order of first appearance, then
Python's `max(stats, key=stats.get)` does exactly that.

Hints and a reference solution live in lessons/0001-why-subword-and-bpe-training.html.
"""


def get_stats(ids: list[int]) -> dict[tuple[int, int], int]:
    """Count how often each adjacent pair occurs.

    ids: [1, 2, 3, 1, 2]  ->  {(1, 2): 2, (2, 3): 1, (3, 1): 1}

    Insert pairs in order of first appearance (a normal dict does this).
    """
    raise NotImplementedError("Your code here")


def merge(ids: list[int], pair: tuple[int, int], new_id: int) -> list[int]:
    """Replace every non-overlapping occurrence of `pair` with `new_id`.

    merge([1, 2, 3, 1, 2], (1, 2), 99)  ->  [99, 3, 99]
    merge([7, 7, 7],       (7, 7), 99)  ->  [99, 7]      (scan left to right)

    Returns a NEW list; do not modify `ids` in place.
    """
    raise NotImplementedError("Your code here")


# ---------------------------------------------------------------------------
# Provided: the training loop (this is the algorithm from the lesson).
# ---------------------------------------------------------------------------
def train(text: str, num_merges: int) -> tuple[dict[tuple[int, int], int], list[int]]:
    """Return (merges, final_ids). Vocabulary size = 256 + num_merges."""
    ids = list(text.encode("utf-8"))  # start from raw bytes, values 0..255
    merges: dict[tuple[int, int], int] = {}
    for i in range(num_merges):
        stats = get_stats(ids)
        pair = max(stats, key=stats.get)  # most frequent; ties -> first seen
        new_id = 256 + i
        ids = merge(ids, pair, new_id)
        merges[pair] = new_id
    return merges, ids


# ---------------------------------------------------------------------------
# Checker. No need to edit below this line.
# ---------------------------------------------------------------------------
TEXT = "the cat sat on the mat. the cat ate the rat."

EXPECTED_MERGES = {
    (97, 116): 256,   # "a" + "t"            -> "at"
    (101, 32): 257,   # "e" + " "            -> "e "
    (116, 104): 258,  # "t" + "h"            -> "th"
    (258, 257): 259,  # "th" + "e "          -> "the "
    (256, 32): 260,   # "at" + " "           -> "at "
    (259, 99): 261,   # "the " + "c"         -> "the c"
    (261, 260): 262,  # "the c" + "at "      -> "the cat "
    (256, 46): 263,   # "at" + "."           -> "at."
    (262, 115): 264,  # "the cat " + "s"     -> "the cat s"
    (264, 260): 265,  # "the cat s" + "at "  -> "the cat sat "
}


def check(label: str, ok: bool) -> bool:
    print(f"{label}: {'OK' if ok else 'MISMATCH'}")
    return ok


def main() -> None:
    all_ok = True

    # 1. get_stats
    stats = get_stats([1, 2, 3, 1, 2])
    all_ok &= check("get_stats counts pairs", stats == {(1, 2): 2, (2, 3): 1, (3, 1): 1})
    all_ok &= check("get_stats keeps first-seen order", list(stats) == [(1, 2), (2, 3), (3, 1)])

    # 2. merge
    all_ok &= check("merge replaces a pair", merge([1, 2, 3, 1, 2], (1, 2), 99) == [99, 3, 99])
    all_ok &= check("merge handles overlap [7,7,7]", merge([7, 7, 7], (7, 7), 99) == [99, 7])
    original = [5, 6, 5, 6]
    merge(original, (5, 6), 99)
    all_ok &= check("merge does not mutate its input", original == [5, 6, 5, 6])

    # 3. small training run with a tie ("aaabdaaabac", Wikipedia's BPE example)
    m, ids = train("aaabdaaabac", 3)
    all_ok &= check(
        "train 'aaabdaaabac', 3 merges",
        m == {(97, 97): 256, (256, 97): 257, (257, 98): 258} and ids == [258, 100, 258, 97, 99],
    )

    # 4. the lesson's text, 10 merges
    merges, ids = train(TEXT, 10)
    n_bytes = len(TEXT.encode("utf-8"))
    all_ok &= check("learned merges match", merges == EXPECTED_MERGES)
    all_ok &= check("final length is 14 tokens", len(ids) == 14)
    ratio = n_bytes / len(ids) if ids else 0.0
    all_ok &= check("compression ratio is 44 / 14 = 3.14", abs(ratio - 44 / 14) < 1e-9)

    print()
    print(f"bytes: {n_bytes}   tokens after 10 merges: {len(ids)}   vocab size: {256 + 10}")
    print(f"compression ratio (bytes per token): {ratio:.2f}")
    if all_ok:
        print("\nAll checks pass. You just trained a tokenizer.")
    else:
        print("\nSome checks failed. Re-read the docstrings, especially the tie-breaking rule.")


if __name__ == "__main__":
    main()
