"""Lesson 0002 exercise: encode and decode with learned BPE merges.

Goal
----
Training gave us `merges` (pair -> new id). Now use them:

  decode(ids, vocab)    ids -> str      (bytes in, string out)
  encode(text, merges)  str -> ids      (apply merges in RANK order)

then verify the round trip decode(encode(s)) == s on several strings,
including non-ASCII text and emoji.

Run it (from the repo root):
    uv run python learnzone/LLM101/18-bpe-tokenization/exercises/l0002_encode_decode.py

Data shapes (plain Python)
--------------------------
ids:    list[int]               token ids
merges: dict[tuple, int]        (a, b) -> new_id. Ids are assigned 256, 257, ...
                                so a SMALLER new_id means an EARLIER merge.
vocab:  dict[int, bytes]        id -> the bytes that token stands for.
                                vocab[116] == b"t", vocab[256] == b"at", ...

Encoding rule: start from the UTF-8 bytes of the text. Repeatedly look at all
adjacent pairs that exist in `merges`, pick the one with the LOWEST new_id
(the earliest-learned merge), and merge it everywhere. Stop when no adjacent
pair is in `merges`.

Decoding rule: look up each id's bytes in `vocab`, join them, then decode the
joined bytes as UTF-8. Use errors="replace" so a lone bad byte gives "\\ufffd"
instead of crashing.

Hints and a reference solution live in lessons/0002-encoding-and-quirks.html.
"""


# ---------------------------------------------------------------------------
# Provided: everything from lesson 1.
# ---------------------------------------------------------------------------
def get_stats(ids: list[int]) -> dict[tuple[int, int], int]:
    stats: dict[tuple[int, int], int] = {}
    for pair in zip(ids, ids[1:]):
        stats[pair] = stats.get(pair, 0) + 1
    return stats


def merge(ids: list[int], pair: tuple[int, int], new_id: int) -> list[int]:
    out, i = [], 0
    while i < len(ids):
        if i < len(ids) - 1 and (ids[i], ids[i + 1]) == pair:
            out.append(new_id)
            i += 2
        else:
            out.append(ids[i])
            i += 1
    return out


def train(text: str, num_merges: int) -> tuple[dict[tuple[int, int], int], dict[int, bytes]]:
    ids = list(text.encode("utf-8"))
    merges: dict[tuple[int, int], int] = {}
    vocab = {i: bytes([i]) for i in range(256)}
    for i in range(num_merges):
        stats = get_stats(ids)
        pair = max(stats, key=stats.get)
        new_id = 256 + i
        ids = merge(ids, pair, new_id)
        merges[pair] = new_id
        vocab[new_id] = vocab[pair[0]] + vocab[pair[1]]
    return merges, vocab


# ---------------------------------------------------------------------------
# YOUR TURN
# ---------------------------------------------------------------------------
def decode(ids: list[int], vocab: dict[int, bytes]) -> str:
    """ids: e.g. [262, 115, 97]  ->  the string those tokens stand for.

    Steps: join vocab[i] for each id (bytes), then bytes.decode("utf-8", ...).
    """
    raise NotImplementedError("Your code here")


def encode(text: str, merges: dict[tuple[int, int], int]) -> list[int]:
    """text -> list of token ids, using the learned merges in rank order.

    Steps:
      1. ids = list(text.encode("utf-8"))
      2. while there are at least 2 ids:
           stats = get_stats(ids)
           pair  = the key of `stats` with the smallest merges.get(pair, inf)
           if pair is not in merges: stop
           ids = merge(ids, pair, merges[pair])
    """
    raise NotImplementedError("Your code here")


# ---------------------------------------------------------------------------
# Checker. No need to edit below this line.
# ---------------------------------------------------------------------------
TRAIN_TEXT = "the cat sat on the mat. the cat ate the rat."


def check(label: str, ok: bool) -> bool:
    print(f"{label}: {'OK' if ok else 'MISMATCH'}")
    return ok


def main() -> None:
    merges, vocab = train(TRAIN_TEXT, 10)
    all_ok = True

    # Known answers
    all_ok &= check("encode('') is empty", encode("", merges) == [])
    all_ok &= check("no merge applies: 'xyz' stays bytes", encode("xyz", merges) == [120, 121, 122])
    all_ok &= check("'é' is two UTF-8 bytes", encode("é", merges) == [195, 169])
    all_ok &= check("training text -> 14 tokens", len(encode(TRAIN_TEXT, merges)) == 14)
    all_ok &= check("'that' -> 'th' + 'at'", encode("that", merges) == [258, 256])
    all_ok &= check(
        "'the rat sat on a mat' (rank order matters)",
        encode("the rat sat on a mat", merges) == [259, 114, 260, 115, 260, 111, 110, 32, 97, 32, 109, 256],
    )
    all_ok &= check("decode([264, 256]) is 'the cat sat'", decode([264, 256], vocab) == "the cat sat")
    all_ok &= check("decode lone bad byte -> U+FFFD", decode([0xE6], vocab) == "�")

    # Round trips
    samples = [
        "the cat sat on the mat.",
        "",
        "hello world",
        "naïve café",
        "日本語のテキスト",
        "emoji 🙂 and tabs\tand\nnewlines",
        "  leading and  double  spaces ",
    ]
    print()
    for s in samples:
        ids = encode(s, merges)
        back = decode(ids, vocab)
        n_bytes = len(s.encode("utf-8"))
        ok = back == s
        all_ok &= ok
        print(f"round trip {s!r:<42} chars={len(s):>2} bytes={n_bytes:>2} tokens={len(ids):>2}  {'OK' if ok else 'MISMATCH'}")

    print()
    if all_ok:
        print("All checks pass. Note how non-ASCII text stays at ~1 token per byte: the merges never saw it.")
    else:
        print("Some checks failed. Check the rank-order rule (lowest new_id first) and errors='replace'.")


if __name__ == "__main__":
    main()
