"""Lesson 0002 exercise: a SwiGLU feed-forward block and its parameter count.

Goal
----
1. Implement `swiglu_ffn`:      out = ( swish(x @ W) * (x @ V) ) @ W2
2. Implement `swiglu_hidden`:   the hidden size that keeps the parameter count
   (almost) equal to a standard FFN with hidden size 4 * d.

Shapes (n tokens, model width d, hidden width h):
    x  : (n, d)
    W  : (d, h)     "gate" projection  (goes through swish)
    V  : (d, h)     "up" projection    (stays linear)
    W2 : (h, d)     "down" projection
    out: (n, d)

    swish(z) = z * sigmoid(z) = z / (1 + exp(-z))
    `*` is the element-wise product (the paper writes it as a circled dot).

Parameter counting (no biases, as in the papers):
    standard FFN : 2 matrices of size d x 4d      -> 2 * d * 4d = 8 d^2
    SwiGLU FFN   : 3 matrices of size d x h       -> 3 * d * h
    Equal when   : h = (2/3) * 4d  (round DOWN to an int here)

Run it (from the repo root):
    uv run python learnzone/LLM101/06-rmsnorm-swiglu/exercises/l0002_swiglu_ffn.py

Hints and a reference solution live in lessons/0002-swiglu-and-the-two-thirds-rule.html.
"""

import numpy as np


def swish(z: np.ndarray) -> np.ndarray:
    """z * sigmoid(z), element-wise. Same shape as z."""
    raise NotImplementedError("Your code here")


def swiglu_ffn(x: np.ndarray, W: np.ndarray, V: np.ndarray, W2: np.ndarray) -> np.ndarray:
    """x: (n, d), W: (d, h), V: (d, h), W2: (h, d) -> (n, d)."""
    raise NotImplementedError("Your code here")


def swiglu_hidden(d: int) -> int:
    """Hidden size h = (2/3) * 4d, rounded down to an int."""
    raise NotImplementedError("Your code here")


# ---------------------------------------------------------------------------
# Checker. No need to edit below this line.
# ---------------------------------------------------------------------------
def report(name: str, ok: bool) -> bool:
    print(f"{name:<60} {'OK' if ok else 'MISMATCH'}")
    return bool(ok)


def standard_ffn_params(d: int) -> int:
    return 2 * d * (4 * d)


def swiglu_params(W: np.ndarray, V: np.ndarray, W2: np.ndarray) -> int:
    return W.size + V.size + W2.size


def slow_reference(x, W, V, W2):
    """One token at a time, with plain Python math. Slow but obviously right."""
    rows = []
    for row in x:
        gate = row @ W
        up = row @ V
        hidden = np.array([gv / (1.0 + np.exp(-gv)) * uv for gv, uv in zip(gate, up)])
        rows.append(hidden @ W2)
    return np.array(rows)


def main() -> None:
    rng = np.random.default_rng(0)
    ok = True

    ok &= report("swish(0) == 0", np.isclose(swish(np.array([0.0]))[0], 0.0))
    ok &= report("swish(1) == 0.7311", np.isclose(swish(np.array([1.0]))[0], 0.7311, atol=1e-4))
    ok &= report("swish(-10) is tiny and negative", -1e-3 < swish(np.array([-10.0]))[0] < 0)

    n, d = 4, 96
    h = swiglu_hidden(d)
    ok &= report(f"swiglu_hidden(96) == 256   (got {h})", h == 256)

    W, V = rng.normal(size=(d, h)), rng.normal(size=(d, h))
    W2 = rng.normal(size=(h, d))
    x = rng.normal(size=(n, d))
    out = swiglu_ffn(x, W, V, W2)
    ok &= report("swiglu_ffn: output shape is (4, 96)", out.shape == (n, d))
    ok &= report("swiglu_ffn: matches the slow reference", np.allclose(out, slow_reference(x, W, V, W2)))
    ok &= report("swiglu_ffn: zero gate -> zero output", np.allclose(swiglu_ffn(x, np.zeros((d, h)), V, W2), 0))

    print()
    print(f"{'d':>6} {'4d FFN params':>16} {'SwiGLU h':>10} {'SwiGLU params':>16} {'ratio':>8}")
    for dd in (96, 512, 4096):
        hh = swiglu_hidden(dd)
        std, sw = standard_ffn_params(dd), 3 * dd * hh
        print(f"{dd:>6} {std:>16,} {hh:>10,} {sw:>16,} {sw / std:>8.5f}")
        ok &= report(f"d={dd}: params within 0.1% of the standard FFN", abs(sw / std - 1) < 1e-3)
    ok &= report("d=96: counts match exactly", 3 * 96 * swiglu_hidden(96) == standard_ffn_params(96))
    ok &= report("counted from real arrays (d=96)", swiglu_params(W, V, W2) == standard_ffn_params(96))

    print()
    print("All checks passed. Nice work." if ok else "Some checks failed. Re-read the shapes in the docstring.")


if __name__ == "__main__":
    main()
