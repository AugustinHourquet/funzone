"""Lesson 0002 exercise: tiled attention with an online softmax, in NumPy.

Goal
----
Implement `tiled_attention(Q, K, V, br, bc)` so it matches ordinary
softmax attention while NEVER building an (n, n) score matrix: only
(br, bc) tiles of scores exist at any moment.

Shapes (one head, no mask):
    Q: (n, d)   K: (n, d)   V: (n, d)   ->   O: (n, d)

Structure (FlashAttention's loop order, Dao et al. 2022, Algorithm 1,
with the loops swapped as in FlashAttention-2 so each Q block finishes
before the next starts):
    for each Q block  Qi = Q[i:i+br]                     # (rows, d)
        m = full(rows, -inf)    running row max          # (rows,)
        l = zeros(rows)         running row sum          # (rows,)
        O = zeros((rows, d))    UNNORMALISED running output
        for each K/V block  Kj, Vj = K[j:j+bc], V[j:j+bc]  # (cols, d)
            S = score_tile(Qi, Kj)                       # (rows, cols)
            ... YOUR update of m, l, O ...
        Oi = O / l[:, None]                              # normalise once, at the end

The update, for one tile (all row-wise):
    m_new = max(m, rowmax(S))
    P     = exp(S - m_new[:, None])                      # (rows, cols)
    scale = exp(m - m_new)                               # rescales the OLD state
    l     = l * scale + rowsum(P)
    O     = O * scale[:, None] + P @ Vj
    m     = m_new                                        # remember it for the next tile

Run it:
    uv run python learnzone/LLM101/05-flashattention/exercises/l0002_online_softmax_attention.py

You are done when every line prints OK. Hints are in the lesson.
"""

import numpy as np

rng = np.random.default_rng(0)

# Largest score tile ever built (rows * cols). Used by the checker.
biggest_tile = {"size": 0}


def score_tile(Qi: np.ndarray, Kj: np.ndarray) -> np.ndarray:
    """Scaled scores for one tile. Qi: (rows, d), Kj: (cols, d) -> (rows, cols)."""
    S = Qi @ Kj.T / np.sqrt(Qi.shape[1])
    biggest_tile["size"] = max(biggest_tile["size"], S.size)
    return S


def reference_attention(Q: np.ndarray, K: np.ndarray, V: np.ndarray) -> np.ndarray:
    """Standard attention: materialises the full (n, n) matrix. (n, d) -> (n, d)."""
    S = Q @ K.T / np.sqrt(Q.shape[1])  # (n, n)
    S = S - S.max(axis=1, keepdims=True)
    P = np.exp(S)
    P = P / P.sum(axis=1, keepdims=True)
    return P @ V


# ---------------------------------------------------------------------------
# YOUR TURN
# ---------------------------------------------------------------------------
def tiled_attention(Q: np.ndarray, K: np.ndarray, V: np.ndarray, br: int, bc: int) -> np.ndarray:
    """Online-softmax tiled attention.

    Q, K, V: (n, d) float arrays. br: Q rows per block. bc: K/V rows per block.
    n need not be a multiple of br or bc: slices like Q[i:i+br] just come out
    shorter at the end.
    Returns O: (n, d).

    Rules: only call score_tile for scores (it records the tile size), and
    never form Q @ K.T for the whole matrices.
    """
    n, d = Q.shape
    O_out = np.zeros((n, d))
    for i in range(0, n, br):
        Qi = Q[i : i + br]  # (rows, d)
        rows = Qi.shape[0]
        m = np.full(rows, -np.inf)  # (rows,)
        l = np.zeros(rows)  # (rows,)
        O = np.zeros((rows, d))  # (rows, d), not yet divided by l
        for j in range(0, n, bc):
            Kj = K[j : j + bc]  # (cols, d)
            Vj = V[j : j + bc]  # (cols, d)
            S = score_tile(Qi, Kj)  # (rows, cols)
            raise NotImplementedError("Your code here")  # update m, l, O
        O_out[i : i + rows] = O / l[:, None]
    return O_out


# ---------------------------------------------------------------------------
# Checker. No need to edit below this line.
# ---------------------------------------------------------------------------
def check(name: str, n: int, d: int, br: int, bc: int, scale: float = 1.0) -> bool:
    Q = rng.normal(size=(n, d)) * scale
    K = rng.normal(size=(n, d)) * scale
    V = rng.normal(size=(n, d))
    biggest_tile["size"] = 0
    got = tiled_attention(Q, K, V, br, bc)
    want = reference_attention(Q, K, V)
    same = got.shape == (n, d) and np.allclose(got, want, atol=1e-9)
    small = biggest_tile["size"] <= br * bc
    print(f"{name:34s} max|diff| = {np.abs(got - want).max():.1e}  "
          f"biggest tile {biggest_tile['size']:5d} (n*n = {n * n})  "
          f"{'OK' if same and small else 'MISMATCH'}")
    return same and small


def main() -> None:
    ok = True
    ok &= check("n=64,  one tile (br=bc=64)", 64, 16, 64, 64)
    ok &= check("n=64,  tiles 16 x 16", 64, 16, 16, 16)
    ok &= check("n=100, ragged tiles 32 x 24", 100, 8, 32, 24)
    ok &= check("n=64,  huge scores (x30)", 64, 16, 16, 8, scale=30.0)
    print()
    if ok:
        print("Tiled online softmax equals full softmax attention. That is exactly why FlashAttention is exact.")
    else:
        print("Mismatch. Check: scale = exp(m_old - m_new) applies to BOTH l and O; divide by l only after the loop.")


if __name__ == "__main__":
    main()
