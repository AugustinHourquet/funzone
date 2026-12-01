"""Lesson 0002 exercise: MLA weight absorption, cache the latent only.

Goal
----
In multi-head latent attention (MLA) the cache holds one small latent vector
c per token (size D_C) instead of H keys and H values. Keys and values are
recovered by up-projections:   k_h = c @ W_UK[h]    v_h = c @ W_UV[h]
The trick: fold the up-projections into the neighbouring weights ("absorb")
so keys and values are never materialised at decode time.

Implement `absorb` and `decode_absorbed` and check they match the naive route
that up-projects the whole cache. (RoPE is left out here; lesson 0002 explains
why the paper adds a separate "decoupled" RoPE part.)

Run it:
    uv run python learnzone/LLM101/02-attention-mqa-gqa-mla/exercises/l0002_mla_absorption.py

Shapes (T = cached tokens, D = D_MODEL, H = N_HEADS, Dh = D_HEAD, C = D_C)
--------------------------------------------------------------------------
    x      (D,)          hidden state of the NEW token
    cache  (T, C)        latent vectors c of all T tokens (incl. the new one)
    W_Q    (H, D, Dh)    query projection of head h
    W_UK   (H, C, Dh)    key up-projection of head h
    W_UV   (H, C, Dh)    value up-projection of head h
    W_O    (H, Dh, D)    slice of the output projection that head h feeds
    W_QK   (H, D, C)     absorbed:  W_Q[h] @ W_UK[h].T
    W_VO   (H, C, D)     absorbed:  W_UV[h] @ W_O[h]
    return (D,)          attention output for the new token, summed over heads

Why it works (one head):  score_j = q . k_j = (x W_Q)(c_j W_UK)^T
                                   = x (W_Q W_UK^T) c_j^T      <- uses c_j directly
                          out = sum_j p_j (c_j W_UV) W_O = (sum_j p_j c_j) (W_UV W_O)

Hints and a reference solution live in lessons/0002-mla-latent-attention.html.
"""

import numpy as np

D_MODEL, N_HEADS, D_HEAD, D_C = 24, 4, 6, 5   # note D_C < N_HEADS * D_HEAD = 24


def softmax(s: np.ndarray) -> np.ndarray:
    s = s - s.max(axis=-1, keepdims=True)
    e = np.exp(s)
    return e / e.sum(axis=-1, keepdims=True)


def decode_naive(x, cache, W_Q, W_UK, W_UV, W_O) -> np.ndarray:
    """Reference: up-project the WHOLE cache into keys and values, per head."""
    out = np.zeros(D_MODEL)
    for h in range(N_HEADS):
        q = x @ W_Q[h]                       # (Dh,)
        K = cache @ W_UK[h]                  # (T, Dh)  materialised keys
        V = cache @ W_UV[h]                  # (T, Dh)  materialised values
        p = softmax(K @ q / np.sqrt(D_HEAD))  # (T,)
        out += (p @ V) @ W_O[h]              # (D,)
    return out


# ---------------------------------------------------------------------------
# YOUR TURN
# ---------------------------------------------------------------------------
def absorb(W_Q, W_UK, W_UV, W_O) -> tuple[np.ndarray, np.ndarray]:
    """Fold up-projections into neighbours. Done once, offline.

    Returns (W_QK, W_VO):
      W_QK: (H, D, C)  with W_QK[h] = W_Q[h] @ W_UK[h].T
      W_VO: (H, C, D)  with W_VO[h] = W_UV[h] @ W_O[h]
    Never touch the cache here.
    """
    raise NotImplementedError("Your code here")


def decode_absorbed(x, cache, W_QK, W_VO) -> np.ndarray:
    """Attention for the new token reading ONLY the latent cache.

    x: (D,)   cache: (T, C)   W_QK: (H, D, C)   W_VO: (H, C, D)
    For each head: score against the latent directly, softmax, average the
    latents, then map to the output with W_VO. Sum over heads. Return (D,).
    Never compute cache @ W_UK or cache @ W_UV. Scale scores by sqrt(D_HEAD).
    """
    raise NotImplementedError("Your code here")


# ---------------------------------------------------------------------------
# Checker. No need to edit below this line.
# ---------------------------------------------------------------------------
def main() -> None:
    rng = np.random.default_rng(0)
    T = 7
    s = 1 / np.sqrt(D_MODEL)
    W_Q = rng.normal(size=(N_HEADS, D_MODEL, D_HEAD)) * s
    W_UK = rng.normal(size=(N_HEADS, D_C, D_HEAD)) * s
    W_UV = rng.normal(size=(N_HEADS, D_C, D_HEAD)) * s
    W_O = rng.normal(size=(N_HEADS, D_HEAD, D_MODEL)) * s
    W_DKV = rng.normal(size=(D_MODEL, D_C)) * s     # down-projection h -> c
    X = rng.normal(size=(T, D_MODEL))
    cache = X @ W_DKV                                # (T, D_C): all we store
    x = X[-1]

    W_QK, W_VO = absorb(W_Q, W_UK, W_UV, W_O)
    shapes_ok = W_QK.shape == (N_HEADS, D_MODEL, D_C) and W_VO.shape == (N_HEADS, D_C, D_MODEL)
    print(f"absorbed shapes (H, D, C) and (H, C, D)  ->  {'OK' if shapes_ok else 'MISMATCH'}")

    want = decode_naive(x, cache, W_Q, W_UK, W_UV, W_O)
    got = decode_absorbed(x, cache, W_QK, W_VO)
    out_ok = got.shape == (D_MODEL,) and np.allclose(got, want)
    print(f"absorbed output equals naive output     ->  {'OK' if out_ok else 'MISMATCH'}")

    mha = 2 * N_HEADS * D_HEAD
    print()
    print(f"cache per token per layer: MHA stores {mha} numbers, this MLA stores {D_C}  ({mha / D_C:.1f}x smaller)")
    print("Matches, with no key or value ever materialised." if shapes_ok and out_ok else "Not yet. Check each head's shapes.")


if __name__ == "__main__":
    main()
