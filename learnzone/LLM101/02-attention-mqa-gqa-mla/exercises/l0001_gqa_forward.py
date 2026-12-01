"""Lesson 0001 exercise: grouped-query attention by repeating K/V heads.

Goal
----
Implement GQA in NumPy and prove it is a dial between two things you know:
  * n_kv_heads == n_heads  ->  plain multi-head attention (MHA)
  * n_kv_heads == 1        ->  multi-query attention (MQA)

Run it:
    uv run python learnzone/LLM101/02-attention-mqa-gqa-mla/exercises/l0001_gqa_forward.py

Shapes (T = tokens, D = D_MODEL, H = n_heads, G = n_kv_heads, Dh = HEAD_DIM)
---------------------------------------------------------------------------
    X      (T, D)         hidden states of T tokens
    W_q    (D, H * Dh)    one query projection per query head, side by side
    W_k    (D, G * Dh)    only G key heads exist
    W_v    (D, G * Dh)    only G value heads exist
    K, V   (G, T, Dh)     per-head keys / values after projection
    out    (T, H * Dh)    heads concatenated

Grouping rule: H must be divisible by G, n_rep = H // G. Query heads
0..n_rep-1 share K/V head 0, the next n_rep share K/V head 1, and so on.
That is exactly what np.repeat(K, n_rep, axis=0) produces.

Hints and a reference solution live in lessons/0001-mha-mqa-gqa.html.
"""

import numpy as np

HEAD_DIM = 4
D_MODEL = 16


def softmax(scores: np.ndarray) -> np.ndarray:
    scores = scores - scores.max(axis=-1, keepdims=True)
    e = np.exp(scores)
    return e / e.sum(axis=-1, keepdims=True)


def causal_attention(Q: np.ndarray, K: np.ndarray, V: np.ndarray) -> np.ndarray:
    """Batched over heads. Q, K, V: (H, T, Dh)  ->  (H, T, Dh)."""
    T = Q.shape[1]
    scores = Q @ K.transpose(0, 2, 1) / np.sqrt(Q.shape[-1])  # (H, T, T)
    future = np.triu(np.ones((T, T), dtype=bool), k=1)
    scores = np.where(future, -np.inf, scores)
    return softmax(scores) @ V


def split_heads(Y: np.ndarray, n_heads: int) -> np.ndarray:
    """(T, n_heads * Dh) -> (n_heads, T, Dh). Given, no need to edit."""
    T = Y.shape[0]
    return Y.reshape(T, n_heads, HEAD_DIM).transpose(1, 0, 2)


# ---------------------------------------------------------------------------
# YOUR TURN
# ---------------------------------------------------------------------------
def repeat_kv(KV: np.ndarray, n_rep: int) -> np.ndarray:
    """Copy each K/V head n_rep times so every query head has its own view.

    KV:    (G, T, Dh)
    n_rep: int, query heads per K/V head (H // G)

    Returns (G * n_rep, T, Dh) where output head h is input head h // n_rep.
    Example: heads [a, b] with n_rep=2 -> [a, a, b, b]  (NOT [a, b, a, b]).
    """
    raise NotImplementedError("Your code here")


def gqa_forward(
    X: np.ndarray, W_q: np.ndarray, W_k: np.ndarray, W_v: np.ndarray,
    n_heads: int, n_kv_heads: int,
) -> np.ndarray:
    """Causal grouped-query attention for T tokens.

    Steps: project, split into heads, repeat K/V heads, attend per head,
    concatenate heads back to (T, H * Dh). Use split_heads, repeat_kv and
    causal_attention from above. Return shape: (T, n_heads * HEAD_DIM).
    """
    raise NotImplementedError("Your code here")


# ---------------------------------------------------------------------------
# Checker. No need to edit below this line.
# ---------------------------------------------------------------------------
def head_by_head(X, W_q, W_k, W_v, n_heads, kv_index) -> np.ndarray:
    """Independent reference: a plain loop, one head at a time.

    kv_index(h) says which K/V head query head h reads. Slices the weights
    directly, so it never calls repeat_kv.
    """
    outs = []
    for h in range(n_heads):
        g = kv_index(h)
        q = X @ W_q[:, h * HEAD_DIM:(h + 1) * HEAD_DIM]
        k = X @ W_k[:, g * HEAD_DIM:(g + 1) * HEAD_DIM]
        v = X @ W_v[:, g * HEAD_DIM:(g + 1) * HEAD_DIM]
        outs.append(causal_attention(q[None], k[None], v[None])[0])
    return np.concatenate(outs, axis=-1)


def cache_numbers(n_kv_heads: int, T: int) -> int:
    """Numbers stored per layer: K and V, each (G, T, Dh)."""
    return 2 * n_kv_heads * T * HEAD_DIM


def main() -> None:
    rng = np.random.default_rng(0)
    H, T = 8, 6
    X = rng.normal(size=(T, D_MODEL))
    scale = 1 / np.sqrt(D_MODEL)
    W_q = rng.normal(size=(D_MODEL, H * HEAD_DIM)) * scale

    # 1) repeat_kv alone
    KV = np.arange(2 * 3 * HEAD_DIM, dtype=float).reshape(2, 3, HEAD_DIM)
    r = repeat_kv(KV, 2)
    ok = r.shape == (4, 3, HEAD_DIM) and np.array_equal(r[0], KV[0]) and np.array_equal(r[1], KV[0]) and np.array_equal(r[2], KV[1]) and np.array_equal(r[3], KV[1])
    print(f"repeat_kv [a, b] -> [a, a, b, b]  ->  {'OK' if ok else 'MISMATCH'}")

    # 2) MHA, GQA, MQA against the head-by-head reference
    all_ok = ok
    for G, label in [(H, "MHA  (G = H)"), (4, "GQA  (G = 4)"), (2, "GQA  (G = 2)"), (1, "MQA  (G = 1)")]:
        W_k = rng.normal(size=(D_MODEL, G * HEAD_DIM)) * scale
        W_v = rng.normal(size=(D_MODEL, G * HEAD_DIM)) * scale
        got = gqa_forward(X, W_q, W_k, W_v, H, G)
        n_rep = H // G
        want = head_by_head(X, W_q, W_k, W_v, H, lambda h: h // n_rep)
        good = got.shape == (T, H * HEAD_DIM) and np.allclose(got, want)
        all_ok &= good
        print(f"{label}: matches head-by-head reference, cache {cache_numbers(G, T):4d} numbers/layer  ->  {'OK' if good else 'MISMATCH'}")

    # 3) The two special cases, explicitly
    G = H  # MHA: give every query head its own K/V head
    W_k = rng.normal(size=(D_MODEL, G * HEAD_DIM)) * scale
    W_v = rng.normal(size=(D_MODEL, G * HEAD_DIM)) * scale
    mha = head_by_head(X, W_q, W_k, W_v, H, lambda h: h)
    good = np.allclose(gqa_forward(X, W_q, W_k, W_v, H, H), mha)
    all_ok &= good
    print(f"groups == heads equals MHA  ->  {'OK' if good else 'MISMATCH'}")

    W_k1 = rng.normal(size=(D_MODEL, HEAD_DIM)) * scale
    W_v1 = rng.normal(size=(D_MODEL, HEAD_DIM)) * scale
    mqa = head_by_head(X, W_q, W_k1, W_v1, H, lambda h: 0)  # every head reads K/V head 0
    good = np.allclose(gqa_forward(X, W_q, W_k1, W_v1, H, 1), mqa)
    all_ok &= good
    print(f"kv_heads == 1 equals MQA    ->  {'OK' if good else 'MISMATCH'}")

    print()
    print(f"cache per layer at T={T}: MHA {cache_numbers(H, T)}, GQA-2 {cache_numbers(2, T)}, MQA {cache_numbers(1, T)} numbers")
    print("All checks pass. GQA is the dial between MHA and MQA." if all_ok else "Some checks failed. Compare shapes step by step.")


if __name__ == "__main__":
    main()
