"""Lesson 0002 exercise: prefill + decode for a 2-layer toy decoder.

Goal
----
Implement `prefill` and `decode_step` so that a cached generation loop gives
exactly the same hidden states as re-running the full model at every step.

    prefill(X_prompt)          -> process ALL prompt tokens in one pass per layer,
                                  fill one (K, V) cache per layer
    decode_step(x_new, caches) -> process ONE new token through every layer,
                                  appending to each layer's cache

Run it:
    uv run python exercises/l0002_prefill_decode.py

Rules (the checker enforces them):
  * use project_qkv for every projection (it counts the work)
  * prefill calls project_qkv exactly once per layer, on the whole prompt
  * decode_step calls project_qkv exactly once per layer, on the new token only

Hints and a reference solution live in lessons/0002-prefill-and-decode.html.
"""

import numpy as np

rng = np.random.default_rng(0)

D_MODEL = 16
N_LAYERS = 2


def init(fan_in: int, fan_out: int) -> np.ndarray:
    # Scaled by 1/sqrt(fan_in) so activations stay O(1) and softmax does not
    # saturate (in lesson 1 the weights were unscaled, which is why one token
    # got ~0.998 of the attention).
    return rng.normal(size=(fan_in, fan_out)) / np.sqrt(fan_in)


LAYERS = [
    {
        "W_q": init(D_MODEL, D_MODEL),
        "W_k": init(D_MODEL, D_MODEL),
        "W_v": init(D_MODEL, D_MODEL),
        "W_o": init(D_MODEL, D_MODEL),
        "W_1": init(D_MODEL, 4 * D_MODEL),
        "W_2": init(4 * D_MODEL, D_MODEL),
    }
    for _ in range(N_LAYERS)
]

# Counts token rows projected (per layer) and calls made (per layer).
stats = {"rows": [0] * N_LAYERS, "calls": [0] * N_LAYERS}


# ---------------------------------------------------------------------------
# Building blocks (provided). Use them; don't edit them.
# ---------------------------------------------------------------------------
def project_qkv(H: np.ndarray, layer: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Project hidden states into q, k, v for one layer.

    H: (n, D_MODEL) -> Q, K, V each (n, D_MODEL)
    """
    H = np.atleast_2d(H)
    stats["rows"][layer] += H.shape[0]
    stats["calls"][layer] += 1
    W = LAYERS[layer]
    return H @ W["W_q"], H @ W["W_k"], H @ W["W_v"]


def softmax(scores: np.ndarray) -> np.ndarray:
    scores = scores - scores.max(axis=-1, keepdims=True)
    e = np.exp(scores)
    return e / e.sum(axis=-1, keepdims=True)


def attention(Q: np.ndarray, K: np.ndarray, V: np.ndarray) -> np.ndarray:
    """Causal attention where the n_q queries are the LAST n_q positions of K.

    Q: (n_q, D)   K, V: (n_k, D) with n_k >= n_q   ->   (n_q, D)

    Query i sits at absolute position (n_k - n_q + i) and may only see keys at
    positions <= that. So:
      * prefill: n_q == n_k  -> the usual lower-triangular causal mask
      * decode:  n_q == 1    -> the single query sees every key (no masking)
    """
    n_q, n_k = Q.shape[0], K.shape[0]
    scores = Q @ K.T / np.sqrt(Q.shape[-1])
    q_pos = np.arange(n_q)[:, None] + (n_k - n_q)
    k_pos = np.arange(n_k)[None, :]
    scores = np.where(k_pos > q_pos, -np.inf, scores)
    return softmax(scores) @ V


def finish_layer(H: np.ndarray, attn_out: np.ndarray, layer: int) -> np.ndarray:
    """Everything in a layer after attention: residual + output proj + MLP.

    H, attn_out: (n, D_MODEL) -> (n, D_MODEL). Works row by row: each token's
    output depends only on its own row.
    """
    W = LAYERS[layer]
    H = H + attn_out @ W["W_o"]
    return H + np.tanh(H @ W["W_1"]) @ W["W_2"]


# ---------------------------------------------------------------------------
# Reference: no cache. Re-runs every layer over the whole sequence.
# ---------------------------------------------------------------------------
def full_forward(X: np.ndarray) -> np.ndarray:
    """X: (T, D_MODEL) -> final hidden states (T, D_MODEL)."""
    H = X
    for layer in range(N_LAYERS):
        Q, K, V = project_qkv(H, layer)
        H = finish_layer(H, attention(Q, K, V), layer)
    return H


# ---------------------------------------------------------------------------
# YOUR TURN
# ---------------------------------------------------------------------------
Cache = list[tuple[np.ndarray, np.ndarray]]  # caches[layer] = (K, V), each (t, D_MODEL)


def prefill(X_prompt: np.ndarray) -> tuple[np.ndarray, Cache]:
    """Process the whole prompt in one pass per layer and build the caches.

    X_prompt: (P, D_MODEL)
    Returns (h_last, caches):
      h_last: (D_MODEL,) final hidden state of the LAST prompt token
              (this is what would predict the first generated token)
      caches: list of N_LAYERS (K, V) pairs, each of shape (P, D_MODEL)
    """
    raise NotImplementedError("Your code here: about 7 lines.")


def decode_step(x_new: np.ndarray, caches: Cache) -> tuple[np.ndarray, Cache]:
    """Process one new token through every layer, using and extending the caches.

    x_new:  (D_MODEL,) embedding of the newest token
    caches: as returned by prefill / the previous decode_step (t rows each)
    Returns (h, caches):
      h:      (D_MODEL,) final hidden state of the new token
      caches: updated list, each (K, V) now has t + 1 rows
    """
    raise NotImplementedError("Your code here: about 8 lines.")


# ---------------------------------------------------------------------------
# Checker. No need to edit below this line.
# ---------------------------------------------------------------------------
def reset_stats() -> None:
    stats["rows"] = [0] * N_LAYERS
    stats["calls"] = [0] * N_LAYERS


def main() -> None:
    P, T = 5, 9  # 5 prompt tokens, then 4 decode steps (teacher-forced embeddings)
    X = rng.normal(size=(T, D_MODEL))

    # No cache: at every step, re-run the full model and keep the last row.
    reset_stats()
    expected = {t: full_forward(X[:t])[-1] for t in range(P, T + 1)}
    no_cache_rows = sum(stats["rows"])

    ok_all = True

    # Prefill.
    reset_stats()
    h, caches = prefill(X[:P])
    prefill_calls = list(stats["calls"])
    ok = (
        h.shape == (D_MODEL,)
        and np.allclose(h, expected[P])
        and len(caches) == N_LAYERS
        and all(K.shape == V.shape == (P, D_MODEL) for K, V in caches)
    )
    one_pass = prefill_calls == [1] * N_LAYERS
    ok_all &= ok and one_pass
    print(f"prefill ({P} tokens): {'OK' if ok else 'MISMATCH'}"
          + ("" if one_pass else f"   but project_qkv calls per layer = {prefill_calls}, expected 1 each"))

    # Decode.
    for t in range(P, T):
        before = list(stats["calls"])
        h, caches = decode_step(X[t], caches)
        calls = [a - b for a, b in zip(stats["calls"], before)]
        ok = (
            h.shape == (D_MODEL,)
            and np.allclose(h, expected[t + 1])
            and all(K.shape == V.shape == (t + 1, D_MODEL) for K, V in caches)
        )
        ok_all &= ok and calls == [1] * N_LAYERS
        print(f"decode step {t - P + 1}: caches hold {caches[0][0].shape[0]} rows per layer  ->  "
              f"{'OK' if ok else 'MISMATCH'}")

    cache_rows = sum(stats["rows"])
    print()
    print(f"token rows projected, all layers, no cache: {no_cache_rows}   (({'+'.join(map(str, range(P, T + 1)))}) x {N_LAYERS} layers)")
    print(f"token rows projected, all layers, cached:   {cache_rows}   ({T} tokens x {N_LAYERS} layers)")
    if ok_all and cache_rows == T * N_LAYERS:
        print("\nPrefill and decode match the full model, every token projected once per layer. Nice work.")
    elif ok_all:
        print("\nOutputs match, but some tokens were projected more than once. Are you re-projecting the cache?")
    else:
        print("\nSomething differs. Check: does layer l+1 receive layer l's OUTPUT for the new token?")


if __name__ == "__main__":
    main()
