"""Lesson 0001 exercise: prove that a KV cache gives exactly the same answer.

Goal
----
Implement `attend_new_token` so that, fed one token at a time, it reproduces
every row of `full_causal_attention` (the no-cache reference) while projecting
each token only ONCE.

Run it:
    uv run python exercises/l0001_cache_equivalence.py

You are done when every step prints OK and the projection counter matches.
Hints and a reference solution live in lessons/0001-why-cache-k-and-v.html.
"""

import numpy as np

rng = np.random.default_rng(0)

D_MODEL = 16  # size of each token's hidden state
D_HEAD = 8  # size of q, k, v for our single attention head

W_q = rng.normal(size=(D_MODEL, D_HEAD))
W_k = rng.normal(size=(D_MODEL, D_HEAD))
W_v = rng.normal(size=(D_MODEL, D_HEAD))

# Counts how many token rows have been pushed through W_k / W_v.
projections = {"kv": 0}


def project_kv(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Project token hidden states into keys and values. Counts the work done.

    x: shape (n_tokens, D_MODEL) or (D_MODEL,)
    """
    x2 = np.atleast_2d(x)
    projections["kv"] += x2.shape[0]
    return x @ W_k, x @ W_v


def softmax(scores: np.ndarray) -> np.ndarray:
    scores = scores - scores.max(axis=-1, keepdims=True)
    e = np.exp(scores)
    return e / e.sum(axis=-1, keepdims=True)


# ---------------------------------------------------------------------------
# Reference: no cache. Projects EVERY token and computes EVERY row.
# ---------------------------------------------------------------------------
def full_causal_attention(X: np.ndarray) -> np.ndarray:
    """X: (T, D_MODEL)  ->  outputs: (T, D_HEAD), one row per token."""
    T = X.shape[0]
    Q = X @ W_q
    K, V = project_kv(X)
    scores = Q @ K.T / np.sqrt(D_HEAD)  # (T, T)
    future = np.triu(np.ones((T, T), dtype=bool), k=1)  # True above diagonal
    scores = np.where(future, -np.inf, scores)  # the causal mask
    return softmax(scores) @ V


# ---------------------------------------------------------------------------
# YOUR TURN: with a cache. Processes ONE new token.
# ---------------------------------------------------------------------------
def attend_new_token(
    x_new: np.ndarray, K_cache: np.ndarray, V_cache: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute the attention output for a single new token.

    x_new:   (D_MODEL,)    hidden state of the newest token
    K_cache: (t, D_HEAD)   keys of the t earlier tokens (t may be 0)
    V_cache: (t, D_HEAD)   values of the t earlier tokens

    Returns (output, K_cache_new, V_cache_new):
      output:      (D_HEAD,)       the new token's attention output
      K_cache_new: (t + 1, D_HEAD) the cache with the new key appended
      V_cache_new: (t + 1, D_HEAD) the cache with the new value appended

    Rules: call project_kv exactly once, on x_new only. Never touch W_k/W_v
    directly, and never re-project earlier tokens.
    """
    raise NotImplementedError("Your code here: about 6 lines.")


# ---------------------------------------------------------------------------
# Checker. No need to edit below this line.
# ---------------------------------------------------------------------------
def main() -> None:
    T = 6
    X = rng.normal(size=(T, D_MODEL))

    # The no-cache way, as a naive generation loop would do it: at every step,
    # re-run full attention over the whole prefix and keep only the last row.
    projections["kv"] = 0
    expected_rows = []
    for t in range(1, T + 1):
        expected_rows.append(full_causal_attention(X[:t])[-1])
    no_cache_work = projections["kv"]

    # The cached way.
    projections["kv"] = 0
    K_cache = np.empty((0, D_HEAD))
    V_cache = np.empty((0, D_HEAD))
    all_ok = True
    for t in range(T):
        out, K_cache, V_cache = attend_new_token(X[t], K_cache, V_cache)
        ok = out.shape == (D_HEAD,) and np.allclose(out, expected_rows[t])
        all_ok &= ok
        print(f"step {t + 1}: cache holds {K_cache.shape[0]} k,v rows  ->  {'OK' if ok else 'MISMATCH'}")
    cache_work = projections["kv"]

    print()
    print(f"k,v projections without cache: {no_cache_work}   (1 + 2 + ... + {T})")
    print(f"k,v projections with cache:    {cache_work}")
    if all_ok and cache_work == T:
        print("\nAll outputs match, and each token was projected once. Nice work.")
    elif all_ok:
        print(f"\nOutputs match, but you projected {cache_work} rows instead of {T}. Are you re-projecting the cache?")
    else:
        print("\nSome outputs differ. Compare your scores with full_causal_attention's last row.")


if __name__ == "__main__":
    main()
