"""Lesson 0001 exercise: a top-2 Mixture-of-Experts layer in NumPy.

Goal
----
An MoE layer replaces the dense FFN. Per token: a router scores E experts,
the top-2 are kept, a softmax over those 2 scores gives the gate weights, and
the output is the weighted sum of the 2 experts' outputs.

You implement three small functions:
  1. top_k_gate(logits, k)       -> which experts, and with what weights
  2. moe_forward(...)            -> the sparse layer: run ONLY the chosen experts
  3. count_params(cfg)           -> total vs active parameters (Mixtral 8x7B)

`dense_reference` (given) computes the same layer the slow way: it runs EVERY
expert on EVERY token and multiplies by a gate matrix that is zero for the
unselected experts. Your sparse version must equal it, using 2 expert calls
per token instead of E.

Shapes (T tokens, D model dim, H expert hidden dim, E experts, k = 2):
  X       (T, D)      token hidden states
  W_gate  (D, E)      router weights
  W1      (E, D, H)   expert e's first matrix:  relu(x @ W1[e]) @ W2[e]
  W2      (E, H, D)   expert e's second matrix
  logits  (T, E)      router scores, X @ W_gate

Run it from the repo root:
    uv run python learnzone/LLM101/08-dense-vs-moe/exercises/l0001_top2_moe.py

Hints and a reference solution live in lessons/0001-the-moe-layer.html.
"""

import numpy as np

rng = np.random.default_rng(0)

T, D, H, E, K = 5, 8, 16, 8, 2

X = rng.normal(size=(T, D))
W_gate = rng.normal(size=(D, E))
W1 = rng.normal(size=(E, D, H)) * 0.3
W2 = rng.normal(size=(E, H, D)) * 0.3

# Counts how many (expert, token) evaluations have been run.
expert_calls = {"n": 0}


def expert(e: int, x: np.ndarray) -> np.ndarray:
    """Run expert e on x. x: (D,) or (n, D)  ->  same shape. Counts calls."""
    expert_calls["n"] += np.atleast_2d(x).shape[0]
    return np.maximum(x @ W1[e], 0.0) @ W2[e]


def softmax(a: np.ndarray) -> np.ndarray:
    a = a - a.max(axis=-1, keepdims=True)
    e = np.exp(a)
    return e / e.sum(axis=-1, keepdims=True)


# ---------------------------------------------------------------------------
# Reference: dense weighted sum over ALL experts (slow, but easy to trust).
# ---------------------------------------------------------------------------
def dense_reference(X: np.ndarray, logits: np.ndarray, k: int) -> np.ndarray:
    """X: (T, D), logits: (T, E) -> (T, D)."""
    e = logits.shape[1]
    kth = np.sort(logits, axis=-1)[:, -k][:, None]  # k-th largest per row
    masked = np.where(logits >= kth, logits, -np.inf)
    gates = softmax(masked)  # softmax over the top-k only; exp(-inf) = 0
    outs = np.stack([expert(i, X) for i in range(e)], axis=1)  # (T, E, D)
    return (gates[:, :, None] * outs).sum(axis=1)


# ---------------------------------------------------------------------------
# YOUR TURN
# ---------------------------------------------------------------------------
def top_k_gate(logits: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """Pick the top-k experts per token and weight them.

    logits: (T, E)
    Returns (idx, weights):
      idx:     (T, k) int array, expert indices of the k largest logits per row
      weights: (T, k) float array, softmax over those k logits (each row sums to 1)

    Tip: np.argsort(logits, axis=-1)[:, -k:] gives the k largest indices
    (in ascending order of logit); np.take_along_axis(logits, idx, axis=-1)
    reads their logits. Use the given softmax().
    """
    raise NotImplementedError("Your code here")


def moe_forward(X: np.ndarray, W_gate: np.ndarray, k: int) -> np.ndarray:
    """Sparse MoE layer: evaluate ONLY the k selected experts per token.

    X: (T, D), W_gate: (D, E)  ->  output (T, D)

    Rules: use top_k_gate, and call expert(e, x_token) only for selected
    experts, one token at a time (x_token has shape (D,)). That is k calls per
    token, never E.
    """
    raise NotImplementedError("Your code here")


def count_params(
    dim: int, hidden: int, layers: int, n_experts: int, top_k: int,
    n_heads: int, n_kv_heads: int, head_dim: int, vocab: int,
) -> tuple[int, int]:
    """Total and active parameters of a Mixtral-style decoder.

    Count only these (ignore norms and the tiny router; the paper's numbers
    are rounded anyway):
      attention per layer: q (dim x n_heads*head_dim) + o (same)
                           + k and v (dim x n_kv_heads*head_dim each)
      one expert (SwiGLU has 3 matrices): 3 * dim * hidden
      embeddings: input embedding + output head = 2 * vocab * dim
    Total  = layers * (attention + n_experts * expert) + embeddings
    Active = layers * (attention + top_k     * expert) + embeddings

    Returns (total, active) as ints.
    """
    raise NotImplementedError("Your code here")


# ---------------------------------------------------------------------------
# Checker. No need to edit below this line.
# ---------------------------------------------------------------------------
def main() -> None:
    logits = X @ W_gate

    # 1. Gate
    idx, w = top_k_gate(logits, K)
    ok_shape = idx.shape == (T, K) and w.shape == (T, K)
    ok_sum = np.allclose(w.sum(axis=-1), 1.0)
    best2 = np.sort(np.argsort(logits, axis=-1)[:, -K:], axis=-1)
    ok_idx = np.array_equal(np.sort(idx, axis=-1), best2)
    print(f"gate shapes (T, k):            {'OK' if ok_shape else 'MISMATCH'}")
    print(f"gate weights sum to 1:         {'OK' if ok_sum else 'MISMATCH'}")
    print(f"gate picks the 2 largest:      {'OK' if ok_idx else 'MISMATCH'}")

    # 2. Dense reference vs sparse
    expert_calls["n"] = 0
    expected = dense_reference(X, logits, K)
    dense_calls = expert_calls["n"]
    expert_calls["n"] = 0
    got = moe_forward(X, W_gate, K)
    sparse_calls = expert_calls["n"]
    ok_out = got.shape == (T, D) and np.allclose(got, expected)
    print(f"sparse == dense weighted sum:  {'OK' if ok_out else 'MISMATCH'}")
    print(f"expert calls: dense {dense_calls} ({T} tokens x {E}), sparse {sparse_calls} ({T} tokens x {K})")
    ok_calls = sparse_calls == T * K
    print(f"only selected experts run:     {'OK' if ok_calls else 'MISMATCH'}")

    # 3. Mixtral 8x7B parameter counts (Table 1 of the paper)
    total, active = count_params(
        dim=4096, hidden=14336, layers=32, n_experts=8, top_k=2,
        n_heads=32, n_kv_heads=8, head_dim=128, vocab=32000,
    )
    print(f"\nMixtral total  = {total / 1e9:.1f}B   (paper says 47B)")
    print(f"Mixtral active = {active / 1e9:.1f}B   (paper says 13B)")
    ok_total = abs(total / 1e9 - 47) < 1.0
    ok_active = abs(active / 1e9 - 13) < 0.5
    print(f"total params ~47B:             {'OK' if ok_total else 'MISMATCH'}")
    print(f"active params ~13B:            {'OK' if ok_active else 'MISMATCH'}")
    if ok_total and ok_active:
        print(f"active / total = {active / total:.2f}: compute follows active, memory follows total.")


if __name__ == "__main__":
    main()
