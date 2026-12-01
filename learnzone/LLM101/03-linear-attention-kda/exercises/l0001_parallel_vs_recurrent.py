"""Lesson 0001 exercise: linear attention has two equivalent forms.

Goal
----
Implement the SAME causal linear attention twice and check they agree:

  parallel_form   - build the (T, T) matrix of scores, mask the future, mix V.
                    This is "attention-shaped": easy to run on a whole sequence.
  recurrent_form  - walk the tokens one at a time, keeping a fixed-size memory
                    S (and normaliser z). This is "RNN-shaped": what decoding uses.

Both use the feature map phi(x) = elu(x) + 1 and the normaliser from
Katharopoulos et al. 2020 ("Transformers are RNNs"), Eq. 4 and Eq. 18-20:

    out_i = phi(q_i) . S_i / phi(q_i) . z_i
    S_i   = sum over j <= i of  outer(phi(k_j), v_j)      shape (D_K, D_V)
    z_i   = sum over j <= i of  phi(k_j)                  shape (D_K,)

There is NO softmax. The scores are plain dot products phi(q_i) . phi(k_j) >= 0.

Shapes (T tokens, D_K = key/query size, D_V = value size):
    Q: (T, D_K)   K: (T, D_K)   V: (T, D_V)   output: (T, D_V)
`phi(Q)` is applied elementwise, so it keeps the shape (T, D_K).

Run it (from the repo root):
    uv run python learnzone/LLM101/03-linear-attention-kda/exercises/l0001_parallel_vs_recurrent.py

You are done when every line prints OK. Hints and a reference solution live in
learnzone/LLM101/03-linear-attention-kda/lessons/0001-linear-attention-as-an-rnn.html.
"""

import numpy as np

rng = np.random.default_rng(0)

T = 6  # tokens
D_K = 4  # query / key size
D_V = 3  # value size (different from D_K on purpose: wrong shapes will show up)


def phi(x: np.ndarray) -> np.ndarray:
    """Feature map elu(x) + 1: strictly positive, so scores and sums stay > 0."""
    return np.where(x > 0, x + 1.0, np.exp(x))


# ---------------------------------------------------------------------------
# YOUR TURN 1: the parallel (masked) form.
# ---------------------------------------------------------------------------
def parallel_form(Q: np.ndarray, K: np.ndarray, V: np.ndarray) -> np.ndarray:
    """Causal linear attention, computed for all T tokens at once.

    Q: (T, D_K)   K: (T, D_K)   V: (T, D_V)
    Returns: (T, D_V)

    Steps:
      1. scores = phi(Q) @ phi(K).T        shape (T, T)   (no softmax!)
      2. zero out the future: keep only entries with j <= i
         (np.tril keeps the lower triangle, diagonal included)
      3. out = (masked scores @ V) / (masked scores summed over each row)
    """
    raise NotImplementedError("Your code here")


# ---------------------------------------------------------------------------
# YOUR TURN 2: the recurrent (state-update) form.
# ---------------------------------------------------------------------------
def recurrent_form(
    Q: np.ndarray, K: np.ndarray, V: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Causal linear attention, one token at a time, with constant memory.

    Q: (T, D_K)   K: (T, D_K)   V: (T, D_V)

    Returns (outputs, S):
      outputs: (T, D_V)     one row per token
      S:       (D_K, D_V)   the final memory matrix (its shape never grows)

    Keep two running quantities, both starting at zero:
      S: (D_K, D_V)   z: (D_K,)
    At each token t (do NOT look at any other row of K or V):
      S = S + outer(phi(k_t), v_t)          np.outer gives shape (D_K, D_V)
      z = z + phi(k_t)
      out_t = (phi(q_t) @ S) / (phi(q_t) @ z)      (D_V,) divided by a scalar
    """
    raise NotImplementedError("Your code here")


# ---------------------------------------------------------------------------
# Checker. No need to edit below this line.
# ---------------------------------------------------------------------------
def reference(Q: np.ndarray, K: np.ndarray, V: np.ndarray) -> np.ndarray:
    """Eq. 4 with j <= i, written as slow, obvious loops."""
    out = np.zeros((Q.shape[0], V.shape[1]))
    for i in range(Q.shape[0]):
        num = np.zeros(V.shape[1])
        den = 0.0
        for j in range(i + 1):
            sim = phi(Q[i]) @ phi(K[j])
            num += sim * V[j]
            den += sim
        out[i] = num / den
    return out


def status(ok: bool) -> str:
    return "OK" if ok else "MISMATCH"


def main() -> None:
    Q = rng.normal(size=(T, D_K))
    K = rng.normal(size=(T, D_K))
    V = rng.normal(size=(T, D_V))
    expected = reference(Q, K, V)

    # 0. Associativity, no mask: (phi(Q) phi(K)^T) V == phi(Q) (phi(K)^T V).
    left = (phi(Q) @ phi(K).T) @ V  # builds a (T, T) matrix first
    right = phi(Q) @ (phi(K).T @ V)  # builds a (D_K, D_V) matrix first
    ok = np.allclose(left, right)
    print(f"associativity (no mask): {status(ok)}   (T,T) matrix vs ({D_K},{D_V}) matrix")

    # 1. Parallel form.
    par = parallel_form(Q, K, V)
    ok_par = par.shape == (T, D_V) and np.allclose(par, expected)
    print(f"parallel form  vs reference: {status(ok_par)}")

    # 2. Recurrent form.
    rec, S = recurrent_form(Q, K, V)
    ok_rec = rec.shape == (T, D_V) and np.allclose(rec, expected)
    print(f"recurrent form vs reference: {status(ok_rec)}")

    # 3. The two forms agree with each other.
    ok_same = ok_par and ok_rec and np.allclose(par, rec)
    print(f"parallel == recurrent:       {status(ok_same)}")

    # 4. The memory is a fixed-size matrix: sum of outer products of phi(k_j), v_j.
    ok_state = S.shape == (D_K, D_V) and np.allclose(S, phi(K).T @ V)
    print(f"final state S is ({D_K}, {D_V}) and equals phi(K)^T V: {status(ok_state)}")

    # 5. Cost of remembering: a KV cache stores 2 * T * d numbers, S stores d_k * d_v.
    for n in (6, 1_000, 100_000):
        cache = 2 * n * D_K
        print(f"  n = {n:>7}: KV cache holds {cache:>8} numbers, state holds {D_K * D_V} (constant)")

    if ok_par and ok_rec and ok_same and ok_state:
        print("\nBoth forms match. Same function, two ways to compute it. Nice work.")
    else:
        print("\nSomething differs. Check shapes first: print Q.shape, S.shape, phi(q) @ S.")


if __name__ == "__main__":
    main()
