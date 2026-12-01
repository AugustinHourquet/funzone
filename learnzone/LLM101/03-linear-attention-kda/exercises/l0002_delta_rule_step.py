"""Lesson 0002 exercise: one step of the (Kimi) delta-rule state update.

Goal
----
Implement `kda_step`: write one (key, value) pair into the memory matrix S and
read the output for one query, following Kimi Linear (Eq. 1):

    S_t = (I - beta_t k_t k_t^T) Diag(alpha_t) S_{t-1}  +  beta_t k_t v_t^T
    o_t = S_t^T q_t

Reading it left to right:
  Diag(alpha_t) S   : the gate. Each ROW of S (one per key channel) is scaled
                      by its own number in [0, 1]. alpha = 1 keeps, 0 forgets.
  (I - beta k k^T)  : the delta rule. It erases what S currently stores under
                      key k, by a fraction beta.
  + beta k v^T      : writes the new value under key k.

Shapes (D_K = key/query size, D_V = value size):
    S:     (D_K, D_V)   memory matrix, rows = key channels
    q, k:  (D_K,)       k is assumed L2-normalised (||k|| = 1)
    v:     (D_V,)
    alpha: (D_K,)       one gate per key channel (a scalar gate = same number repeated)
    beta:  float        write strength in [0, 1]
Returns (S_new, o):  S_new (D_K, D_V),  o (D_V,)

Run it (from the repo root):
    uv run python learnzone/LLM101/03-linear-attention-kda/exercises/l0002_delta_rule_step.py

You are done when every line prints OK. Hints and a reference solution live in
learnzone/LLM101/03-linear-attention-kda/lessons/0002-gating-delta-rule-and-kda.html.
"""

import numpy as np

rng = np.random.default_rng(0)

D_K = 4
D_V = 3


# ---------------------------------------------------------------------------
# YOUR TURN: one KDA / gated delta-rule step.
# ---------------------------------------------------------------------------
def kda_step(
    S: np.ndarray,
    q: np.ndarray,
    k: np.ndarray,
    v: np.ndarray,
    alpha: np.ndarray,
    beta: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply gate, erase-and-write, then read.

    S: (D_K, D_V)  q: (D_K,)  k: (D_K,)  v: (D_V,)  alpha: (D_K,)  beta: float
    Returns (S_new, o) with shapes (D_K, D_V) and (D_V,).

    Do not modify S in place: return a new array.
    You do not need np.eye or np.diag. Instead:
      1. decay S's rows:        S_dec = alpha[:, None] * S          (D_K, D_V)
      2. what S_dec predicts for key k:   pred = S_dec.T @ k        (D_V,)
      3. the error:             err = v - pred                      (D_V,)
      4. S_new = S_dec + beta * np.outer(k, err)                    (D_K, D_V)
      5. o = S_new.T @ q                                            (D_V,)
    (Step 4 is algebraically the same as the formula above. Check on paper.)
    """
    raise NotImplementedError("Your code here")


# ---------------------------------------------------------------------------
# Checker. No need to edit below this line.
# ---------------------------------------------------------------------------
def reference_step(S, q, k, v, alpha, beta):
    """The formula exactly as printed in the paper, with explicit matrices."""
    S_new = (np.eye(D_K) - beta * np.outer(k, k)) @ np.diag(alpha) @ S + beta * np.outer(k, v)
    return S_new, S_new.T @ q


def unit(x: np.ndarray) -> np.ndarray:
    return x / np.linalg.norm(x)


def status(ok: bool) -> str:
    return "OK" if ok else "MISMATCH"


def main() -> None:
    ones = np.ones(D_K)
    all_ok = True

    # 1. Matches the printed formula over a random sequence.
    S_you = np.zeros((D_K, D_V))
    S_ref = np.zeros((D_K, D_V))
    ok = True
    for _ in range(8):
        q, k = rng.normal(size=D_K), unit(rng.normal(size=D_K))
        v = rng.normal(size=D_V)
        alpha, beta = rng.uniform(0.3, 1.0, size=D_K), rng.uniform(0.2, 1.0)
        S_you, o_you = kda_step(S_you, q, k, v, alpha, beta)
        S_ref, o_ref = reference_step(S_ref, q, k, v, alpha, beta)
        ok &= S_you.shape == (D_K, D_V) and o_you.shape == (D_V,)
        ok &= np.allclose(S_you, S_ref) and np.allclose(o_you, o_ref)
    print(f"1. 8 random steps match the paper formula:      {status(ok)}")
    all_ok &= ok

    # 2. Overwrite: same key written twice, delta rule keeps only the latest value.
    k = unit(rng.normal(size=D_K))
    v1, v2 = rng.normal(size=D_V), rng.normal(size=D_V)
    S = np.zeros((D_K, D_V))
    S, _ = kda_step(S, k, k, v1, ones, 1.0)
    S, o = kda_step(S, k, k, v2, ones, 1.0)
    ok = np.allclose(o, v2)
    additive = np.outer(k, v1) + np.outer(k, v2)
    print(f"2. write k->v1 then k->v2, read k gives v2:     {status(ok)}")
    print(f"     (plain linear attention would return v1+v2: {np.allclose(additive.T @ k, v1 + v2)})")
    all_ok &= ok

    # 3. Editing one key leaves an orthogonal key's memory alone (no gate).
    e1, e2 = np.eye(D_K)[0], np.eye(D_K)[1]
    va, vb, vc = (rng.normal(size=D_V) for _ in range(3))
    S = np.zeros((D_K, D_V))
    S, _ = kda_step(S, e1, e1, va, ones, 1.0)
    S, _ = kda_step(S, e2, e2, vb, ones, 1.0)
    S, _ = kda_step(S, e1, e1, vc, ones, 1.0)
    ok = np.allclose(S.T @ e1, vc) and np.allclose(S.T @ e2, vb)
    print(f"3. editing e1 leaves e2's memory untouched:     {status(ok)}")
    all_ok &= ok

    # 4. Channel-wise gate: with beta = 0 only the decay acts, row by row.
    S0 = rng.normal(size=(D_K, D_V))
    alpha = np.array([0.5, 1.0, 0.0, 0.9])
    S_new, _ = kda_step(S0, e1, e1, va, alpha, 0.0)
    ok = np.allclose(S_new, alpha[:, None] * S0)
    print(f"4. beta=0: each row scaled by its own alpha:    {status(ok)}")
    all_ok &= ok

    # 5. Extremes: alpha=1, beta=0 keeps S; alpha=0, beta=1 starts fresh.
    keep, _ = kda_step(S0, e1, e1, va, ones, 0.0)
    fresh, _ = kda_step(S0, e1, e1, va, np.zeros(D_K), 1.0)
    ok = np.allclose(keep, S0) and np.allclose(fresh, np.outer(e1, va))
    print(f"5. alpha=1,beta=0 keeps S; alpha=0,beta=1 resets: {status(ok)}")
    all_ok &= ok

    # 6. The input must not be modified in place.
    S_in = S0.copy()
    kda_step(S_in, e1, e1, va, alpha, 0.7)
    ok = np.array_equal(S_in, S0)
    print(f"6. input S left unchanged:                      {status(ok)}")
    all_ok &= ok

    print()
    if all_ok:
        print("All checks pass. That one function is the heart of a KDA layer's recurrence.")
    else:
        print("Some checks fail. Print shapes of alpha[:, None] * S and np.outer(k, err) first.")


if __name__ == "__main__":
    main()
