"""Lesson 0001 exercise: fit a tiny linear reward model with the Bradley-Terry loss.

Setting
-------
Each response is summarised by FEATURES numbers (helpfulness, length, ...).
A linear reward model scores a response as  r = x @ w.  Humans gave us PAIRS
(chosen, rejected). Bradley-Terry says:  P(chosen wins) = sigmoid(r_c - r_r).
Training minimises the average negative log-likelihood of the labels:

    loss = mean( -log sigmoid(r_chosen - r_rejected) )

Shapes (N pairs, D features)
----------------------------
    w:       (D,)      reward-model weights
    X_c:     (N, D)    features of the CHOSEN responses
    X_r:     (N, D)    features of the REJECTED responses
    r_c,r_r: (N,)      scalar rewards, r_c = X_c @ w
    delta:   (N,)      r_c - r_r

You write three small functions:
  1. bradley_terry_loss(r_c, r_r)      -> float (mean loss)
  2. loss_and_grad(w, X_c, X_r)        -> (float, (D,) array)
  3. fit(X_c, X_r, lr, steps)          -> (D,) learned weights (plain gradient descent from w = 0)

Run it (from the repo root):
    uv run python learnzone/LLM101/10-rlhf/exercises/l0001_bradley_terry.py

Hints and the reference solution live in lessons/0001-three-stages-and-bradley-terry.html.
"""

import numpy as np

FEATURES = ["helpful", "accurate", "rambling", "rude"]
D = len(FEATURES)
W_TRUE = np.array([1.5, 2.0, -1.0, -2.5])  # the "human taste" we try to recover


def sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-z))


def make_pairs(n: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """n noisy human comparisons. Returns (X_chosen, X_rejected), each (n, D)."""
    A = rng.normal(size=(n, D))
    B = rng.normal(size=(n, D))
    p_a_wins = sigmoid((A - B) @ W_TRUE)  # Bradley-Terry with the true reward
    a_wins = rng.random(n) < p_a_wins  # humans are noisy: sometimes pick the worse one
    X_c = np.where(a_wins[:, None], A, B)
    X_r = np.where(a_wins[:, None], B, A)
    return X_c, X_r


# ---------------------------------------------------------------------------
# YOUR TURN
# ---------------------------------------------------------------------------
def bradley_terry_loss(r_c: np.ndarray, r_r: np.ndarray) -> float:
    """Mean of -log(sigmoid(r_c - r_r)) over the pairs.

    r_c, r_r: shape (N,). Returns a Python float.
    Tip: -log(sigmoid(d)) == np.logaddexp(0, -d), which never overflows.
    """
    raise NotImplementedError("Your code here")


def loss_and_grad(w: np.ndarray, X_c: np.ndarray, X_r: np.ndarray) -> tuple[float, np.ndarray]:
    """Loss and its gradient with respect to w.

    w: (D,)   X_c, X_r: (N, D)
    Returns (loss, grad) where grad has shape (D,).
    Chain rule: d loss / d delta_i = -(1 - sigmoid(delta_i)) / N, and
    delta_i = (X_c[i] - X_r[i]) @ w.
    """
    raise NotImplementedError("Your code here")


def fit(X_c: np.ndarray, X_r: np.ndarray, lr: float = 0.5, steps: int = 300) -> np.ndarray:
    """Gradient descent on the Bradley-Terry loss, starting from w = zeros(D).

    Returns the learned weights, shape (D,).
    """
    raise NotImplementedError("Your code here")


# ---------------------------------------------------------------------------
# Checker. No need to edit below this line.
# ---------------------------------------------------------------------------
def main() -> None:
    rng = np.random.default_rng(0)
    ok_all = True

    def report(name: str, ok: bool, extra: str = "") -> None:
        nonlocal ok_all
        ok_all &= bool(ok)
        print(f"{name:<44} {'OK' if ok else 'MISMATCH'} {extra}")

    # 1. The loss on known numbers.
    r_c, r_r = np.array([0.0, 2.0]), np.array([0.0, -1.0])
    expected = (np.log(2.0) + np.log1p(np.exp(-3.0))) / 2
    got = bradley_terry_loss(r_c, r_r)
    report("loss on tied + clear pair", np.isclose(got, expected), f"(got {got:.4f}, want {expected:.4f})")

    # 2. Only the difference matters: shifting every reward changes nothing.
    shifted = bradley_terry_loss(r_c + 100.0, r_r + 100.0)
    report("loss is shift-invariant", np.isclose(shifted, expected))

    # 3. Gradient vs finite differences.
    X_c, X_r = make_pairs(50, rng)
    w0 = rng.normal(size=D)
    loss0, grad = loss_and_grad(w0, X_c, X_r)
    num = np.zeros(D)
    for j in range(D):
        e = np.zeros(D)
        e[j] = 1e-6
        num[j] = (loss_and_grad(w0 + e, X_c, X_r)[0] - loss_and_grad(w0 - e, X_c, X_r)[0]) / 2e-6
    report("gradient matches finite differences", grad.shape == (D,) and np.allclose(grad, num, atol=1e-5))

    # 4. At w = 0 every pair is a coin flip: loss = log 2.
    report("loss at w=0 is log 2", np.isclose(loss_and_grad(np.zeros(D), X_c, X_r)[0], np.log(2)))

    # 5. Train on 400 pairs, evaluate on held-out pairs.
    Xtr_c, Xtr_r = make_pairs(400, rng)
    w = fit(Xtr_c, Xtr_r)
    final_loss = loss_and_grad(w, Xtr_c, Xtr_r)[0]
    report("training loss fell below 0.5", final_loss < 0.5, f"(final {final_loss:.3f})")

    # Held-out: ground truth is the TRUE reward ordering of fresh pairs (no label noise).
    A, B = rng.normal(size=(1000, D)), rng.normal(size=(1000, D))
    true_pref = (A - B) @ W_TRUE > 0
    model_pref = (A - B) @ w > 0
    acc = float(np.mean(true_pref == model_pref))
    report("held-out pairs ranked correctly (>= 90%)", acc >= 0.90, f"(accuracy {acc:.1%})")

    cos = float(w @ W_TRUE / (np.linalg.norm(w) * np.linalg.norm(W_TRUE) + 1e-12))
    report("learned direction matches human taste", cos > 0.95, f"(cosine {cos:.3f})")
    print("\nLearned weights:", {n: round(float(v), 2) for n, v in zip(FEATURES, w)})
    print("All checks passed. You just trained a reward model." if ok_all else "\nSome checks failed. Re-read the hint for the failing line.")


if __name__ == "__main__":
    main()
