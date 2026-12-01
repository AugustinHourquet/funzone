"""Lesson 0002 exercise: the Switch Transformer load-balancing loss.

Goal
----
Given the router's probabilities for a batch of T tokens over N experts, and
the expert each token was actually sent to (top-1), compute

    loss = alpha * N * sum_i  f_i * P_i

    f_i = fraction of the T tokens dispatched to expert i      (hard counts)
    P_i = mean router probability the T tokens gave to expert i (soft)

(Fedus et al. 2021, Eq. 4-6.) Then use it to see why uniform routing is the
sweet spot: perfectly balanced routing scores exactly alpha, and routing
everything to one expert scores alpha * N.

Shapes (T tokens, N experts):
  probs        (T, N)  float, each row is a softmax: sums to 1
  assignments  (T,)    int in [0, N): the expert chosen for each token

Run it from the repo root:
    uv run python learnzone/LLM101/08-dense-vs-moe/exercises/l0002_switch_balance_loss.py

Hints and a reference solution live in lessons/0002-making-moe-work.html.
"""

import numpy as np


# ---------------------------------------------------------------------------
# YOUR TURN
# ---------------------------------------------------------------------------
def switch_balance_loss(probs: np.ndarray, assignments: np.ndarray, alpha: float = 1.0) -> float:
    """Return alpha * N * sum_i f_i * P_i as a float.

    probs: (T, N), assignments: (T,)

    Tip: f = np.bincount(assignments, minlength=N) / T  has shape (N,).
         P = probs.mean(axis=0)  has shape (N,).
    """
    raise NotImplementedError("Your code here")


def loss_when_routing_matches(f: np.ndarray) -> float:
    """Loss (alpha = 1) if the router's mean probabilities equal the load: P = f.

    f: (N,) a distribution over experts (non-negative, sums to 1).
    Returns N * sum_i f_i * f_i as a float.
    """
    raise NotImplementedError("Your code here")


# ---------------------------------------------------------------------------
# Checker. No need to edit below this line.
# ---------------------------------------------------------------------------
def make_case(counts: list[int], sharpness: float, rng: np.random.Generator):
    """Build probs/assignments where token t goes to the expert it prefers."""
    assignments = np.repeat(np.arange(len(counts)), counts)
    n = len(counts)
    logits = rng.normal(size=(len(assignments), n)) * 0.1
    logits[np.arange(len(assignments)), assignments] += sharpness
    e = np.exp(logits - logits.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True), assignments


def main() -> None:
    rng = np.random.default_rng(0)
    N = 4
    all_ok = True

    # 1. Hand-checkable case: 2 experts, 4 tokens.
    probs = np.array([[0.9, 0.1], [0.6, 0.4], [0.7, 0.3], [0.2, 0.8]])
    assign = np.array([0, 0, 0, 1])
    # f = [0.75, 0.25], P = [0.6, 0.4], loss = 2 * (0.75*0.6 + 0.25*0.4) = 1.1
    got = switch_balance_loss(probs, assign)
    ok = np.isclose(got, 1.1)
    all_ok &= ok
    print(f"hand case (expect 1.10):       {got:.2f}  {'OK' if ok else 'MISMATCH'}")

    # 2. Uniform routing, perfectly flat router -> exactly alpha.
    probs = np.full((8, N), 1 / N)
    assign = np.repeat(np.arange(N), 2)
    got = switch_balance_loss(probs, assign, alpha=0.01)
    ok = np.isclose(got, 0.01)
    all_ok &= ok
    print(f"uniform, alpha=0.01 (0.0100):  {got:.4f}  {'OK' if ok else 'MISMATCH'}")

    # 3. Collapse: every token goes to expert 0 with probability 1 -> alpha * N.
    probs = np.zeros((8, N)); probs[:, 0] = 1.0
    got = switch_balance_loss(probs, np.zeros(8, dtype=int))
    ok = np.isclose(got, N)
    all_ok &= ok
    print(f"collapse (expect {N}.00):         {got:.2f}  {'OK' if ok else 'MISMATCH'}")

    # 4. Slide from uniform to collapse: the loss must rise at every step.
    print("\nuniform -> collapse (confident router, P tracks f):")
    prev, mono = 0.0, True
    for counts in ([25, 25, 25, 25], [40, 30, 20, 10], [60, 20, 10, 10], [85, 5, 5, 5], [100, 0, 0, 0]):
        probs, assign = make_case(counts, sharpness=6.0, rng=rng)
        loss = switch_balance_loss(probs, assign)
        mono &= loss > prev
        prev = loss
        print(f"  tokens per expert {counts!s:18} loss = {loss:.2f}")
    all_ok &= mono
    print(f"loss rises with imbalance:     {'OK' if mono else 'MISMATCH'}")

    # 5. Uniform is the minimum when P = f: sample 20000 random distributions.
    fs = rng.dirichlet(np.ones(N), size=20000)
    losses = np.array([loss_when_routing_matches(f) for f in fs])
    uniform = loss_when_routing_matches(np.full(N, 1 / N))
    ok = np.isclose(uniform, 1.0) and losses.min() >= uniform - 1e-12
    all_ok &= ok
    print(f"\nuniform loss = {uniform:.4f}; smallest of 20000 random f = {losses.min():.4f}  {'OK' if ok else 'MISMATCH'}")

    print("\nAll checks pass. Balanced routing is the minimum." if all_ok else "\nSome checks failed.")


if __name__ == "__main__":
    main()
