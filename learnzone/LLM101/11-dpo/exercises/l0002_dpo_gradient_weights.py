"""Lesson 0002 exercise: which preference pairs does DPO update the most?

Background
----------
For one pair, with margin m = beta * [(log pi(y_w) - log pi_ref(y_w)) - (log pi(y_l) - log pi_ref(y_l))]
and loss L = -log sigmoid(m), the gradient is

    dL/d log pi(y_w) = -beta * w          where  w = sigmoid(-m)
    dL/d log pi(y_l) = +beta * w

so gradient descent raises log pi(chosen) and lowers log pi(rejected), each pair
scaled by the weight w = sigmoid(-m) = sigmoid(r_hat(y_l) - r_hat(y_w)).
w is near 1 when the implicit reward ranks the pair WRONG, and near 0 when the
pair is already ranked right by a wide margin.

Your tasks (shapes: B pairs, everything is a 1-D float array of shape (B,))
-----------------------------------------------------------------------
1. grad_weights(margins)   -> (B,)  the weight sigmoid(-margin) for each pair
2. grad_logps(margins, beta) -> tuple (g_w, g_l), each (B,):
       g_w = dL/d log pi(y_w),  g_l = dL/d log pi(y_l)

The checker verifies your gradients against finite differences of the loss
(a standard way to test a hand-derived gradient), then prints a table of a toy
batch so you can see which pair gets the biggest update.

Run it (from the repo root):
    uv run python learnzone/LLM101/11-dpo/exercises/l0002_dpo_gradient_weights.py

Hints and a reference solution live in lessons/0002-dpo-in-practice.html.
"""

import numpy as np


def margins_from_ratios(dw: np.ndarray, dl: np.ndarray, beta: float) -> np.ndarray:
    """margin = beta * (dw - dl), where dw = log pi(y_w) - log pi_ref(y_w), dl likewise. (B,) -> (B,)"""
    return beta * (dw - dl)


def dpo_loss_from_margins(margins: np.ndarray) -> np.ndarray:
    """-log sigmoid(margin), numerically stable. (B,) -> (B,)"""
    return np.logaddexp(0.0, -margins)


# ---------------------------------------------------------------------------
# YOUR TURN
# ---------------------------------------------------------------------------
def grad_weights(margins: np.ndarray) -> np.ndarray:
    """Weight sigmoid(-margin) for each pair. margins: (B,) -> (B,)."""
    raise NotImplementedError("Your code here")


def grad_logps(margins: np.ndarray, beta: float) -> tuple[np.ndarray, np.ndarray]:
    """Gradient of the per-pair loss wrt (log pi(y_w), log pi(y_l)).

    margins: (B,)
    Returns (g_w, g_l), each (B,). Hint: reuse grad_weights.
    """
    raise NotImplementedError("Your code here")


# ---------------------------------------------------------------------------
# Checker. No need to edit below this line.
# ---------------------------------------------------------------------------
def report(name: str, ok: bool) -> bool:
    print(f"{name:<60} {'OK' if ok else 'MISMATCH'}")
    return bool(ok)


def main() -> None:
    beta = 0.1
    names = ["A: clearly right", "B: ranked wrong", "C: at reference", "D: already won"]
    # log-ratios vs the reference: chosen (dw) and rejected (dl)
    dw = np.array([3.0, -2.0, 0.0, 8.0])
    dl = np.array([-3.0, 2.0, 0.0, -8.0])
    m = margins_from_ratios(dw, dl, beta)  # [0.6, -0.4, 0.0, 1.6]

    ok = True
    w = grad_weights(m)
    ok &= report("weights have shape (4,)", w.shape == (4,))
    ok &= report("weight at margin 0 is exactly 0.5", np.isclose(w[2], 0.5))
    ok &= report("weight = 1/(1+e^margin) on all pairs", np.allclose(w, 1 / (1 + np.exp(m))))
    ok &= report("weights lie strictly in (0, 1)", bool(np.all((w > 0) & (w < 1))))

    # Finite-difference check of the gradient wrt the chosen / rejected log-probs.
    g_w, g_l = grad_logps(m, beta)
    eps = 1e-6
    num_w = (dpo_loss_from_margins(margins_from_ratios(dw + eps, dl, beta))
             - dpo_loss_from_margins(margins_from_ratios(dw - eps, dl, beta))) / (2 * eps)
    num_l = (dpo_loss_from_margins(margins_from_ratios(dw, dl + eps, beta))
             - dpo_loss_from_margins(margins_from_ratios(dw, dl - eps, beta))) / (2 * eps)
    ok &= report("dL/dlog pi(chosen) matches finite differences", np.allclose(g_w, num_w, atol=1e-6))
    ok &= report("dL/dlog pi(rejected) matches finite differences", np.allclose(g_l, num_l, atol=1e-6))
    ok &= report("chosen and rejected gradients are equal and opposite", np.allclose(g_w, -g_l))

    top = int(np.argmax(w))
    ok &= report("the wrongly ranked pair B gets the largest weight", names[top].startswith("B"))

    print()
    print(f"{'pair':<20}{'margin':>8}{'weight':>9}{'dL/dlogp(w)':>13}{'dL/dlogp(l)':>13}")
    for i, n in enumerate(names):
        flag = "  <- biggest update" if i == top else ""
        print(f"{n:<20}{m[i]:>8.2f}{w[i]:>9.3f}{g_w[i]:>13.4f}{g_l[i]:>13.4f}{flag}")

    # Effect of beta: a bigger beta makes the same log-ratios a bigger margin, so weights shrink faster.
    print("\nSame batch, different beta (weight of pair A, the correctly ranked one):")
    for b in (0.01, 0.1, 0.5, 1.0):
        print(f"  beta={b:<5} margin={margins_from_ratios(dw, dl, b)[0]:.2f}  weight={grad_weights(margins_from_ratios(dw, dl, b))[0]:.3f}")

    print()
    print("All checks pass. DPO spends its updates where the implicit reward is wrong." if ok else "Some checks failed: re-derive d/dm of -log sigmoid(m).")


if __name__ == "__main__":
    main()
