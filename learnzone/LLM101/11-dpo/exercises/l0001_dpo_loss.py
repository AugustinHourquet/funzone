"""Lesson 0001 exercise: implement the DPO loss and its implicit reward.

Goal
----
Given the log-probabilities of whole responses (sequence level, already summed
over tokens) under the policy and under the frozen reference model, compute

    implicit reward   r_hat(y)  = beta * (log pi(y) - log pi_ref(y))
    DPO loss per pair  L        = -log sigmoid( r_hat(y_w) - r_hat(y_l) )
                                = -log sigmoid( beta * [ (log pi(y_w) - log pi_ref(y_w))
                                                        - (log pi(y_l) - log pi_ref(y_l)) ] )

w = "winner" (chosen), l = "loser" (rejected). No reward model, no sampling.

Shapes: every log-prob argument is a 1-D float array of shape (B,), one entry
per preference pair. Both functions return shape (B,).

Hint on numerics: -log(sigmoid(x)) = log(1 + exp(-x)) = np.logaddexp(0.0, -x).
This stays finite even for x = -1000, where a naive np.log(1/(1+np.exp(1000)))
overflows.

Run it (from the repo root):
    uv run python learnzone/LLM101/11-dpo/exercises/l0001_dpo_loss.py

Hints and a reference solution live in lessons/0001-from-rlhf-to-dpo.html.
"""

import numpy as np


# ---------------------------------------------------------------------------
# YOUR TURN
# ---------------------------------------------------------------------------
def implicit_reward(logp: np.ndarray, ref_logp: np.ndarray, beta: float) -> np.ndarray:
    """Implicit reward beta * (log pi(y) - log pi_ref(y)).

    logp:     (B,) log pi_theta(y | x) for B responses
    ref_logp: (B,) log pi_ref(y | x) for the same responses
    Returns:  (B,)
    """
    raise NotImplementedError("Your code here")


def dpo_loss(
    logp_w: np.ndarray,
    logp_l: np.ndarray,
    ref_logp_w: np.ndarray,
    ref_logp_l: np.ndarray,
    beta: float,
) -> np.ndarray:
    """Per-pair DPO loss. All inputs (B,). Returns (B,).

    Use implicit_reward for the chosen and rejected side, take the difference
    (the margin), then apply -log sigmoid.
    """
    raise NotImplementedError("Your code here")


# ---------------------------------------------------------------------------
# Checker. No need to edit below this line.
# ---------------------------------------------------------------------------
def report(name: str, ok: bool) -> bool:
    print(f"{name:<58} {'OK' if ok else 'MISMATCH'}")
    return bool(ok)


def main() -> None:
    beta = 0.1
    # Three pairs. Policy and reference log-probs are chosen so the log-ratios are
    # easy to compute by hand:
    #   pair A: chosen up (+2),  rejected down (-2)  -> margin = 0.1 * ( 2 - (-2)) =  0.4
    #   pair B: chosen down (-3), rejected up (+1)   -> margin = 0.1 * (-3 - ( 1)) = -0.4
    #   pair C: policy == reference on both          -> margin = 0
    logp_w = np.array([-10.0, -13.0, -7.0])
    ref_w = np.array([-12.0, -10.0, -7.0])
    logp_l = np.array([-20.0, -17.0, -9.0])
    ref_l = np.array([-18.0, -18.0, -9.0])

    ok = True
    r_w = implicit_reward(logp_w, ref_w, beta)
    ok &= report("implicit reward of chosen = [0.2, -0.3, 0.0]", np.allclose(r_w, [0.2, -0.3, 0.0]))

    loss = dpo_loss(logp_w, logp_l, ref_w, ref_l, beta)
    ok &= report("shape is (B,)", loss.shape == (3,))
    # Hand values: log(1 + e^-0.4) = 0.51301, log(1 + e^+0.4) = 0.91301, log 2 = 0.69315
    ok &= report("pair A loss = log(1+e^-0.4) = 0.5130", np.isclose(loss[0], 0.51301, atol=1e-4))
    ok &= report("pair B loss = log(1+e^+0.4) = 0.9130", np.isclose(loss[1], 0.91301, atol=1e-4))
    ok &= report("pair C loss = log 2 = 0.6931", np.isclose(loss[2], np.log(2), atol=1e-6))

    # Sanity property from the lesson: at initialisation the policy IS the reference.
    rng = np.random.default_rng(0)
    lw, ll = rng.normal(-15, 4, size=8), rng.normal(-15, 4, size=8)
    init = dpo_loss(lw, ll, lw, ll, beta=0.37)
    ok &= report("pi == pi_ref  ->  loss = log 2 for every pair", np.allclose(init, np.log(2)))

    # Swapping chosen and rejected must give the "mirror" loss: L(m) - L(-m) = -m.
    swapped = dpo_loss(logp_l, logp_w, ref_l, ref_w, beta)
    margin = beta * ((logp_w - ref_w) - (logp_l - ref_l))
    ok &= report("L(swap) - L = margin  (log-sigmoid identity)", np.allclose(swapped - loss, margin))

    # Numerical stability: a hugely wrong pair should give a big finite loss.
    big = dpo_loss(np.array([-2000.0]), np.array([0.0]), np.array([0.0]), np.array([0.0]), beta=1.0)
    ok &= report("margin = -2000 gives finite loss ~ 2000", np.isfinite(big).all() and np.isclose(big[0], 2000.0))

    # The metric TRL logs as rewards/accuracies: how often is r_hat(chosen) > r_hat(rejected)?
    acc = np.mean(margin > 0)
    ok &= report("reward accuracy on the 3 pairs = 1/3", np.isclose(acc, 1 / 3))

    print()
    print("All checks pass. You just wrote the whole DPO objective." if ok else "Some checks failed: re-read the formula in the docstring.")


if __name__ == "__main__":
    main()
