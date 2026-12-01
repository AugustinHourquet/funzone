"""Lesson 0002 exercise: the two formulas inside an RLHF PPO step.

Setting
-------
One sampled response has T tokens. For every token we know the log-probability
of the sampled token under the current policy and under the frozen reference
(SFT) model. The reward model gives ONE scalar score for the whole response.

Shapes (T tokens)
-----------------
    logp_pi:   (T,)   log pi(token_t | prefix)      current policy
    logp_ref:  (T,)   log pi_ref(token_t | prefix)  frozen reference model
    rm_score:  float  reward-model score of the full response
    beta:      float  KL coefficient

You write two functions:

  1. kl_penalised_rewards(logp_pi, logp_ref, rm_score, beta) -> (T,)
       reward_t = -beta * (logp_pi[t] - logp_ref[t])        for every token
       and the reward-model score is ADDED to the LAST token only.

  2. ppo_clipped_objective(logp_new, logp_old, advantages, eps) -> float
       ratio_t = exp(logp_new[t] - logp_old[t])
       term_t  = min(ratio_t * A_t, clip(ratio_t, 1-eps, 1+eps) * A_t)
       return the MEAN of term_t over tokens (this is what gradient ASCENT maximises).

Run it (from the repo root):
    uv run python learnzone/LLM101/10-rlhf/exercises/l0002_kl_reward_and_ppo.py

Hints and the reference solution live in lessons/0002-the-rl-step-kl-and-ppo.html.
"""

import numpy as np


# ---------------------------------------------------------------------------
# YOUR TURN
# ---------------------------------------------------------------------------
def kl_penalised_rewards(
    logp_pi: np.ndarray, logp_ref: np.ndarray, rm_score: float, beta: float
) -> np.ndarray:
    """Per-token reward = -beta * log-ratio, plus rm_score on the final token.

    logp_pi, logp_ref: shape (T,). Returns shape (T,). Do not modify the inputs.
    """
    raise NotImplementedError("Your code here")


def ppo_clipped_objective(
    logp_new: np.ndarray, logp_old: np.ndarray, advantages: np.ndarray, eps: float = 0.2
) -> float:
    """PPO clipped surrogate, averaged over tokens.

    logp_new, logp_old, advantages: shape (T,). Returns a Python float.
    """
    raise NotImplementedError("Your code here")


# ---------------------------------------------------------------------------
# Checker. No need to edit below this line.
# ---------------------------------------------------------------------------
def main() -> None:
    ok_all = True

    def report(name: str, ok: bool, extra: str = "") -> None:
        nonlocal ok_all
        ok_all &= bool(ok)
        print(f"{name:<46} {'OK' if ok else 'MISMATCH'} {extra}")

    # --- Part 1: KL-penalised rewards, hand-computed -----------------------
    logp_pi = np.array([-1.0, -0.5, -2.0, -0.2])
    logp_ref = np.array([-1.5, -0.5, -1.0, -1.2])
    # log-ratios: 0.5, 0.0, -1.0, 1.0   with beta = 0.1 -> -0.05, 0.0, +0.1, -0.1
    got = kl_penalised_rewards(logp_pi, logp_ref, rm_score=2.0, beta=0.1)
    want = np.array([-0.05, 0.0, 0.1, 1.9])
    report("per-token rewards (RM score on last token)", got.shape == (4,) and np.allclose(got, want), f"got {np.round(got, 3)}")

    # Policy == reference -> zero penalty, so only the final RM score remains.
    got0 = kl_penalised_rewards(logp_ref, logp_ref, rm_score=1.0, beta=0.5)
    report("no drift from reference -> penalty is 0", np.allclose(got0, [0, 0, 0, 1.0]))

    # Sum of the penalty part is -beta * (sum of log-ratios): a sample estimate of -beta * KL.
    pen = kl_penalised_rewards(logp_pi, logp_ref, rm_score=0.0, beta=0.1).sum()
    report("penalty sums to -beta * sum(log-ratio)", np.isclose(pen, -0.1 * (logp_pi - logp_ref).sum()))

    # --- Part 2: PPO clipped objective, hand-computed ----------------------
    # ratios = exp([0, ln 1.5, ln 0.5, ln 1.5, ln 0.5]) = [1, 1.5, 0.5, 1.5, 0.5]
    logp_old = np.zeros(5)
    logp_new = np.log(np.array([1.0, 1.5, 0.5, 1.5, 0.5]))
    adv = np.array([1.0, 1.0, 1.0, -1.0, -1.0])
    # eps = 0.2 -> clip range [0.8, 1.2]
    # t0: min(1*1, 1*1)         =  1.0
    # t1: min(1.5*1, 1.2*1)     =  1.2   (A>0, ratio too high: gradient dead)
    # t2: min(0.5*1, 0.8*1)     =  0.5   (A>0, ratio low: unclipped, still pushes up)
    # t3: min(1.5*-1, 1.2*-1)   = -1.5   (A<0, ratio high: unclipped, still pushes down)
    # t4: min(0.5*-1, 0.8*-1)   = -0.8   (A<0, ratio too low: gradient dead)
    want_obj = (1.0 + 1.2 + 0.5 - 1.5 - 0.8) / 5
    got_obj = ppo_clipped_objective(logp_new, logp_old, adv, eps=0.2)
    report("clipped objective on 5 tokens", np.isclose(got_obj, want_obj), f"(got {got_obj:.4f}, want {want_obj:.4f})")

    # With the old policy as the new policy, ratio = 1 and the objective is mean(A).
    a = np.array([0.3, -1.2, 0.7])
    same = ppo_clipped_objective(np.array([-1.0, -2.0, -0.3]), np.array([-1.0, -2.0, -0.3]), a)
    report("ratio = 1 -> objective is mean(advantage)", np.isclose(same, a.mean()))

    # Clipping caps the upside: a huge ratio with A > 0 can never score above (1+eps)*A.
    capped = ppo_clipped_objective(np.array([np.log(50.0)]), np.array([0.0]), np.array([2.0]), eps=0.2)
    report("upside is capped at (1+eps)*A", np.isclose(capped, 2.4))

    print("\nAll checks passed. That is the core arithmetic of a PPO RLHF step." if ok_all else "\nSome checks failed. Compare against the worked numbers in the comments.")


if __name__ == "__main__":
    main()
