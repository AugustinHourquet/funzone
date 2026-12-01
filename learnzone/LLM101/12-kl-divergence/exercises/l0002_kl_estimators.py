"""Lesson 0002 exercise: Monte-Carlo estimators of KL (Schulman's k1, k2, k3).

Setting (Schulman's notation). We can SAMPLE x ~ q and can evaluate log q(x) and
log p(x), but we do not sum over all x. We want KL(q || p) = E_{x~q}[log q(x)/p(x)].
Let  r = p(x) / q(x),  so  log r = log p(x) - log q(x).

Part A. Implement the three per-sample estimators.

    k1 = -log r
    k2 = (log r)^2 / 2
    k3 = (r - 1) - log r

  logr: shape (N,)  one log-ratio per sample
  returns: shape (N,)  one estimate per sample (their MEAN estimates the KL)

Part B. This is the RLHF per-token penalty. For each response, the penalty is
beta * sum over tokens of (log pi_policy - log pi_ref), i.e. the k1 estimate of
KL(policy || ref) summed over the response's tokens, times beta.

  logp_policy: shape (B, T)  log-prob of each sampled token under the policy
  logp_ref:    shape (B, T)  log-prob of the same tokens under the reference
  returns:     shape (B,)    one penalty per response

Run it:
    uv run python learnzone/LLM101/12-kl-divergence/exercises/l0002_kl_estimators.py

You are done when every line prints OK.
Hints and a reference solution live in lessons/0002-kl-in-llm-training.html.
"""

import numpy as np

rng = np.random.default_rng(0)


# ---------------------------------------------------------------------------
# YOUR TURN
# ---------------------------------------------------------------------------
def kl_estimators(logr: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (k1, k2, k3), each shape (N,), from logr = log p(x) - log q(x)."""
    raise NotImplementedError("Your code here")


def kl_penalty(logp_policy: np.ndarray, logp_ref: np.ndarray, beta: float) -> np.ndarray:
    """Per-response KL penalty, shape (B,): beta * sum_t (logp_policy - logp_ref)."""
    raise NotImplementedError("Your code here")


# ---------------------------------------------------------------------------
# Checker. No need to edit below this line.
# ---------------------------------------------------------------------------
Q = np.array([0.40, 0.30, 0.20, 0.10])  # we sample from this one
P = np.array([0.30, 0.30, 0.20, 0.20])  # compared against this one
EXACT = float(np.sum(Q * np.log(Q / P)))  # KL(q || p)

N_SAMPLES = 50  # samples per estimate
N_TRIALS = 4000  # how many independent estimates we make


def report(ok: bool, msg: str) -> bool:
    print(f"{'OK      ' if ok else 'MISMATCH'}  {msg}")
    return ok


def main() -> None:
    all_ok = True

    print("Part A: the three estimators")
    logr_test = np.array([-0.5, 0.0, 0.3, 1.0])
    r = np.exp(logr_test)
    got = kl_estimators(logr_test)
    exp = (-logr_test, 0.5 * logr_test**2, (r - 1) - logr_test)
    for name, g, e in zip(("k1", "k2", "k3"), got, exp):
        all_ok &= report(np.shape(g) == (4,) and np.allclose(g, e), f"{name} matches the formula on a test vector")

    # many trials: each trial draws N_SAMPLES from q and averages
    idx = rng.choice(len(Q), size=(N_TRIALS, N_SAMPLES), p=Q)  # shape (trials, samples)
    logr = np.log(P[idx]) - np.log(Q[idx])
    k1, k2, k3 = (a.reshape(N_TRIALS, N_SAMPLES).mean(axis=1) for a in kl_estimators(logr.reshape(-1)))

    print(f"\n  exact KL(q||p) = {EXACT:.5f} nats;  {N_TRIALS} trials of {N_SAMPLES} samples each")
    print(f"  {'':4s} {'mean':>9s} {'bias/true':>10s} {'std/true':>9s}")
    for name, a in (("k1", k1), ("k2", k2), ("k3", k3)):
        print(f"  {name:4s} {a.mean():9.5f} {(a.mean() - EXACT) / EXACT:+10.3f} {a.std() / EXACT:9.2f}")

    print("\nWhat the numbers should show")
    se = lambda a: a.std() / np.sqrt(N_TRIALS)
    all_ok &= report(abs(k1.mean() - EXACT) < 4 * se(k1), "k1 is unbiased (mean within noise of exact)")
    all_ok &= report(abs(k3.mean() - EXACT) < 4 * se(k3), "k3 is unbiased (mean within noise of exact)")
    all_ok &= report(abs(k2.mean() - EXACT) > 4 * se(k2), "k2 is biased (mean is measurably off, here too LOW)")
    all_ok &= report(k3.std() < k1.std(), "k3 has lower variance than k1")
    per_sample_k1, _, per_sample_k3 = kl_estimators(logr.reshape(-1))
    all_ok &= report(per_sample_k1.min() < 0, "k1 goes negative on some single samples")
    all_ok &= report(per_sample_k3.min() >= 0, "k3 is never negative (distance to a tangent line)")

    print("\nPart B: RLHF per-token penalty")
    lp_pol = np.log(np.array([[0.5, 0.4, 0.9], [0.2, 0.3, 0.6]]))  # shape (2, 3)
    lp_ref = np.log(np.array([[0.25, 0.4, 0.9], [0.4, 0.3, 0.3]]))  # shape (2, 3)
    pen = kl_penalty(lp_pol, lp_ref, beta=0.1)
    want = 0.1 * np.array([np.log(2.0), np.log(0.5) + np.log(2.0)])
    all_ok &= report(np.shape(pen) == (2,) and np.allclose(pen, want), f"penalty = {np.round(want, 4)}")

    print()
    if all_ok:
        print("All checks pass. Note the trade: k1 unbiased but noisy, k2 biased, k3 both fine.")
    else:
        print("Some checks failed. Check the sign of log r, and remember r = p/q, not q/p.")


if __name__ == "__main__":
    main()
