"""Lesson 0001 exercise: KL, cross-entropy, and forward vs reverse KL.

Part A. Implement two functions on discrete distributions:

    kl(p, q)             = sum_i p_i * log(p_i / q_i)       KL(P || Q)
    cross_entropy(p, q)  = - sum_i p_i * log(q_i)           H(P, Q)

  p, q: shape (K,), non-negative, each sums to 1. Use natural log (nats).
  Convention: terms with p_i == 0 contribute 0 (0 * log 0 = 0). Assume q_i > 0
  wherever p_i > 0. Both functions return a Python float / NumPy scalar.

Part B. Implement `fit_gaussian` by grid search. The target P is bimodal
(two bumps, at x = -2 and x = +2). We fit ONE discretised Gaussian Q(mu, sigma)
to it, once minimising forward KL(P || Q) and once reverse KL(Q || P).

  xs: shape (N,)  the bin centres
  p:  shape (N,)  the target distribution over those bins
  discretised_gaussian(xs, mu, sigma) -> shape (N,), sums to 1 (provided)

Run it:
    uv run python learnzone/LLM101/12-kl-divergence/exercises/l0001_kl_cross_entropy.py

You are done when every line prints OK.
Hints and a reference solution live in lessons/0001-kl-definition-and-direction.html.
"""

import numpy as np

rng = np.random.default_rng(0)


# ---------------------------------------------------------------------------
# Part A: YOUR TURN
# ---------------------------------------------------------------------------
def kl(p: np.ndarray, q: np.ndarray) -> float:
    """KL(P || Q) in nats. p, q: shape (K,). Skip terms where p_i == 0."""
    raise NotImplementedError("Your code here")


def cross_entropy(p: np.ndarray, q: np.ndarray) -> float:
    """H(P, Q) = -sum p_i log q_i in nats. p, q: shape (K,). Skip p_i == 0."""
    raise NotImplementedError("Your code here")


# ---------------------------------------------------------------------------
# Part B helpers (provided)
# ---------------------------------------------------------------------------
def discretised_gaussian(xs: np.ndarray, mu: float, sigma: float) -> np.ndarray:
    """Gaussian bump evaluated at xs, normalised to sum to 1. Shape (N,)."""
    w = np.exp(-0.5 * ((xs - mu) / sigma) ** 2) + 1e-12  # tiny floor: no exact zeros
    return w / w.sum()


XS = np.linspace(-6, 6, 121)  # N = 121 bins
P_BIMODAL = 0.5 * discretised_gaussian(XS, -2.0, 0.5) + 0.5 * discretised_gaussian(XS, 2.0, 0.5)

MUS = np.linspace(-4, 4, 81)  # candidate means, shape (81,)
SIGMAS = np.linspace(0.3, 4.0, 38)  # candidate std-devs, shape (38,)


# ---------------------------------------------------------------------------
# Part B: YOUR TURN
# ---------------------------------------------------------------------------
def fit_gaussian(p: np.ndarray, direction: str) -> tuple[float, float]:
    """Grid-search the (mu, sigma) in MUS x SIGMAS that minimises a KL.

    direction == "forward": minimise KL(P || Q)   (P = target p, Q = the Gaussian)
    direction == "reverse": minimise KL(Q || P)

    Build Q with discretised_gaussian(XS, mu, sigma), score it with your `kl`,
    keep the best. Return (best_mu, best_sigma).
    """
    raise NotImplementedError("Your code here")


# ---------------------------------------------------------------------------
# Checker. No need to edit below this line.
# ---------------------------------------------------------------------------
def random_dist(k: int) -> np.ndarray:
    w = rng.random(k) + 0.05
    return w / w.sum()


def report(ok: bool, msg: str) -> bool:
    print(f"{'OK      ' if ok else 'MISMATCH'}  {msg}")
    return ok


def main() -> None:
    all_ok = True
    p, q = random_dist(6), random_dist(6)

    ref_kl = float(np.sum(p * np.log(p / q)))
    ref_ce = float(-np.sum(p * np.log(q)))
    ref_h = float(-np.sum(p * np.log(p)))

    print("Part A: definitions")
    all_ok &= report(np.isclose(kl(p, q), ref_kl), f"KL(P||Q) = {ref_kl:.4f}")
    all_ok &= report(np.isclose(cross_entropy(p, q), ref_ce), f"H(P,Q)  = {ref_ce:.4f}")
    all_ok &= report(np.isclose(kl(p, p), 0.0), "KL(P||P) = 0")
    all_ok &= report(kl(p, q) >= 0 and kl(q, p) >= 0, "KL is never negative")
    all_ok &= report(not np.isclose(kl(p, q), kl(q, p)), f"asymmetric: KL(P||Q)={kl(p, q):.4f} vs KL(Q||P)={kl(q, p):.4f}")
    all_ok &= report(
        np.isclose(cross_entropy(p, q), cross_entropy(p, p) + kl(p, q)),
        f"identity H(P,Q) = H(P) + KL(P||Q):  {ref_ce:.4f} = {ref_h:.4f} + {ref_kl:.4f}",
    )
    zero_p = np.array([0.5, 0.5, 0.0])
    zero_q = np.array([0.25, 0.5, 0.25])
    all_ok &= report(np.isclose(kl(zero_p, zero_q), 0.5 * np.log(2.0)), "p_i = 0 terms are skipped")

    print("\nPart B: fit one Gaussian to a two-bump target")
    mu_f, sd_f = fit_gaussian(P_BIMODAL, "forward")
    mu_r, sd_r = fit_gaussian(P_BIMODAL, "reverse")
    print(f"  forward KL(P||Q): mu = {mu_f:+.2f}, sigma = {sd_f:.2f}")
    print(f"  reverse KL(Q||P): mu = {mu_r:+.2f}, sigma = {sd_r:.2f}")
    all_ok &= report(abs(mu_f) < 0.3 and sd_f > 1.5, "forward is mode-COVERING: sits between the bumps, wide")
    all_ok &= report(abs(abs(mu_r) - 2.0) < 0.3 and sd_r < 0.8, "reverse is mode-SEEKING: locks onto one bump, narrow")

    print()
    if all_ok:
        print("All checks pass. Forward KL covers, reverse KL seeks.")
    else:
        print("Some checks failed. Re-read the formulas in the lesson and check which argument is the expectation.")


if __name__ == "__main__":
    main()
