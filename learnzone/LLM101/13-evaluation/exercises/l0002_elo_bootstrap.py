"""Lesson 0002 exercise: Elo ratings from pairwise battles, and a bootstrap CI.

Run it (from the repo root):
    uv run python learnzone/LLM101/13-evaluation/exercises/l0002_elo_bootstrap.py

Part A: Elo
-----------
battles: list of (winner, loser) tuples of model names, in the order they happened.
Every model starts at 1000. After each battle, with K = 32:

    expected_winner = 1 / (1 + 10 ** ((r_loser - r_winner) / 400))
    r_winner += K * (1 - expected_winner)
    r_loser  -= K * (1 - expected_winner)        (the loser gives up exactly what the winner gains)

    elo_ratings(battles, k=32.0, init=1000.0) -> dict[str, float]

Hand-computed checks:
    [("A","B")]                -> A = 1016.0, B = 984.0      (expected 0.5, so K * 0.5 = 16)
    [("A","B"), ("A","B")]     -> A = 1030.53, B = 969.47    (second win: expected 0.5459, gain 14.53)
    Elo is order-dependent: the same battles in a different order can give different ratings.

Part B: Bootstrap confidence interval for an accuracy
-----------------------------------------------------
    correct: np.ndarray, shape (n,), values 0 or 1 (1 = the model got item i right)
    rng:     np.random.Generator
    returns: (low, high), the 2.5th and 97.5th percentiles of the bootstrap means

Recipe: draw n_boot resamples of the n items WITH replacement, take the mean of
each resample, then np.percentile(means, [2.5, 97.5]).
    idx = rng.integers(0, n, size=(n_boot, n))    # shape (n_boot, n): item indices
    correct[idx] has shape (n_boot, n); .mean(axis=1) has shape (n_boot,)

Checks: 60/100 correct should give about 0.60 +/- 1.96 * sqrt(0.6 * 0.4 / 100),
i.e. [0.504, 0.696]; the same 60% on 10 items must give a much wider interval;
all-correct data gives a zero-width interval at 1.0.

BT (Bradley-Terry) is provided for you. Read bt_ratings: it is what Chatbot Arena
fits instead of online Elo. Hints and solutions live in lessons/0002-evals-from-real-failures.html.
"""

import numpy as np


# ---------------------------------------------------------------------------
# YOUR TURN
# ---------------------------------------------------------------------------
def elo_ratings(
    battles: list[tuple[str, str]], k: float = 32.0, init: float = 1000.0
) -> dict[str, float]:
    """Run the Elo update over the battles in order. Return {model: rating}."""
    raise NotImplementedError("Your code here")


def bootstrap_ci(
    correct: np.ndarray, rng: np.random.Generator, n_boot: int = 5000
) -> tuple[float, float]:
    """95% percentile bootstrap CI for the mean of a 0/1 array of shape (n,)."""
    raise NotImplementedError("Your code here")


# ---------------------------------------------------------------------------
# Provided: Bradley-Terry by gradient ascent on the log-likelihood.
# P(a beats b) = 1 / (1 + exp(-(xi_a - xi_b))).  Order of battles does not matter.
# ---------------------------------------------------------------------------
def bt_ratings(
    battles: list[tuple[str, str]], iters: int = 2000, lr: float = 0.5
) -> dict[str, float]:
    models = sorted({m for pair in battles for m in pair})
    index = {m: i for i, m in enumerate(models)}
    w = np.array([index[a] for a, _ in battles])  # winner index per battle, shape (T,)
    l = np.array([index[b] for _, b in battles])  # loser index per battle, shape (T,)
    xi = np.zeros(len(models))
    for _ in range(iters):
        p_win = 1.0 / (1.0 + np.exp(-(xi[w] - xi[l])))  # (T,)
        grad = np.zeros_like(xi)
        np.add.at(grad, w, 1.0 - p_win)
        np.add.at(grad, l, -(1.0 - p_win))
        xi += lr * grad / len(battles)
        xi -= xi.mean()  # ratings are only defined up to a shift
    return {m: float(xi[index[m]]) for m in models}


# ---------------------------------------------------------------------------
# Checker. No need to edit below this line.
# ---------------------------------------------------------------------------
def check(label: str, ok: bool, detail: str) -> bool:
    print(f"{label:<40} {detail:<34} ->  {'OK' if ok else 'MISMATCH'}")
    return ok


def main() -> None:
    all_ok = True

    print("Part A: Elo")
    r = elo_ratings([("A", "B")])
    all_ok &= check("one battle", np.isclose(r["A"], 1016) and np.isclose(r["B"], 984),
                    f"A={r['A']:.2f} B={r['B']:.2f}")
    r = elo_ratings([("A", "B"), ("A", "B")])
    all_ok &= check("two battles", np.isclose(r["A"], 1030.53, atol=0.01) and np.isclose(r["B"], 969.47, atol=0.01),
                    f"A={r['A']:.2f} B={r['B']:.2f}")

    battles = [("A", "B"), ("B", "C"), ("A", "C"), ("C", "A"), ("B", "A"), ("A", "B")]
    fwd = elo_ratings(battles)
    rev = elo_ratings(battles[::-1])
    all_ok &= check("ratings sum stays 3000", np.isclose(sum(fwd.values()), 3000.0), f"sum={sum(fwd.values()):.2f}")
    print(f"  same battles, order reversed: A {fwd['A']:.1f} vs {rev['A']:.1f}  (Elo is order-dependent)")

    print("\nBT (provided): A beats B 3 times out of 4  ->  xi_A - xi_B should be ln 3 = 1.0986")
    bt = bt_ratings([("A", "B")] * 3 + [("B", "A")])
    diff = bt["A"] - bt["B"]
    all_ok &= check("BT gap", np.isclose(diff, np.log(3), atol=1e-3), f"gap={diff:.4f}")
    print(f"  on the Elo scale that is {400 * diff / np.log(10):.1f} points  (400 * log10(3) = 190.8)")

    print("\nPart B: bootstrap CI")
    rng = np.random.default_rng(0)
    data = np.array([1] * 60 + [0] * 40)
    lo, hi = bootstrap_ci(data, rng)
    se = np.sqrt(0.6 * 0.4 / 100)
    all_ok &= check("60/100 vs normal 0.504..0.696",
                    abs(lo - (0.6 - 1.96 * se)) < 0.02 and abs(hi - (0.6 + 1.96 * se)) < 0.02,
                    f"[{lo:.3f}, {hi:.3f}]")
    lo10, hi10 = bootstrap_ci(np.array([1] * 6 + [0] * 4), rng)
    all_ok &= check("60% on 10 items is much wider", (hi10 - lo10) > 2 * (hi - lo), f"[{lo10:.3f}, {hi10:.3f}]")
    lo1, hi1 = bootstrap_ci(np.ones(50), rng)
    all_ok &= check("all correct -> zero width", lo1 == 1.0 and hi1 == 1.0, f"[{lo1:.3f}, {hi1:.3f}]")

    print("\nAll checks pass. Nice work." if all_ok else "\nSome checks failed. Re-read the recipe in the docstring.")


if __name__ == "__main__":
    main()
