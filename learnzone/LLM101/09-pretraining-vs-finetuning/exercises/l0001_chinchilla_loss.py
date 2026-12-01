"""Lesson 0001 exercise: size a pretraining run, and score a language model.

Two small jobs, both numpy-only.

Job 1: `chinchilla_optimal(C)`
    Given a training compute budget C (FLOPs), return the compute-optimal
    parameter count N and token count D, using
        C = 6 * N * D        (FLOPs for forward + backward, per Kaplan et al.)
        D = 20 * N           (Chinchilla rule of thumb: ~20 tokens/parameter)
    Solve those two equations for N and D.

Job 2: `cross_entropy(logits, targets)` and `perplexity(loss)`
    logits:  shape (T, V)  float, one row of raw scores per position
    targets: shape (T,)    int,   the TRUE next-token id at each position
    Return the MEAN over the T positions of  -log softmax(logits)[t, targets[t]]
    (natural log, so the unit is nats). Perplexity = exp(loss).
    Use a numerically stable log-softmax: subtract each row's max first.

Run it from the repo root:
    uv run python learnzone/LLM101/09-pretraining-vs-finetuning/exercises/l0001_chinchilla_loss.py

Hints and a worked example live in lessons/0001-pretraining.html.
"""

import math

import numpy as np


# ---------------------------------------------------------------------------
# YOUR TURN
# ---------------------------------------------------------------------------
def chinchilla_optimal(C: float, tokens_per_param: float = 20.0) -> tuple[float, float]:
    """Return (N, D): parameters and training tokens that spend exactly C FLOPs.

    C: compute budget in FLOPs, e.g. 5.76e23
    tokens_per_param: the ratio D / N (20 = Chinchilla-optimal)
    Must satisfy 6 * N * D == C and D == tokens_per_param * N.
    """
    raise NotImplementedError("Your code here")


def cross_entropy(logits: np.ndarray, targets: np.ndarray) -> float:
    """Mean next-token cross-entropy in nats.

    logits:  (T, V) raw scores
    targets: (T,)   integer ids in [0, V)
    Returns a single float.
    """
    raise NotImplementedError("Your code here")


def perplexity(loss: float) -> float:
    """exp(loss): 'the model is as unsure as a fair die with this many sides'."""
    raise NotImplementedError("Your code here")


# ---------------------------------------------------------------------------
# Checker. No need to edit below this line.
# ---------------------------------------------------------------------------
def _reference_cross_entropy(logits: np.ndarray, targets: np.ndarray) -> float:
    """Slow, loop-based reference (plain math, no tricks)."""
    total = 0.0
    for row, y in zip(logits, targets):
        m = max(row)
        log_z = m + math.log(sum(math.exp(v - m) for v in row))
        total += -(row[y] - log_z)
    return total / len(targets)


def _check(name: str, ok: bool, detail: str = "") -> bool:
    print(f"{name:<44} {'OK' if ok else 'MISMATCH'}  {detail}")
    return ok


def main() -> None:
    all_ok = True

    # --- Job 1: sizing -------------------------------------------------
    print("Job 1: compute-optimal sizing")
    N, D = chinchilla_optimal(5.76e23)  # the compute Chinchilla (70B, 1.4T) used
    all_ok &= _check("C=5.76e23: N about 69B", math.isclose(N, 6.93e10, rel_tol=0.01), f"N={N:.3e}")
    all_ok &= _check("C=5.76e23: D about 1.39T", math.isclose(D, 1.386e12, rel_tol=0.01), f"D={D:.3e}")
    all_ok &= _check("D == 20 * N", math.isclose(D, 20 * N, rel_tol=1e-9))
    all_ok &= _check("6 * N * D == C", math.isclose(6 * N * D, 5.76e23, rel_tol=1e-9))

    N1, D1 = chinchilla_optimal(1.21e20)  # paper's Table 3 row for a 1B model
    all_ok &= _check("C=1.21e20: N about 1.0B", math.isclose(N1, 1.0e9, rel_tol=0.01), f"N={N1:.3e}")

    N2, D2 = chinchilla_optimal(4.0e22, tokens_per_param=150.0)  # an over-trained 7B-ish run
    all_ok &= _check("ratio 150, C=4e22: N about 6.7B", math.isclose(N2, 6.67e9, rel_tol=0.01), f"N={N2:.3e}")
    all_ok &= _check("ratio 150: 6 * N * D == C", math.isclose(6 * N2 * D2, 4.0e22, rel_tol=1e-9))

    # --- Job 2: loss and perplexity -----------------------------------------
    print("\nJob 2: cross-entropy and perplexity")
    V = 50
    uniform = np.zeros((4, V))
    tg = np.array([3, 7, 7, 0])
    loss_u = cross_entropy(uniform, tg)
    all_ok &= _check("uniform logits: loss == ln(V)", math.isclose(loss_u, math.log(V), rel_tol=1e-9), f"{loss_u:.4f}")
    all_ok &= _check("uniform logits: perplexity == V", math.isclose(perplexity(loss_u), V, rel_tol=1e-9))

    rng = np.random.default_rng(0)
    logits = rng.normal(size=(6, 11)) * 3
    targets = rng.integers(0, 11, size=6)
    all_ok &= _check(
        "random logits match reference",
        math.isclose(cross_entropy(logits, targets), _reference_cross_entropy(logits, targets), rel_tol=1e-9),
    )

    big = np.array([[1000.0, 0.0, -1000.0]])  # overflows a naive exp()
    loss_big = cross_entropy(big, np.array([0]))
    all_ok &= _check("huge logits stay finite (stable softmax)", math.isfinite(loss_big) and loss_big < 1e-6)

    sure = np.array([[0.0, 20.0, 0.0]])
    all_ok &= _check("confident and right: loss near 0", cross_entropy(sure, np.array([1])) < 1e-6)
    all_ok &= _check(
        "confident and wrong: loss large",
        cross_entropy(sure, np.array([0])) > 19.0,
        f"{cross_entropy(sure, np.array([0])):.2f}",
    )

    print()
    print("All checks passed. You can now size a run and score a model." if all_ok else "Some checks failed. Re-read the docstring formulas.")


if __name__ == "__main__":
    main()
