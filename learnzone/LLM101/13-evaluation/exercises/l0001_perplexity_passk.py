"""Lesson 0001 exercise: perplexity from token log-probs, and unbiased pass@k.

Run it (from the repo root):
    uv run python learnzone/LLM101/13-evaluation/exercises/l0001_perplexity_passk.py

Part A: perplexity
------------------
perplexity(logprobs) = exp( - mean(logprobs) )

    logprobs: np.ndarray, shape (n_tokens,)   natural-log probability the model
                                               gave to each actual next token.
                                               All values are <= 0.
    returns:  float

Then word_perplexity divides the SAME total negative log-likelihood by the
number of WORDS instead of tokens, so it does not depend on the tokenizer:

    word_perplexity(logprobs, n_words) = exp( - sum(logprobs) / n_words )

Hand-computed checks (see lesson 0001, section 01):
    two tokens with p = 1/2 and p = 1/4      -> perplexity 2**1.5 = 2.8284
    tokenizer A: 6 tokens, each p = 1/2      -> perplexity 2
    tokenizer B: 3 tokens, each p = 1/4      -> perplexity 4
    both texts are the same 3 words, total NLL = 6 ln 2 in both cases
                                             -> word perplexity 4 for both

Part B: pass@k (Chen et al. 2021, "Evaluating Large Language Models Trained on Code")
-------------------------------------------------------------------------------------
You sampled n programs for one problem; c of them passed the unit tests.
Unbiased estimate that at least one of k samples passes:

    pass@k = 1 - C(n-c, k) / C(n, k)

The paper's numerically stable form (no huge binomials):

    if n - c < k:  return 1.0
    else:          return 1 - prod_{i = n-c+1 .. n} (1 - k / i)

    n, c, k: ints, with 0 <= c <= n and 1 <= k <= n
    np.arange(n - c + 1, n + 1) has shape (c,) and holds i = n-c+1 .. n
    (when c == 0 it is empty and np.prod of an empty array is 1.0, so pass@k = 0)

Hand-computed checks (n = 5, c = 2):
    k=1: 1 - 3/5  = 0.4       k=2: 1 - 3/10 = 0.7
    k=3: 1 - 1/10 = 0.9       k=4: 1.0 (only 3 failures, any 4 samples contain a pass)

Hints and a reference solution live in lessons/0001-automatic-evaluation.html.
"""

import math

import numpy as np


# ---------------------------------------------------------------------------
# YOUR TURN
# ---------------------------------------------------------------------------
def perplexity(logprobs: np.ndarray) -> float:
    """exp of the average negative log-likelihood. logprobs: (n_tokens,)."""
    raise NotImplementedError("Your code here")


def word_perplexity(logprobs: np.ndarray, n_words: int) -> float:
    """Total NLL divided by the number of words (not tokens), then exp."""
    raise NotImplementedError("Your code here")


def pass_at_k(n: int, c: int, k: int) -> float:
    """Unbiased pass@k from n samples of which c passed. Stable product form."""
    raise NotImplementedError("Your code here")


# ---------------------------------------------------------------------------
# Checker. No need to edit below this line.
# ---------------------------------------------------------------------------
def check(label: str, got: float, want: float) -> bool:
    ok = bool(np.isclose(got, want, atol=1e-9))
    print(f"{label:<44} got {got:.4f}  want {want:.4f}  ->  {'OK' if ok else 'MISMATCH'}")
    return ok


def main() -> None:
    ln = math.log
    all_ok = True

    print("Part A: perplexity")
    all_ok &= check("p = 1/2, 1/4", perplexity(np.array([ln(1 / 2), ln(1 / 4)])), 2**1.5)
    all_ok &= check("tokenizer A: 6 tokens, p = 1/2", perplexity(np.full(6, ln(1 / 2))), 2.0)
    all_ok &= check("tokenizer B: 3 tokens, p = 1/4", perplexity(np.full(3, ln(1 / 4))), 4.0)
    all_ok &= check("word ppl, tokenizer A (3 words)", word_perplexity(np.full(6, ln(1 / 2)), 3), 4.0)
    all_ok &= check("word ppl, tokenizer B (3 words)", word_perplexity(np.full(3, ln(1 / 4)), 3), 4.0)

    print("\nPart B: pass@k, n=5, c=2")
    for k, want in [(1, 0.4), (2, 0.7), (3, 0.9), (4, 1.0)]:
        all_ok &= check(f"pass@{k}", pass_at_k(5, 2, k), want)
    all_ok &= check("pass@1, n=10, c=0", pass_at_k(10, 0, 1), 0.0)
    all_ok &= check("pass@10, n=10, c=10", pass_at_k(10, 10, 10), 1.0)

    # Cross-check against the textbook binomial formula on bigger numbers.
    n, c = 200, 37
    for k in (1, 10, 100):
        exact = 1 - math.comb(n - c, k) / math.comb(n, k)
        all_ok &= check(f"pass@{k}, n=200, c=37 vs math.comb", pass_at_k(n, c, k), exact)

    # Why not 1 - (1 - c/n)^k ? It is a different (biased) estimator.
    naive = 1 - (1 - 2 / 5) ** 2
    print(f"\nnaive 1-(1-c/n)^k at n=5, c=2, k=2: {naive:.2f}  (unbiased estimator: 0.70)")

    print("\nAll checks pass. Nice work." if all_ok else "\nSome checks failed. Re-read the formulas in the docstring.")


if __name__ == "__main__":
    main()
