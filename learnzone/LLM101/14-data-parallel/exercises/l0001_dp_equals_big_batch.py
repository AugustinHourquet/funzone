"""Lesson 0001 exercise: data parallelism == one big batch.

Goal
----
Simulate N data-parallel workers in NumPy on a linear-regression model and show
that "each worker computes a gradient on its shard, all-reduce (mean) the
gradients, everyone takes the same step" gives EXACTLY the same update as one
process training on the full batch.

Model:  y_hat = X @ w        loss = mean((X @ w - y) ** 2)   (mean over the rows it sees)

Shapes
------
    w        (D,)        weights; every replica holds its own copy
    X_shard  (n, D)      one worker's slice of the batch (n = B / N rows)
    y_shard  (n,)        its targets
    grads    list of N arrays, each (D,)   one local gradient per worker

Run it:
    uv run python learnzone/LLM101/14-data-parallel/exercises/l0001_dp_equals_big_batch.py

You are done when every check prints OK. Hints and a reference solution live in
lessons/0001-replicate-split-average.html.
"""

import numpy as np

rng = np.random.default_rng(0)

D = 5  # number of weights
B = 12  # global batch size (rows)
N = 4  # number of workers (B divisible by N)
LR = 0.1


def local_gradient(w: np.ndarray, X: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Gradient of mean((X @ w - y) ** 2) with respect to w, on the rows given.

    w: (D,)   X: (n, D)   y: (n,)   ->  returns (D,)

    Hint: the gradient is (2 / n) * X.T @ (X @ w - y)
    """
    raise NotImplementedError("Your code here")


def all_reduce_mean(grads: list[np.ndarray]) -> np.ndarray:
    """What all-reduce(mean) leaves on EVERY worker.

    grads: list of N arrays, each (D,), one per worker
    returns: (D,) the element-wise mean over workers
    """
    raise NotImplementedError("Your code here")


def dp_step(weights: list[np.ndarray], shards: list[tuple[np.ndarray, np.ndarray]], lr: float) -> list[np.ndarray]:
    """One data-parallel SGD step. Each worker must end with its own updated copy.

    weights: list of N arrays (D,), worker i's replica
    shards:  list of N (X_i, y_i) pairs
    returns: list of N updated weight arrays (D,)

    Steps: local gradient on own shard -> all_reduce_mean -> every worker applies
    w_i - lr * averaged_gradient. Do not modify the input arrays in place.
    """
    raise NotImplementedError("Your code here")


# ---------------------------------------------------------------------------
# Checker. No need to edit below this line.
# ---------------------------------------------------------------------------
def main() -> None:
    X = rng.normal(size=(B, D))
    true_w = rng.normal(size=D)
    y = X @ true_w + 0.1 * rng.normal(size=B)
    w0 = rng.normal(size=D)

    # Reference: ONE process, the full batch of B rows.
    ref = w0 - LR * local_gradient(w0, X, y)

    # Data parallel: N replicas, each sees B / N rows. Same starting weights.
    shards = [(X[i :: N], y[i :: N]) for i in range(N)]
    replicas = [w0.copy() for _ in range(N)]
    new = dp_step(replicas, shards, LR)

    print(f"{N} workers x {B // N} rows each  vs  1 worker x {B} rows")
    ok_all = True
    for i, w in enumerate(new):
        ok = np.allclose(w, ref)
        ok_all &= ok
        print(f"worker {i}: update equals full-batch update  ->  {'OK' if ok else 'MISMATCH'}")
    same = all(np.array_equal(new[0], w) for w in new)
    print(f"all replicas identical after the step  ->  {'OK' if same else 'MISMATCH'}")
    ok_all &= same

    # Ten more steps: replicas should stay in lockstep with the big-batch run.
    w_ref = ref.copy()
    for _ in range(10):
        w_ref = w_ref - LR * local_gradient(w_ref, X, y)
        new = dp_step(new, shards, LR)
    ok10 = all(np.allclose(w, w_ref) for w in new)
    ok_all &= ok10
    print(f"after 11 steps, still equal to full-batch training  ->  {'OK' if ok10 else 'MISMATCH'}")

    # The trap: uneven shards. The mean of per-shard means is NOT the full-batch mean.
    cuts = [0, 2, 3, 12]  # shard sizes 2, 1, 9
    uneven = [(X[a:b], y[a:b]) for a, b in zip(cuts[:-1], cuts[1:])]
    naive = all_reduce_mean([local_gradient(w0, Xs, ys) for Xs, ys in uneven])
    full = local_gradient(w0, X, y)
    weighted = sum(len(ys) * local_gradient(w0, Xs, ys) for Xs, ys in uneven) / B
    print()
    print(f"uneven shards, plain mean of gradients equals full batch?  {np.allclose(naive, full)}  (expected False)")
    print(f"uneven shards, mean weighted by shard size equals it?      {np.allclose(weighted, full)}  (expected True)")
    ok_all &= (not np.allclose(naive, full)) and np.allclose(weighted, full)

    print(f"\nMemory: each of the {N} workers holds its own {D}-weight copy -> {N * D} numbers in total, not {D}.")
    print("\nAll checks passed. Nice work." if ok_all else "\nSome checks failed. Re-read the docstrings.")


if __name__ == "__main__":
    main()
