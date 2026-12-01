"""Lesson 0002 exercise: sharded SGD (ZeRO-3 / FSDP style) equals plain SGD.

Goal
----
N simulated workers each store ONLY a 1/N shard of the parameters. Every
step they (1) all-gather the full parameters, (2) compute a gradient on their
own mini-batch, (3) reduce-scatter the gradients so each worker receives the
averaged gradient for ITS shard only, (4) update their own shard.
Show that this reproduces ordinary data-parallel SGD exactly.

Shapes (P parameters, N workers, P divisible by N, S = P // N):
    shards:        list of N arrays, each (S,)       worker i owns params[i*S:(i+1)*S]
    full params:   (P,)
    local grads:   list of N arrays, each (P,)       one full gradient per worker
    grad shards:   list of N arrays, each (S,)

Run it:
    uv run python learnzone/LLM101/17-fsdp-zero/exercises/l0002_sharded_sgd.py

You are done when every line prints OK.
Hints and a reference solution live in lessons/0002-how-fsdp-runs.html.
"""

import numpy as np

N = 4  # workers
P = 12  # parameters (divisible by N)
D_BATCH = 8  # examples per worker per step
STEPS = 20
LR = 0.1


def local_grad(w: np.ndarray, X: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Gradient of 0.5 * mean((X @ w - y)**2) w.r.t. w. X: (B, P), y: (B,) -> (P,)"""
    return X.T @ (X @ w - y) / len(y)


# ---------------------------------------------------------------------------
# Reference: ordinary data parallelism. Every worker holds ALL of w.
# ---------------------------------------------------------------------------
def dp_step(w: np.ndarray, batches: list[tuple[np.ndarray, np.ndarray]]) -> np.ndarray:
    """w: (P,). Average the N local gradients (that is the all-reduce), then step."""
    g = np.mean([local_grad(w, X, y) for X, y in batches], axis=0)
    return w - LR * g


# ---------------------------------------------------------------------------
# YOUR TURN: the two collectives and one sharded step.
# ---------------------------------------------------------------------------
def all_gather(shards: list[np.ndarray]) -> np.ndarray:
    """Every worker receives every shard. Return the full (P,) vector.

    shards: N arrays of shape (S,). Return shape (P,) (the same on every worker,
    so we return it once).
    """
    raise NotImplementedError("Your code here")


def reduce_scatter(local_grads: list[np.ndarray]) -> list[np.ndarray]:
    """Average the N full gradients, then give worker i only slice i.

    local_grads: N arrays of shape (P,), one per worker.
    Return a list of N arrays of shape (S,): the AVERAGED gradient's i-th slice.
    """
    raise NotImplementedError("Your code here")


def sharded_step(
    shards: list[np.ndarray], batches: list[tuple[np.ndarray, np.ndarray]]
) -> list[np.ndarray]:
    """One ZeRO-3 style step. Returns the N updated shards, each (S,).

    shards:  N arrays of shape (S,)
    batches: N (X, y) pairs, X: (D_BATCH, P), y: (D_BATCH,); batches[i] is worker i's data.
    Use all_gather, local_grad (with the gathered params), reduce_scatter, and
    update each worker's own shard with LR. Do not keep the full vector afterwards.
    """
    raise NotImplementedError("Your code here")


# ---------------------------------------------------------------------------
# Checker. No need to edit below this line.
# ---------------------------------------------------------------------------
def main() -> None:
    rng = np.random.default_rng(0)
    S = P // N
    w_true = rng.normal(size=P)
    w0 = rng.normal(size=P)

    # --- collectives on their own ---
    parts = [np.arange(S) + 10 * i for i in range(N)]
    ok1 = np.array_equal(all_gather(parts), np.concatenate(parts))
    print(f"all_gather concatenates shards           ->  {'OK' if ok1 else 'MISMATCH'}")

    gs = [rng.normal(size=P) for _ in range(N)]
    rs = reduce_scatter(gs)
    mean_g = np.mean(gs, axis=0)
    ok2 = len(rs) == N and all(
        r.shape == (S,) and np.allclose(r, mean_g[i * S : (i + 1) * S]) for i, r in enumerate(rs)
    )
    print(f"reduce_scatter = mean gradient, sliced   ->  {'OK' if ok2 else 'MISMATCH'}")

    # --- full training run: sharded vs plain DP ---
    w_dp = w0.copy()
    shards = [w0[i * S : (i + 1) * S].copy() for i in range(N)]
    ok3 = True
    for step in range(STEPS):
        batches = []
        for _ in range(N):
            X = rng.normal(size=(D_BATCH, P))
            batches.append((X, X @ w_true))
        w_dp = dp_step(w_dp, batches)
        shards = sharded_step(shards, batches)
        ok3 &= len(shards) == N and all(s.shape == (S,) for s in shards)
        if ok3:
            ok3 &= np.allclose(np.concatenate(shards), w_dp)
        if step in (0, STEPS - 1):
            gap = np.abs(np.concatenate(shards) - w_dp).max() if ok3 else float("nan")
            print(f"step {step + 1:>2}: max |sharded - DP| = {gap:.2e}  ->  {'OK' if ok3 else 'MISMATCH'}")

    dist = np.linalg.norm(np.concatenate(shards) - w_true)
    print(f"distance to true weights after {STEPS} steps: {dist:.3f} (started at {np.linalg.norm(w0 - w_true):.3f})")
    print("\nSharded training equals plain DP, and each worker stored only 1/N of the parameters."
          if ok1 and ok2 and ok3 else "\nSomething differs. Check shapes first, then the order of gather / scatter / update.")


if __name__ == "__main__":
    main()
