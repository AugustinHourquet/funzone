"""Lesson 0001 exercise: shard a transformer MLP across N simulated devices.

Goal
----
The unsharded MLP is   Y = GeLU(X @ W1) @ W2.
Megatron-LM splits it so that every device holds a slice of W1 (by COLUMNS)
and a slice of W2 (by ROWS), runs the whole MLP on its own slice, and then
ONE all-reduce adds the partial outputs. You will write:

  1. shard_mlp(W1, W2, n)            -> the two lists of weight shards
  2. tp_mlp_forward(X, W1s, W2s, comm) -> per-device forward + one all-reduce

Shapes (B = batch rows, D = model dim, F = hidden dim, n = devices):
    X   : (B, D)          replicated on every device
    W1  : (D, F)   ->  n shards, each (D, F/n)    split along axis 1 (columns)
    W2  : (F, D)   ->  n shards, each (F/n, D)    split along axis 0 (rows)
    H_i = GeLU(X @ W1_i)  : (B, F/n)   stays on device i, never communicated
    P_i = H_i @ W2_i      : (B, D)     a PARTIAL sum, same shape as the output
    Y   = P_0 + P_1 + ... : (B, D)     what the all-reduce produces

Run it (from the repo root):
    uv run python learnzone/LLM101/15-tensor-parallel/exercises/l0001_shard_mlp.py

You are done when every line prints OK. Hints: lessons/0001-split-a-matmul.html.
"""

import numpy as np

rng = np.random.default_rng(0)

B, D, F = 4, 8, 32  # F = 4 * D, the usual MLP expansion
W1 = rng.normal(size=(D, F)) / np.sqrt(D)
W2 = rng.normal(size=(F, D)) / np.sqrt(F)
X = rng.normal(size=(B, D))


def gelu(x: np.ndarray) -> np.ndarray:
    """The tanh approximation of GeLU (as used in GPT-2 and Megatron)."""
    return 0.5 * x * (1.0 + np.tanh(np.sqrt(2.0 / np.pi) * (x + 0.044715 * x**3)))


class Comm:
    """A fake interconnect. Counts how many all-reduces were issued."""

    def __init__(self) -> None:
        self.all_reduces = 0

    def all_reduce(self, parts: list[np.ndarray]) -> list[np.ndarray]:
        """parts: one array per device, all the same shape.
        Returns a list with the elementwise SUM, one copy per device."""
        self.all_reduces += 1
        total = np.sum(parts, axis=0)
        return [total.copy() for _ in parts]


def mlp_reference(X: np.ndarray) -> np.ndarray:
    """Unsharded MLP. X: (B, D) -> (B, D)."""
    return gelu(X @ W1) @ W2


# ---------------------------------------------------------------------------
# YOUR TURN
# ---------------------------------------------------------------------------
def shard_mlp(
    W1: np.ndarray, W2: np.ndarray, n: int
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Split the weights for n devices.

    W1: (D, F)  -> returns W1_shards: a Python list of n arrays, each (D, F // n)
    W2: (F, D)  -> returns W2_shards: a Python list of n arrays, each (F // n, D)

    Return the pair (W1_shards, W2_shards). Device i uses W1_shards[i] and
    W2_shards[i]. Hint: np.split(array, n, axis=...) returns a list.
    """
    raise NotImplementedError("Your code here")


def tp_mlp_forward(
    X: np.ndarray,
    W1_shards: list[np.ndarray],
    W2_shards: list[np.ndarray],
    comm: Comm,
) -> list[np.ndarray]:
    """Forward pass of the tensor-parallel MLP.

    X: (B, D), the same input on every device.
    For each device i: compute GeLU(X @ W1_shards[i]) @ W2_shards[i]  -> (B, D).
    Then call comm.all_reduce(...) EXACTLY ONCE on the list of n partial outputs.

    Returns what comm.all_reduce returns: a list of n arrays, each (B, D).
    """
    raise NotImplementedError("Your code here")


# ---------------------------------------------------------------------------
# Checker. No need to edit below this line.
# ---------------------------------------------------------------------------
def main() -> None:
    expected = mlp_reference(X)
    all_ok = True
    for n in (1, 2, 4, 8):
        W1s, W2s = shard_mlp(W1, W2, n)
        shapes_ok = (
            len(W1s) == n
            and len(W2s) == n
            and all(w.shape == (D, F // n) for w in W1s)
            and all(w.shape == (F // n, D) for w in W2s)
        )
        comm = Comm()
        outs = tp_mlp_forward(X, W1s, W2s, comm)
        match = all(o.shape == (B, D) and np.allclose(o, expected) for o in outs)
        ok = shapes_ok and match and comm.all_reduces == 1
        all_ok &= ok
        print(
            f"n={n}: shard shapes {'OK' if shapes_ok else 'WRONG'}, "
            f"output {'OK' if match else 'MISMATCH'}, "
            f"all-reduces = {comm.all_reduces}  ->  {'OK' if ok else 'MISMATCH'}"
        )

    # Why layer 1 is split by COLUMNS: splitting it by rows would put GeLU in
    # front of an unfinished sum, and GeLU(a + b) != GeLU(a) + GeLU(b).
    X1, X2 = X[:, : D // 2], X[:, D // 2 :]
    A1, A2 = W1[: D // 2, :], W1[D // 2 :, :]
    wrong = gelu(X1 @ A1) + gelu(X2 @ A2)
    right = gelu(X @ W1)
    gap = np.abs(wrong - right).max()
    print(f"\nrow-split first layer, GeLU applied per shard: max error {gap:.3f} (not zero, so we need a sync first)")

    if all_ok:
        print("\nAll sharded MLPs match the unsharded one with one all-reduce each. Nice work.")
    else:
        print("\nSomething differs. Check shard axes (columns for W1, rows for W2) and the all-reduce count.")


if __name__ == "__main__":
    main()
