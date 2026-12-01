"""Lesson 0002 exercise: tensor-parallel multi-head attention, plus the comm bill.

Goal
----
Megatron-LM splits attention BY HEADS. Each device owns whole heads: a column
slice of W_q, W_k, W_v (so it projects only its own heads) and the matching
ROW slice of W_o. It runs attention for its heads with no communication, and
one all-reduce adds the partial outputs. Because it owns those heads, it also
owns their slice of the KV cache. You will write:

  1. shard_attention(...)   split the four weight matrices for n devices
  2. device_forward(...)    causal attention over one device's local heads
  3. layer_comm_per_gpu(..) per-GPU ring traffic for one layer, forward + backward

Shapes (T = tokens, D = model dim, H = heads, DH = D / H = head dim, n = devices,
        c = D / n = columns a device owns = (H / n) heads * DH):
    X      : (T, D)       replicated on every device
    Wq, Wk, Wv, Wo : (D, D)
    shard i: Wq_i, Wk_i, Wv_i : (D, c)   column slices (heads i*H/n ... (i+1)*H/n - 1)
             Wo_i             : (c, D)   row slice
    K_i, V_i = X @ Wk_i, X @ Wv_i : (T, c)   this device's KV cache (its heads only)
    partial_i : (T, D)                      sum over devices = the true output

Run it (from the repo root):
    uv run python learnzone/LLM101/15-tensor-parallel/exercises/l0002_shard_attention.py

You are done when every line prints OK. Hints: lessons/0002-attention-and-communication.html.
"""

import numpy as np

rng = np.random.default_rng(1)

T, D, H = 6, 32, 8
DH = D // H  # 4
Wq, Wk, Wv, Wo = (rng.normal(size=(D, D)) / np.sqrt(D) for _ in range(4))
X = rng.normal(size=(T, D))


def softmax(s: np.ndarray) -> np.ndarray:
    s = s - s.max(axis=-1, keepdims=True)
    e = np.exp(s)
    return e / e.sum(axis=-1, keepdims=True)


class Comm:
    """A fake interconnect. Counts all-reduces."""

    def __init__(self) -> None:
        self.all_reduces = 0

    def all_reduce(self, parts: list[np.ndarray]) -> list[np.ndarray]:
        self.all_reduces += 1
        total = np.sum(parts, axis=0)
        return [total.copy() for _ in parts]


def causal_heads(Q: np.ndarray, K: np.ndarray, V: np.ndarray, n_heads: int) -> np.ndarray:
    """Causal multi-head attention core (no projections, no output matrix).

    Q, K, V: (T, n_heads * DH). Returns (T, n_heads * DH): the heads concatenated.
    Provided for you: use it inside device_forward.
    """
    t = Q.shape[0]
    q = Q.reshape(t, n_heads, DH).transpose(1, 0, 2)  # (n_heads, T, DH)
    k = K.reshape(t, n_heads, DH).transpose(1, 0, 2)
    v = V.reshape(t, n_heads, DH).transpose(1, 0, 2)
    scores = q @ k.transpose(0, 2, 1) / np.sqrt(DH)  # (n_heads, T, T)
    scores = np.where(np.triu(np.ones((t, t), dtype=bool), k=1), -np.inf, scores)
    out = softmax(scores) @ v  # (n_heads, T, DH)
    return out.transpose(1, 0, 2).reshape(t, n_heads * DH)


def mha_reference(X: np.ndarray) -> np.ndarray:
    """Unsharded multi-head attention. X: (T, D) -> (T, D)."""
    return causal_heads(X @ Wq, X @ Wk, X @ Wv, H) @ Wo


# ---------------------------------------------------------------------------
# YOUR TURN
# ---------------------------------------------------------------------------
def shard_attention(Wq, Wk, Wv, Wo, n):
    """Split the weights for n devices (n divides H).

    Returns a list of n tuples (Wq_i, Wk_i, Wv_i, Wo_i):
      Wq_i, Wk_i, Wv_i : (D, c) with c = D // n   (a block of COLUMNS)
      Wo_i             : (c, D)                   (the matching block of ROWS)
    Device i takes columns/rows i*c ... (i+1)*c - 1. Because heads are laid out
    side by side in the columns, a block of c columns is exactly H // n whole heads.
    """
    raise NotImplementedError("Your code here")


def device_forward(X, shard, heads_local):
    """What ONE device computes, with no communication.

    X: (T, D).  shard: (Wq_i, Wk_i, Wv_i, Wo_i).  heads_local = H // n.
    Steps: project Q, K, V with the local slices -> each (T, c);
           run causal_heads(Q, K, V, heads_local) -> (T, c);
           multiply by Wo_i -> (T, D) partial output.

    Returns (partial, K, V): partial (T, D); K and V (T, c), i.e. the device's
    own slice of the KV cache.
    """
    raise NotImplementedError("Your code here")


def layer_comm_per_gpu(b, s, h, t, bytes_per_number):
    """Bytes each GPU sends+receives for ONE layer, forward AND backward.

    Megatron: 2 all-reduces in the forward pass + 2 in the backward pass = 4.
    Each all-reduce tensor has b * s * h numbers.
    A ring all-reduce over t GPUs moves 2 * (t - 1) / t * (tensor bytes) per GPU.
    Return a float (bytes).
    """
    raise NotImplementedError("Your code here")


# ---------------------------------------------------------------------------
# Checker. No need to edit below this line.
# ---------------------------------------------------------------------------
def tp_mha(X, n):
    comm = Comm()
    shards = shard_attention(Wq, Wk, Wv, Wo, n)
    results = [device_forward(X, s, H // n) for s in shards]
    outs = comm.all_reduce([r[0] for r in results])
    return outs, [(r[1], r[2]) for r in results], comm


def main() -> None:
    expected = mha_reference(X)
    full_kv_numbers = 2 * T * D  # K and V for all heads
    all_ok = True
    for n in (1, 2, 4, 8):
        outs, caches, comm = tp_mha(X, n)
        match = all(o.shape == (T, D) and np.allclose(o, expected) for o in outs)
        kv_numbers = [K.size + V.size for K, V in caches]
        kv_ok = all(k == full_kv_numbers // n for k in kv_numbers)
        ok = match and kv_ok and comm.all_reduces == 1
        all_ok &= ok
        print(
            f"n={n}: heads/device {H // n}, output {'OK' if match else 'MISMATCH'}, "
            f"KV numbers/device {kv_numbers[0]} of {full_kv_numbers} "
            f"({'OK' if kv_ok else 'WRONG'}), all-reduces = {comm.all_reduces}  ->  {'OK' if ok else 'MISMATCH'}"
        )

    got = layer_comm_per_gpu(1, 4096, 4096, 8, 2)
    want = 4 * (2 * 7 / 8) * (1 * 4096 * 4096 * 2)  # 234,881,024 bytes = 224 MiB
    comm_ok = abs(got - want) < 1
    all_ok &= comm_ok
    print(f"\ncomm per GPU per layer (b=1, s=4096, h=4096, t=8, fp16): {got / 2**20:.0f} MiB  ->  {'OK' if comm_ok else 'MISMATCH'} (expected 224 MiB)")
    decode = layer_comm_per_gpu(1, 1, 4096, 8, 2)
    print(f"same layer, one decode token (s=1): {decode / 1024:.0f} KiB per GPU")

    if all_ok:
        print("\nSharded attention equals the unsharded one, with one all-reduce and a 1/n KV cache per device. Nice work.")
    else:
        print("\nSomething differs. Check the column/row slices and the head count passed to causal_heads.")


if __name__ == "__main__":
    main()
