"""Lesson 0001 exercise: count the HBM traffic of naive vs tiled attention.

Goal
----
Write two closed-form byte counts for ONE attention head, forward pass,
no mask, with Q, K, V, O of shape (n, d). Counting model (element counts):

NAIVE (Algorithm 0 in Dao et al. 2022: three separate kernels)
    kernel 1  S = Q K^T      read Q (n*d), read K (n*d), write S (n*n)
    kernel 2  P = softmax(S) read S (n*n), write P (n*n)
    kernel 3  O = P V        read P (n*n), read V (n*d), write O (n*d)

TILED (Algorithm 1, FlashAttention). K and V are cut into tc = ceil(n / bc)
tiles of bc rows each. For each K/V tile (outer loop):
    read the K tile and the V tile                (over all tiles: 2*n*d)
    then for every Q block (inner loop, covers all n rows):
        read Q rows (n*d in total), read O rows (n*d), write O rows (n*d)
        read the row stats m and l (2*n), write them back (2*n)
S and P never touch HBM: they live in SRAM and are recomputed per tile.

Run it:
    uv run python learnzone/LLM101/05-flashattention/exercises/l0001_hbm_bytes.py

You are done when every line prints OK. The lesson has a hint and the
worked example (n=1024, d=64).
"""

import math


def naive_hbm_bytes(n: int, d: int, bytes_per_elem: int = 2) -> int:
    """HBM bytes read + written by naive attention.

    n: sequence length (int); d: head dim (int); bytes_per_elem: 2 for FP16.
    Returns an int (bytes), summing every read and every write above.
    """
    raise NotImplementedError("Your code here")


def tiled_hbm_bytes(n: int, d: int, bc: int, bytes_per_elem: int = 2) -> int:
    """HBM bytes read + written by tiled attention with K/V tile size bc.

    n: sequence length; d: head dim; bc: rows per K/V tile (int);
    Returns an int (bytes). Hint: tc = math.ceil(n / bc) tiles, and the
    Q / O / m / l traffic is paid once PER tile.
    """
    raise NotImplementedError("Your code here")


# ---------------------------------------------------------------------------
# Checker. No need to edit below this line.
# ---------------------------------------------------------------------------
def _simulate_naive(n: int, d: int, b: int) -> int:
    reads = (n * d + n * d) + (n * n) + (n * n + n * d)
    writes = (n * n) + (n * n) + (n * d)
    return (reads + writes) * b


def _simulate_tiled(n: int, d: int, bc: int, b: int) -> int:
    total = 0
    for _ in range(0, n, bc):  # one pass per K/V tile
        tile = min(bc, n - _)
        total += 2 * tile * d  # read K tile and V tile
        total += 3 * n * d  # read Q, read O, write O (all n rows)
        total += 4 * n  # read + write m and l
    return total * b


def main() -> None:
    cases = [(1024, 64, 200), (4096, 64, 200), (4096, 128, 128), (1000, 64, 300)]
    all_ok = True
    for n, d, bc in cases:
        try:
            a = naive_hbm_bytes(n, d)
            t = tiled_hbm_bytes(n, d, bc)
        except NotImplementedError:
            raise
        ok_a = a == _simulate_naive(n, d, 2)
        ok_t = t == _simulate_tiled(n, d, bc, 2)
        all_ok &= ok_a and ok_t
        print(f"n={n:5d} d={d:3d} bc={bc:3d}  naive {a / 1e6:8.1f} MB {'OK' if ok_a else 'MISMATCH'}"
              f"  tiled {t / 1e6:8.1f} MB {'OK' if ok_t else 'MISMATCH'}"
              f"  ratio {a / t:4.1f}x")
    # bytes_per_elem must be respected (FP32 doubles everything)
    ok_b = naive_hbm_bytes(512, 64, 4) == 2 * naive_hbm_bytes(512, 64, 2)
    print(f"bytes_per_elem respected: {'OK' if ok_b else 'MISMATCH'}")
    all_ok &= ok_b
    if all_ok:
        print("\nAll counts match. Notice the ratio grows with n: naive pays n^2, tiled pays n^2 * d / bc.")
    else:
        print("\nSome counts differ. Re-read the counting model in the docstring, term by term.")


if __name__ == "__main__":
    main()
