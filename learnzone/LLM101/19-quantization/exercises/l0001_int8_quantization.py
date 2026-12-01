"""Lesson 0001 exercise: int8 quantization, absmax vs zero-point, per-tensor vs per-channel.

Goal
----
Implement four small functions, then watch the checker measure how much error
each scheme adds when one column of a weight matrix is an outlier.

Run it (from the repo root):
    uv run python learnzone/LLM101/19-quantization/exercises/l0001_int8_quantization.py

Conventions (read these, they are the whole spec)
-------------------------------------------------
x: a float array, any shape, e.g. a weight matrix W of shape (64, 16)
   = (d_in, d_out). "Per-channel" means ONE SCALE PER OUTPUT COLUMN, so the
   max is taken over axis 0 (the 64 rows) and scales have shape (1, 16).
axis: None -> per-tensor (one scalar scale); 0 -> per-channel as above.
      Use keepdims=True so the scale broadcasts against x.

Absmax (symmetric):   scale = max|x| / 127
                      q     = clip(round(x / scale), -127, 127)       (int8)
                      x_hat = q * scale
Zero-point (asymmetric): scale = (max(x) - min(x)) / 255
                      zp    = round(-128 - min(x) / scale)            (int8)
                      q     = clip(round(x / scale) + zp, -128, 127)  (int8)
                      x_hat = (q - zp) * scale
Use np.round (round half to even); cast q with .astype(np.int8). When you
subtract zp, cast to float or int32 first: int8 arithmetic overflows.
Hints and a reference solution live in lessons/0001-number-formats-and-int8.html.
"""

import numpy as np

rng = np.random.default_rng(0)


# ---------------------------------------------------------------------------
# YOUR TURN
# ---------------------------------------------------------------------------
def absmax_quantize(x: np.ndarray, axis=None) -> tuple[np.ndarray, np.ndarray]:
    """Symmetric int8 quantization.

    x:    float array, e.g. (64, 16)
    axis: None (per-tensor) or 0 (per-channel, max over rows)
    Returns (q, scale): q int8 with x's shape; scale shape (1, 1) for
    axis=None or (1, 16) for axis=0 (anything that broadcasts is fine).
    """
    raise NotImplementedError("Your code here")


def absmax_dequantize(q: np.ndarray, scale: np.ndarray) -> np.ndarray:
    """q int8 (same shape as x), scale from absmax_quantize -> float array, x's shape."""
    raise NotImplementedError("Your code here")


def zeropoint_quantize(x: np.ndarray, axis=None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Asymmetric int8 quantization. Returns (q, scale, zp); scale and zp
    broadcast against x just like in absmax_quantize."""
    raise NotImplementedError("Your code here")


def zeropoint_dequantize(q: np.ndarray, scale: np.ndarray, zp: np.ndarray) -> np.ndarray:
    """Inverse of zeropoint_quantize -> float array, x's shape."""
    raise NotImplementedError("Your code here")


# ---------------------------------------------------------------------------
# Checker. No need to edit below this line.
# ---------------------------------------------------------------------------
def rmse(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.sqrt(np.mean((a - b) ** 2)))


def report(name: str, ok: bool) -> bool:
    print(f"{name:<58} {'OK' if ok else 'MISMATCH'}")
    return ok


def main() -> None:
    all_ok = True

    # 1. Hand-computed examples (no ties, so rounding is unambiguous).
    x = np.array([-2.0, -0.9, 0.0, 0.5, 2.0])
    q, s = absmax_quantize(x)
    all_ok &= report(
        "absmax: q == [-127, -57, 0, 32, 127], int8",
        q.dtype == np.int8 and q.tolist() == [-127, -57, 0, 32, 127],
    )
    all_ok &= report("absmax: zero maps back to exactly 0", absmax_dequantize(q, s)[2] == 0.0)

    x = np.array([-1.0, 0.0, 1.0, 3.0])
    q, s, zp = zeropoint_quantize(x)
    all_ok &= report(
        "zero-point: q == [-128, -64, 0, 127], int8",
        q.dtype == np.int8 and q.tolist() == [-128, -64, 0, 127],
    )
    back = zeropoint_dequantize(q, s, zp)
    all_ok &= report("zero-point: round trip within one step", bool(np.all(np.abs(back - x) <= float(np.max(s)) + 1e-9)))

    # 2. A weight matrix (64, 16) where column 3 is an outlier (50x bigger).
    W = rng.normal(size=(64, 16))
    W[:, 3] *= 50.0
    normal_cols = [c for c in range(16) if c != 3]

    q, s = absmax_quantize(W, axis=None)
    W_t = absmax_dequantize(q, s)
    q, s = absmax_quantize(W, axis=0)
    W_c = absmax_dequantize(q, s)
    all_ok &= report("absmax per-channel: one scale per column", np.asarray(s).size == 16)

    t_err = rmse(W[:, normal_cols], W_t[:, normal_cols])
    c_err = rmse(W[:, normal_cols], W_c[:, normal_cols])
    print(f"\n  RMSE on the 15 NORMAL columns, with an outlier column present:")
    print(f"    absmax per-tensor : {t_err:.4f}")
    print(f"    absmax per-channel: {c_err:.4f}   ({t_err / max(c_err, 1e-12):.0f}x smaller)\n")
    all_ok &= report("per-channel protects normal columns (>= 10x better)", c_err * 10 <= t_err)

    # 3. Skewed (all-positive) data, like activations after a ReLU.
    A = np.abs(rng.normal(size=(64, 16)))
    qa, sa = absmax_quantize(A)
    qz, sz, zz = zeropoint_quantize(A)
    a_err = rmse(A, absmax_dequantize(qa, sa))
    z_err = rmse(A, zeropoint_dequantize(qz, sz, zz))
    print(f"\n  RMSE on all-positive data (per-tensor):")
    print(f"    absmax    : {a_err:.5f}   (half the int8 range is never used)")
    print(f"    zero-point: {z_err:.5f}\n")
    all_ok &= report("zero-point beats absmax on all-positive data", z_err < a_err)

    print()
    if all_ok:
        print("All checks pass. Take-away: the outlier column wrecks per-tensor scales, not per-channel ones.")
    else:
        print("Some checks failed. Re-read the formulas in the docstring, shape by shape.")


if __name__ == "__main__":
    main()
