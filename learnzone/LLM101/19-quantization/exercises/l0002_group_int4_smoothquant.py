"""Lesson 0002 exercise: per-group int4 weights and SmoothQuant-style scaling.

Goal
----
Implement two ideas from the papers and measure the error they add to a matmul:
  A. per-group int4 weight quantization (the format behind GPTQ / AWQ models)
  B. SmoothQuant: move activation outliers into the weights, output unchanged.

Run it (from the repo root):
    uv run python learnzone/LLM101/19-quantization/exercises/l0002_group_int4_smoothquant.py

Shapes
------
X: (n_tokens, d_in) = (32, 64)   activations; two input channels are outliers
W: (d_in, d_out)    = (64, 16)   weights;  Y = X @ W has shape (32, 16)

A. Groups run along d_in: for each output column, split the 64 rows into
   groups of `group_size` consecutive rows, one scale per group.
   q: (64, 16) int8 holding values in [-8, 7]     scales: (64 // g, 16)
   scale = max|w in group| / 7;  q = clip(round(w / scale), -8, 7)
   Tip: reshape W to (d_in // g, g, d_out); the max over axis=1 is the scale.
   Reshape back to (64, 16) at the end (and in dequantize).

B. For each INPUT channel j (a column of X, a row of W):
   s_j   = max|X[:, j]| ** alpha / max|W[j, :]| ** (1 - alpha)      shape (64,)
   X_hat = X / s          (broadcast over rows; s acts on columns of X)
   W_hat = W * s[:, None] (s acts on rows of W)
   Then X_hat @ W_hat == X @ W exactly (up to float error).

Hints and reference solutions live in lessons/0002-quantizing-llms.html.
"""

import numpy as np

rng = np.random.default_rng(0)

D_IN, D_OUT, N_TOKENS = 64, 16, 32


# ---------------------------------------------------------------------------
# Given: int8 fake-quantization (quantize then dequantize), as in lesson 1.
# ---------------------------------------------------------------------------
def fake_quant_int8(x: np.ndarray, axis=None) -> np.ndarray:
    """Symmetric absmax int8 round trip. axis=None per-tensor, 0 or 1 per slice."""
    scale = np.max(np.abs(x), axis=axis, keepdims=True) / 127
    return np.clip(np.round(x / scale), -127, 127) * scale


# ---------------------------------------------------------------------------
# YOUR TURN
# ---------------------------------------------------------------------------
def quantize_int4_groups(W: np.ndarray, group_size: int) -> tuple[np.ndarray, np.ndarray]:
    """W: (d_in, d_out) float -> (q, scales).

    q:      (d_in, d_out) int8, values in [-8, 7]
    scales: (d_in // group_size, d_out) float
    """
    raise NotImplementedError("Your code here")


def dequantize_int4_groups(q: np.ndarray, scales: np.ndarray, group_size: int) -> np.ndarray:
    """Inverse: (q, scales) -> (d_in, d_out) float."""
    raise NotImplementedError("Your code here")


def smooth(X: np.ndarray, W: np.ndarray, alpha: float = 0.5):
    """SmoothQuant scaling.

    X: (n_tokens, d_in), W: (d_in, d_out)
    Returns (X_hat, W_hat, s) with s of shape (d_in,).
    """
    raise NotImplementedError("Your code here")


# ---------------------------------------------------------------------------
# Checker. No need to edit below this line.
# ---------------------------------------------------------------------------
def rel_err(Y_hat: np.ndarray, Y: np.ndarray) -> float:
    """Relative Frobenius error of a matmul output."""
    return float(np.linalg.norm(Y_hat - Y) / np.linalg.norm(Y))


def report(name: str, ok: bool) -> bool:
    print(f"{name:<60} {'OK' if ok else 'MISMATCH'}")
    return ok


def main() -> None:
    all_ok = True

    X = rng.normal(size=(N_TOKENS, D_IN))
    X[:, [5, 40]] *= 60.0  # two outlier channels, large for every token
    W = rng.normal(size=(D_IN, D_OUT)) * 0.1
    Y = X @ W

    # ---- Part A: per-group int4 weights -----------------------------------
    print("Part A: int4 weights (activations stay float), error of Y = X @ W")
    q, scales = quantize_int4_groups(W, 16)
    all_ok &= report(
        "int4: q is int8 in [-8, 7], scales shape (4, 16)",
        q.dtype == np.int8 and q.shape == W.shape and q.min() >= -8 and q.max() <= 7 and scales.shape == (4, 16),
    )
    W_back = dequantize_int4_groups(q, scales, 16)
    all_ok &= report("int4: each weight within half a step of its group", bool(np.all(np.abs(W_back - W) <= np.repeat(scales, 16, axis=0) / 2 + 1e-9)))

    errs = {}
    for g in (64, 16, 4):
        qg, sg = quantize_int4_groups(W, g)
        errs[g] = rel_err(X @ dequantize_int4_groups(qg, sg, g), Y)
        label = "one scale per column" if g == 64 else f"group size {g}"
        print(f"    {label:<22} relative error {errs[g]:.4f}")
    all_ok &= report("smaller groups -> smaller error (64 > 16 > 4)", errs[64] > errs[16] > errs[4])

    # ---- Part B: SmoothQuant ----------------------------------------------
    print("\nPart B: W8A8, activations quantized per-tensor, weights per-channel")
    X_hat, W_hat, s = smooth(X, W, alpha=0.5)
    all_ok &= report("smooth: s has shape (64,)", s.shape == (D_IN,))
    all_ok &= report("smooth: X_hat @ W_hat equals X @ W (same math)", bool(np.allclose(X_hat @ W_hat, Y)))
    all_ok &= report(
        "smooth: activation max-per-channel is flattened",
        np.abs(X_hat).max(axis=0).max() / np.abs(X_hat).max(axis=0).min()
        < 0.2 * np.abs(X).max(axis=0).max() / np.abs(X).max(axis=0).min(),
    )

    plain = rel_err(fake_quant_int8(X) @ fake_quant_int8(W, axis=0), Y)
    smoothed = rel_err(fake_quant_int8(X_hat) @ fake_quant_int8(W_hat, axis=0), Y)
    print(f"    without smoothing relative error {plain:.4f}")
    print(f"    with smoothing    relative error {smoothed:.4f}   ({plain / max(smoothed, 1e-12):.1f}x smaller)")
    all_ok &= report("smoothing reduces W8A8 error (>= 3x)", smoothed * 3 <= plain)

    print()
    if all_ok:
        print("All checks pass. Outliers move from activations (hard) into weights (easy).")
    else:
        print("Some checks failed. Check which axis each scale lives on, shape by shape.")


if __name__ == "__main__":
    main()
