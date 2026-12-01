"""Lesson 0001 exercise: LayerNorm vs RMSNorm in NumPy.

Goal
----
Implement both normalisation layers, normalising over the LAST axis (the
feature axis of each token).

    x : (batch, d)   one row per token, d features
    g : (d,)         learned gain (a.k.a. weight / scale)
    b : (d,)         learned bias (LayerNorm only)
    out: (batch, d)  same shape as x

    LayerNorm:  y = (x - mean) / sqrt(var + eps) * g + b
    RMSNorm:    y =  x / sqrt(mean(x**2) + eps) * g          (no mean, no bias)

Tip: use keepdims=True, e.g. x.mean(axis=-1, keepdims=True) has shape (batch, 1)
so it broadcasts against x of shape (batch, d).

Run it (from the repo root):
    uv run python learnzone/LLM101/06-rmsnorm-swiglu/exercises/l0001_layernorm_vs_rmsnorm.py

Hints and a reference solution live in lessons/0001-layernorm-vs-rmsnorm.html.
"""

import numpy as np

EPS = 1e-5


def layer_norm(x: np.ndarray, g: np.ndarray, b: np.ndarray, eps: float = EPS) -> np.ndarray:
    """Re-centre AND re-scale. x: (batch, d), g: (d,), b: (d,) -> (batch, d)."""
    raise NotImplementedError("Your code here")


def rms_norm(x: np.ndarray, g: np.ndarray, eps: float = EPS) -> np.ndarray:
    """Re-scale only. x: (batch, d), g: (d,) -> (batch, d). No mean, no bias."""
    raise NotImplementedError("Your code here")


# ---------------------------------------------------------------------------
# Checker. No need to edit below this line.
# ---------------------------------------------------------------------------
def report(name: str, ok: bool) -> bool:
    print(f"{name:<58} {'OK' if ok else 'MISMATCH'}")
    return bool(ok)


def rms(a: np.ndarray) -> np.ndarray:
    return np.sqrt((a**2).mean(axis=-1))


def main() -> None:
    rng = np.random.default_rng(0)
    d = 64
    ones, zeros = np.ones(d), np.zeros(d)
    x = rng.normal(loc=3.0, scale=2.0, size=(5, d))  # deliberately NOT zero-mean
    ok = True

    # 1. A hand-checkable case: x = [3, 4]  ->  RMS = sqrt(12.5) = 3.5355...
    tiny = rms_norm(np.array([[3.0, 4.0]]), np.ones(2), eps=0.0)
    ok &= report("rms_norm([3, 4]) == [0.8485, 1.1314]", np.allclose(tiny, [[0.8485, 1.1314]], atol=1e-4))

    # 2. LayerNorm output (g=1, b=0): per-row mean 0 and variance 1.
    y = layer_norm(x, ones, zeros, eps=0.0)
    ok &= report("layer_norm: shape is (5, 64)", y.shape == x.shape)
    ok &= report("layer_norm: each row has mean 0", np.allclose(y.mean(axis=-1), 0, atol=1e-9))
    ok &= report("layer_norm: each row has variance 1", np.allclose(y.var(axis=-1), 1, atol=1e-9))

    # 3. RMSNorm output (g=1): per-row RMS is 1, but the mean is NOT removed.
    y = rms_norm(x, ones, eps=0.0)
    ok &= report("rms_norm: each row has RMS ~ 1", np.allclose(rms(y), 1, atol=1e-9))
    ok &= report("rms_norm: mean is NOT removed (still > 0)", bool((y.mean(axis=-1) > 0.1).all()))

    # 4. On zero-mean inputs the two layers agree (Zhang & Sennrich 2019).
    xc = x - x.mean(axis=-1, keepdims=True)
    ok &= report(
        "zero-mean input: rms_norm == layer_norm",
        np.allclose(rms_norm(xc, ones), layer_norm(xc, ones, zeros)),
    )
    ok &= report(
        "non-zero-mean input: they differ",
        not np.allclose(rms_norm(x, ones), layer_norm(x, ones, zeros), atol=1e-3),
    )

    # 5. Gain and bias act per feature; scaling the input changes nothing.
    g = rng.normal(size=d)
    b = rng.normal(size=d)
    ok &= report("gain: rms_norm(x, g) == rms_norm(x, 1) * g", np.allclose(rms_norm(x, g), rms_norm(x, ones) * g))
    ok &= report("bias: layer_norm(x, g, b) == layer_norm(x, g, 0) + b", np.allclose(layer_norm(x, g, b), layer_norm(x, g, zeros) + b))
    ok &= report("scale invariance: rms_norm(10 * x) == rms_norm(x)", np.allclose(rms_norm(10 * x, ones), rms_norm(x, ones), atol=1e-4))

    # 6. Epsilon keeps an all-zero row finite.
    z = rms_norm(np.zeros((1, d)), ones)
    ok &= report("epsilon: all-zero row gives zeros, not NaN", np.isfinite(z).all() and np.allclose(z, 0))

    print()
    print("All checks passed. Nice work." if ok else "Some checks failed. Re-read the formulas in the docstring.")


if __name__ == "__main__":
    main()
