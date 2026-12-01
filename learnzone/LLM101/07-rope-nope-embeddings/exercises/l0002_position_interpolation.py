"""Lesson 0002 exercise: stretch RoPE to a longer context without leaving the trained angle range.

Setup
-----
A model was trained with context length L = 4096 and then we want to run it at
L' = 16384. The scale factor is s = L' / L = 4. RoPE rotates pair i by the
angle  m * theta_i  with theta_i = BASE ** (-2 * i / D).

Direct extrapolation feeds positions up to 16383, so the low-frequency pairs
rotate by angles the model never saw in training.

Implement two fixes (Chen et al. 2023; bloc97 / Peng et al. 2023):

1. interpolate_positions(positions, L, L_new) -> (T,) float array
   Position Interpolation: shrink every position by L / L_new, so the
   largest position (L_new - 1) lands below L.

2. ntk_base(base, s, d) -> float
   "NTK-aware" base change: the new base  b' = b * s ** (d / (d - 2)).
   (YaRN paper, appendix A.2.) Pair i then rotates at b' ** (-2 i / d).

Shapes: positions is (T,); the frequency vector theta is (D // 2,).

Run it:
    uv run python learnzone/LLM101/07-rope-nope-embeddings/exercises/l0002_position_interpolation.py

You are done when every check prints OK. Hints and a reference solution live in
lessons/0002-nope-and-stretching-rope.html.
"""

import numpy as np

D = 16  # head dimension; 8 rotation pairs
BASE = 10000.0
L = 4096  # trained context length
L_NEW = 16384  # target context length
S = L_NEW / L  # scale factor, 4.0


def thetas(base: float, d: int = D) -> np.ndarray:
    """Frequencies theta_i = base ** (-2 i / d), shape (d // 2,)."""
    return base ** (-2 * np.arange(d // 2) / d)


def interpolate_positions(positions: np.ndarray, trained_len: int, new_len: int) -> np.ndarray:
    """Position Interpolation: m  ->  m * trained_len / new_len.

    positions: (T,) integer positions in [0, new_len)
    Returns:   (T,) float positions in [0, trained_len)
    """
    raise NotImplementedError("Your code here")


def ntk_base(base: float, s: float, d: int) -> float:
    """NTK-aware new base: base * s ** (d / (d - 2))."""
    raise NotImplementedError("Your code here")


# ---------------------------------------------------------------------------
# Checker. No need to edit below this line.
# ---------------------------------------------------------------------------
def report(name: str, ok: bool) -> bool:
    print(f"{name:<66} {'OK' if ok else 'MISMATCH'}")
    return ok


def main() -> None:
    all_ok = True
    pos = np.arange(L_NEW)
    theta = thetas(BASE)

    trained_max = L * theta  # trained angles lie in [0, L * theta_i) for each pair, shape (D // 2,)

    # 0. Without a fix, some pairs leave the trained range (this is the problem).
    raw_max = pos.max() * theta
    n_out = int((raw_max > trained_max + 1e-9).sum())
    all_ok &= report(f"extrapolation: all {D // 2} pairs exceed their trained angle range", n_out == D // 2)

    # 1. Position Interpolation
    scaled = interpolate_positions(pos, L, L_NEW)
    all_ok &= report("PI returns one float position per input position, shape (T,)", scaled.shape == pos.shape)
    all_ok &= report("PI: largest scaled position is below the trained length L", float(scaled.max()) < L)
    pi_max = scaled.max() * theta
    all_ok &= report("PI: every pair's largest angle is inside its trained range", bool(np.all(pi_max <= trained_max + 1e-9)))
    all_ok &= report("PI: position 0 stays 0, position L_NEW/2 maps to L/2", scaled[0] == 0 and np.isclose(scaled[L_NEW // 2], L / 2))
    # Relative offsets shrink by s too: an offset of 4 tokens now looks like 1 token.
    off = (scaled[8] - scaled[4]) * theta
    all_ok &= report("PI: an offset of s tokens looks like an offset of 1 token", bool(np.allclose(off, 1 * theta)))

    # 2. NTK-aware base change
    new_base = ntk_base(BASE, S, D)
    ratio = thetas(new_base) / theta  # how much each pair's frequency was scaled
    all_ok &= report("NTK: highest-frequency pair (i = 0) is unchanged", bool(np.isclose(ratio[0], 1.0)))
    all_ok &= report("NTK: lowest-frequency pair is slowed down by exactly 1/s", bool(np.isclose(ratio[-1], 1 / S)))
    all_ok &= report("NTK: in between, the slowdown grows smoothly with i", bool(np.all(np.diff(ratio) < 0)))

    print()
    print(f"frequency scale per pair (L={L}, L'={L_NEW}, s={S:g}):")
    print("  pair        " + "  ".join(f"{i:5d}" for i in range(D // 2)))
    print("  PI          " + "  ".join(f"{1 / S:5.2f}" for _ in range(D // 2)))
    print("  NTK-aware   " + "  ".join(f"{r:5.2f}" for r in ratio))
    print()
    print("All checks pass. PI slows every pair by the same 1/s; NTK-aware slows the fast ones less." if all_ok else "Some checks failed. Re-read the docstring formulas.")


if __name__ == "__main__":
    main()
