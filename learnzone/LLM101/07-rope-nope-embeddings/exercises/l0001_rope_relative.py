"""Lesson 0001 exercise: implement RoPE and check that scores depend only on m - n.

Goal
----
RoPE (Su et al., 2021) rotates each PAIR of dimensions of a query or key by an
angle that grows with the token's position m:

    pair i of the vector (i = 0 .. D/2 - 1)  is rotated by  m * theta_i
    theta_i = BASE ** (-2 * i / D)           (BASE = 10000)

Pairing convention used here: dims (0, 1) form pair 0, dims (2, 3) form pair 1,
and so on (adjacent pairs, as in the RoFormer paper). One pair (a, b) rotated
by an angle t becomes:

    a' = a * cos(t) - b * sin(t)
    b' = a * sin(t) + b * cos(t)

Implement the two functions below. Shapes:

    rope_angles(positions, D)  -> (T, D // 2)   angle m * theta_i for every token and pair
    apply_rope(x, positions)   -> (T, D)        x with every pair rotated

where positions is an integer array of shape (T,) and x has shape (T, D).

Run it:
    uv run python learnzone/LLM101/07-rope-nope-embeddings/exercises/l0001_rope_relative.py

You are done when every check prints OK. Hints and a reference solution live in
lessons/0001-rope-rotate-q-and-k.html.
"""

import numpy as np

rng = np.random.default_rng(0)

D = 8  # head dimension (must be even)
BASE = 10000.0


def rope_angles(positions: np.ndarray, d: int) -> np.ndarray:
    """Angle m * theta_i for every position m and every pair i.

    positions: (T,) integer or float positions
    d:         head dimension (even)
    Returns:   (T, d // 2)
    """
    raise NotImplementedError("Your code here")


def apply_rope(x: np.ndarray, positions: np.ndarray) -> np.ndarray:
    """Rotate every pair of dimensions of every row of x.

    x:         (T, D)  one query or key per row
    positions: (T,)    position m of each row
    Returns:   (T, D)  rotated rows (same shape, same norm)

    Hint: the even columns x[:, 0::2] are the first element of each pair, the
    odd columns x[:, 1::2] the second. Write the result back into a new array.
    """
    raise NotImplementedError("Your code here")


# ---------------------------------------------------------------------------
# Checker. No need to edit below this line.
# ---------------------------------------------------------------------------
def rotation_matrix(m: int, d: int) -> np.ndarray:
    """Reference: the block-diagonal matrix R_m from the RoFormer paper."""
    R = np.zeros((d, d))
    for i in range(d // 2):
        t = m * BASE ** (-2 * i / d)
        R[2 * i : 2 * i + 2, 2 * i : 2 * i + 2] = [[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]]
    return R


def report(name: str, ok: bool) -> bool:
    print(f"{name:<62} {'OK' if ok else 'MISMATCH'}")
    return ok


def main() -> None:
    q = rng.normal(size=D)
    k = rng.normal(size=D)
    all_ok = True

    # 1. Shapes
    ang = rope_angles(np.arange(5), D)
    all_ok &= report("rope_angles has shape (T, D/2) = (5, 4)", ang.shape == (5, D // 2))
    all_ok &= report("angle of position 0 is 0, of pair 0 at position m is m", np.allclose(ang[0], 0) and np.allclose(ang[:, 0], np.arange(5)))

    # 2. Matches the explicit rotation matrix
    ok = all(
        np.allclose(apply_rope(q[None, :], np.array([m]))[0], rotation_matrix(m, D) @ q)
        for m in (0, 1, 7, 100)
    )
    all_ok &= report("apply_rope equals R_m @ x for m in 0, 1, 7, 100", ok)

    # 3. Rotation keeps the length of the vector
    X = rng.normal(size=(6, D))
    Xr = apply_rope(X, np.arange(6))
    all_ok &= report("rotation preserves each vector's norm", np.allclose(np.linalg.norm(X, axis=1), np.linalg.norm(Xr, axis=1)))

    # 4. THE POINT: the score depends only on the offset m - n
    def score(m: int, n: int) -> float:
        qm = apply_rope(q[None, :], np.array([m]))[0]
        kn = apply_rope(k[None, :], np.array([n]))[0]
        return float(qm @ kn)

    base_score = score(5, 2)  # offset 3
    shifted = [score(5 + s, 2 + s) for s in (1, 10, 100, 1000)]
    all_ok &= report("score(m, n) is unchanged when both positions shift by s", np.allclose(shifted, base_score))
    offsets = [score(m, 0) for m in range(6)]
    all_ok &= report("...but changes when the offset m - n changes", len({round(v, 6) for v in offsets}) == 6)

    # 5. Tie to the KV cache: rotate each key once, when it is appended
    T = 6
    K = rng.normal(size=(T, D))
    K_cache = np.empty((0, D))
    for t in range(T):
        K_cache = np.vstack([K_cache, apply_rope(K[t : t + 1], np.array([t]))])
    all_ok &= report("keys rotated one at a time as cached == rotated in one batch", np.allclose(K_cache, apply_rope(K, np.arange(T))))
    q_new = apply_rope(q[None, :], np.array([T]))[0]  # new token sits at position T
    s_cached = K_cache @ q_new
    s_ref = np.array([(rotation_matrix(T, D) @ q) @ (rotation_matrix(n, D) @ K[n]) for n in range(T)])
    all_ok &= report("new rotated q against the cached rotated keys is correct", np.allclose(s_cached, s_ref))

    print()
    print("All checks pass. The cache can store rotated keys safely." if all_ok else "Some checks failed. Re-read the formulas in the docstring.")


if __name__ == "__main__":
    main()
