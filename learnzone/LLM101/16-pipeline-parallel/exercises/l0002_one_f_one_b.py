"""Lesson 0002 exercise: simulate 1F1B and count activations in flight.

Goal
----
Compare two schedules with the same P stages and M micro-batches:
  GPipe: every stage runs all M forwards, then all M backwards.
  1F1B:  every stage runs a few warm-up forwards, then alternates one
         forward / one backward, then drains the remaining backwards.

"In flight" at a stage = micro-batches whose forward has run there but whose
backward has not yet. Their activations must be kept in memory.

Encoding (same as lesson 0001). An operation is an int:
    +(i + 1) = forward of micro-batch i      -(i + 1) = backward of micro-batch i
A stage's "order" is a plain Python list of these ints, e.g. [1, 2, -1, -2].
The simulator below turns the P orders into a (P, T) grid (0 = idle slot).
One forward = one backward = 1 slot.

Your tasks (hints in lessons/0002-one-forward-one-backward.html):
  1. one_f_one_b_order(P, M, s) -> the list of ops for stage s (0-indexed).
     Warm-up length for stage s is min(P - s - 1, M) forwards.
  2. peak_in_flight(grid)       -> int array of shape (P,): the maximum number
     of micro-batches in flight at each stage.

Run it from the repo root:
    uv run python learnzone/LLM101/16-pipeline-parallel/exercises/l0002_one_f_one_b.py

You are done when every check prints OK: same length and bubble as GPipe, but
a much lower peak.
"""

import numpy as np


def gpipe_order(P: int, M: int, s: int) -> list[int]:
    """Worked example. GPipe order for stage s: all forwards, then all backwards."""
    return [i + 1 for i in range(M)] + [-(i + 1) for i in range(M)]


def one_f_one_b_order(P: int, M: int, s: int) -> list[int]:
    """The 1F1B order for stage s (0 = first stage, P - 1 = last stage).

    Returns a list of 2 * M ints: M forwards (+1..+M) and M backwards (-1..-M),
    forwards in increasing order, backwards in increasing order.
    Shape of the idea: [warm-up forwards] [F B F B ...] [remaining backwards]
    """
    raise NotImplementedError("Your code here")


def peak_in_flight(grid: np.ndarray) -> np.ndarray:
    """Peak number of micro-batches in flight on each stage.

    grid: int array of shape (P, T), encoded as above.
    Returns: int array of shape (P,).
    Walk each row left to right: a forward adds one, a backward removes one.
    """
    raise NotImplementedError("Your code here")


# ---------------------------------------------------------------------------
# Simulator and checker. No need to edit below this line.
# ---------------------------------------------------------------------------
def simulate(orders: list[list[int]], P: int, M: int) -> np.ndarray:
    """Run P stages, each following its own order, one slot at a time.

    An op runs as soon as the op it depends on finished in an EARLIER slot:
    F(i, s) needs F(i, s-1); B(i, s) needs B(i, s+1); B(i, last) needs F(i, last).
    Returns the (P, T) grid.
    """
    done: set[tuple[int, int]] = set()  # (signed id, stage) finished
    pos = [0] * P
    rows: list[list[int]] = [[] for _ in range(P)]
    remaining = 2 * P * M
    while remaining:
        if len(rows[0]) > 10 * (M + P) * 2:
            raise RuntimeError("Deadlock: the orders can never finish. Check your order function.")
        chosen = []
        for s in range(P):
            op = orders[s][pos[s]] if pos[s] < len(orders[s]) else 0
            if op > 0:
                ready = s == 0 or (op, s - 1) in done
            elif op < 0:
                ready = (-op, s) in done if s == P - 1 else (op, s + 1) in done
            else:
                ready = False
            chosen.append(op if ready else 0)
        for s, op in enumerate(chosen):
            rows[s].append(op)
            if op:
                done.add((op, s))
                pos[s] += 1
                remaining -= 1
    return np.array(rows)


def show(grid: np.ndarray) -> None:
    for s, row in enumerate(grid):
        cells = [" . " if v == 0 else f"{'F' if v > 0 else 'B'}{abs(v):<2}" for v in row]
        print(f"stage {s}: " + "".join(cells))


def main() -> None:
    P, M = 4, 8
    print(f"1F1B schedule for P={P} stages, M={M} micro-batches:\n")
    g1 = simulate([one_f_one_b_order(P, M, s) for s in range(P)], P, M)
    show(g1)
    print()

    all_ok = True
    for p, m in [(4, 8), (4, 16), (8, 8), (4, 2), (3, 12)]:
        gp = simulate([gpipe_order(p, m, s) for s in range(p)], p, m)
        g1 = simulate([one_f_one_b_order(p, m, s) for s in range(p)], p, m)
        peak_g, peak_1 = peak_in_flight(gp), peak_in_flight(g1)
        expect_g = np.full(p, m)
        expect_1 = np.minimum(p - np.arange(p), m)
        same_len = g1.shape == gp.shape
        same_bubble = np.isclose((g1 == 0).mean(), (gp == 0).mean())
        ok = same_len and same_bubble and np.array_equal(peak_g, expect_g) and np.array_equal(peak_1, expect_1)
        all_ok &= ok
        print(
            f"P={p} M={m:<2}  GPipe peak {peak_g.max():>2}   1F1B peak per stage {peak_1.tolist()}"
            f"   same bubble: {same_bubble}  ->  {'OK' if ok else 'MISMATCH'}"
        )

    print()
    if all_ok:
        print("1F1B: same schedule length and bubble as GPipe, but at most min(P - s, M) in flight. Nice work.")
    else:
        print("Something is off. Expected: GPipe peak = M on every stage; 1F1B peak on stage s = min(P - s, M).")


if __name__ == "__main__":
    main()
