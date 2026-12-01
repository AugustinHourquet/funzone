"""Lesson 0001 exercise: generate the GPipe schedule and measure its bubble.

Goal
----
A pipeline has P stages (one per device) and a mini-batch is split into M
micro-batches. GPipe runs ALL forwards first, then ALL backwards.

Time is measured in slots. One forward = 1 slot, one backward = 1 slot.

Encoding of the schedule: an integer array `grid` of shape (P, T), where
    grid[s, t] =  0        stage s is idle in slot t   (a "bubble" cell)
    grid[s, t] = +(i + 1)  stage s runs the FORWARD  of micro-batch i (i = 0..M-1)
    grid[s, t] = -(i + 1)  stage s runs the BACKWARD of micro-batch i
and T = 2 * (M + P - 1) slots in total.

Rules of the pipeline:
    forward  of micro-batch i on stage s needs the forward  of i on stage s-1
    backward of micro-batch i on stage s needs the backward of i on stage s+1
    (the last stage's backward of i needs its own forward of i)
    stage s's backwards run in micro-batch order 0, 1, ..., M-1

Your tasks (see the hints in lessons/0001-split-the-model-pipeline-it.html):
  1. gpipe_grid(P, M)    -> the (P, T) grid above
  2. bubble_fraction(grid) -> idle cells / all cells

Run it from the repo root:
    uv run python learnzone/LLM101/16-pipeline-parallel/exercises/l0001_gpipe_schedule.py

You are done when every check prints OK and the measured bubble matches the
formula (P - 1) / (M + P - 1).
"""

import numpy as np


def gpipe_grid(P: int, M: int) -> np.ndarray:
    """Return the GPipe schedule.

    P: number of stages (devices), P >= 1
    M: number of micro-batches,   M >= 1
    Returns: int array of shape (P, 2 * (M + P - 1)), encoded as described above.
    """
    raise NotImplementedError("Your code here")


def bubble_fraction(grid: np.ndarray) -> float:
    """Fraction of grid cells that are idle.

    grid: int array of shape (P, T). Returns a float in [0, 1].
    """
    raise NotImplementedError("Your code here")


# ---------------------------------------------------------------------------
# Checker. No need to edit below this line.
# ---------------------------------------------------------------------------
def show(grid: np.ndarray) -> None:
    """Print the grid as a table: rows are stages, columns are time slots."""
    for s, row in enumerate(grid):
        cells = [" . " if v == 0 else f"{'F' if v > 0 else 'B'}{abs(v):<2}" for v in row]
        print(f"stage {s}: " + "".join(cells))


def is_valid(grid: np.ndarray, P: int, M: int) -> str | None:
    """Return None if the grid is a legal schedule, else a message saying why not."""
    if grid.shape != (P, 2 * (M + P - 1)):
        return f"shape {grid.shape}, expected {(P, 2 * (M + P - 1))}"
    when: dict[tuple[int, int], int] = {}  # (signed micro-batch id, stage) -> slot
    for s in range(P):
        for t in range(grid.shape[1]):
            v = int(grid[s, t])
            if v == 0:
                continue
            if (v, s) in when:
                return f"stage {s} runs {v:+d} twice"
            when[(v, s)] = t
    for s in range(P):
        for i in range(1, M + 1):
            if (i, s) not in when or (-i, s) not in when:
                return f"stage {s} is missing forward or backward of micro-batch {i - 1}"
            if s > 0 and when[(i, s)] <= when[(i, s - 1)]:
                return f"forward {i - 1} runs on stage {s} before stage {s - 1} finished it"
            nxt = (-i, s + 1) if s < P - 1 else (i, s)
            if when[(-i, s)] <= when[nxt]:
                return f"backward {i - 1} runs on stage {s} too early"
            if i > 1 and when[(-i, s)] <= when[(-(i - 1), s)]:
                return f"stage {s} runs backwards out of order"
    return None


def main() -> None:
    P, M = 4, 4
    grid = gpipe_grid(P, M)
    print(f"GPipe schedule for P={P} stages, M={M} micro-batches:\n")
    show(grid)
    print()

    all_ok = True
    for p, m in [(4, 4), (4, 8), (4, 16), (8, 8), (2, 1), (1, 5)]:
        g = gpipe_grid(p, m)
        problem = is_valid(g, p, m)
        measured = bubble_fraction(g)
        formula = (p - 1) / (m + p - 1)
        ok = problem is None and np.isclose(measured, formula)
        all_ok &= ok
        detail = problem or f"measured {measured:.4f}  formula {formula:.4f}"
        print(f"P={p} M={m:<2}  {detail}  ->  {'OK' if ok else 'MISMATCH'}")

    print()
    if all_ok:
        print("Schedule is legal and the bubble matches (P-1)/(M+P-1). Nice work.")
    else:
        print("Something is off. Print the grid with show(grid) and compare with the lesson's visualiser.")


if __name__ == "__main__":
    main()
