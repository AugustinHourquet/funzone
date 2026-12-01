"""Lesson 0002 exercise: ring all-reduce, step by step.

Goal
----
Simulate a ring all-reduce (SUM) over N workers arranged in a ring. Worker i can
only send to worker (i + 1) % N. Cut each worker's buffer into N chunks, then:

  1. reduce-scatter: N - 1 steps. In step s, worker i sends chunk (i - s) % N to
     its right neighbour, which ADDS it into its own copy of that chunk.
     Afterwards worker i holds the fully summed chunk (i + 1) % N.
  2. all-gather: N - 1 steps. In step s, worker i sends chunk (i + 1 - s) % N to
     its right neighbour, which OVERWRITES its copy of that chunk.

All workers send at the same time in a step, so read what everyone sends BEFORE
you apply any receive.

Shapes
------
    buffers  (N, N, C)   buffers[i, c] is worker i's chunk c (C numbers per chunk);
                         worker i's whole buffer is buffers[i].reshape(-1), K = N * C numbers
    returns  result      (N, N, C)  after all-reduce every worker holds the same sum
             sent        (N,)       how many numbers each worker sent in total

Run it:
    uv run python learnzone/LLM101/14-data-parallel/exercises/l0002_ring_all_reduce.py

You are done when every check prints OK. Hints and a reference solution live in
lessons/0002-making-dp-efficient.html.
"""

import numpy as np

rng = np.random.default_rng(1)


def ring_all_reduce(buffers: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Ring all-reduce (sum). Do not just call buffers.sum(axis=0): move chunks around the ring.

    buffers: (N, N, C)   (do not modify the input; work on a copy)
    returns: (result (N, N, C), sent (N,)) where sent[i] counts numbers worker i sent
    """
    raise NotImplementedError("Your code here")


# ---------------------------------------------------------------------------
# Checker. No need to edit below this line.
# ---------------------------------------------------------------------------
def main() -> None:
    ok_all = True
    for n, c in [(2, 3), (4, 5), (8, 2)]:
        k = n * c  # numbers per worker buffer
        buffers = rng.integers(-5, 6, size=(n, n, c)).astype(float)
        expected = buffers.sum(axis=0)  # (N, C): the true sum of each chunk
        result, sent = ring_all_reduce(buffers)

        right = result.shape == (n, n, c) and all(np.allclose(result[i], expected) for i in range(n))
        want_sent = 2 * (n - 1) * k // n
        bytes_ok = np.all(sent == want_sent)
        ok_all &= bool(right and bytes_ok)
        print(
            f"N={n}: sum correct on every worker -> {'OK' if right else 'MISMATCH'};  "
            f"each sent {sent.tolist()[0] if len(set(sent.tolist())) == 1 else sent.tolist()} numbers, "
            f"2(N-1)K/N = {want_sent} -> {'OK' if bytes_ok else 'MISMATCH'}"
        )

    n, k = 8, 8 * 2
    print(f"\nNaive all-to-all would send (N-1)K = {(n - 1) * k} numbers per worker at N={n}, K={k}; ring sends {2 * (n - 1) * k // n}.")
    print("Ring cost per worker approaches 2K as N grows, whatever N is.")
    print("\nAll checks passed. Nice work." if ok_all else "\nSome checks failed. Re-read the docstring.")


if __name__ == "__main__":
    main()
