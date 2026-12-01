"""Lesson 0001 exercise: per-GPU memory for plain data parallelism and ZeRO.

Goal
----
Implement `model_state_bytes` so it returns the bytes ONE GPU must hold for
model states (not activations) under mixed-precision Adam, for each stage.

Memory model (ZeRO paper, Sec. 3.1), with psi = number of parameters:
    fp16 parameters      2 * psi bytes
    fp16 gradients       2 * psi bytes
    optimizer states     K * psi bytes   (K = 12: fp32 master weights,
                                          momentum and variance, 4 B each)

Stages (n_gpus = N data-parallel GPUs):
    0  plain DP:  nothing is sharded
    1  ZeRO-1:    optimizer states are divided by N
    2  ZeRO-2:    ... and gradients are divided by N
    3  ZeRO-3:    ... and parameters are divided by N

Run it:
    uv run python learnzone/LLM101/17-fsdp-zero/exercises/l0001_zero_memory.py

You are done when every line prints OK. The expected numbers are the paper's
Table 1 (7.5B parameters, K = 12, GB = 10**9 bytes).
Hints and a reference solution live in lessons/0001-where-training-memory-goes.html.
"""

GB = 1e9


def model_state_bytes(
    psi: float, n_gpus: int, stage: int, k: int = 12
) -> tuple[float, float, float]:
    """Bytes per GPU for model states.

    psi:    number of parameters (e.g. 7.5e9)
    n_gpus: data-parallel degree N (>= 1)
    stage:  0 (plain DP), 1, 2 or 3
    k:      optimizer-state bytes per parameter (12 for mixed-precision Adam)

    Returns (param_bytes, grad_bytes, optimizer_bytes), each a float, for ONE GPU.
    Their sum is the model-state memory per GPU.
    """
    raise NotImplementedError("Your code here")


# ---------------------------------------------------------------------------
# Checker. No need to edit below this line.
# ---------------------------------------------------------------------------
# (n_gpus, stage) -> GB per GPU, from Table 1 of the ZeRO paper (arXiv:1910.02054)
PAPER_TABLE_1 = {
    (1, 0): 120,
    (4, 1): 52.5, (4, 2): 41.3, (4, 3): 30,
    (16, 1): 35.6, (16, 2): 21.6, (16, 3): 7.5,
    (64, 1): 31.4, (64, 2): 16.6, (64, 3): 1.88,
    (256, 1): 30.4, (256, 2): 15.4, (256, 3): 0.47,
    (1024, 1): 30.1, (1024, 2): 15.1, (1024, 3): 0.12,
}
NAMES = {0: "plain DP", 1: "ZeRO-1", 2: "ZeRO-2", 3: "ZeRO-3"}


def main() -> None:
    psi = 7.5e9
    all_ok = True

    print("Paper Table 1 (7.5B params, K=12): GB per GPU")
    for (n, stage), expected in PAPER_TABLE_1.items():
        got = sum(model_state_bytes(psi, n, stage)) / GB
        ok = abs(got - expected) <= max(0.01, 0.005 * expected)
        all_ok &= ok
        print(f"  N={n:<5} {NAMES[stage]:<8} expected {expected:>6}  got {got:>7.2f}  ->  {'OK' if ok else 'MISMATCH'}")

    # Plain DP never shards, whatever N is.
    ok = model_state_bytes(psi, 64, 0) == model_state_bytes(psi, 1, 0)
    all_ok &= ok
    print(f"plain DP ignores N                       ->  {'OK' if ok else 'MISMATCH'}")

    # The 16-bytes-per-parameter rule for a single GPU.
    ok = abs(sum(model_state_bytes(1.0, 1, 3)) - 16) < 1e-9
    all_ok &= ok
    print(f"16 bytes/param at N=1                    ->  {'OK' if ok else 'MISMATCH'}")

    # Stage 3 with N GPUs is exactly 16*psi/N.
    ok = abs(sum(model_state_bytes(psi, 8, 3)) - 16 * psi / 8) < 1.0
    all_ok &= ok
    print(f"ZeRO-3 = 16*psi/N                        ->  {'OK' if ok else 'MISMATCH'}")

    # The 64-GPU headline: ZeRO-3 is a 64x cut vs plain DP.
    ratio = sum(model_state_bytes(psi, 64, 0)) / sum(model_state_bytes(psi, 64, 3))
    ok = abs(ratio - 64) < 1e-6
    all_ok &= ok
    print(f"ZeRO-3 cuts memory by N (ratio {ratio:.1f})       ->  {'OK' if ok else 'MISMATCH'}")

    print("\nAll checks pass. You can now do the 16*psi/N arithmetic in your head." if all_ok
          else "\nSome checks failed. Re-read the stage table in the lesson.")


if __name__ == "__main__":
    main()
