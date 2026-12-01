"""Lesson 0003 exercise: KV-cache memory math (about 10 minutes).

Goal
----
1. kv_cache_bytes: total KV-cache size for one model and workload.
2. max_sequences:  how many sequences fit on a GPU next to the weights.

Then read the comparison table the checker prints: it is the interview
answer to "why did Mistral 7B adopt grouped-query attention?".

Run it:
    uv run python exercises/l0003_kv_memory.py

Formula and model numbers are in lessons/0003-kv-cache-memory.html.
"""

def kv_cache_bytes(
    n_layers: int,
    n_kv_heads: int,
    head_dim: int,
    seq_len: int,
    batch: int,
    bytes_per_elem: int,
) -> int:
    """Total bytes of K and V cached across all layers, tokens and sequences."""
    raise NotImplementedError("Your code here: one line.")


def max_sequences(gpu_bytes: float, weight_bytes: float, bytes_per_sequence: int) -> int:
    """How many full-length sequences fit in the memory left after the weights.

    Ignore activations and fragmentation. Return a whole number.
    """
    raise NotImplementedError("Your code here: one line.")


# ---------------------------------------------------------------------------
# Checker. No need to edit below this line.
# ---------------------------------------------------------------------------
LLAMA2_7B = dict(n_layers=32, n_kv_heads=32, head_dim=128)  # MHA: K/V heads == query heads
MISTRAL_7B = dict(n_layers=32, n_kv_heads=8, head_dim=128)  # GQA: 32 query heads share 8 K/V heads


def main() -> None:
    ok = True

    # NVIDIA's worked example: Llama 2 7B, FP16, batch 1, 4096 tokens -> ~2 GB
    got = kv_cache_bytes(**LLAMA2_7B, seq_len=4096, batch=1, bytes_per_elem=2)
    want = 1 * 4096 * 2 * 32 * 4096 * 2
    ok &= got == want
    print(f"Llama 2 7B, 4096 tokens, FP16: {got:,} bytes  {'OK' if got == want else f'MISMATCH (want {want:,})'}")

    got = kv_cache_bytes(**MISTRAL_7B, seq_len=4096, batch=1, bytes_per_elem=2)
    want = 2 * 32 * 8 * 128 * 2 * 4096
    ok &= got == want
    print(f"Mistral 7B, 4096 tokens, FP16: {got:,} bytes  {'OK' if got == want else f'MISMATCH (want {want:,})'}")

    got = kv_cache_bytes(n_layers=3, n_kv_heads=5, head_dim=7, seq_len=11, batch=13, bytes_per_elem=1)
    want = 2 * 3 * 5 * 7 * 11 * 13
    ok &= got == want
    print(f"odd-sized sanity check:        {got:,} bytes  {'OK' if got == want else f'MISMATCH (want {want:,})'}")

    m = max_sequences(80e9, 14e9, 2 * 2**30)
    ok &= m == 30 and isinstance(m, int)
    print(f"max_sequences(80 GB, 14 GB, 2 GiB) = {m!r}  {'OK' if m == 30 and isinstance(m, int) else 'MISMATCH (want int 30)'}")

    if not ok:
        print("\nFix the mismatches above, then re-run to see the comparison table.")
        return

    # The interview table: one 80 GB GPU, ~14 GB of FP16 weights for both models
    # (both are ~7B parameters; same weight budget isolates the cache effect).
    print("\nOne 80 GB GPU, ~14 GB weights, 4096-token sequences:")
    print(f"  {'model':<22}{'cache / sequence':>18}{'sequences that fit':>22}")
    rows = [
        ("Llama 2 7B  MHA FP16", LLAMA2_7B, 2),
        ("Mistral 7B  GQA FP16", MISTRAL_7B, 2),
        ("Mistral 7B  GQA FP8", MISTRAL_7B, 1),
    ]
    for name, cfg, b in rows:
        per_seq = kv_cache_bytes(**cfg, seq_len=4096, batch=1, bytes_per_elem=b)
        n = max_sequences(80e9, 14e9, per_seq)
        print(f"  {name:<22}{per_seq / 2**30:>14.2f} GiB{n:>22}")
    print("\nAll correct. More sequences in memory = bigger decode batches = more throughput.")


if __name__ == "__main__":
    main()
