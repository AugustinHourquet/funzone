"""Lesson 0002 exercise: a parameter and FLOP calculator, checked on real models.

Goal
----
Implement three functions:

  count_params(cfg)                 -> dict of parameter counts (all plain ints)
  train_flops(n_params, n_tokens)   -> total training FLOPs      (the 6 N D rule)
  decode_flops_per_token(n_params)  -> FLOPs for one generated token (the 2 N rule)

then the checker compares against GPT-2 small (124M, nanoGPT config) and
Llama 2 7B (HF config). Every number is a plain Python int or float.

Run it (from the repo root):
    uv run python learnzone/LLM101/04-transformers/exercises/l0002_param_flop_calculator.py

Config fields (cfg is a dict)
-----------------------------
vocab, n_ctx, d_model, n_layer, n_head, n_kv_head, d_ff   ints
bias         bool  True: every Linear and norm has a bias (GPT-2). False: none (Llama).
tied         bool  True: unembedding reuses the token embedding matrix (no extra params).
learned_pos  bool  True: a learned (n_ctx, d_model) position table (GPT-2). False: RoPE (no params).
gated_mlp    bool  False: 2 matrices (up, down). True: 3 matrices (gate, up, down) as in SwiGLU.
rmsnorm      bool  True: a norm has only a gain (d_model params). False: LayerNorm, gain + bias (2 * d_model).

head_dim = d_model // n_head. With grouped-query attention, K and V have
n_kv_head heads (n_kv_head == n_head means plain multi-head attention).

Shapes of the matrices in ONE block (use these to count, ignoring bias for now):
  W_q: (d_model, d_model)                 W_k, W_v: (d_model, n_kv_head * head_dim)
  W_o: (d_model, d_model)
  MLP : up (d_model, d_ff), down (d_ff, d_model), plus gate (d_model, d_ff) if gated_mlp
  Two norms per block, one final norm after the last block.
Biases (only if bias=True): one per output column of each Linear.

Return keys of count_params: "embedding" (token table + learned positions if any, + the
separate unembedding matrix if not tied), "per_block", "blocks" (n_layer * per_block,
final norm NOT included), "total" (embedding + blocks + final norm).

Hints and a reference solution live in lessons/0002-counting-parameters-and-flops.html.
"""

GPT2_SMALL = dict(
    vocab=50257, n_ctx=1024, d_model=768, n_layer=12, n_head=12, n_kv_head=12, d_ff=3072,
    bias=True, tied=True, learned_pos=True, gated_mlp=False, rmsnorm=False,
)
LLAMA2_7B = dict(
    vocab=32000, n_ctx=4096, d_model=4096, n_layer=32, n_head=32, n_kv_head=32, d_ff=11008,
    bias=False, tied=False, learned_pos=False, gated_mlp=True, rmsnorm=True,
)


# ---------------------------------------------------------------------------
# YOUR TURN 1: parameter counting
# ---------------------------------------------------------------------------
def count_params(cfg: dict) -> dict:
    """See the module docstring for the field list and return keys."""
    raise NotImplementedError("Your code here")


# ---------------------------------------------------------------------------
# YOUR TURN 2: FLOP rules of thumb
# ---------------------------------------------------------------------------
def train_flops(n_params: float, n_tokens: float) -> float:
    """Total training FLOPs: forward + backward over n_tokens tokens."""
    raise NotImplementedError("Your code here")


def decode_flops_per_token(n_params: float) -> float:
    """FLOPs to generate ONE token (forward pass only, ignoring attention over the context)."""
    raise NotImplementedError("Your code here")


# ---------------------------------------------------------------------------
# Checker. No need to edit below this line.
# ---------------------------------------------------------------------------
def check(name: str, ok: bool, detail: str) -> bool:
    print(f"{name:<52} {detail:<34} {'OK' if ok else 'MISMATCH'}")
    return ok


def main() -> None:
    all_ok = True

    g = count_params(GPT2_SMALL)
    all_ok &= check("GPT-2 small per block", g["per_block"] == 7_087_872, f"{g['per_block']:,}")
    all_ok &= check("GPT-2 small total (nanoGPT: 124M)", g["total"] == 124_439_808, f"{g['total']:,}")

    # The 12 d^2 rule: no biases, 4d MLP, MHA. Compare with the real non-embedding count.
    d, L = GPT2_SMALL["d_model"], GPT2_SMALL["n_layer"]
    rule = 12 * L * d * d
    err = abs(g["blocks"] - rule) / g["blocks"]
    all_ok &= check("12 * L * d^2 within 0.5% of GPT-2 blocks", err < 0.005, f"{rule:,} ({err:.2%} off)")

    # Tying matters: untie GPT-2 and the embedding matrix is counted twice.
    untied = count_params({**GPT2_SMALL, "tied": False})
    all_ok &= check("GPT-2 untied adds one vocab x d matrix", untied["total"] - g["total"] == 50257 * 768,
                    f"+{untied['total'] - g['total']:,}")

    l = count_params(LLAMA2_7B)
    all_ok &= check("Llama 2 7B per block", l["per_block"] == 202_383_360, f"{l['per_block']:,}")
    all_ok &= check("Llama 2 7B total (published: 7B)", l["total"] == 6_738_415_616, f"{l['total']:,}")

    # GQA: 8 KV heads shrinks only K and V projections.
    gqa = count_params({**LLAMA2_7B, "n_kv_head": 8})
    saved = LLAMA2_7B["n_layer"] * 2 * 4096 * (32 - 8) * 128
    all_ok &= check("Llama-7B-shaped with 8 KV heads saves K,V weights", l["total"] - gqa["total"] == saved,
                    f"-{l['total'] - gqa['total']:,}")

    n = l["total"]
    tokens = 2.0e12  # Llama 2 7B was trained on 2.0T tokens (Touvron et al. 2023, Table 1)
    all_ok &= check("Training FLOPs, 7B x 2T tokens = 6 N D", abs(train_flops(n, tokens) - 6 * n * tokens) < 1e6,
                    f"{train_flops(n, tokens):.2e}")
    all_ok &= check("Decode FLOPs per token = 2 N", abs(decode_flops_per_token(n) - 2 * n) < 1,
                    f"{decode_flops_per_token(n):.2e}")
    all_ok &= check("Training a token costs 3x generating one", abs(train_flops(n, 1) / decode_flops_per_token(n) - 3) < 1e-9,
                    "6N / 2N = 3")

    print("\nAll checks pass. Nice work." if all_ok else "\nSome checks failed. Count matrices one by one against the shapes in the docstring.")


if __name__ == "__main__":
    main()
