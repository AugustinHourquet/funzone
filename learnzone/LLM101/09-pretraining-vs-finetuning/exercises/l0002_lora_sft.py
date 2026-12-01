"""Lesson 0002 exercise: a LoRA layer and a loss-masked SFT loss.

Three jobs, numpy-only. Row-vector convention (like the earlier exercises).

Shapes
------
    x : (T, d_in)       activations, one row per token
    W : (d_out, d_in)   frozen pretrained weight  (so the base layer is  x @ W.T)
    A : (r, d_in)       LoRA "down" matrix, trainable
    B : (d_out, r)      LoRA "up" matrix, trainable, initialised to ZERO
    LoRA update  dW = (alpha / r) * B @ A          shape (d_out, d_in)
    LoRA layer       h = x @ W.T + (alpha / r) * (x @ A.T) @ B.T     shape (T, d_out)
    (compute (x @ A.T) first: it is only (T, r), never build the d_out x d_in matrix)

Job 1: `lora_forward(x, W, A, B, alpha)`      -> (T, d_out)
Job 2: `count_trainable(d_in, d_out, r)`      -> (full_params, lora_params)
Job 3: `sft_loss(logits, token_ids, prompt_len)`
    logits:     (T, V)  scores; row t predicts token t+1
    token_ids:  (T,)    the full sequence = prompt tokens followed by response tokens
    prompt_len: int     the first `prompt_len` tokens are the PROMPT
    Return the mean cross-entropy (nats) over positions whose TARGET is a
    response token, i.e. targets token_ids[prompt_len:], predicted from rows
    logits[prompt_len - 1 : T - 1]. Prompt tokens must contribute nothing.
    (Row T-1 has no next token, so it is never used.)

Run it from the repo root:
    uv run python learnzone/LLM101/09-pretraining-vs-finetuning/exercises/l0002_lora_sft.py

Hints and a reference solution live in lessons/0002-finetuning.html.
"""

import math

import numpy as np


def log_softmax(z: np.ndarray) -> np.ndarray:
    """Stable log-softmax over the last axis (given, from lesson 1)."""
    z = z - z.max(axis=-1, keepdims=True)
    return z - np.log(np.exp(z).sum(axis=-1, keepdims=True))


def base_forward(x: np.ndarray, W: np.ndarray) -> np.ndarray:
    """The frozen layer. x: (T, d_in), W: (d_out, d_in) -> (T, d_out)."""
    return x @ W.T


# ---------------------------------------------------------------------------
# YOUR TURN
# ---------------------------------------------------------------------------
def lora_forward(x: np.ndarray, W: np.ndarray, A: np.ndarray, B: np.ndarray, alpha: float) -> np.ndarray:
    """h = x W^T + (alpha / r) * (x A^T) B^T, with r = A.shape[0]. Returns (T, d_out)."""
    raise NotImplementedError("Your code here")


def count_trainable(d_in: int, d_out: int, r: int) -> tuple[int, int]:
    """Return (full_params, lora_params) for ONE d_out x d_in weight matrix."""
    raise NotImplementedError("Your code here")


def sft_loss(logits: np.ndarray, token_ids: np.ndarray, prompt_len: int) -> float:
    """Mean next-token cross-entropy over RESPONSE targets only. Returns a float."""
    raise NotImplementedError("Your code here")


# ---------------------------------------------------------------------------
# Checker. No need to edit below this line.
# ---------------------------------------------------------------------------
def _check(name: str, ok: bool, detail: str = "") -> bool:
    print(f"{name:<52} {'OK' if ok else 'MISMATCH'}  {detail}")
    return ok


def main() -> None:
    rng = np.random.default_rng(0)
    all_ok = True

    # --- Job 1 + 2: LoRA ---------------------------------------------------
    print("LoRA")
    T, d_in, d_out, r, alpha = 5, 32, 24, 4, 8.0
    x = rng.normal(size=(T, d_in))
    W = rng.normal(size=(d_out, d_in))
    A = rng.normal(size=(r, d_in)) * 0.1
    B = np.zeros((d_out, r))

    h0 = lora_forward(x, W, A, B, alpha)
    all_ok &= _check("output shape is (T, d_out)", h0.shape == (T, d_out), str(h0.shape))
    all_ok &= _check("B = 0  =>  identical to the base layer", np.allclose(h0, base_forward(x, W)))

    B = rng.normal(size=(d_out, r)) * 0.1
    h1 = lora_forward(x, W, A, B, alpha)
    all_ok &= _check("B != 0  =>  output changes", not np.allclose(h1, base_forward(x, W)))
    dW = (alpha / r) * B @ A
    all_ok &= _check("equals merged weights x @ (W + dW).T", np.allclose(h1, x @ (W + dW).T))

    full, lora = count_trainable(4096, 4096, 8)
    all_ok &= _check("4096x4096, r=8: full = 16,777,216", full == 16_777_216, f"{full:,}")
    all_ok &= _check("4096x4096, r=8: LoRA = 65,536", lora == 65_536, f"{lora:,}")
    full2, lora2 = count_trainable(d_in, d_out, r)
    all_ok &= _check("toy layer: LoRA = r * (d_in + d_out)", lora2 == r * (d_in + d_out) and full2 == d_in * d_out)
    print(f"    (4096x4096, r=8 trains {100 * lora / full:.2f}% of that matrix)")

    # --- Job 3: loss masking -------------------------------------------------
    print("\nSFT loss masking")
    Tn, V, P = 9, 13, 5  # 5 prompt tokens + 4 response tokens
    logits = rng.normal(size=(Tn, V)) * 2
    ids = rng.integers(0, V, size=Tn)

    lp = log_softmax(logits)
    expected = -np.mean([lp[t, ids[t + 1]] for t in range(P - 1, Tn - 1)])
    got = sft_loss(logits, ids, P)
    all_ok &= _check("matches loss over response targets only", math.isclose(got, expected, rel_tol=1e-9), f"{got:.4f}")

    # Changing PROMPT-position logits (rows < P - 1) must not change the loss.
    shaken = logits.copy()
    shaken[: P - 1] += rng.normal(size=(P - 1, V)) * 5
    all_ok &= _check("prompt rows cannot affect the loss", math.isclose(sft_loss(shaken, ids, P), got, rel_tol=1e-9))

    # Changing the FINAL row (no next token) must not change it either.
    shaken2 = logits.copy()
    shaken2[-1] += 7.0 * rng.normal(size=V)
    all_ok &= _check("last row (no target) cannot affect it", math.isclose(sft_loss(shaken2, ids, P), got, rel_tol=1e-9))

    # With a one-token prompt, nearly everything counts: same as plain next-token CE.
    full_ce = -np.mean([lp[t, ids[t + 1]] for t in range(Tn - 1)])
    all_ok &= _check("prompt_len=1 equals full next-token CE", math.isclose(sft_loss(logits, ids, 1), full_ce, rel_tol=1e-9))

    print()
    print("All checks passed. LoRA starts as the base model, and SFT grades only the answer." if all_ok else "Some checks failed. Re-read the shapes in the docstring.")


if __name__ == "__main__":
    main()
