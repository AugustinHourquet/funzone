"""Lesson 0001 exercise: a tiny 1-block decoder, forward pass in NumPy.

Goal
----
Implement two functions so that token ids go in and next-token logits come out:

    token ids (T,) -> embeddings (T, D) -> [norm -> attention -> add -> norm -> MLP -> add]
                   -> final norm (T, D) -> unembedding -> logits (T, V)

Then the checker verifies three things: the output SHAPE, the exact numbers
(against a stored answer), and CAUSALITY: changing a future token must not
change any earlier row of logits.

Run it (from the repo root):
    uv run python learnzone/LLM101/04-transformers/exercises/l0001_decoder_forward.py

Sizes (tiny on purpose)
-----------------------
T = number of tokens in the sequence (here 6; at most T_MAX = 16)
V = 11    vocabulary size
D = 8     d_model, width of the residual stream
H = 2     attention heads, so head_dim = D // H = 4
D_FF = 32 MLP hidden width (= 4 * D)

Hints and a reference solution live in lessons/0001-one-decoder-block.html.
"""

import numpy as np

V, D, H, D_FF, T_MAX = 11, 8, 2, 32, 16
HEAD_DIM = D // H

rng = np.random.default_rng(0)


def _w(*shape):
    return rng.normal(scale=0.3, size=shape)


# All parameters, in one dict. Shapes in the comments.
P = {
    "wte": _w(V, D),  # token embedding table; also reused as the unembedding (tied)
    "wpe": _w(T_MAX, D),  # learned position embeddings
    "ln1_g": 1 + _w(D), "ln1_b": _w(D),  # norm before attention: gain, bias, each (D,)
    "W_qkv": _w(D, 3 * D),  # one matrix producing q, k, v side by side: columns [q | k | v]
    "W_o": _w(D, D),  # attention output projection
    "ln2_g": 1 + _w(D), "ln2_b": _w(D),  # norm before MLP
    "W_fc": _w(D, D_FF),  # MLP up-projection
    "W_proj": _w(D_FF, D),  # MLP down-projection
    "lnf_g": 1 + _w(D), "lnf_b": _w(D),  # final norm
}


# ---------------------------------------------------------------------------
# Given: building blocks. No need to edit.
# ---------------------------------------------------------------------------
def softmax(s: np.ndarray) -> np.ndarray:
    s = s - s.max(axis=-1, keepdims=True)
    e = np.exp(s)
    return e / e.sum(axis=-1, keepdims=True)


def layer_norm(x: np.ndarray, g: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Normalise each row (token) over its D features. x: (T, D) -> (T, D)."""
    mu = x.mean(axis=-1, keepdims=True)
    var = x.var(axis=-1, keepdims=True)
    return (x - mu) / np.sqrt(var + 1e-5) * g + b


def gelu(x: np.ndarray) -> np.ndarray:
    return 0.5 * x * (1 + np.tanh(np.sqrt(2 / np.pi) * (x + 0.044715 * x**3)))


def mlp(x: np.ndarray) -> np.ndarray:
    """x: (T, D) -> (T, D_FF) -> (T, D). Applied to every token independently."""
    return gelu(x @ P["W_fc"]) @ P["W_proj"]


# ---------------------------------------------------------------------------
# YOUR TURN 1: causal multi-head self-attention
# ---------------------------------------------------------------------------
def causal_self_attention(x: np.ndarray) -> np.ndarray:
    """x: (T, D) -> (T, D).

    Steps, with shapes:
      1. qkv = x @ P["W_qkv"]                  (T, 3*D); split into q, k, v, each (T, D)
      2. split each into H heads: reshape (T, H, HEAD_DIM), then transpose to (H, T, HEAD_DIM)
      3. scores = q @ k.transpose(0, 2, 1) / sqrt(HEAD_DIM)     (H, T, T)
      4. causal mask: put -inf where column j > row i (use np.triu(..., k=1))
      5. weights = softmax(scores); out = weights @ v           (H, T, HEAD_DIM)
      6. merge heads back to (T, D): transpose to (T, H, HEAD_DIM), reshape (T, D)
      7. return out @ P["W_o"]                                   (T, D)
    """
    raise NotImplementedError("Your code here")


# ---------------------------------------------------------------------------
# YOUR TURN 2: the whole decoder (1 block, pre-norm)
# ---------------------------------------------------------------------------
def decoder_forward(tokens: np.ndarray) -> np.ndarray:
    """tokens: (T,) integer ids in [0, V)  ->  logits: (T, V).

    Steps:
      1. x = P["wte"][tokens] + P["wpe"][:T]            (T, D)   token + position embedding
      2. x = x + causal_self_attention(layer_norm(x, ln1_g, ln1_b))     residual add (pre-norm)
      3. x = x + mlp(layer_norm(x, ln2_g, ln2_b))                       residual add
      4. x = layer_norm(x, lnf_g, lnf_b)                                final norm
      5. logits = x @ P["wte"].T                        (T, V)   unembedding: tied with the embedding table
    """
    raise NotImplementedError("Your code here")


# ---------------------------------------------------------------------------
# Checker. No need to edit below this line.
# ---------------------------------------------------------------------------
EXPECTED_LAST_ROW = np.array(
    [0.293749, 0.531909, 0.914276, 0.289442, -0.090475, -0.945142, 0.050922, -0.767854, -1.080763, 0.684751, 0.735082]
)


def main() -> None:
    T = 6
    tokens = np.array([3, 1, 4, 1, 5, 9])

    logits = decoder_forward(tokens)
    ok_shape = logits.shape == (T, V)
    print(f"shape {logits.shape}, expected {(T, V)}  ->  {'OK' if ok_shape else 'MISMATCH'}")
    if not ok_shape:
        return

    ok_num = np.allclose(logits[-1], EXPECTED_LAST_ROW, atol=1e-4)
    print(f"logits for the last token match the stored answer  ->  {'OK' if ok_num else 'MISMATCH'}")

    # Causality: change the LAST token; rows 0..T-2 must be untouched.
    other = tokens.copy()
    other[-1] = (other[-1] + 1) % V
    logits2 = decoder_forward(other)
    ok_early = np.allclose(logits[:-1], logits2[:-1])
    ok_late = not np.allclose(logits[-1], logits2[-1])
    print(f"change token {T}: earlier rows unchanged  ->  {'OK' if ok_early else 'MISMATCH (information leaks from the future)'}")
    print(f"change token {T}: its own row does change  ->  {'OK' if ok_late else 'MISMATCH'}")

    # Causality at every position: changing token k leaves rows < k untouched.
    leaks = []
    for k in range(1, T):
        t3 = tokens.copy()
        t3[k] = (t3[k] + 3) % V
        if not np.allclose(decoder_forward(t3)[:k], logits[:k]):
            leaks.append(k + 1)
    print(f"change any single token: earlier rows unchanged  ->  {'OK' if not leaks else f'MISMATCH (leaks from token(s) {leaks})'}")

    if ok_num and ok_early and ok_late and not leaks:
        print("\nAll checks pass. Now delete your causal mask and rerun: the causality lines should fail.")


if __name__ == "__main__":
    main()
