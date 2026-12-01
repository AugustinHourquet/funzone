# RMSNorm and SwiGLU Resources

## Knowledge

- [Paper: Zhang & Sennrich, "Root Mean Square Layer Normalization" (NeurIPS 2019)](https://arxiv.org/abs/1910.07467)
  Defines RMSNorm, states it equals LayerNorm on zero-mean inputs, reports 7%-64% running-time reductions. Read via the arXiv HTML mirror (ar5iv). Use for: formulas, invariance argument, speed claims. The equations as read do not mention epsilon.
- [Paper: Shazeer, "GLU Variants Improve Transformer" (2020)](https://arxiv.org/abs/2002.05202)
  Short paper: GLU, Bilinear, ReGLU, GEGLU, SwiGLU equations; bias-free FFN; d_ff 3072 for the baseline and 2048 for GLU variants to keep parameters constant; "no explanation" conclusion. Use for: SwiGLU definition and the 2/3 rule.
- [Paper: Touvron et al., "LLaMA: Open and Efficient Foundation Language Models" (2023)](https://arxiv.org/abs/2302.13971)
  Section 2.2: pre-normalisation with RMSNorm, SwiGLU with dimension 2/3 4d instead of 4d, rotary embeddings; Table 2 model sizes. Use for: what a real model does.

## Wisdom (Communities)

- [r/MachineLearning](https://www.reddit.com/r/MachineLearning/)
  Moderated, research-leaning. Use for: discussing why architectural choices like gating or pre-norm work.
- [r/LocalLLaMA](https://www.reddit.com/r/LocalLLaMA/)
  Practitioners reading real model configs. Use for: checking actual hidden sizes against the 2/3 rule.

## Gaps

- **Rounded hidden sizes in released models** (e.g. why a model's intermediate size is not exactly 2/3 · 4d): read a real `config.json`; not verified.
- **Typical epsilon values and exact RMSNorm implementations** in released code: not read.
- **Why pre-norm trains more stably**: Llama only asserts it; no analysis source read.
- **Why gating helps**: Shazeer offers no explanation; no theory source found.
