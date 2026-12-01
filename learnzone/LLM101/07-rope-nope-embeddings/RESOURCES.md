# Positional Encoding (RoPE / NoPE) Resources

## Knowledge

- [Paper: Su et al., "RoFormer: Enhanced Transformer with Rotary Position Embedding" (2021)](https://arxiv.org/abs/2104.09864)
  Original RoPE. Read sections 3.1 to 3.4: 2-D derivation, block-diagonal rotation matrix, θ_i = 10000^(-2(i-1)/d), elementwise implementation, decay property. Use for: RoPE definition and the relative-offset proof.
- [Paper: Kazemnejad et al., "The Impact of Positional Encoding on Length Generalization in Transformers" (NeurIPS 2023)](https://arxiv.org/abs/2305.19466)
  Compares APE, T5 relative, ALiBi, Rotary and NoPE on algorithmic tasks, small decoders from scratch. Theorems: NoPE can recover absolute and relative position via the causal mask. Use for: NoPE; also the descriptions of each encoding family. Limitation: no large-scale pretraining.
- [Paper: Chen et al., "Extending Context Window of Large Language Models via Position Interpolation" (2023)](https://arxiv.org/abs/2306.15595)
  m -> m·L/L'; LLaMA 7B to 65B, 2048 to 32768 in about 1000 fine-tuning steps; interpolation bound ~600x smaller than extrapolation (LLaMA 7B). Use for: why extrapolation fails, PI.
- [Paper: Peng et al., "YaRN: Efficient Context Window Extension of Large Language Models" (2023)](https://arxiv.org/abs/2309.00071)
  Best single account of PI, NTK-aware (b' = b·s^(d/(d-2))), NTK-by-parts, YaRN temperature, dynamic scaling, and the "cache keys before RoPE" remark. Use for: everything in lesson 2.
- [Paper: Yang et al. (Cohere), "Rope to Nope and Back Again: A New Hybrid Attention Strategy" (2025)](https://arxiv.org/abs/2501.18795)
  8B ablation of RoPE, NoPE, QK-Norm; proposes the hybrid. Use for: why hybrids; the all-NoPE benchmark gap.
- [Paper: Cohere, "Command A: An Enterprise-Ready Large Language Model" (2025)](https://arxiv.org/abs/2504.00698)
  Section 2.3: sliding-window (RoPE) and full-attention (NoPE) layers interleaved 3:1. Use for: a verified production NoPE example.
- [Blog: Meta AI, "The Llama 4 herd" (2025)](https://ai.meta.com/blog/llama-4-multimodal-intelligence/)
  Defines iRoPE: interleaved attention layers without positional embeddings, RoPE in most layers. Use for: Llama 4 claim; no ratio given in the passage read.
- [Blog: Hugging Face, "SmolLM3" (2025)](https://huggingface.co/blog/smollm3)
  NoPE in every 4th layer, citing Yang et al.; YaRN to 128k. Use for: a small, open NoPE hybrid.

## Wisdom (Communities)

- [r/LocalLLaMA](https://www.reddit.com/r/LocalLLaMA/)
  Where NTK-aware scaling and Dynamic NTK first circulated (per the YaRN paper, as Reddit posts). Use for: practitioner experience with rope scaling settings. Unmoderated for correctness: check against papers.
- [r/MachineLearning](https://www.reddit.com/r/MachineLearning/)
  Use for: discussing the papers above.
- [EleutherAI Discord](https://www.eleuther.ai/)
  Open-research community whose GPT-NeoX family uses RoPE. Not visited; verify before relying on it.

## Gaps

- No fetched explanation of Llama 3's rope_theta or Llama 3.1 scaling; do not state numbers for them.
- Llama 4's NoPE-layer ratio and chunked-attention details: only the Meta blog sentence was read.
- Large-scale evidence for NoPE (Kazemnejad et al. only trained small models; their appendix F 1.3B experiment was not read).
- No interview-question source specific to positional encoding.
