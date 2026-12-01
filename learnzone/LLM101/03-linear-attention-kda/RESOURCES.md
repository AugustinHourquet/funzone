# Linear Attention Resources

## Knowledge

- [Paper: Katharopoulos, Vyas, Pappas, Fleuret, "Transformers are RNNs: Fast Autoregressive Transformers with Linear Attention" (2020)](https://arxiv.org/abs/2006.16236)
  Read via ar5iv (HTML). Kernel attention (Eq. 4), the bracket swap (Eq. 6), running sums S and Z (Eq. 10-12), the RNN form (Eq. 16-20), phi(x) = elu(x) + 1. Use for: lesson 1; what exactly is linear attention. It reports no recall/retrieval results.
- [Paper: Schlag, Irie, Schmidhuber, "Linear Transformers Are Secretly Fast Weight Programmers" (2021)](https://arxiv.org/abs/2102.11174)
  Abstract read only. Memory-capacity limitation of linearised attention; replaces the additive update with a delta-rule-like one. Use for: the motivation for the delta rule. Read the body before teaching beyond that.
- [Paper: Yang, Wang, Zhang, Shen, Kim, "Parallelizing Linear Transformers with the Delta Rule over Sequence Length" (2024)](https://arxiv.org/abs/2406.06484)
  Abstract read only. Hardware-efficient parallel training of DeltaNet (Householder products); 1.3B / 100B-token results; hybrids. Use for: DeltaNet's place in the lineage.
- [Paper: Yang, Kautz, Hatamizadeh, "Gated Delta Networks: Improving Mamba2 with Delta Rule" (2024)](https://arxiv.org/abs/2412.06464)
  Read via arXiv HTML (first ~100k characters). Recurrences for linear attention, Mamba2, DeltaNet, Gated DeltaNet (Eq. 10); delta rule as online regression; gating vs delta rule; hybrids H1/H2. Use for: lesson 2 update rules. Note: stores S as d_v x d_k.
- [Paper: Kimi Team, "Kimi Linear: An Expressive, Efficient Attention Architecture" (2025)](https://arxiv.org/abs/2510.26692)
  Read via arXiv HTML v2 (first ~100k of ~143k characters; the appendix was not read). KDA recurrence (Eq. 1), gate parameterisation, 3:1 hybrid, NoPE, ablations, efficiency claims with conditions. Use for: everything about KDA. Caveat: the paper's decoding speed-up figures are not fully consistent across sections (6x / 6.3x / 2.2x vs 2.3x at batch 1); quote with conditions.
- [Repo: MoonshotAI/Kimi-Linear (GitHub)](https://github.com/MoonshotAI/Kimi-Linear)
  README: 48B total / 3B active, 5.7T tokens, 1M context, checkpoints, vLLM usage, KDA kernel in fla. Use for: model facts, running the model.
- [Blog: Songlin Yang, "DeltaNet Explained (Part I)"](https://sustcsonglin.github.io/blog/2024/deltanet-1/)
  Gentle derivation from linear attention to DeltaNet by a DeltaNet/GDN/KDA author. Read Part I only; Parts II-III (parallel algorithm, architecture) not read. Use for: intuition for the delta rule.

## Wisdom (Communities)

- [flash-linear-attention (fla-org) on GitHub, with Discord](https://github.com/fla-org/flash-linear-attention)
  Open-source library with DeltaNet, Gated DeltaNet, KDA and GLA implementations; has a Discussions tab and a Discord badge. Use for: questions about implementations and kernels, reading reference code.
- [r/MachineLearning](https://www.reddit.com/r/MachineLearning/)
  Research-leaning, moderated. Use for: discussing linear attention / hybrid papers.
- [r/LocalLLaMA](https://www.reddit.com/r/LocalLLaMA/)
  Practitioners running models locally. Use for: real-world reports on running Kimi Linear and other hybrid models.

## Gaps

- Independent (non-author) replication of Kimi Linear's long-context and speed claims: none read yet.
- The Kimi Linear appendix and last ~43k characters of the arXiv HTML were not read.
- No source read on where hybrid linear models fail (retrieval/copy benchmarks such as MQAR) beyond the abstracts above.
- Interview-specific practice questions on linear attention: none curated.
