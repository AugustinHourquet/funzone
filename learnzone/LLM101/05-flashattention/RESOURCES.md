# FlashAttention Resources

## Knowledge

- [Paper: Dao, Fu, Ermon, Rudra, Ré, "FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness" (NeurIPS 2022)](https://arxiv.org/abs/2205.14135)
  The original. Fetched (HTML version): memory hierarchy figures, Algorithm 0/1, IO-complexity theorem, recomputation, GPT-2 attention benchmark (66.6 vs 75.2 GFLOPs, 40.3 vs 4.4 GB, 41.7 vs 7.3 ms). Use for: everything in both lessons; Section 2.1 and 3 first.
- [Paper: Dao, "FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning" (2023)](https://arxiv.org/abs/2307.08691)
  Fetched: unscaled output and logsumexp, row-block parallelism, split-Q warp partitioning, 50-73% A100 utilisation. Use for: FA-2 paragraph, loop order of the exercise.
- [Paper: Shah et al., "FlashAttention-3: Fast and Accurate Attention with Asynchrony and Low-precision" (2024)](https://arxiv.org/abs/2407.08608)
  Fetched: Hopper async Tensor Cores and TMA, softmax/matmul overlap, FP8 with block quantisation and incoherent processing, 740 TFLOPs/s FP16. Use for: FA-3 paragraph.
- [Paper: Milakov & Gimelshein, "Online normalizer calculation for softmax" (2018)](https://arxiv.org/abs/1805.02867)
  Fetched (via ar5iv): one-pass running max and sum, 4 to 3 memory accesses per element, ~1.3x on V100. Use for: the online-softmax recurrence.

## Wisdom (Communities)

- [GPU MODE (Discord) and lecture series](https://github.com/gpu-mode/lectures)
  Community of GPU programmers with weekly talks; per a web search it includes FlashAttention-3 and -4 talks. Not opened directly. Use for: kernel-level questions beyond interview depth.
- [r/MachineLearning](https://www.reddit.com/r/MachineLearning/)
  Moderated, research-leaning. Use for: paper discussion.

## Gaps

- No source fetched on **FlashAttention in interviews** (typical follow-up questions), nor on **how PyTorch exposes it** (`scaled_dot_product_attention` backends). Add when needed.
- A hardware-neutral explainer of arithmetic intensity with the A100 FLOPs/bandwidth ridge point: not fetched, so no ridge-point number is taught.
- The paper's own wording of the Theorem 1 proof and Appendix B backward derivation was only skimmed via summaries; lessons do not go beyond what was verified.
