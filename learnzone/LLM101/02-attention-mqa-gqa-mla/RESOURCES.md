# Attention Variants Resources

## Knowledge

- [Paper: Shazeer, "Fast Transformer Decoding: One Write-Head is All You Need" (2019)](https://arxiv.org/abs/1911.02150)
  Original MQA. Abstract fetched; numbers (46 to 3.8 µs per token, ln PPL 1.424 vs 1.439, the memory-access ratio) read from the arXiv HTML mirror, not the PDF. Use for: why shared K/V speeds up incremental decoding.
- [Paper: Ainslie et al., "GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints" (EMNLP 2023)](https://arxiv.org/abs/2305.13245)
  GQA definition, mean-pooling conversion, 5% uptraining, T5-XXL results table. Read via arXiv HTML. Use for: GQA lesson and quality/speed numbers.
- [Paper: DeepSeek-AI, "DeepSeek-V2" (2024)](https://arxiv.org/abs/2405.04434)
  Section 2.1 (MLA equations 9-19, Table 1 cache comparison, absorption, decoupled RoPE), Section 3.1.2 (dimensions), Appendix D (MHA/GQA/MQA and MLA ablations). Read via arXiv HTML. Use for: all of lesson 2.
- [Paper: Jiang et al., "Mistral 7B" (2023)](https://arxiv.org/abs/2310.06825)
  Real GQA config (32 query heads, 8 K/V heads), cited from the KV-caching course. Use for: worked cache-size example.

## Wisdom (Communities)

- [r/LocalLLaMA](https://www.reddit.com/r/LocalLLaMA/)
  Practitioners discussing context length vs VRAM across GQA/MLA models. Use for: sanity-checking cache estimates.
- [r/MachineLearning](https://www.reddit.com/r/MachineLearning/)
  Moderated, research-leaning. Use for: discussing MLA and attention-variant papers.

## Gaps

- The PDF versions could not be read by the fetch tool; claims come from arXiv HTML text and were not cross-checked against the PDFs. Re-verify exact figures before quoting them in writing.
- No source read on how MLA is implemented in an inference engine (kernels, absorbed-form decode in practice).
- No independent (non-DeepSeek) quality comparison of MLA vs GQA.
