# Quantization Resources

## Knowledge

- [Article: "A Visual Guide to Quantization" by Maarten Grootendorst](https://newsletter.maartengrootendorst.com/p/a-visual-guide-to-quantization)
  Illustrated tour: number formats, absmax, zero-point, clipping, calibration, dynamic vs static, GPTQ, GGUF, QAT vs PTQ, BitNet. Formulas and bit layouts are in images (not verified from text). Use for: lesson 1 and intuition.
- [Paper: Dettmers et al., "LLM.int8()" (2022)](https://arxiv.org/abs/2208.07339)
  Outlier features, vector-wise quantization, mixed-precision decomposition; threshold 6.0, emergence between 6B and 6.7B. Use for: activation-outlier problem.
- [Paper: Xiao et al., "SmoothQuant" (2022)](https://arxiv.org/abs/2211.10438)
  Offline migration of difficulty from activations to weights; s_j formula, alpha = 0.5; up to 1.56x speedup, 2x memory. Use for: W8A8.
- [Paper: Frantar et al., "GPTQ" (2022)](https://arxiv.org/abs/2210.17323)
  One-shot, approximate second-order weight quantization to 3-4 bits. Only the abstract was read. Use for: GPTQ headline numbers.
- [Paper: Lin et al., "AWQ" (2023)](https://arxiv.org/abs/2306.00978)
  Protect ~1% salient channels via activation-aware scaling. Only the abstract was read. Use for: AWQ idea.
- [Paper: Micikevicius et al., "FP8 Formats for Deep Learning" (2022)](https://arxiv.org/abs/2209.05433)
  E4M3 and E5M2 definitions and max values (448, 57,344). Use for: FP8.
- [Article: NVIDIA, "Introducing NVFP4"](https://developer.nvidia.com/blog/introducing-nvfp4-for-efficient-and-accurate-low-precision-inference/)
  E2M1 values, FP8 scale per 16, 4.5 bits/value. Use for: FP4 hardware.
- [Article: NVIDIA, "Mastering LLM Techniques: Inference Optimization"](https://developer.nvidia.com/blog/mastering-llm-techniques-inference-optimization/)
  Decode is memory-bound. Use for: why quantization speeds up decode.
- [Docs: vLLM, "Quantized KV Cache"](https://docs.vllm.ai/en/latest/features/quantization/quantized_kvcache.html)
  FP8 KV cache, scales, calibration. Use for: KV-cache quantization.
- Wikipedia: [binary32](https://en.wikipedia.org/wiki/Single-precision_floating-point_format), [binary16](https://en.wikipedia.org/wiki/Half-precision_floating-point_format), [bfloat16](https://en.wikipedia.org/wiki/Bfloat16_floating-point_format)
  Bit layouts and max values. Use for: format table.

## Wisdom (Communities)

- [r/LocalLLaMA](https://www.reddit.com/r/LocalLLaMA/)
  Practitioners comparing quantized models (GGUF, AWQ, GPTQ) in practice. Use for: real-world quality/speed trade-offs.
- [r/MachineLearning](https://www.reddit.com/r/MachineLearning/)
  Use for: paper discussion.
- [Hugging Face Forums](https://discuss.huggingface.co/)
  Use for: bitsandbytes / transformers quantization questions.

## Gaps

- GPTQ and AWQ papers were read only at abstract level; algorithm details unverified.
- No fetched source for hardware bandwidth numbers or measured end-to-end speedups of weight-only int4 decode.
- FP8 training and BitNet-style low-bit models not covered.
