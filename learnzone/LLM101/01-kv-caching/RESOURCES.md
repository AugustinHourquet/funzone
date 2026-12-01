# KV Caching Resources

## Knowledge

- [Docs: Hugging Face Transformers, "Caching"](https://huggingface.co/docs/transformers/en/cache_explanation)
  Official explanation of the KV cache. The only source here that ties caching explicitly to the causal mask; gives cache tensor shape `[batch_size, num_heads, seq_len, head_dim]`. Use for: the "why K/V are fixed" argument, cache shapes, HF `Cache` API behaviour.
- [Article: "Understanding and Coding the KV Cache in LLMs from Scratch" by Sebastian Raschka (Ahead of AI, Jun 2025)](https://magazine.sebastianraschka.com/p/coding-the-kv-cache-in-llms)
  Best from-scratch walkthrough; GPT-2-sized model with and without cache, measured ~5× CPU speed-up, honest downsides (memory, complexity, inference-only). Code: [gpt_with_kv_cache.py](https://github.com/rasbt/LLMs-from-scratch/blob/main/ch04/03_kv-cache/gpt_with_kv_cache.py). Use for: implementation lessons, benchmarking.
- [Paper: Pope et al., "Efficiently Scaling Transformer Inference" (2022)](https://arxiv.org/abs/2211.05102)
  Google/PaLM inference paper. Abstract does not discuss KV caching directly; cite only for multiquery attention enabling "32x larger context lengths" and latency vs large-batch processing. Use for: memory-bound decoding, MQA motivation (read the body before teaching from it).
- [Paper: Shazeer, "Fast Transformer Decoding: One Write-Head is All You Need" (2019)](https://arxiv.org/abs/1911.02150)
  Original multi-query attention (MQA) paper. Use for: the MQA lesson.
- [Paper: Ainslie et al., "GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints" (EMNLP 2023)](https://arxiv.org/abs/2305.13245)
  Grouped-query attention: groups of query heads share one K/V head; interpolates between MHA and MQA. Use for: GQA lesson, KV memory reduction.
- [Paper: Kwon et al., "Efficient Memory Management for Large Language Model Serving with PagedAttention" (SOSP 2023)](https://arxiv.org/abs/2309.06180)
  vLLM. Abstract: KV cache memory is "significantly wasted by fragmentation and redundant duplication"; PagedAttention gives "near-zero waste" and 2–4× throughput vs FasterTransformer/Orca. Use for: serving / memory management lesson.
- [Article: NVIDIA Technical Blog, "Mastering LLM Techniques: Inference Optimization" by Shashank Verma & Neal Vaidya (Nov 2023)](https://developer.nvidia.com/blog/mastering-llm-techniques-inference-optimization/)
  Clear primary-industry explanation of prefill (parallel, "matrix-matrix", "saturates GPU utilization") vs decode ("matrix-vector", "memory-bound"); gives the KV-cache size formula `2 * num_layers * (num_heads * dim_head) * precision_in_bytes` per token and a Llama 2 7B example (~2 GB at batch 1, 4096 tokens, FP16). Also brief MQA/GQA/PagedAttention notes. Use for: prefill/decode lesson, memory-math lesson.
- [Paper: Zhong et al., "DistServe: Disaggregating Prefill and Decoding for Goodput-optimized LLM Serving" (OSDI 2024)](https://arxiv.org/abs/2401.09670)
  Defines TTFT (duration of prefill) and TPOT (avg time per output token after the first); prefill "tends to be compute-bound", decoding "constrained by the GPU's memory bandwidth". Use for: serving metrics, prefill/decode interference, disaggregated serving.
- [Paper: Jiang et al., "Mistral 7B" (2023)](https://arxiv.org/abs/2310.06825)
  Table 1 gives a real GQA config (32 layers, 32 heads, 8 KV heads, head_dim 128); states GQA "reduces the memory requirement during decoding, allowing for higher batch sizes". Also the rolling-buffer (sliding window) cache. Use for: GQA memory examples.
- [Docs: vLLM, "Automatic Prefix Caching"](https://docs.vllm.ai/en/latest/design/prefix_caching.html)
  Short design doc: reuse KV blocks of shared prefixes across requests; "almost a free lunch and won't change model outputs". Use for: prefix / prompt caching.
- [Docs: vLLM, "Quantized KV Cache"](https://docs.vllm.ai/en/latest/features/quantization/quantized_kvcache.html)
  FP8 KV cache: memory footprint, more tokens, longer contexts; calibration advice. Use for: quantized cache.
- [Blog: Lilian Weng, "Large Transformer Model Inference Optimization" (Jan 2023)](https://lilianweng.github.io/posts/2023-01-10-inference-optimization/)
  Broad survey of inference optimizations (quantization, pruning, distillation, architecture). Use for: placing KV caching within the wider inference landscape. Not yet read directly; verify before citing.

## Wisdom (Communities)

- [r/LocalLLaMA](https://www.reddit.com/r/LocalLLaMA/)
  Large community of practitioners running models locally; frequent real-world KV cache discussions (context length vs VRAM, quantized caches). Use for: sanity-checking memory estimates against people's real setups.
- [r/MachineLearning](https://www.reddit.com/r/MachineLearning/)
  Research-leaning, moderated. Use for: discussing papers (GQA, PagedAttention, MLA).
- [Hugging Face Forums](https://discuss.huggingface.co/)
  Use for: questions about the Transformers cache implementation.

## Gaps

- ~~KV-cache memory formula~~ and ~~prefill vs decode~~: now covered by the NVIDIA article and DistServe (2026-11-08). Still want: a real model `config.json` (e.g. a GQA model) to practise the formula with num_kv_heads ≠ num_heads.
- **Prefix / prompt caching** (e.g. vLLM automatic prefix caching, API provider prompt caching): no source yet.
- **Interview-specific practice**: no curated source of real ML-systems interview questions yet.
