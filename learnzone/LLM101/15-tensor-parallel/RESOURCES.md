# Tensor Parallelism Resources

## Knowledge

- [Paper: Shoeybi et al., "Megatron-LM: Training Multi-Billion Parameter Language Models Using Model Parallelism" (2019)](https://arxiv.org/abs/1909.08053)
  The origin of the column-then-row MLP, head-parallel attention, the f/g operators, and "two all-reduces in the forward path and two in the backward path" per layer. Read Section 3; Section 5 has the scaling numbers (8-way: 77% of linear; 300 GB/s NVSwitch inside a server vs 100 GB/s between servers). Use for: the core mechanism and the original numbers.
- [Paper: Korthikanti et al., "Reducing Activation Recomputation in Large Transformer Models" (2022)](https://arxiv.org/abs/2205.05198)
  Introduces sequence parallelism for the LayerNorm/dropout regions; gives the per-layer activation memory formula with and without TP/SP and shows SP adds no communication bandwidth. Use for: sequence parallelism, activation memory, "TP is limited to NVLink-connected GPUs".
- [Article: Hugging Face nanotron, "The Ultra-Scale Playbook"](https://huggingface.co/spaces/nanotron/ultrascale-playbook)
  Readable tour of all parallelism types; the TP section covers column/row linear, TP degree not exceeding the number of heads, the exposed all-reduce, and the TP=8 to TP=16 throughput drop. Appendix has ring all-reduce traffic 2(N-1)K/N. Use for: intuition, trade-offs, TP+SP, GQA caveat.
- [Docs: vLLM, "Parallelism and Scaling"](https://docs.vllm.ai/en/latest/serving/parallelism_scaling.html)
  How TP is used for serving: `tensor_parallel_size` = GPUs per node, pipeline parallelism across nodes. Use for: TP for inference serving.

## Wisdom (Communities)

- [r/LocalLLaMA](https://www.reddit.com/r/LocalLLaMA/)
  Practitioners splitting models across consumer GPUs (including PCIe-only boxes where TP scales badly). Use for: real-world TP-on-PCIe vs NVLink experience.
- [r/MachineLearning](https://www.reddit.com/r/MachineLearning/)
  Moderated, research-leaning. Use for: discussing Megatron-style parallelism papers.
- [vLLM forum / GitHub discussions](https://github.com/vllm-project/vllm/discussions)
  Use for: questions about `tensor_parallel_size`, KV cache sharding, GQA with high TP.

## Gaps

- No fetched source with measured NVLink generation bandwidths (A100/H100) for a modern comparison; only the 2019 DGX-2H numbers from Megatron-LM are cited.
- No fetched source on TP with GQA when TP degree exceeds num_kv_heads (K/V head replication); the Playbook only says it needs "careful implementation".
- No fetched primary source on latency characteristics of TP all-reduce in decode (small messages); the lesson flags this as reasoning, not citation.
- Interview-specific practice questions for distributed training/inference.
