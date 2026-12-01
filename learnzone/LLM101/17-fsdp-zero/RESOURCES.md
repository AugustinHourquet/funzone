# FSDP and ZeRO Resources

## Knowledge

- [Paper: Rajbhandari et al., "ZeRO: Memory Optimizations Toward Training Trillion Parameter Models" (SC 2020)](https://arxiv.org/abs/1910.02054)
  Source of the 16-byte memory model, the per-stage formulas, Table 1 (7.5B params, K=12) and the 1.5x communication analysis (read via ar5iv HTML). Use for: all memory and communication numbers.
- [Paper: Zhao et al., "PyTorch FSDP: Experiences on Scaling Fully Sharded Data Parallel" (VLDB 2023)](https://arxiv.org/abs/2304.11277)
  FlatParameter, all-gather / reduce-scatter schedule, backward prefetch (~18% on GPT-175B), rate limiter, hybrid sharding, relation to ZeRO (read via ar5iv HTML). Use for: how a real implementation runs.
- [Docs: PyTorch FullyShardedDataParallel](https://docs.pytorch.org/docs/2.15/fsdp.html)
  ShardingStrategy, CPUOffload, backward_prefetch, forward_prefetch, limit_all_gathers. Only the first ~100k characters read; fully_shard/FSDP2 section not read. Use for: naming and config knobs.
- [Docs: DeepSpeed, "Zero Redundancy Optimizer" tutorial](https://www.deepspeed.ai/tutorials/zero/)
  What each stage partitions and config keys (stage, offload_optimizer, offload_param); does not explain overlap_comm or prefetch settings. Use for: DeepSpeed vocabulary.
- [Book: Hugging Face, "The Ultra-Scale Playbook"](https://huggingface.co/spaces/nanotron/ultrascale-playbook)
  ZeRO formulas (k notation), 2*num_layers-1 extra all-gathers, prefetch overlap and DP~512 rule of thumb, activations not sharded. Only the first ~100k characters read. Use for: narrative explanations, interview framing.
- [Paper: Ren et al., "ZeRO-Offload" (2021)](https://arxiv.org/abs/2101.06840)
  What goes to CPU, builds on ZeRO-2, >13B params on one GPU. Read via ar5iv HTML. Use for: offload questions.

## Wisdom (Communities)

- [PyTorch Forums, "distributed" category](https://discuss.pytorch.org/c/distributed/)
  Official forum with FSDP maintainers answering. Use for: FSDP debugging questions.
- [DeepSpeed GitHub Discussions](https://github.com/deepspeedai/DeepSpeed/discussions)
  Use for: ZeRO config questions. (Not opened this session; verify the URL.)
- [r/MachineLearning](https://www.reddit.com/r/MachineLearning/)
  Use for: discussing scaling papers.

## Gaps

- No source read on FSDP2 (`fully_shard`) or on how DeepSpeed's hybrid / hierarchical sharding maps to HYBRID_SHARD.
- Interview-specific question banks on distributed training: none curated.
- ZeRO paper and FSDP paper were read via HTML renderings; no multi-GPU hands-on lab.
