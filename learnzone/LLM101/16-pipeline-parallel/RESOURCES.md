# Pipeline Parallelism Resources

## Knowledge

- [Paper: Huang et al., "GPipe: Easy Scaling with Micro-Batch Pipeline Parallelism" (2018)](https://arxiv.org/abs/1811.06965)
  Micro-batch pipelining, bubble O((K−1)/(M+K−1)), "negligible when M ≥ 4 × K", communication only at partition boundaries, re-materialization. Fetched and read. Use for: lesson 1, bubble and communication claims.
- [Paper: Narayanan et al., "Efficient Large-Scale Language Model Training on GPU Clusters Using Megatron-LM" (SC21, 2021)](https://arxiv.org/abs/2104.04473)
  Bubble (p−1)/m, PipeDream-Flush (1F1B) with at most p in-flight micro-batches, interleaved schedule (bubble ÷ v, communication × v), PP vs TP communication volumes, Takeaways #1 and #2, 502 petaFLOP/s on 3072 GPUs. Fetched and read. Use for: nearly every formula; 3D parallelism.
- [Paper: Harlap et al., "PipeDream: Fast and Efficient Pipeline Parallel DNN Training" (2018)](https://arxiv.org/abs/1806.03377)
  Origin of 1F1B (round-robin forward/backward). Only the abstract was read; the asynchronous weight-versioning design is out of scope. Use for: attribution.
- [Paper: Qi et al., "Zero Bubble Pipeline Parallelism" (2024)](https://arxiv.org/abs/2401.10241)
  Zero bubbles under synchronous semantics; up to 23% over 1F1B (31% with relaxed memory). Only the abstract was read; the B/W split is taken from the Playbook. Use for: the one-line zero-bubble mention.
- [Blog/book: Tazi et al., "The Ultra-Scale Playbook: Training LLMs on GPU Clusters" (Hugging Face, 2025)](https://huggingface.co/spaces/nanotron/ultrascale-playbook)
  Pipeline section with AFAB, 1F1B, interleaving, zero bubble and DualPipe; decision process for combining TP/PP/DP. Fetched the static HTML and read the pipeline and combination sections. Use for: intuition, layout guidance.

## Wisdom (Communities)

- [r/MachineLearning](https://www.reddit.com/r/MachineLearning/)
  Moderated, research-leaning. Use for: discussing parallelism papers.
- [Hugging Face Forums](https://discuss.huggingface.co/)
  Use for: nanotron / Transformers distributed training questions.
- [GPU MODE Discord](https://discord.gg/gpumode)
  Active community of systems and kernel practitioners. Link not verified in this session. Use for: distributed-training practice questions.

## Gaps

- Real production configs (e.g. the exact p, t, d of a published large run) were not verified; the lessons give only an illustrative layout.
- No curated source of ML-systems interview questions on parallelism.
- Full texts of PipeDream and Zero Bubble were not read; claims about them rest on abstracts and the Playbook.
