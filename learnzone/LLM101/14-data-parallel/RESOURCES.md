# Data Parallelism Resources

## Knowledge

- [Paper: Li et al., "PyTorch Distributed: Experiences on Accelerating Data Parallel Training" (VLDB 2020)](https://arxiv.org/abs/2006.15704)
  DDP design paper (read via arXiv HTML). Mathematical-equivalence requirement, why not parameter averaging, bucketing (default 25 MB), overlap via autograd hooks, `no_sync`, 256-GPU scaling results. Use for: how DDP works and what it costs.
- [Docs: PyTorch, "Distributed Data Parallel" design notes](https://docs.pytorch.org/docs/2.15/notes/ddp.html)
  Official internal design: rank-0 broadcast at construction, Reducer, buckets, async all-reduce per ready bucket. Note: states it was written for v1.4. Use for: what DDP does step by step.
- [Interactive book: Hugging Face (nanotron), "The Ultra-Scale Playbook"](https://huggingface.co/spaces/nanotron/ultrascale-playbook)
  Data Parallelism section (read from the static HTML export): replicate, all-reduce, overlap, bucketing, `bs = mbs × grad_acc × dp`, worked example, 16Ψ memory accounting, ZeRO motivation. Use for: batch-size arithmetic, the bridge to FSDP.
- [Paper: Goyal et al., "Accurate, Large Minibatch SGD: Training ImageNet in 1 Hour" (2017)](https://arxiv.org/abs/1706.02677)
  Linear scaling rule, gradual warmup, batch 8192 on 256 GPUs, Remark 3 on loss normalisation. ImageNet/ResNet-50 only. Use for: learning-rate scaling.
- [Blog: Andrew Gibiansky, "Bringing HPC Techniques to Deep Learning" (Baidu, 2017)](https://andrew.gibiansky.com/blog/machine-learning/baidu-allreduce/)
  Clearest step-by-step ring all-reduce with the 2(N−1)K/N derivation; cites Patarasuk & Yuan (2009) for bandwidth optimality (that paper not read). Use for: the ring exercise.

## Wisdom (Communities)

- [PyTorch Forums, "distributed" category](https://discuss.pytorch.org/c/distributed/)
  Official forum; frequent DDP hangs, bucket and `no_sync` questions. Not fetched.
- [r/MachineLearning](https://www.reddit.com/r/MachineLearning/)
  Moderated, research-leaning. Use for: discussing scaling and large-batch papers.
- [Hugging Face Forums](https://discuss.huggingface.co/)
  Use for: Accelerate / Trainer multi-GPU questions.

## Gaps

- Patarasuk & Yuan (2009) bandwidth-optimality proof: cited secondhand through Gibiansky, not read.
- Siboehm, "Data-Parallel Distributed Training of Deep Learning Models": recommended by the playbook, not read.
- NCCL's actual algorithm choice (ring vs tree) per message size: no source fetched.
- Large-batch behaviour for LLM pretraining (critical batch size): no source yet; Goyal et al. is vision only.
