# RLHF Resources

## Knowledge

- [Paper: Ouyang et al., "Training language models to follow instructions with human feedback" (InstructGPT, 2022)](https://arxiv.org/abs/2203.02155)
  Read (sections 3.1, 3.2, 3.5, via PDF text). The canonical three-stage recipe: SFT, reward model with the K-choose-2 trick and loss (eq. 1), PPO with per-token KL penalty and PPO-ptx (eq. 2). Dataset sizes: ~13k/33k/31k prompts. Use for: pipeline, reward-model loss, the RL objective.
- [Paper: Christiano et al., "Deep reinforcement learning from human preferences" (2017)](https://arxiv.org/abs/1706.03741)
  Abstract read only. Origin of learning rewards from pairwise human preferences between trajectory segments; feedback on under 1% of interactions. Use for: history, why preferences instead of hand-written rewards.
- [Paper: Schulman et al., "Proximal Policy Optimization Algorithms" (2017)](https://arxiv.org/abs/1707.06347)
  Read (sections 3-5). Clipped objective L^CLIP, ε = 0.2, pessimistic lower bound, combined objective with value loss and entropy bonus. Use for: the PPO objective.
- [Paper: Shao et al., "DeepSeekMath" (2024)](https://arxiv.org/abs/2402.03300)
  Read section 4.1. PPO vs GRPO: no critic, group-relative advantage (r − mean)/std, KL in the loss, outcome vs process supervision, 64 samples per question, KL coeff 0.04. Also states the value model's memory burden. Use for: GRPO, why PPO is expensive.
- [Paper: Gao, Schulman, Hilton, "Scaling Laws for Reward Model Overoptimization" (2022)](https://arxiv.org/abs/2210.10760)
  Abstract read only. Gold-vs-proxy reward under RL and best-of-n; depends on RM size, data size, KL coefficient. Use for: reward hacking, why the KL penalty matters.
- [Paper: Tülu 3 technical report (2024)](https://arxiv.org/abs/2411.15124)
  Read abstract and first half of the HTML page. Introduces the name RLVR: reward only when the output is verified correct, no reward model. Exact reward formula not read. Use for: RLVR.
- [Paper: DeepSeek-R1 (2025)](https://arxiv.org/abs/2501.12948)
  Abstract read only. Reasoning incentivised by pure RL, no human-labeled reasoning trajectories. Use for: why RL with verifiable rewards matters now.
- [Book: Nathan Lambert, "RLHF Book" (rlhfbook.com; arXiv:2504.12501; Manning edition)](https://rlhfbook.com)
  Chapter 5 (reward models: Bradley-Terry loss, softplus form) and chapter 6 (policy gradients: PPO clipping, GRPO advantage, KL in reward vs loss) read via page summaries; the final fifth of chapter 6 was read partially. Use for: textbook-level explanations and loss code.

## Wisdom (Communities)

- [r/MachineLearning](https://www.reddit.com/r/MachineLearning/)
  Research-leaning, moderated. Use for: discussing RLHF papers and failure modes.
- [r/LocalLLaMA](https://www.reddit.com/r/LocalLLaMA/)
  Practitioners fine-tuning open models; frequent discussion of preference tuning, GRPO and reasoning-model training. Use for: seeing how people actually run these recipes.
- [Hugging Face Forums](https://discuss.huggingface.co/)
  Use for: questions about open-source RLHF training libraries.

## Gaps

- DPO and other offline preference methods: no source read yet (out of scope for now, likely next question in an interview).
- Hands-on numbers for a real PPO RLHF run (memory per model, throughput): no source fetched.
- InstructGPT appendix C (reward-model training stability, value-function details) not read.
- Interview-specific RLHF question bank: none curated.
