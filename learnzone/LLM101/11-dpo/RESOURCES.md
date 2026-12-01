# DPO Resources

## Knowledge

- [Paper: Rafailov et al., "Direct Preference Optimization: Your Language Model is Secretly a Reward Model" (2023)](https://arxiv.org/abs/2305.18290)
  The original. Read via ar5iv HTML: Eq. 3-7 derivation, gradient weighting, beta=0.5 for TL;DR, limitations list. Use for: the derivation and the loss.
- [Docs: Hugging Face TRL, "DPO Trainer"](https://huggingface.co/docs/trl/main/en/dpo_trainer)
  Dataset format, loss-type table, logged metrics (`rewards/margins`, ...), `ref_model`, `precompute_ref_log_probs`, default beta 0.1. Use for: implementation questions and reading training logs.
- [Paper: Azar et al., "A General Theoretical Paradigm to Understand Learning from Human Preferences" (IPO, 2023)](https://arxiv.org/abs/2310.12036)
  Why deterministic preferences make DPO's KL regularisation weaker; IPO squared loss. Use for: over-optimisation explanation.
- [Paper: Ethayarajh et al., "KTO" (2024)](https://arxiv.org/abs/2402.01306)
  Binary-signal alignment, prospect theory. Use for: unpaired data.
- [Paper: Meng et al., "SimPO" (2024)](https://arxiv.org/abs/2405.14734)
  Length-normalised reference-free reward with target margin; reports gains over DPO. Use for: length bias and metric-mismatch argument.
- [Paper: Hong et al., "ORPO" (2024)](https://arxiv.org/abs/2403.07691) (abstract only)
  Odds-ratio penalty on SFT, no reference model.
- [Paper: Pal et al., "Smaug / DPO-Positive" (2024)](https://arxiv.org/abs/2402.13228) (abstract only)
  Chosen likelihood can fall under DPO. Use for: that failure mode.
- [Paper: Xu et al., "Is DPO Superior to PPO for LLM Alignment?" (2024)](https://arxiv.org/abs/2404.10719) (abstract only)
  PPO outperformed other methods in their benchmarks. Use for: DPO vs PPO.
- [Paper: Tajwar et al., "Preference Fine-Tuning of LLMs Should Leverage Suboptimal, On-Policy Data" (2024)](https://arxiv.org/abs/2404.14367) (abstract only)
  On-policy sampling and negative gradients help. Use for: offline vs on-policy.

## Wisdom (Communities)

- [Hugging Face forums](https://discuss.huggingface.co) and [TRL GitHub issues/discussions](https://github.com/huggingface/trl)
  Practitioners debugging real DPO runs. Use for: training-log oddities, hyperparameters. (Not fetched; unverified quality.)
- [r/LocalLLaMA](https://www.reddit.com/r/LocalLLaMA/)
  Active fine-tuning community. Use for: anecdotal recipes; treat claims sceptically. (Not fetched.)

## Gaps
- Only abstracts were read for IPO-body-adjacent papers (Pal, Xu, Tajwar, ORPO); IPO, KTO and SimPO details came from HTML mirrors. DPO paper's final ~20% (appendix) unread.
- No fetched source on recommended beta ranges beyond TRL's default and the DPO/SimPO papers.
- No fetched practitioner guide on diagnosing a failing DPO run.
