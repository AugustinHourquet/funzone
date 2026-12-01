# KL Divergence Resources

## Knowledge

- [Lecture notes: Korbinian Strimmer, "Risk and divergence" (MATH27720 Statistics 2, ch. 4)](https://strimmerlab.github.io/publications/lecture-notes/MATH27720-stats2/04-entropy2.html)
  Fetched and read. Cross-entropy as mean log-loss, Gibbs' inequality (H(Q,P) ≥ H(Q)), KL as excess risk H(Q,P) − H(Q), non-negativity, asymmetry ("divergence rather than distance"). Uses D_KL(Q,P) notation. Use for: definitions and the cross-entropy identity.
- [Blog: John Schulman, "Approximating KL Divergence" (2020)](http://joschu.net/blog/kl-approx.html)
  Fetched and read. Defines k1, k2, k3 with r = p/q for samples from q; bias/variance table for Gaussians; control-variate and Bregman arguments for k3. Use for: Monte-Carlo estimators, per-token KL in RL.
- [Paper: Ouyang et al., "Training language models to follow instructions with human feedback" (InstructGPT, 2022)](https://arxiv.org/abs/2203.02155)
  Read the RL paragraph of §3.5 (ar5iv HTML): per-token KL penalty from the SFT model, Eq. 2 with β and PPO-ptx γ. Use for: the RLHF objective. Does not give a numeric β or justify the direction in so many words.
- [Paper: Gu et al., "MiniLLM: On-Policy Distillation of Large Language Models" (2023)](https://arxiv.org/abs/2306.08543)
  Read §1–2 and Table 3 (ar5iv HTML). Forward vs reverse KL for white-box distillation of generative LMs, toy Gaussian-mixture figure, policy-gradient optimisation, 120M to 13B models. Use for: distillation direction, covering vs seeking.
- [Paper: Hinton, Vinyals, Dean, "Distilling the Knowledge in a Neural Network" (2015)](https://arxiv.org/abs/1503.02531)
  Read §1–2 (ar5iv HTML). Soft targets, temperature softmax, T² gradient scaling. Use for: temperature in distillation.

## Wisdom (Communities)

- [r/MachineLearning](https://www.reddit.com/r/MachineLearning/)
  Moderated, research-leaning. Use for: discussions of RLHF/distillation papers and KL estimator debates.
- [Hugging Face Forums](https://discuss.huggingface.co/)
  Use for: practical questions about TRL's KL penalty implementation.
- [Cross Validated (Stats StackExchange)](https://stats.stackexchange.com/)
  High-quality answers on KL direction, mode-seeking vs covering. Use for: intuition checks.

## Gaps

- **Cover & Thomas, _Elements of Information Theory_ (ch. 2)**: the standard textbook reference; not fetched, so the lessons cite Strimmer's notes instead.
- **Why the KL penalty direction is chosen in RLHF**: InstructGPT states the objective but not a justification; lesson 2 gives a derived argument, clearly marked as such. A source that discusses it would help.
- **Gradient properties of k1/k2/k3** when the penalty sits inside the loss (versus as a reward term): no source read yet; flagged as out of scope in lesson 2.
- **Interview-specific practice** questions on KL: no curated source.
