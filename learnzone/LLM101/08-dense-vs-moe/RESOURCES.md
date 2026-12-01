# Dense vs MoE Resources

## Knowledge

- [Paper: Jiang et al., "Mixtral of Experts" (2024)](https://arxiv.org/abs/2401.04088)
  Read via the arXiv HTML. Gate formula (softmax over top-2 logits), Table 1 config, 47B total / 13B active, memory proportional to total, routing analysis. Use for: lesson 1, all Mixtral numbers.
- [Paper: Shazeer et al., "Outrageously Large Neural Networks: The Sparsely-Gated Mixture-of-Experts Layer" (2017)](https://arxiv.org/abs/1701.06538)
  Origin of the sparsely-gated layer, 1000x capacity claim, collapse problem, importance and load (CV²) losses. Read via ar5iv. Use for: history, why balancing exists.
- [Paper: Fedus, Zoph, Shazeer, "Switch Transformers" (2021)](https://arxiv.org/abs/2101.03961)
  Top-1 routing, capacity factor, token dropping, the balancing loss (Eq. 4-6), float32 router, 7x pre-training speed-up. Read first ~100k characters of the HTML plus the appendix pseudocode. Use for: lesson 2.
- [Paper: Dai et al., "DeepSeekMoE" (2024)](https://arxiv.org/abs/2401.06066)
  Fine-grained segmentation, shared experts, 16B config (16.4B total / ~2.8B active). Use for: lesson 2.
- [Paper: DeepSeek-AI, "DeepSeek-V3 Technical Report" (2024)](https://arxiv.org/abs/2412.19437)
  671B / 37B, 1 shared + 256 routed experts, auxiliary-loss-free balancing, no token dropping. Read first ~100k characters (Sections 1-4). Use for: modern practice.

## Wisdom (Communities)

- [r/LocalLLaMA](https://www.reddit.com/r/LocalLLaMA/)
  Practitioners running Mixtral-style models locally; real memory-vs-speed experience of MoE. Use for: sanity-checking serving trade-offs.
- [r/MachineLearning](https://www.reddit.com/r/MachineLearning/)
  Paper discussion. Use for: routing and balancing debates.
- [Hugging Face Forums](https://discuss.huggingface.co/)
  Use for: questions about MoE implementations in Transformers.

## Gaps

- Not read in full: Shazeer 2017 body (via ar5iv summary only), the last ~25% of the Switch, DeepSeekMoE and DeepSeek-V3 pages (training stability, evaluation, deployment details).
- No source yet for MoE inference systems (expert-parallel serving, e.g. DeepSeek-V3 deployment section, or vLLM MoE docs).
- No curated source of MoE interview questions.
