# Pretraining vs Finetuning Resources

All entries below were fetched and read on 2026-11-08/09 (PDFs text-extracted locally).

## Knowledge

- [Paper: Hoffmann et al., "Training Compute-Optimal Large Language Models" (Chinchilla, 2022)](https://arxiv.org/abs/2203.15556)
  Scale parameters and tokens equally; Chinchilla 70B/1.4T beats Gopher 280B/300B. Table 3 gives compute → size → tokens (ratio stays ~20-22). Does not state "6ND" or "20 tokens/param" as formulas: those are read off Table 3 and Kaplan. Use for: compute-optimal sizing, the Gopher comparison.
- [Paper: Kaplan et al., "Scaling Laws for Neural Language Models" (2020)](https://arxiv.org/abs/2001.08361)
  Defines C ≈ 6N per training token (backward ≈ 2× forward). Exponents 0.73/0.27 are the "before Chinchilla" baseline. Use for: the 6ND derivation.
- [Paper: Touvron et al., "LLaMA: Open and Efficient Foundation Language Models" (2023)](https://arxiv.org/abs/2302.13971)
  States the inference-cost argument for training smaller models longer; 7B on 1T tokens. Use for: why over-train past Chinchilla.
- [Paper: Ouyang et al., "Training language models to follow instructions with human feedback" (InstructGPT, 2022)](https://arxiv.org/abs/2203.02155)
  Three-step pipeline (SFT, reward model, PPO); LM objective is "misaligned"; 1.3B InstructGPT preferred over 175B GPT-3; ~13k SFT prompts, 16 epochs; "alignment tax" and PPO-ptx. Use for: why SFT, where it sits, forgetting.
- [Paper: Hu et al., "LoRA: Low-Rank Adaptation of Large Language Models" (2021)](https://arxiv.org/abs/2106.09685)
  W0 + BA, Gaussian A / zero B init, α/r scaling, 10,000× fewer trainable params and 3× less memory on GPT-3 175B, no inference latency. Use for: LoRA mechanics and numbers.
- [Paper: Dettmers et al., "QLoRA: Efficient Finetuning of Quantized LLMs" (2023)](https://arxiv.org/abs/2305.14314)
  4-bit NF4 frozen base, double quantization, paged optimizers; 65B from >780 GB to <48 GB; dequantize to bf16 per matmul; LoRA on all linear layers needed to match full finetuning. Use for: QLoRA, LoRA hyperparameter caveats.
- [Paper: Biderman et al., "LoRA Learns Less and Forgets Less" (TMLR 2024)](https://arxiv.org/abs/2405.09673)
  LoRA underperforms full finetuning in standard settings but better preserves out-of-domain performance. Only the abstract was read. Use for: the learns-less/forgets-less trade-off.
- [Docs: Hugging Face Transformers, "Chat templates"](https://huggingface.co/docs/transformers/en/chat_templating)
  Causal LMs continue token sequences; chat templates and generation prompt; train with the template you serve with. Use for: chat-template section.
- [Docs: Hugging Face TRL, "SFT Trainer"](https://huggingface.co/docs/trl/en/sft_trainer)
  Token-level cross-entropy, -100 ignore index, `assistant_only_loss` and `completion_only_loss`. Use for: loss masking in practice.

## Wisdom (Communities)

- [r/LocalLLaMA](https://www.reddit.com/r/LocalLLaMA/)
  Practitioners running and finetuning models locally (LoRA/QLoRA recipes, VRAM budgets). Use for: sanity-checking what finetuning fits on a given GPU.
- [r/MachineLearning](https://www.reddit.com/r/MachineLearning/)
  Moderated, research-leaning. Use for: discussing scaling-law papers and finetuning results.
- [Hugging Face Forums](https://discuss.huggingface.co/)
  Use for: TRL / PEFT usage questions.

## Gaps

- Not read in full: Chinchilla Section 3 fitting details, Biderman et al. body (only abstract), QLoRA ablations beyond the cited paragraphs.
- Fitted loss-formula constants (E, A, B, α, β) were not verified in the paper text and are not taught.
- No source yet for preference tuning (DPO/RLHF details) or for interview-style questions on this topic.
