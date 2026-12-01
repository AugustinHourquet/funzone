# The Transformer Resources

## Knowledge

- [Paper: "Attention Is All You Need", Vaswani et al. 2017](https://arxiv.org/abs/1706.03762)
  Original encoder-decoder Transformer. Fetched: base config (d_model 512, d_ff 2048, 8 heads), post-norm formula, masked decoder self-attention, cross-attention, embedding/softmax weight sharing. Use for: block definition, encoder vs decoder.
- [Code: nanoGPT `model.py`, Karpathy](https://github.com/karpathy/nanoGPT/blob/master/model.py)
  Whole GPT-2 in one file. Fetched: pre-norm Block, 3d attention projection, 4d MLP, weight tying, final norm, last-position lm_head, `estimate_mfu` (6N + 12LHQT, A100 312 TFLOPS). Use for: shapes, code-level answers.
- [Video: "Let's build GPT: from scratch, in code, spelled out", Karpathy](https://www.youtube.com/watch?v=kCc8FmEb1nY)
  Step-by-step build of the same model. Only the title was verified (video not watched by the agent). Use for: a guided walk-through after lesson 1.
- [Paper: "On Layer Normalization in the Transformer Architecture", Xiong et al. 2020](https://arxiv.org/abs/2002.04745)
  Why pre-norm trains more easily than post-norm (abstract read). Use for: the pre-norm vs post-norm answer.
- [Paper: "Scaling Laws for Neural Language Models", Kaplan et al. 2020](https://arxiv.org/abs/2001.08361)
  Section 2.1 and Table 1: N ≈ 12·L·d², forward ≈ 2N, C ≈ 6N per token. Use for: all counting formulas.
- [Paper: "Llama 2", Touvron et al. 2023](https://arxiv.org/abs/2307.09288)
  Table 1 (7B: 2.0T tokens, no GQA), Section 2.2 (RMSNorm pre-norm, SwiGLU). Use for: a modern config.
- [Config: Llama 2 7B `config.json` (NousResearch mirror)](https://huggingface.co/NousResearch/Llama-2-7b-hf/blob/main/config.json) and [GPT-2 `config.json`](https://huggingface.co/openai-community/gpt2/blob/main/config.json)
  Exact dimensions for the counting exercise. The official Meta repo is gated.

## Wisdom (Communities)

- [r/MachineLearning](https://www.reddit.com/r/MachineLearning/)
  Large, moderated research discussion. Use for: how practitioners talk about architecture choices. (Not fetched.)
- [Hugging Face forums](https://discuss.huggingface.co/)
  Use for: questions about specific model configs and implementations. (Not fetched.)

## Gaps
- GPT-2 paper's exact pre-norm sentence not read (PDF was unreadable by the fetcher); the lesson relies on nanoGPT code and Xiong et al. instead.
- Llama 2's FFN width derivation (11008) is not stated in the parts of the paper read.
- No source read for encoder-only (BERT) models; the lessons mention them as general knowledge.
