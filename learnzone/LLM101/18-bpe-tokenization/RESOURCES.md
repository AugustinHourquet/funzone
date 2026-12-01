# BPE Tokenization Resources

## Knowledge

- [Paper: Sennrich, Haddow & Birch, "Neural Machine Translation of Rare Words with Subword Units" (ACL 2016)](https://arxiv.org/abs/1508.07909)
  Original adaptation of BPE to subword segmentation. Read §3.2: algorithm, "vocabulary size is initial vocabulary plus number of merges", open-vocabulary argument. Use for: why subwords, the training loop.
- [Paper: Radford et al., "Language Models are Unsupervised Multitask Learners" (GPT-2, 2019), §2.2](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf)
  Why byte-level BPE (256 base vocabulary vs 130,000+ for code points), the "dog." problem and the no-merging-across-categories rule; §2.3 gives V = 50,257 and Table 2 gives d_model. Use for: byte-level motivation, regex rationale.
- [Code: Karpathy, minbpe](https://github.com/karpathy/minbpe)
  Minimal BasicTokenizer and RegexTokenizer (train/encode/decode, special tokens, GPT-2 and GPT-4 split patterns) plus a README. Read basic.py and regex.py. Use for: reference implementations.
- [Written lecture: Karpathy, "Let's build the GPT Tokenizer" (lecture.md in minbpe; video at youtube.com/watch?v=zduSFxRajkE)](https://github.com/karpathy/minbpe/blob/master/lecture.md)
  Lists the tokenization-caused quirks (arithmetic, whitespace, non-English, SolidGoldMagikarp). Outline only was read; the video itself was not watched. Use for: quirks, the "primary" long-form source.
- [Code: OpenAI tiktoken, openai_public.py](https://github.com/openai/tiktoken/blob/main/tiktoken_ext/openai_public.py)
  Authoritative split regexes, vocabulary sizes and special-token ids for gpt2, p50k, cl100k and o200k. README mentions the `_educational` module. Use for: real numbers.
- [Paper: Petrov et al., "Language Model Tokenizers Introduce Unfairness Between Languages" (NeurIPS 2023)](https://arxiv.org/abs/2305.15425)
  Same text can differ by up to 15× in token count across languages. Only the abstract/summary was read. Use for: non-English cost.
- [Post: "SolidGoldMagikarp (plus, prompt generation)" (LessWrong, 2023)](https://www.greaterwrong.com/posts/aPeJE8bSo6rAFoLqg/)
  Original glitch-token report. Mechanism taken from search summaries of its comments, not read in full. Use for: glitch tokens (treat the explanation as community-sourced).

## Wisdom (Communities)

- [r/LocalLLaMA](https://www.reddit.com/r/LocalLLaMA/)
  Practitioners who hit tokenizer and chat-template bugs daily. Use for: real-world tokenizer pitfalls.
- [Hugging Face Forums](https://discuss.huggingface.co/)
  Use for: questions about `tokenizers`/`transformers` behaviour.
- [r/MachineLearning](https://www.reddit.com/r/MachineLearning/)
  Use for: discussing tokenization papers.

## Gaps

- Not yet fetched: Hugging Face "Summary of the tokenizers" (compares BPE, WordPiece, Unigram); Karpathy video itself; a source on the quantitative effect of vocabulary size on model quality.
- No verified source yet for how GPT-2 ties embedding and output matrices.
