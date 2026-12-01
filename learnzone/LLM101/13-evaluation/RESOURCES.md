# Evaluation Resources

## Knowledge

- [Docs: Hugging Face Transformers, "Perplexity of fixed-length models"](https://huggingface.co/docs/transformers/perplexity)
  Perplexity as exp of average negative log-likelihood; explicit warning that tokenization affects it; sliding-window vs chunked evaluation (19.44 vs 16.44 on GPT-2 large / WikiText-2). Use for: perplexity definition and pitfalls.
- [Paper: Hendrycks et al., "Measuring Massive Multitask Language Understanding" (2020)](https://arxiv.org/abs/2009.03300)
  MMLU: 57 tasks; answer chosen as the highest-probability letter among A-D. Use for: multiple-choice knowledge evals. Abstract and HTML skimmed; question counts in the HTML looked garbled, so none are quoted.
- [Paper: Cobbe et al., "Training Verifiers to Solve Math Word Problems" (2021)](https://arxiv.org/abs/2110.14168)
  GSM8K, 8.5K grade-school math problems. Use for: math benchmark.
- [Paper: Chen et al., "Evaluating Large Language Models Trained on Code" (2021)](https://arxiv.org/abs/2107.03374)
  HumanEval (164 problems), pass@k, the unbiased estimator and its stable numpy form, n = 200 samples. Formula text in the HTML was garbled, so the formula was taken from the paper's description plus the standard binomial form and verified numerically. Use for: code evals.
- [Docs: EleutherAI lm-evaluation-harness (README and task guide)](https://github.com/EleutherAI/lm-evaluation-harness)
  Task types loglikelihood, multiple_choice, loglikelihood_rolling, generate_until; num_fewshot; acc / acc_norm; models without logprobs run generate_until only. Does not explain scoring internals. Use for: how benchmarks are actually run.
- [Paper: Sclar et al., "Quantifying Language Models' Sensitivity to Spurious Features in Prompt Design" (2023)](https://arxiv.org/abs/2310.11324)
  Formatting changes in few-shot prompts move accuracy by up to 76 points. Use for: few-shot / prompt sensitivity.
- [Paper: Zhang et al., "A Careful Examination of LLM Performance on Grade School Arithmetic" (GSM1k, 2024)](https://arxiv.org/abs/2405.00332)
  Fresh matched benchmark; some models drop up to 8%; evidence of partial memorisation. Use for: contamination.
- [Paper: Chiang et al., "Chatbot Arena" (2024)](https://arxiv.org/abs/2403.04132)
  Over 240K votes; Bradley-Terry fitted by reweighted MLE; sandwich confidence intervals; rank from intervals; switched from Elo. Use for: preference ratings.
- [Wikipedia: Elo rating system](https://en.wikipedia.org/wiki/Elo_rating_system)
  Expected-score and update formulas; 200 points = 76%. Use for: Elo arithmetic.
- [Paper: Zheng et al., "Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena" (2023)](https://arxiv.org/abs/2306.05685)
  Position, verbosity, self-enhancement biases with numbers; swap-positions, CoT, reference-guided mitigations; >80% agreement with humans. Use for: judge biases.
- [Blog: Hamel Husain, "Your AI Product Needs Evals"](https://hamel.dev/blog/posts/evals/) and ["A Field Guide to Rapidly Improving AI Products"](https://hamel.dev/blog/posts/field-guide/)
  Practitioner method: look at data, error analysis, binary pass/fail judges audited against human labels. Use for: building task-specific evals.
- [Paper: "Adding Error Bars to Evals" (2024)](https://arxiv.org/abs/2411.00640)
  SE = sqrt(p(1-p)/n), 95% CI = 1.96 SE, paired differences, clustered SEs. Only the abstract and HTML summary were read; read the full paper before quoting beyond the formulas.

## Wisdom (Communities)

- [r/LocalLLaMA](https://www.reddit.com/r/LocalLLaMA/)
  Practitioners compare benchmarks against real use and call out contamination. Use for: sanity-checking leaderboard claims.
- [r/MachineLearning](https://www.reddit.com/r/MachineLearning/)
  Moderated, research-leaning. Use for: discussing eval papers and methodology.
- [EleutherAI Discord](https://discord.gg/eleutherai)
  Home of lm-evaluation-harness. Use for: harness questions. (Link not fetched; verify.)

## Gaps

- No fetched source on benchmark saturation beyond the MMLU abstract; the lesson defines it without a citation.
- Elo online-update details came from Wikipedia, not a primary paper; Arena's paper does not give an Elo formula.
- Perplexity per word / bits per character: only the HF doc links the idea. A primary source for bits-per-character is missing.
- No curated source of real interview questions about evals.
