# Shipping AI agents to production: Resources

Every entry below was opened and checked on 2026-11-12 by a source verifier (title, author, date read from the page). Per-entry verification notes, corrections to the seed list and rejected links are in `.work/sources/<cluster>.md`. This field moves fast: re-check dates before quoting a number.

## Knowledge

### Harness, workflows, context (lessons 1, 4, 5)

- [Article: "Building effective agents" by Erik S. and Barry Zhang (Anthropic, 19 Dec 2024)](https://www.anthropic.com/engineering/building-effective-agents)
  Defines workflows (LLMs and tools on predefined code paths) versus agents (LLMs directing their own process and tool use); catalogues prompt chaining, routing, parallelization, orchestrator-workers, evaluator-optimizer; argues for the simplest solution that works. Use for: lesson 1 (core definitions and patterns), lesson 5 (tool design appendix).

- [Article: "Effective context engineering for AI agents" by Prithvi Rajasekaran, Ethan Dixon, Carly Ryan, Jeremy Hadfield (Anthropic Applied AI, 29 Sep 2025)](https://www.anthropic.com/engineering/effective-context-engineering-for-ai-agents)
  Context as a finite resource; system prompts, efficient tools, just-in-time retrieval, and long-horizon techniques (compaction, structured note-taking, sub-agent architectures). Use for: lesson 4 (context engineering), lesson 5 (subagents as context isolation).

- [Article: "Effective harnesses for long-running agents" by Justin Young (Anthropic, 26 Nov 2025)](https://www.anthropic.com/engineering/effective-harnesses-for-long-running-agents)
  Two-part harness for work spanning many context windows: an initializer agent (feature list, progress notes, init script) and a coding agent that makes incremental progress and leaves clean state for the next session. Use for: lesson 4 (harness anatomy, state across sessions).

- [Article: "Harness design for long-running application development" by Prithvi Rajasekaran (Anthropic Labs, 24 Mar 2026)](https://www.anthropic.com/engineering/harness-design-long-running-apps)
  Generator-evaluator, then planner-generator-evaluator harness for multi-hour autonomous coding; context resets; separating evaluation from generation; removing components as models improve. Contains the quote: "every component in a harness encodes an assumption about what the model can't do on its own." Use for: lesson 4 (harness components as assumptions about model limits), lesson 1 (evaluator-optimizer in practice).

- [Article: "Scaling Managed Agents: Decoupling the brain from the hands" by Lance Martin, Gabe Cemaj, Michael Cohen (Anthropic, 8 Apr 2026)](https://www.anthropic.com/engineering/managed-agents)
  Splits an agent into session (durable event log), harness (loop that calls the model and routes tool calls) and sandbox (where code runs), each swappable; why the single-container design was abandoned; credentials kept out of the sandbox; time-to-first-token gains. Use for: lesson 4 (harness anatomy), lesson 5 (sandboxes).

- [Article: "Writing effective tools for agents — with agents" by Ken Aizawa (Anthropic, 11 Sep 2025)](https://www.anthropic.com/engineering/writing-tools-for-agents)
  Prototype tools, evaluate them with agent-run tasks, refine with an agent; principles: which tools to build, namespacing, returning useful context, limiting token use, clear descriptions. Use for: lesson 5 (tool design).

- [Article: "Code execution with MCP: Building more efficient agents" by Adam Jones and Conor Kelly (Anthropic, 4 Nov 2025)](https://www.anthropic.com/engineering/code-execution-with-mcp)
  Loading many MCP tool definitions and routing intermediate results through context is slow and costly; presents MCP servers as code APIs called from an execution environment to cut tokens, keep sensitive data out of the model, and persist state. Use for: lesson 5 (MCP, sandboxes), lesson 4 (context cost of tools).

- [Article: "How we built our multi-agent research system" by Jeremy Hadfield, Barry Zhang, Kenneth Lien, Florian Scholz, Jeremy Fox, Daniel Ford (Anthropic, 13 Jun 2025)](https://www.anthropic.com/engineering/multi-agent-research-system)
  Lead agent plans and spawns parallel search subagents; architecture, prompting, evaluation, production reliability, and the higher token cost that restricts the pattern to high-value tasks. Use for: lesson 5 (subagents), lesson 1 (orchestrator-workers in production).

- [Article: "The Anatomy of an Agent Harness" by Vivek Trivedy (LangChain, 10 Mar 2026)](https://www.langchain.com/blog/the-anatomy-of-an-agent-harness)
  States "TLDR: Agent = Model + Harness."; harness is all code, configuration and execution logic that is not the model: system prompts, tools and skills, bundled infrastructure (filesystem, sandbox, browser), orchestration (subagent spawning, model routing), hooks and middleware (compaction, lint checks). Use for: lesson 4 (definition and component list).

- [Article: "Agent Harness Engineering" by Addy Osmani (addyosmani.com, 19 Apr 2026)](https://addyosmani.com/blog/agent-harness-engineering/)
  Argues coding-agent performance depends heavily on the harness (prompts, tools, context management, hooks, feedback loops); turning each observed mistake into a durable rule or config change; survey of emerging patterns and terminology. Use for: lesson 4 (practitioner view, vocabulary).

- [Repo: "12-Factor Agents - Principles for building reliable LLM applications" by Dex (HumanLayer)](https://github.com/humanlayer/12-factor-agents)
  Twelve principles: natural language to tool calls; own your prompts; own your context window; tools are just structured outputs; unify execution and business state; launch/pause/resume; contact humans with tool calls; own your control flow; compact errors into context; small focused agents; trigger from anywhere; stateless reducer. Use for: lesson 1 (owning control flow, workflows vs agents), lesson 4 (context window ownership), lesson 5 (tools as structured outputs).

- [Spec: Model Context Protocol Specification, revision 2026-07-28 (modelcontextprotocol.io)](https://modelcontextprotocol.io/specification/2026-07-28)
  Normative protocol: JSON-RPC 2.0 between hosts, clients and servers; server features (resources, prompts, tools); client feature (elicitation); stateless self-contained requests with per-request capability negotiation; opt-in extensions (Tasks, Skills over MCP, MCP Apps); security principles (user consent, tool descriptions untrusted). Use for: lesson 5 (MCP).

### Evaluation (lessons 7, 8, 9)

- [Article: "AI Evals: Everything You Need to Know" (the AI Evals FAQ) by Hamel Husain & Shreya Shankar (hamel.dev, page dated 2026-09-18, last modified 2026-09-21)](https://hamel.dev/blog/posts/evals-faq/)
  Long FAQ: traces, minimum viable eval setup, open and axial coding to build a failure taxonomy, binary pass/fail over Likert scales, judge validation with train/dev/test splits and TPR/TNR against human labels, single domain expert as quality owner, guardrails vs evaluators, two-phase agent evaluation (end-to-end success, then step-level diagnostics and transition failure matrices), CI evals (small curated sets of 100+ examples, deterministic assertions preferred) vs production monitoring (sampled live traces, reference-free judges, confidence intervals). Use for: lessons 7, 8 and 9; the backbone source of the cluster.

- [Article: "Advanced evals: How to find (and fix) hidden AI failures in your product" by Hamel Husain & Shreya Shankar (Lenny's Newsletter, 2026-09-22)](https://lennysnewsletter.com/p/advanced-evals-how-to-find-and-fix)
  Subtitle "Why you should never skip error discovery". Three-step workflow: collect traces (or synthetic ones), review and annotate about 100 diverse traces (with a coding agent assisting), turn annotations into prioritised failure modes. States that the authors renamed "error analysis" to "error discovery", and that agents catch obvious failures but miss those needing product judgment. Use for: lesson 7 (current vocabulary and workflow).

- [Book: _Evals for AI Engineers: Systematically Measuring and Improving AI Applications_ by Shreya Shankar & Hamel Husain (O'Reilly Media, 2026)](https://books.google.com/books/about/Evals_for_AI_Engineers.html?id=J0Tx0QEACAAJ)
  225 pages, paperback ISBN 9798341660724. Covers error analysis, synthetic data generation, LLM-as-a-judge, production monitoring, cost optimisation, data flywheels; drawn from consulting on 35+ AI products. Use for: lessons 7, 8 and 9 as the book-length reference, once a copy is in hand.

- [Article: "A Field Guide to Rapidly Improving AI Products" by Hamel Husain (hamel.dev, 2025-03-24)](https://hamel.dev/blog/posts/field-guide/)
  Six practices: error analysis as the highest-return activity, a custom data viewer, domain experts writing prompts, synthetic data to bootstrap, trust in evals through binary judgments with critiques, experiment-based roadmaps. Use for: lesson 7 (why error analysis comes first, data viewers) and lesson 8 (binary plus critique).

- [Article: "Using LLM-as-a-Judge For Evaluation: A Complete Guide" by Hamel Husain (hamel.dev, 2024-10-29, last modified 2026-09-01)](https://hamel.dev/blog/posts/llm-judge/)
  "Critique Shadowing": one principal domain expert gives binary pass/fail plus written critiques, which become few-shot examples for the judge prompt; iterate until judge and expert agree; measure with TPR/TNR, not raw agreement; argues against uncalibrated 1 to 5 scales. Use for: lesson 8.

- [Paper: "Who Validates the Validators? Aligning LLM-Assisted Evaluation of LLM Outputs with Human Preferences" by Shankar, Zamfirescu-Pereira, Hartmann, Parameswaran & Arawjo (arXiv 2404.12272, submitted 2024-04-18; UIST 2024)](https://arxiv.org/abs/2404.12272)
  Introduces EvalGen, a tool to align LLM-generated evaluators with human grades, and the finding that criteria and grading shape each other (criteria drift). Use for: lesson 8 (why judges must be validated against human labels, and why criteria cannot be fully fixed before looking at outputs).

- [Article: "Demystifying evals for AI agents" by Mikaela Grace, Jeremy Hadfield, Rodrigo Olivares & Jiri De Jonghe (Anthropic Engineering, 2026-01-09)](https://www.anthropic.com/engineering/demystifying-evals-for-ai-agents)
  Vocabulary (task, trial, grader, transcript, outcome, suite); evaluation harness vs agent harness (an "agent" eval scores harness plus model); code-based, model-based and human graders; capability evals vs regression evals; pass@k and pass^k for non-determinism; start with 20 to 50 tasks from real failures; isolate trials; read transcripts; watch for saturation; how evals sit beside production monitoring, A/B tests and human review. Use for: lesson 9 (primary), lesson 8 (grader types).

- [Book: _AI Engineering_ by Chip Huyen (O'Reilly, 2025)](https://github.com/chiphuyen/aie-book)
  Chapter 3 "Evaluation Methodology" and chapter 4 "Evaluate AI Systems" for evaluation; chapter 9 "Inference Optimization" and chapter 10 "AI Engineering Architecture and User Feedback" for serving. Use for: lessons 8 and 9 as a textbook cross-check; chapter 9 for the serving lessons.

- [Article: "What We've Learned From A Year of Building with LLMs" by Eugene Yan, Bryan Bischof, Charles Frye, Hamel Husain, Jason Liu & Shreya Shankar (applied-llms.org, 2024-06-08)](https://applied-llms.org)
  Evaluation section: assertion-based unit tests from real samples, LLM-as-judge limits and bias controls (pairwise comparison, swapped order, ties allowed), the "intern test", Goodhart's law, binary and pairwise annotation over Likert, reference-free evals as guardrails. Use for: lesson 8 (judge pitfalls) and lesson 9 (unit-test style evals run on every pipeline change).

### Benchmarks (lesson 10)

#### SWE-bench

- [Paper: "SWE-bench: Can Language Models Resolve Real-World GitHub Issues?" by Jimenez, Yang, Wettig, Yao, Pei, Press, Narasimhan (ICLR 2024; arXiv v1 2023-10-10, v3 2024-11-11)](https://arxiv.org/abs/2310.06770)
  The original benchmark: resolve real GitHub issues, graded by the repository's tests. Use for: lesson 10 (what the benchmark actually measures before reading any score).

- [Leaderboard: "SWE-bench Leaderboards" by the SWE-bench team (swebench.com, no date shown)](https://www.swebench.com)
  Official leaderboards for Verified, Multimodal, Multilingual, Lite and Full, with a "Bash Only" filter that holds the scaffold constant. Use for: lesson 10 (same model, different scaffold, different score).

- [Review: "SWE-bench Verified (Benchmark Review)" by Epoch AI (reviewed 2026-09-03)](https://epoch.ai/benchmarks/swe-bench-verified/review)
  Verdict "Flawed". Reports OpenAI's audit: 27.6% of tasks were audited and 59.4% of those had tests rejecting correct solutions, which implies at least 16.4% of all tasks are broken. Also covers contamination (static, public tasks and solutions), a reward hack reaching a perfect score, and scaffold dependence. The review is partial: Epoch stopped once the error threshold was passed. Use for: lesson 10 (contamination, broken graders, construct validity).

- [Paper: "SWE-Bench Pro: Can AI Agents Solve Long-Horizon Software Engineering Tasks?" by Deng, Da, Pan, He, Ide et al., 22 authors (Scale AI; arXiv v1 2025-09-21, v2 2025-11-14)](https://arxiv.org/abs/2509.16941)
  1,865 problems from 41 repositories, split into public, held-out and commercial sets as a contamination defence. Use for: lesson 10 (how a benchmark is designed against contamination; the successor OpenAI recommends).

#### Terminal-Bench

- [Paper: "Terminal-Bench: Benchmarking Agents on Hard, Realistic Tasks in Command Line Interfaces" by Merrill, Shaw, Carlini, Li, Raj et al., 85 authors, last authors Dimakis, Konwinski, Schmidt (arXiv, 2026-01-17)](https://arxiv.org/abs/2601.11868)
  Presents Terminal-Bench 2.0: 89 command-line tasks, each with its own environment, human reference solution and verification tests; frontier agents scored under 65% at publication. Use for: lesson 10 (anatomy of an agentic benchmark task).

- [Leaderboard: "Terminal-Bench" by Stanford, Harbor and the Laude Institute (tbench.ai, no date shown)](https://tbench.ai)
  Live leaderboard with separate Model and Agent columns, resolution rate with 95% confidence intervals, cost and tokens. Use for: lesson 10 (scores belong to a model plus agent pair; reading confidence intervals).

- [Blog: "Quantifying infrastructure noise in agentic coding evals" by Gian Segato (Anthropic Engineering, 2026-02-05)](https://www.anthropic.com/engineering/infrastructure-noise)
  On Terminal-Bench 2.0, resource configuration alone moved scores by 6 percentage points (p < 0.01) between strict and uncapped setups; infra error rate fell from 5.8% to 0.5%. Recommends treating resources as a controlled variable and being sceptical of leaderboard gaps under 3 points. Use for: lesson 10 (harness and infrastructure caveats).

#### τ-bench family (Sierra)

- [Paper: "τ-bench: A Benchmark for Tool-Agent-User Interaction in Real-World Domains" by Yao, Shinn, Razavi, Narasimhan (Sierra; arXiv, 2024-06-17)](https://arxiv.org/abs/2406.12045)
  Simulated user talks to an agent with domain tools and a policy; introduces the pass^k reliability metric and shows inconsistency across repeated trials. Use for: lesson 10 (reliability versus single-run accuracy).

- [Paper: "τ²-Bench: Evaluating Conversational Agents in a Dual-Control Environment" by Barres, Dong, Ray, Si, Narasimhan (Sierra; arXiv, 2025-06-09)](https://arxiv.org/abs/2506.07982)
  Adds a telecom domain where the user also acts on the shared system; performance drops from no-user to dual-control settings. Use for: lesson 10 (a benchmark's setup assumptions change the score).

- [Leaderboard: "τ-bench" by Sierra (taubench.com, tracks dated June 2024 to March 2026)](https://taubench.com)
  Current home of the family: original τ-bench, τ²-bench, τ³-Banking and τ³-Voice (March 2026), plus a February 2026 task audit and fixes for Airline and Retail. Leaderboards report Pass^1. Code: https://github.com/sierra-research/tau2-bench (MIT, changelog v1.0.1 dated 2026-07-15). Use for: lesson 10 (benchmarks get audited and revised; check which version a score refers to).

#### METR time horizons

- [Paper: "Measuring AI Ability to Complete Long Software Tasks" by Kwa, West, Becker, Deng, Garcia et al., 26 authors, last authors Barnes, Chan (METR; arXiv v1 2025-03-18, v4 2026-07-10)](https://arxiv.org/abs/2503.14499)
  Defines the 50% task-completion time horizon: the human time for tasks a model completes half the time. Reports a doubling of about seven months since 2019. Use for: lesson 10 (a metric expressed in human task time, and what "50%" hides).

- [Dashboard: "Task-Completion Time Horizons of Frontier AI Models" by METR (last updated 2026-09-08)](https://metr.org/time-horizons/)
  Time Horizon 1.1 results with stated caveats: measurements above 16 hours are unreliable with the current task suite, tasks are mostly software, ML and cybersecurity, human baselines likely overestimate professional time. Use for: lesson 10 (reading a metric's own caveats).

#### GAIA

- [Paper: "GAIA: a benchmark for General AI Assistants" by Mialon, Fourrier, Swift, Wolf, LeCun, Scialom (arXiv, 2023-11-21)](https://arxiv.org/abs/2311.12983)
  Questions that are easy for people but need reasoning, browsing and tool use; at publication humans scored 92% against 15% for GPT-4 with plugins. Use for: lesson 10 (general-assistant benchmarks; how fast a 2023 baseline dates).

#### BFCL

- [Paper: "The Berkeley Function Calling Leaderboard (BFCL): From Tool Use to Agentic Evaluation of Large Language Models" by Patil, Mao, Yan, Ji, Suresh, Stoica, Gonzalez (ICML 2025, PMLR 267, pp. 48371-48392)](https://proceedings.mlr.press/v267/patil25a.html)
  Function-calling benchmark with AST-based checking across call patterns and languages; models handle single calls well but struggle with state tracking and multi-step tasks. Use for: lesson 10 (tool-calling accuracy as a model-selection signal).

- [Leaderboard: "Berkeley Function Calling Leaderboard (BFCL) V4" by UC Berkeley, Gorilla project (last updated 2026-04-12)](https://gorilla.cs.berkeley.edu/leaderboard.html)
  Overall accuracy as an unweighted average of sub-categories, plus cost in USD and latency per model. Use for: lesson 10 (reading accuracy next to cost and latency).

#### Artificial Analysis

- [Methodology: "Intelligence Benchmarking" by Artificial Analysis (Intelligence Index v5.0.1, November 2026)](https://artificialanalysis.ai/methodology/intelligence-benchmarking)
  Composite of 9 evaluations in four 25% categories (Knowledge Work, Coding, Science, General), run by Artificial Analysis with its own harness and dataset copies. The version history shows the constituents changed in 4.0, 4.1, 4.2, 4.3 and 5.0 within 2026. Use for: lesson 10 (what a composite index contains; scores are not comparable across index versions).

### Hallucination and RAG (lessons 6, 11)

#### Hallucination

- [Paper: "Why Language Models Hallucinate" by Adam Tauman Kalai, Ofir Nachum, Santosh S. Vempala, Edwin Zhang (OpenAI / Georgia Tech, arXiv 2509.04664, v1 4 Sep 2025)](https://arxiv.org/abs/2509.04664)
  Argues hallucinations arise from statistical pressures akin to binary-classification errors, and persist because training and evaluation reward confident guessing over admitting uncertainty; recommends changing how existing leaderboard benchmarks are scored rather than adding new hallucination tests. Use for: lesson 11 (why accuracy-only scoring rewards guessing; the case for abstention-aware scoring).

- [Paper: "SelfCheckGPT: Zero-Resource Black-Box Hallucination Detection for Generative Large Language Models" by Potsawee Manakul, Adian Liusie, Mark J. F. Gales (EMNLP 2023; arXiv 2303.08896, v1 15 Mar 2023, v3 11 Oct 2023)](https://arxiv.org/abs/2303.08896)
  Detects likely hallucinations by sampling several responses from the same model and flagging statements that are inconsistent across samples; needs neither model internals nor an external knowledge base. Use for: lesson 11 (sampling-based consistency checks as a detection signal when no reference corpus exists).

- [Paper: "Chain-of-Verification Reduces Hallucination in Large Language Models" by Shehzaad Dhuliawala, Mojtaba Komeili, Jing Xu, Roberta Raileanu, Xian Li, Asli Celikyilmaz, Jason Weston (arXiv 2309.11495, v1 20 Sep 2023, v2 25 Sep 2023)](https://arxiv.org/abs/2309.11495)
  The model drafts an answer, plans verification questions, answers them independently of the draft, then writes a revised answer. Use for: lesson 11 (self-verification as a mitigation pattern, and its latency and cost trade-off).

- [Paper: "FActScore: Fine-grained Atomic Evaluation of Factual Precision in Long Form Text Generation" by Sewon Min, Kalpesh Krishna, Xinxi Lyu, Mike Lewis, Wen-tau Yih, Pang Wei Koh, Mohit Iyyer, Luke Zettlemoyer, Hannaneh Hajishirzi (EMNLP 2023; arXiv 2305.14251, v1 23 May 2023, v2 11 Oct 2023)](https://arxiv.org/abs/2305.14251)
  Splits long-form output into atomic facts and scores the share supported by a reference source; includes an automated estimator of the human-annotated score. Use for: lesson 11 (claim-level factual precision as a metric; decomposition before judging).

#### RAG

- [Paper: "Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks" by Patrick Lewis, Ethan Perez, Aleksandra Piktus, Fabio Petroni, Vladimir Karpukhin, Naman Goyal, Heinrich Küttler, Mike Lewis, Wen-tau Yih, Tim Rocktäschel, Sebastian Riedel, Douwe Kiela (NeurIPS 2020; arXiv 2005.11401, v1 22 May 2020, v4 12 Apr 2021)](https://arxiv.org/abs/2005.11401)
  The original RAG paper: a pretrained seq2seq model combined with a dense retrieval index over Wikipedia. Use for: lesson 6 (origin and definition of RAG, parametric vs non-parametric memory).

- [Paper: "Seven Failure Points When Engineering a Retrieval Augmented Generation System" by Scott Barnett, Stefanus Kurniawan, Srikanth Thudumu, Zach Brannelly, Mohamed Abdelrazek (arXiv 2401.05856, v1 11 Jan 2024)](https://arxiv.org/abs/2401.05856)
  Experience report from three case studies (research, education, biomedical) naming seven places a RAG system breaks; concludes that validation is only feasible in operation and robustness evolves rather than being designed in up front. Use for: lesson 6 (failure taxonomy for production RAG, basis for error analysis).

- [Article: "Introducing Contextual Retrieval", research and writing by Daniel Ford (Anthropic Engineering, 19 Sep 2024)](https://www.anthropic.com/news/contextual-retrieval)
  Prepends a short chunk-specific context to each chunk before embedding and BM25 indexing. Reported top-20-chunk retrieval failure rate: 5.7% baseline, 3.7% with contextual embeddings (35% reduction), 2.9% with contextual embeddings plus contextual BM25 (49%), 1.9% with reranking added (67%). Use for: lesson 6 (chunking, hybrid search, reranking, and how to report a retrieval metric).

- [Paper: "Lost in the Middle: How Language Models Use Long Contexts" by Nelson F. Liu, Kevin Lin, John Hewitt, Ashwin Paranjape, Michele Bevilacqua, Fabio Petroni, Percy Liang (TACL 2023; arXiv 2307.03172, v1 6 Jul 2023, v3 20 Nov 2023)](https://arxiv.org/abs/2307.03172)
  Models use relevant information best when it sits at the start or end of a long context and worst when it sits in the middle. Use for: lesson 6 (ordering of retrieved chunks, why more context is not always better).

- [Paper: "Ragas: Automated Evaluation of Retrieval Augmented Generation" by Shahul Es, Jithin James, Luis Espinosa-Anke, Steven Schockaert (arXiv 2309.15217, v1 26 Sep 2023, v2 28 Apr 2025)](https://arxiv.org/abs/2309.15217)
  Reference-free evaluation framework that scores a RAG pipeline on retrieval quality, faithfulness and generation quality without human-annotated ground truth. Use for: lessons 6 and 11 (faithfulness and context-relevance metrics; a starting point that still needs validating against human labels).

- [Paper: "From Local to Global: A Graph RAG Approach to Query-Focused Summarization" by Darren Edge, Ha Trinh, Newman Cheng, Joshua Bradley, Alex Chao, Apurva Mody, Steven Truitt, Dasha Metropolitansky, Robert Osazuwa Ness, Jonathan Larson (Microsoft, arXiv 2404.16130, v1 24 Apr 2024, v2 19 Feb 2025)](https://arxiv.org/abs/2404.16130)
  Builds an LLM-derived entity knowledge graph with precomputed community summaries to answer corpus-wide ("global") questions that plain vector RAG handles poorly. Use for: lesson 6 (when vector RAG is the wrong tool; indexing cost versus query-time benefit).

### Monitoring, auditability, governance (lessons 12, 13)

- [Spec: "Semantic Conventions for Generative AI" (docs/gen-ai) by OpenTelemetry (GitHub repo `open-telemetry/semantic-conventions-genai`, main branch, no tagged release, opened 2026-11-12)](https://github.com/open-telemetry/semantic-conventions-genai/blob/main/docs/gen-ai/README.md)
  Standard span, metric and event names for LLM calls, tool execution, retrieval, agent invocation, plus provider pages (Anthropic, OpenAI, Bedrock, Azure) and MCP/A2A. Use for: lesson 12 (what to put in a trace; vendor-neutral attribute names).
  - Location: the seeded URL https://opentelemetry.io/docs/specs/semconv/gen-ai/ is now a stub titled "Moved: Generative AI semantic conventions". Wording: "GenAI semantic conventions have moved to the OpenTelemetry GenAI semantic conventions repository" and "This page has moved and is no longer maintained in this repository." The sub-pages `/gen-ai-spans/` and `/gen-ai-agent-spans/` show the same stub. Cite the GitHub repo, not opentelemetry.io.
  - Status: `docs/gen-ai/README.md` and `docs/gen-ai/gen-ai-spans.md` both carry "**Status**: Development". Most attributes are marked Development; only shared ones such as `error.type`, `server.address`, `server.port` are Stable. Not stable: teach it as a moving target.
  - Releases: the repo's Releases section is empty and the README "Schema URL" section says "TODO". There is no version to pin.
  - Not confirmed on the primary source: the date of the move and the "v1.42.0 / 12 June 2026" detail (third-party blogs only); the latest commit date (not visible). Do not state these as fact.
  - Model spans doc: https://github.com/open-telemetry/semantic-conventions-genai/blob/main/docs/gen-ai/gen-ai-spans.md

- [Docs: "Observability overview" by Langfuse (langfuse.com docs, undated, opened 2026-11-12)](https://langfuse.com/docs/observability/overview)
  Tracing concepts (trace = prompt, response, tokens, latency, tool and retrieval steps), cost tracking, scores, LLM-as-a-judge, datasets. Use for: lesson 12 (hands-on tracing and online evals).

- [Docs: "What is Arize Phoenix?" by Arize AI (arize.com/docs/phoenix, undated, opened 2026-11-12)](https://arize.com/docs/phoenix)
  Tracing over OTLP, OpenInference instrumentation, evaluators (LLM, code, human), datasets and experiments. Use for: lesson 12 (second tracing tool to compare with Langfuse).

- [Law: "Regulation (EU) 2024/1689 (Artificial Intelligence Act)" by European Parliament and Council (EUR-Lex, adopted 13 June 2024, OJ 12 July 2024; consolidated version 27 July 2026)](https://eur-lex.europa.eu/eli/reg/2024/1689/oj)
  The base text: risk tiers, high-risk requirements (logging, human oversight, technical documentation), transparency duties, GPAI obligations. Use for: lesson 13 (which obligations drive audit logs and documentation).

- [Law: "Regulation (EU) 2026/1744 ... (Digital Omnibus on AI)" by European Parliament and Council (EUR-Lex, adopted 8 July 2026, OJ L 24 July 2026)](https://eur-lex.europa.eu/eli/reg/2026/1744/oj)
  Amends the AI Act: postpones high-risk application dates, adds Article 5 prohibitions, adds a transition for Article 50(2) marking. Use for: lesson 13 (current compliance calendar).
  Entry into force: Article 4, "shall enter into force on the third day following that of its publication in the Official Journal", published 24.7.2026, hence 27 July 2026 (matches the consolidation date and the "27 July 2026" used in amended Art. 113(d) and recital 18).
  Application dates of AI Act obligations as read in this act (amended Articles 111 and 113, recital 40):
  - 2 February 2025: Chapters I and II (general provisions, Article 5 prohibitions). Unchanged.
  - 2 August 2026: general date of application. Recital 40: "the general date of application is 2 August 2026".
  - 2 December 2026: new Article 5(1) points (ba) and (bb) and Article 5(1a), (1b): "which shall apply from 2 December 2026".
  - 2 December 2026: new Art. 111(4), providers of generative AI systems placed on the market before 2 August 2026 "shall take the necessary steps in order to comply with Article 50(2) by 2 December 2026".
  - 2 December 2027: Chapter III Sections 1 to 3 for high-risk systems under "Article 6(2) and Annex III" (was 2 August 2026).
  - 2 August 2028: Chapter III Sections 1 to 3 for high-risk systems under "Article 6(1) and Annex I" (was 2 August 2027).
  - 2 August 2030: Art. 111(2), high-risk systems intended for use by public authorities, comply "by 2 August 2030".
  - Other dates: 2 August 2027, at least one national AI regulatory sandbox per Member State (Art. 57(1)) and Commission guidelines on Arts. 8(2), 9(10), 17(3); 2 September 2027, guidance and template for the post-market monitoring plan (Art. 72(3)); 28 January 2028, notified bodies under Annex I legislation apply for designation (Art. 43(3)).
  - Not re-read on the primary page in this pass: the GPAI (Chapter V) date of 2 August 2025 and the governance and penalties dates in Art. 113(b). Check Article 113 of the consolidated text before quoting them. Which obligations the "general date" of 2 August 2026 still covers after the amendment (for example Article 50 transparency for new systems) should also be read in the consolidated Article 113 before a lesson states it.

- [Framework: "Artificial Intelligence Risk Management Framework (AI RMF 1.0)" by NIST (nist.gov, released 26 January 2023)](https://www.nist.gov/itl/ai-risk-management-framework)
  Voluntary framework built on four functions: Govern, Map, Measure, Manage. Use for: lesson 13 (structure for a governance checklist).

- [Framework: "Artificial Intelligence Risk Management Framework: Generative Artificial Intelligence Profile" (NIST AI 600-1) by Autio, Schwartz, Dunietz, Jain, Stanley, Tabassi, Hall, Roberts (NIST, 26 July 2024)](https://www.nist.gov/publications/artificial-intelligence-risk-management-framework-generative-artificial-intelligence)
  Companion to AI RMF 1.0 for generative AI: risk list and suggested actions mapped to the four functions. Use for: lesson 13 (generative-AI-specific risks and controls).

- [Standard: "ISO/IEC 42001:2023 Information technology - Artificial intelligence - Management system" by ISO/IEC JTC 1/SC 42 (edition 1.0, 18 December 2023)](https://webstore.iec.ch/en/publication/90574)
  Certifiable AI management system standard (policy, roles, risk assessment, lifecycle controls). Paywalled (CHF 225, 51 pages). Use for: lesson 13 (what an auditor asks for; name-check only, text is not free).

### Security (lessons 14, 15)

- [Standard: "OWASP Top 10 for Agentic Applications for 2026" by OWASP GenAI Security Project (OWASP Foundation, 9 Dec 2025)](https://genai.owasp.org/resource/owasp-top-10-for-agentic-applications-for-2026/)
  Risk taxonomy for autonomous agents, ASI01 to ASI10: Agent Goal Hijack, Tool Misuse, Identity & Privilege Abuse, Agentic Supply Chain Vulnerabilities, Unexpected Code Execution, Memory & Context Poisoning, Insecure Inter-Agent Communication, Cascading Failures, Human-Agent Trust Exploitation, Rogue Agents. Use for: lesson 14 as the threat-model checklist; lesson 15 for ASI09 (humans approving harmful actions, the limit of human-in-the-loop).

- [Article: "OWASP Top 10 for Agentic Applications – The Benchmark for Agentic Security in the Age of Autonomous AI" by John Sotiropoulos (OWASP GenAI Security Project, 9 Dec 2025)](https://genai.owasp.org/2025/12/09/owasp-top-10-for-agentic-applications-the-benchmark-for-agentic-security-in-the-age-of-autonomous-ai/)
  Launch post listing ASI01 to ASI10 in HTML, each paired with a real incident (EchoLeak, Amazon Q, GitHub MCP exploit, AutoGPT RCE, Gemini memory attack, Replit). One-line labels only, no mitigations. Use for: lesson 14, a readable index of the list and incident examples to threat-model against.

- [Standard: "OWASP GenAI LLM Top 10 2026" by OWASP GenAI Security Project (OWASP Foundation, 3 Aug 2026)](https://genai.owasp.org/resource/owasp-genai-llm-top-10-2026/)
  Current edition of the LLM application Top 10. Covers the model as a component of an application; agent risks (tools, memory) are delegated to the Agentic Top 10. Use for: lesson 14, application-level risks (prompt injection, sensitive information disclosure, excessive agency) and the boundary between the two OWASP lists.

- [News: "OWASP 2026 LLM Top 10: 'The model will be fooled'" by Zeljka Zorz (Help Net Security, 6 Aug 2026)](https://www.helpnetsecurity.com/2026/08/06/owasp-2026-llm-top-10-released/)
  Independent report of what changed in the 2026 edition: Prompt Injection stays first, Sensitive Information Disclosure second, Excessive Agency rises to third, Output Handling falls to tenth, System Prompt Leakage is renamed Hidden Context Exposure; ranking is now 75% community vote and 25% incident data (6,639 incidents). Use for: lesson 14, as the secondary source for 2026 changes until the PDF is read.

- [Standard: "LLM Top 10 for 2025" (OWASP Top 10 for LLM Applications 2025) by OWASP GenAI Security Project (OWASP Foundation)](https://genai.owasp.org/llm-top-10/)
  Previous edition, with one HTML page per risk: LLM01:2025 Prompt Injection, LLM02 Sensitive Information Disclosure, LLM03 Supply Chain, LLM04 Data and Model Poisoning, LLM05 Improper Output Handling, LLM06 Excessive Agency, LLM07 System Prompt Leakage, LLM08 Vector and Embedding Weaknesses, LLM09 Misinformation, LLM10 Unbounded Consumption. Use for: lesson 14, readable per-risk detail (prompt injection, excessive agency); label it as the 2025 edition, superseded by 2026.

- [Article: "The lethal trifecta for AI agents: private data, untrusted content, and external communication" by Simon Willison (simonwillison.net, 16 Jun 2025)](https://simonwillison.net/2025/Jun/16/the-lethal-trifecta/)
  An agent that combines access to private data, exposure to untrusted content and the ability to communicate externally can be made to exfiltrate data, because the model cannot reliably separate instructions from content; guardrail products are not a dependable fix. Use for: lesson 14, the core mental model for threat-modelling; lesson 15, why filtering guardrails are not sufficient.

- [Article: "Agents Rule of Two: A Practical Approach to AI Agent Security" by Meta (Meta AI blog, 31 Oct 2025)](https://ai.meta.com/blog/practical-ai-agent-security/)
  Within one session an agent should satisfy no more than two of: [A] processes untrustworthy inputs, [B] accesses sensitive systems or private data, [C] changes state or communicates externally. If all three are needed, the agent must not run autonomously and needs supervision such as human-in-the-loop approval. States its own limits: does not cover hallucination, mistakes or excessive privilege, and a user who blindly confirms defeats it. Use for: lesson 14, a design rule that turns the trifecta into a review check; lesson 15, when human approval is required.

- [Paper: "Defeating Prompt Injections by Design" (CaMeL) by Debenedetti, Shumailov, Fan, Hayes, Carlini, Fabian, Kern, Shi, Terzis, Tramèr (arXiv 2503.18813, v1 24 Mar 2025, v2 24 Jun 2025)](https://arxiv.org/abs/2503.18813)
  A system layer around the model: control flow and data flow are extracted from the trusted user query so untrusted retrieved data cannot alter the program, and capabilities enforce policies at tool-call time. Solves 77% of AgentDojo tasks with provable security against 84% for the undefended system. Use for: lesson 14, defence by architecture rather than by detection, and its utility cost.

### Serving, hosting, scaling, cost (lessons 16, 17, 18)

- [Paper: "Efficient Memory Management for Large Language Model Serving with PagedAttention" by Woosuk Kwon, Zhuohan Li, Siyuan Zhuang, Ying Sheng, Lianmin Zheng, Cody Hao Yu, Joseph E. Gonzalez, Hao Zhang, Ion Stoica (UC Berkeley, SOSP 2023; arXiv v1 12 Sep 2023)](https://arxiv.org/abs/2309.06180)
  The vLLM paper: OS-style paging for the KV cache, which cuts memory waste and raises batch throughput. Use for: lesson 16 (what a serving engine does), lesson 17 (why KV-cache memory bounds concurrency).

- [Docs: "Welcome to vLLM" by the vLLM project (originally Sky Computing Lab, UC Berkeley; now community maintained; page dated 6 Nov 2026 on the latest build)](https://docs.vllm.ai)
  Entry point to the vLLM docs: Quickstart, User Guide, Developer Guide, supported models. Stable docs live at https://docs.vllm.ai/en/stable/ (User Guide: https://docs.vllm.ai/en/stable/usage/). Use for: lesson 16 (self-hosted engine), lesson 17 (engine settings that drive capacity).

- [Paper: "SGLang: Efficient Execution of Structured Language Model Programs" by Lianmin Zheng, Liangsheng Yin, Zhiqiang Xie, Chuyue Sun, Jeff Huang, Cody Hao Yu, Shiyi Cao, Christos Kozyrakis, Ion Stoica, Joseph E. Gonzalez, Clark Barrett, Ying Sheng (arXiv v1 12 Dec 2023, v2 6 Jun 2024)](https://arxiv.org/abs/2312.07104)
  Introduces SGLang and its runtime, with KV-cache reuse across multi-call LLM programs (RadixAttention); reports up to 6.4x throughput over prior systems. Use for: lesson 18 (prefix reuse as the mechanism behind prompt caching), lesson 16 (alternative engine to vLLM).

- [Paper: "DistServe: Disaggregating Prefill and Decoding for Goodput-optimized Large Language Model Serving" by Yinmin Zhong, Shengyu Liu, Junda Chen, Jianbo Hu, Yibo Zhu, Xuanzhe Liu, Xin Jin, Hao Zhang (OSDI 2024; arXiv v1 18 Jan 2024, v3 6 Jun 2024)](https://arxiv.org/abs/2401.09670)
  Runs prefill and decode on separate GPUs to remove interference and size each phase against its own latency target (TTFT vs time per output token); defines goodput. Use for: lesson 17 (goodput and SLO-based capacity planning), lesson 16 (disaggregated topology).

- [Repo: "llm-d" by the llm-d project (CNCF Sandbox; founded by Red Hat, Google Cloud, IBM Research, CoreWeave, NVIDIA; Apache 2.0; v1.0 listed Oct 2026)](https://github.com/llm-d/llm-d)
  Kubernetes-native distributed inference stack: prefix-cache and load-aware routing, prefill/decode disaggregation, KV-cache indexing, on top of model servers such as vLLM and SGLang. Use for: lesson 16 (Kubernetes hosting topology), lesson 17 (routing and scaling).

- [Project page: "llm-d" by CNCF (accepted 12 Mar 2026)](https://www.cncf.io/projects/llm-d/)
  Primary source for status. Quote: "llm-d was accepted to CNCF on March 12, 2026 at the Sandbox maturity level." Use for: lesson 16 (project maturity when recommending a stack).

- [Blog: "Welcome llm-d to the CNCF: Evolving Kubernetes into SOTA AI infrastructure" by Carlos Costa (IBM Research), Clayton Coleman (Google), Rob Shaw (Red Hat) (CNCF, 24 Mar 2026)](https://www.cncf.io/blog/2026/03/24/welcome-llm-d-to-the-cncf-evolving-kubernetes-into-sota-ai-infrastructure/)
  Architecture overview: llm-d as an implementation of the Gateway API Inference Extension (Endpoint Picker, prefix-cache-aware routing), prefill/decode pods, LeaderWorkerSet, tiered KV-cache offload; sits between KServe and vLLM. Launched May 2025. Use for: lesson 16.

- [Paper: "RouteLLM: Learning to Route LLMs with Preference Data" by Isaac Ong, Amjad Almahairi, Vincent Wu, Wei-Lin Chiang, Tianhao Wu, Joseph E. Gonzalez, M Waleed Kadous, Ion Stoica (arXiv v1 26 Jun 2024, v4 23 Feb 2025)](https://arxiv.org/abs/2406.18665)
  Trains routers that choose between a strong and a weak model per query; abstract claims cost cut "over 2 times in certain cases" without quality loss, and transfer to unseen model pairs. Use for: lesson 18 (model routing as a cost lever).

- [Docs: "Prompt caching" by Mistral AI (Mistral Docs, no date shown; footer 2026)](https://docs.mistral.ai/studio/conversations/advanced/prompt-caching)
  Pricing rule as read on 2026-11-12: "Cached prompt tokens are billed at 10% of the standard input token price." Cache blocks are 64 tokens; "Prompts with fewer than 64 prompt tokens do not have cache hits." `prompt_cache_key` "increases the chance of a cache hit, but it doesn't guarantee one." Reported in `usage.prompt_tokens_details.cached_tokens`. Use for: lesson 18 (cost maths).

- [Docs: "Prompt caching" by Anthropic (Claude Platform docs, no date shown; examples reference API version 2026-10-21)](https://platform.claude.com/docs/en/build-with-claude/prompt-caching)
  Pricing rule as read on 2026-11-12: cache writes cost 1.25x base input (5-minute TTL) or 2x (1-hour TTL); cache reads cost 0.1x base input, with per-model exceptions (0.025x on Claude Fable/Mythos 5.1 and 5.2; 0.05x on Opus 5.5 and Sonnet 5.5). Default TTL 5 minutes, refreshed free on each hit. Up to 4 explicit breakpoints; automatic caching via one top-level `cache_control` field (not on Amazon Bedrock). Minimum cacheable length is 512 to 4,096 tokens depending on model. Use for: lesson 18 (cost maths, write premium vs read discount break-even).

- [Docs: "Prompt caching" by OpenAI (OpenAI API docs, no date shown)](https://developers.openai.com/api/docs/guides/prompt-caching)
  Pricing rule as read on 2026-11-12: caching is on by default; cached input tokens are "discounted up to 95%" (model dependent, no write premium stated). "The minimum cacheable prompt length is 1,024 tokens for GPT-5.6 and later." TTL on GPT-5.6+: default 30 minutes, 12 hours available via `prompt_cache_options.ttl`; earlier models have a `24h` extended retention option. Reported in `usage.input_tokens_details.cached_tokens`. Use for: lesson 18.

### Mistral-specific (role context; lessons 2, 3, 16, 18)

- [Announcement: "Introducing Mistral AI Studio." by Mistral AI (mistral.ai news, 24 Oct 2025)](https://mistral.ai/news/ai-studio)
  Product announcement defining the three pillars: Observability, Agent Runtime, AI Registry ("the system of record for every asset across the AI lifecycle"). It is a vendor announcement, so use it for vocabulary and product framing only, not as neutral evidence. Use for: role context, lessons on observability and agent runtime.

- [Docs: "Observability" (Mistral Docs, Studio section, undated)](https://docs.mistral.ai/studio/observability)
  Overview of traces (span trees with inputs, outputs, latency, token counts), offline evaluations (rule-based evaluators or LLM judges over datasets) and online evaluations (judges scoring live traffic). States traces are collected with OpenTelemetry and any OTel-instrumented app can send them; 30-day trace retention; Enterprise-tier Public Preview. Use for: monitoring and evaluation lessons, mapping the course's generic concepts to Studio.

- [Docs: "Agents & Conversations" (Mistral Docs, Studio > Agents, undated)](https://docs.mistral.ai/studio-api/agents/agents-api)
  The Agents API page: Agents, Conversations, Entries; built-in tools (`function`, `web_search`, `code_interpreter`, `image_generation`, `document_library`); `handoff_execution` server/client; `client.beta.agents` and `client.beta.conversations`. Use for: harness lessons, reading existing customer code.

- [Docs: "Managed Agents" (Mistral Docs, Studio > Agents, undated)](https://docs.mistral.ai/studio/agents/introduction)
  The current agent stack. Defines model, harness ("Runs the agent loop: calls the model, runs the tools the model picks, and records each step"), session and environment; three run modes (in-process, `agents serve` on your servers, `agents deploy` on Mistral). States "Managed Agents and the Agents SDK are in public preview." Use for: harness lessons, session/harness/sandbox split, deployment modes.

- [Docs: "Move from the Agents API" (Mistral Docs, undated)](https://docs.mistral.ai/studio/agents/getting-started/from-agents-api)
  Migration guide: "The Agents SDK replaces the Agents and Conversations API." Install shown as `mistralai-agents==1.1.0`. No deprecation date is given on this page. Use for: explaining the API-to-SDK transition to a customer.

- [Docs: "vLLM" (Mistral Docs, Inference > Deployment > Self-Deployment, undated)](https://docs.mistral.ai/models/deployment/local-deployment/vllm)
  Self-deployment with vLLM: Hugging Face token prerequisite, offline inference, OpenAI-compatible server mode, Docker; flags `--tokenizer_mode mistral`, `--load_format mistral`, `--config_format mistral`. Use for: serving lessons, self-hosted cost comparison.

- [Docs: "Deployment" (Mistral Docs, undated)](https://docs.mistral.ai/models/deployment)
  Parent page for cloud and self-hosted deployment. Hardware line, verbatim: "Supports configurations from single-GPU setups (RTX 4090) to multi-node clusters (4+ H100s for larger models)." Use for: serving lessons, sizing conversations.

- [Docs: "API pricing" (Mistral Docs, undated)](https://docs.mistral.ai/inference/pricing)
  The authoritative price list (USD shown; EUR toggle exists). See "Pricing notes" below. `https://mistral.ai/pricing/api/` 301-redirects here. Use for: cost maths in lessons 3 and 18.

- [Docs: "Models Overview" (Mistral Docs, undated)](https://docs.mistral.ai/models)
  Current and deprecated models with versions, licences, deprecation and retirement dates. Carries no prices (links to the pricing page). `https://docs.mistral.ai/getting-started/models/models_overview/` serves the same page. Use for: model selection, lessons 3 and 18.

- [Docs: "Batch Processing" (Mistral Docs, undated)](https://docs.mistral.ai/studio/batch-processing)
  Asynchronous inference at "a 50% discount"; "up to 1 million requests in a single batch"; inline batching under 10,000 requests. Use for: cost maths in lesson 18.

- [Job posting: "AI Deployment Strategist - USA" (Mistral AI, Solutions / Deployment Strategist team, published 10 Jul 2026)](https://jobs.ashbyhq.com/mistral.ai/22fee4f2-f6c9-4516-a0cd-92d6aeb21a52)
  Current posting; see "Role notes" for how it was read and the responsibilities. Use for: role context across the course.

### Discovery, PoV and ROI (lessons 2, 3; added by the lesson researchers, opened 2026-11-12)

All opened 2026-11-12.

- [Docs: "Define success criteria and build evaluations" (Anthropic, Claude platform docs, undated)](https://platform.claude.com/docs/en/test-and-evaluate/define-success)
  Specific / Measurable / Achievable / Relevant criteria; two bad-versus-good examples with numbers; list of common criteria (task fidelity, consistency, latency, price); eval design principles and code examples. Use for: lesson 2 (primary), lesson 8. Note: the fetch reported the page's own URL field as `.../test-and-evaluate/develop-tests`; both paths appear in search results under the same title. Only the first 100,000 characters were read (through the fifth example eval). No author or date on the page.

- [Guide: "Rules of Machine Learning: Best Practices for ML Engineering" by Martin Zinkevich (Google for Developers, undated on page)](https://developers.google.com/machine-learning/guides/rules-of-ml/)
  Rules #1 to #3 read: launch without ML first, design and implement metrics first, prefer ML over a complex heuristic once data exists. Use for: lesson 2 (baseline before model), lesson 1 (script as baseline). Classical-ML guidance, applied here by analogy.

- [Article: "It's Not You — It's Your Goals: Knowing When to Quit" by Annie Duke (Knowledge at Wharton, Nano Tools for Leaders, 30 May 2023)](https://knowledge.wharton.upenn.edu/article/its-not-you-its-your-goals-knowing-when-to-quit/)
  Set kill criteria when the goal is set; escalation of commitment; reevaluate at set times. Based on her book _Quit_ (not opened). Use for: lesson 2 (kill criterion). Does not contain the phrase "states and dates".

- [Sponsored article: "The crucial first step for designing a successful enterprise AI system" by Corentin Petit and Sarah Beldo (MIT Technology Review, 2 Feb 2026; "Provided by Mistral AI")](https://www.technologyreview.com/2026/02/02/1131822/the-crucial-first-step-for-designing-a-successful-enterprise-ai-system/)
  Mistral's four tests for a first use case (strategic, urgent, impactful, feasible), six poor use-case types, validation and building phases, about three months to production. Use for: lesson 2 and interview preparation, as Mistral's stated method. Vendor-produced, not editorial; gives no KPIs. Keep the "sponsored" label wherever it is cited.

Opened and not recommended:

- `https://mistral.ai/services` — marketing page ("Pinpoint the workflows where AI drives measurable business value, define success metrics"). Does not use the term "proof of value". Rejected as marketing; not cited.
- `https://docs.mistral.ai/guides/evaluation/` — now resolves to the Prompting page (`/inference/prompting`), which has no evaluation content. Not usable.
- First Round Review "Grit or Quit?" and other summaries of _Quit_ — seen in search results only, not opened, not cited.

All opened on 2026-11-12.

- [Guidance: "Guidance on the Impact Evaluation of AI Interventions" by the Evaluation Task Force (UK government, annex to HM Treasury's Magenta Book; authors not named; page shows "Updated 15 May 2026"; a PDF of the first edition is dated 5 Nov 2024 in its file name, not opened)](https://www.gov.uk/government/publications/the-magenta-book/guidance-on-the-impact-evaluation-of-ai-interventions-html). Baseline, counterfactual, scaling from pilot. Only the first 100,000 of about 134,000 characters were read.
- [Study: "Measuring the Impact of Early-2025 AI on Experienced Open-Source Developer Productivity" by Joel Becker, Nate Rush, Beth Barnes, David Rein (METR, 10 Jul 2025)](https://metr.org/blog/2025-07-10-early-2025-ai-experienced-os-dev-study/). Randomized trial; perceived vs measured time. The page itself says the results are out of date.
- [Update: "We are Changing our Developer Productivity Experiment Design" by Joel Becker, Nate Rush, Tom Cunningham, David Rein, Khalid Mahamud (METR, 24 Feb 2026)](https://metr.org/blog/2026-02-24-uplift-update/). Must be cited alongside the 2025 study.
- [Paper: "Generative AI at Work" by Erik Brynjolfsson, Danielle Li, Lindsey R. Raymond (NBER Working Paper 31161, April 2023, revised November 2023)](https://www.nber.org/papers/w31161). Abstract only was read.
- [Essay: "Building effective agents" by Erik S. and Barry Zhang (Anthropic, 19 Dec 2024)](https://www.anthropic.com/engineering/building-effective-agents). Probably already in the agents cluster; listed here because it was opened for this brief. Vendor engineering post; used for a design principle, not for ROI evidence.

Considered and not used

- Gartner press release, 29 Jul 2024, "Gartner Predicts 30% of Generative AI Projects Will Be Abandoned After Proof of Concept By End of 2025" (https://www.gartner.com/en/newsroom/press-releases/2024-07-29-gartner-predicts-30-percent-of-generative-ai-projects-will-be-abandoned-after-proof-of-concept-by-end-of-2025): HTTP 403 on two attempts. Not opened, not cited.
- RAND, "The Root Causes of Failure for Artificial Intelligence Projects and How They Can Succeed" by Ryseff, De Bruhl, Newberry, Aug 2024 (https://www.rand.org/pubs/research_reports/RRA2680-1.html): HTTP 403 on the page and the PDF. Not opened, not cited.
- McKinsey, "The state of AI in 2025: Agents, innovation, and transformation" (https://www.mckinsey.com/capabilities/quantumblack/our-insights/the-state-of-ai): timed out three times. Not opened, not cited.
- MIT NANDA, "The GenAI Divide: State of AI in Business 2025" (the "95% of pilots" figure): rejected. Not opened; search results show the method and sample are disputed. Do not use the 95% figure.

### Added by the lesson researchers (lessons 4–21, opened 2026-11-12/13)

Each entry was opened by the researcher of that lesson; details and caveats are in `.work/briefs/NN-*.md`.

#### From the lesson 4 brief

- [Report: "Context Rot: How Increasing Input Tokens Impacts LLM Performance" by Kelly Hong, Anton Troynikov, Jeff Huber (Chroma, 14 Jul 2025)](https://www.trychroma.com/research/context-rot). Opened 2026-11-12 (old URL `research.trychroma.com/context-rot` 301-redirects here). 18 LLMs; performance degrades with input length; distractors and haystack structure matter. Fills the `harness.md` gap "no independent empirical source" for context rot. Caveat: Chroma sells a retrieval database, so it has an interest in "retrieve, don't stuff"; the methodology is published, which makes it usable. Use for lesson 4, and lesson 6.
- [Docs: "Mistral Large 4" model page (Mistral Docs, release date shown 5 Nov 2026, status GA)](https://docs.mistral.ai/models/mistral-large-4-0). Opened 2026-11-12. Gives context length "1M" and prices; the Models Overview page does not give context windows. Use for lessons 4, 17, 18.

#### From the lesson 5 brief

Both opened 2026-11-12; both fill the "Sandboxes" gap in `harness.md`.

- [Article: "Beyond permission prompts: making Claude Code more secure and autonomous" by David Dworken and Oliver Weller-Davies (Anthropic, 20 Oct 2025)](https://www.anthropic.com/engineering/claude-code-sandboxing)
  Sandbox design for a coding agent: both filesystem and network isolation; domain-allowlist proxy outside the sandbox; credentials kept outside with a git proxy; 84% fewer permission prompts (internal usage). Browser title is "Making Claude Code safer with sandboxing". Use for: lesson 5 (sandboxes), lesson 14 (limiting injection damage), lesson 15 (approval vs sandbox).
- [Article: "How we contain Claude across products" by Max McGuinness, Mikaela Grace, Jiri De Jonghe, Jake Eaton, Abel Ribbink (Anthropic, 25 May 2026)](https://anthropic.com/engineering/how-we-contain-claude)
  Three containment patterns (ephemeral gVisor container, OS-level sandbox with network denied by default, local VM with credentials kept in the host keychain); environment as the hard boundary; approval fatigue (about 93% of prompts approved). Use for: lesson 5 (sandboxes), lesson 15 (limits of HITL), lesson 16 (isolation by hosting topology). Vendor post describing its own products: use for architecture, not as independent evidence.

Also opened and worth adding to the Mistral cluster:
- [Docs: "Function Calling" (Mistral Docs, Studio > Conversations, undated, read 2026-11-12)](https://docs.mistral.ai/studio/conversations/function-calling)
  Tool definition format, `tool_choice` (`auto`, `any`, `none`), `parallel_tool_calls`, the 5-step loop, list of supporting models (non-exhaustive). No legacy warning seen on this page, although it sits under "Conversations". Use for: lesson 5, lab `--live`.
- [Spec page: MCP "Tools", revision 2026-07-28](https://modelcontextprotocol.io/specification/2026-07-28/server/tools)
  Tool data type, naming rules, protocol vs execution errors, security considerations, stateful handles. Sub-page of the already-verified spec.

#### From the lesson 6 brief

- BEIR, Thakur et al., NeurIPS 2021 Datasets and Benchmarks; arXiv 2104.08663, v1 17 Apr 2021, v4 21 Oct 2021. https://arxiv.org/abs/2104.08663. Opened 2026-11-12. Independent evidence that BM25 is a robust baseline and rerankers are best zero-shot but costly. Partly fills the gap "Independent evidence for retrieval techniques". Dated (2021, pre-LLM retrievers).
- Mistral Docs, "RAG Quickstart", undated (footer 2026). https://docs.mistral.ai/studio/knowledge-rag/rag_quickstart. Opened 2026-11-12. `mistral-embed`, chunking advice, metadata filtering.
- Mistral Docs, Search Toolkit "Text splitters", "Retrieval", "Document extractors", "Chunk enrichers", undated (footer 2026). https://docs.mistral.ai/studio/search/search-toolkit/ingestion/splitters, https://docs.mistral.ai/studio/search/search-toolkit/retrieval, https://docs.mistral.ai/studio/search/search-toolkit/ingestion/extractors, https://docs.mistral.ai/studio/search/search-toolkit/ingestion/enrichers. Opened 2026-11-12. Splitter defaults, hybrid search via RRF, `top_k` limits, OCR-based extraction. Not marked preview on the pages read.
- Mistral Docs, "OCR Processor", undated (footer 2026). https://docs.mistral.ai/studio/document-processing/basic_ocr. Opened 2026-11-12. Per-page Markdown, `table_format`.
- Full-text HTML of 7FP (https://arxiv.org/html/2401.05856v1) and Ragas v2 (https://arxiv.org/html/2309.15217v2): same works as the verified list, opened for section-level detail.
- Seen in search results only, not opened, not cited: Mistral OCR 3 and OCR 4 announcement pages (mistral.ai/news), Mistral changelog entry on `table_format`, Mistral cookbook pages.

#### From the lesson 7 brief

- [Encyclopedia entry: "Axial coding" in The SAGE Encyclopedia of Qualitative Research Methods, ed. Lisa M. Given (SAGE, 2008-09-15); entry author not shown](https://sk.sagepub.com/ency/edvol/embed/research/chpt/axial-coding). Opened 2026-11-12; page text truncated after the first lines. Use only for the origin of the terms (Strauss and Corbin, grounded theory).

No other source was added. All other claims come from the verified evaluation cluster.

#### From the lesson 8 brief

- [Code: `judgy` (GitHub org ai-evals-course, MIT licence; no author or commit date shown on the page; 4 commits on `main`)](https://github.com/ai-evals-course/judgy). README states the bias-corrected success-rate formula, the TPR + TNR > 1 assumption, and bootstrap CIs (default 20,000 iterations, 0.95). Use for: lesson 8 (correction formula), lesson 9 (CIs on production metrics). Trust caveat: the org name matches the Husain/Shankar course but the page names no authors; treat as a reference implementation, not an authority. Verified 2026-11-12.
- [Paper: "How to Correctly Report LLM-as-a-Judge Evaluations" by Chungpa Lee, Thomas Zeng, Jongwon Jeong, Jy-Yong Sohn, Kangwook Lee (ICML 2026, PMLR 306, pp. 65231-65252)](https://proceedings.mlr.press/v306/lee26bl.html). Abstract: naive judge scores are biased by imperfect sensitivity/specificity; plug-in correction with CIs covering both test and calibration uncertainty; adaptive calibration-sample allocation; unbiased under test/calibration distribution shift. Code: https://github.com/UW-Madison-Lee-Lab/LLM-judge-reporting (not opened). Only the abstract page was read; the formula was not read from the PDF. Use for: lesson 8 (why correct), partly fills the "judge error correction" gap. Verified 2026-11-12.

#### From the lesson 9 brief

- [Paper: "τ-bench: A Benchmark for Tool-Agent-User Interaction in Real-World Domains" by Shunyu Yao, Noah Shinn, Pedram Razavi, Karthik Narasimhan (arXiv 2406.12045, v1 17 Jun 2024)](https://arxiv.org/abs/2406.12045). Origin of pass^k and of LLM-simulated users with end-state grading. Opened 2026-11-12 (abstract page). RESOURCES has τ²-bench and taubench.com but not this original paper. Use for: lesson 9 (multi-turn evals, pass^k origin), lesson 10.
- [Paper: "Adding Error Bars to Evals: A Statistical Approach to Language Model Evaluations" by Evan Miller (arXiv 2411.00640, v1 1 Nov 2024)](https://arxiv.org/abs/2411.00640). Treats evals as experiments; formulas for analysis, model comparison and planning. Opened 2026-11-12, abstract only (returned as paraphrase); affiliation not shown on the arXiv page. Fills part of the "statistical treatment" gap in `evaluation.md`. Use for: lessons 9 and 10.
- Re-read, no change needed: [NOISE] (already in RESOURCES under benchmarks) is also useful for lesson 9 (pin the eval environment before gating).

#### From the lesson 10 brief

All opened on 2026-11-12.

- [Paper: "Model Cards for Model Reporting" by Margaret Mitchell, Simone Wu, Andrew Zaldivar, Parker Barnes, Lucy Vasserman, Ben Hutchinson, Elena Spitzer, Inioluwa Deborah Raji, Timnit Gebru (FAT* 2019; arXiv v2 14 Jan 2019)](https://arxiv.org/abs/1810.03993). Neutral definition of a model card. Abstract read only. Partly fills the "model cards" gap.
- [Paper: "Adding Error Bars to Evals: A Statistical Approach to Language Model Evaluations" by Evan Miller (arXiv v1, 1 Nov 2024)](https://arxiv.org/abs/2411.00640). SE, paired and clustered SE for evals. Author affiliation not checked this run. Fills the "statistical reading" gap.
- [Paper: "A Careful Examination of Large Language Model Performance on Grade School Arithmetic" by Hugh Zhang, Jeff Da, Dean Lee et al., 15 authors (Scale AI; arXiv v4, 22 Nov 2024)](https://arxiv.org/abs/2405.00332). Primary measurement of contamination via a fresh look-alike set. Partly fills the "contamination primary source" gap.
- [Leaderboard: "Terminal-Bench 4.0 Leaderboard and Methodology" by Vals AI (last updated 11/11/2026)](https://vals.ai/benchmarks/terminal-bench-4). Fixed harness (mini-swe-agent), avg@3, cost per test. Commercial evaluator; funding not checked.
- [Launch post: "Introducing Claude Opus 5.5" by Anthropic (22 Sep 2026)](https://www.anthropic.com/news/claude-opus-5-5). Vendor card with disclosed effort, SE and harness reproduction footnotes. Use as an example of disclosure, not as capability evidence.
- [Announcement: "Mistral Large 4 (Le Chonk) is now open weight" by Mistral AI (undated on page; 2026)](https://mistral.ai/news/mistral-large-4-oss/). Vendor card with undisclosed settings; includes FinWorkBench. Use only as an object to critique.
- [Article: "Mistral has released Mistral Large 4, making France home to the most intelligent model outside the US and China" by Artificial Analysis (6 Oct 2026, author not named)](https://artificialanalysis.ai/articles/mistral-large-4-france-ai). Preview scores and 512k context. Third-party but promotional in tone.

Considered and not used: third-party blogs on Opus 5.5 benchmarks (codersera, kingy.ai, aiwiki, plainenglish, mixed-news, benchmarklist.com, benchlm.ai, tech-insider) — secondary or aggregator, not opened. A "59.6%" Artificial Analysis figure for Opus 5.5 appears only in a secondary article and was not verified; do not use it.

#### From the lesson 11 brief

All opened 2026-11-12 by this researcher. Fill the `## Gaps` entry "Abstention-aware scoring in practice".

- [Paper: "Measuring short-form factuality in large language models" (SimpleQA) by Jason Wei, Nguyen Karina, Hyung Won Chung, Yunxin Joy Jiao, Spencer Papay, Amelia Glaese, John Schulman, William Fedus (OpenAI; arXiv 2411.04368 v1, 7 Nov 2024)](https://arxiv.org/abs/2411.04368). Correct / incorrect / not attempted grading; correct-given-attempted; F-score and its 50% loophole; penalty-p metric (p = 9 ↔ 90%); calibration via stated confidence and via answer frequency over 100 samples; models overstate confidence. Use for: lesson 11 (abstention metrics, calibration), lesson 10 (reading factuality benchmarks). Read: abstract page and HTML text; section headings were not captured.
- [Paper: "Selective Classification for Deep Neural Networks" by Yonatan Geifman, Ran El-Yaniv (arXiv 1705.08500, v1 23 May 2017, v2 1 Jun 2017; no venue listed)](https://arxiv.org/abs/1705.08500). Reject option; coverage vs risk; set a desired risk and reject to meet it. Use for: lesson 11 (risk-coverage vocabulary, by analogy; classical ML, not LLMs). Abstract only.
- [Docs: "Citations & References" (Mistral Docs, undated; footer © 2026)](https://docs.mistral.ai/studio/conversations/citations). Citations via function-call responses; `TextChunk` / `ReferenceChunk`; `reference_ids`. Vendor claim of training for grounding, no accuracy data. Use for: lesson 11 (grounding per field), lesson 6. Same content appears to be served under `/inference/conversations/citations` and `/capabilities/citations` (the latter seen in search only).
- Also read in full this run (already in RESOURCES.md, no change needed except the gap note): WLMH full HTML text sections 1 to 4 now confirm the scoring rule, so the gap note "read the full paper before quoting specifics" can be closed. 7FP section 5 (failure point names) was read in HTML.

#### From the lesson 12 brief

- [Book chapter: "Chapter 6 - Monitoring Distributed Systems" by Rob Ewaschuk, edited by Betsy Beyer (*Site Reliability Engineering*, Google / O'Reilly, 2016; page undated)](https://sre.google/sre-book/monitoring-distributed-systems/). Four golden signals, symptoms vs causes, actionable pages, tail latency. Opened 2026-11-12. Use for: lesson 12 (alert design), lesson 17.
- [Book chapter: "Chapter 5 - Alerting on SLOs" by Steven Thurgood with Jess Frame, Anthony Lenton, Carmela Quinito, Anton Tolchanov, Nejc Trdin (*The Site Reliability Workbook*, Google / O'Reilly, 2018; page undated)](https://sre.google/workbook/alerting-on-slos/). Precision, recall, detection and reset time; burn rate; multiwindow multi-burn-rate table (14.4 / 6 / 1). Opened 2026-11-12. Use for: lesson 12, lesson 20.
- [Docs: "Instrumentation" (Python) by OpenTelemetry (opentelemetry.io, no date shown)](https://opentelemetry.io/docs/languages/python/instrumentation/). TracerProvider, ConsoleSpanExporter, nested spans, attributes, status and exceptions. Opened 2026-11-12 (first attempt HTTP 500, second succeeded). Use for: lab 12.
- Sub-pages of the already-verified GenAI repo opened for the first time: `client-inference.md`, `execute-tool.md`, `gen-ai-agent-spans.md`, `client-invoke-agent.md`, `gen-ai-token-metrics.md`. All "Status: Development". Note for RESOURCES: inference span conventions are in `client-inference.md`, not `gen-ai-spans.md` (which now holds fetch-response, memory and content-capture rules).

#### From the lesson 13 brief

All opened 2026-11-12.

- [Crosswalk: "NIST AI RMF to ISO/IEC FDIS 42001 AI Management system Crosswalk" (provided by Microsoft; PDF author Gregory Montgomery; created 23 May 2023; listed on NIST AI Resource Center)](https://airc.nist.gov/docs/NIST_AI_RMF_to_ISO_IEC_42001_Crosswalk.pdf)
  Table mapping every AI RMF subcategory to ISO/IEC 42001 (final draft) clauses and Annex controls, with control titles, e.g. "B.6.2.8 AI system recording of event logs". The only free, high-trust place found to read 42001 control titles. NIST listing (https://airc.nist.gov/airmf-resources/crosswalks/) disclaims endorsement and completeness. Use for: lesson 13 (ISO control names in the audit-trail map). Caveat: draft numbering, minor errors.
- [Glossary: "audit trail" (NIST CSRC; definitions from SP 800-53 Rev. 5, SP 800-37 Rev. 2, CNSSI 4009-2022, NISTIR 7316)](https://csrc.nist.gov/glossary/term/audit_trail)
  Standard definition of an audit trail as a chronological record reconstructing a sequence of activities from inception to result. Use for: lesson 13 (definition).
- [Glossary: "traceability" (NIST CSRC; from SP 800-160v1r1 / ISO/IEC TR 29110-1:2016)](https://csrc.nist.gov/glossary/term/traceability)
  One-line definition. Use for: lesson 13 (definition).
- [Docs: "Zero data retention" (Mistral Docs, Admin > Monitor & comply, undated, footer 2026)](https://docs.mistral.ai/admin/monitor-comply/zero-data-retention)
  ZDR scope (stateless endpoints only; excludes Agents, Conversations, Libraries, batch files, Studio Observability traces); request process; separate from training opt-out. Use for: lesson 13 (who keeps logs), lesson 16 (hosting and data residency talk with customers).
- Additions to the existing [AIA] entry: Articles 6(3)–(4), 11(1), 12, 13(3)(f), 14(4), 17(1), 18(1), 19(1), 25(1), 26(1)–(2), (5)–(6), 72(2), 73(2), 99(4), 113 and Annex III point 5, Annex IV 2(g) were read on the consolidated text this run. Article 113 confirmed: Chapter V and Chapter XII (except Art. 101) apply from 2 August 2025; Articles 102 to 110 from 27 July 2026. This closes the "GPAI and penalties dates" gap in `monitoring-governance.md`.

Opened and not used as sources:

- https://www.iso.org/standard/42001 — HTTP 403 again.
- IEC webstore preview PDF URL pattern — returned the store's navigation page, no preview.
- Search results from cyberday.ai, isms.online, avisoconsultancy, watchdogsecurity, agenticrail, conductatlas, waimakers and similar — secondary or vendor summaries of ISO 42001 controls or Mistral policies. Not opened, not cited.

#### From the lesson 14 brief

- [Standard: "LLM01:2025 Prompt Injection" by OWASP GenAI Security Project](https://genai.owasp.org/llmrisk/llm01-prompt-injection/). Per-risk page of the 2025 list (already covered by the `llm-top-10` entry). Opened 2026-11-12. Gives direct vs indirect definitions, mitigation headings and a RAG document attack scenario. Page date not shown.
- [Standard: "LLM06:2025 Excessive Agency" by OWASP GenAI Security Project](https://genai.owasp.org/llmrisk/llm062025-excessive-agency/). Opened 2026-11-12. Three root causes, mitigation headings, mailbox example. Page date not shown.
- [Docs: "Moderation & Guardrailing" by Mistral AI](https://docs.mistral.ai/studio-api/safety-moderation). Opened 2026-11-12. `mistral-moderation-2603`; 11 categories including Jailbreaking; custom guardrails input-only; no last-updated date. Product docs, not marketing; use only for Mistral product facts.
- Rejected: third-party summaries of Mistral moderation (NeuralTrust docs, DEV Community post, tech-insider "Shieldstral" tutorial): seen in search results only, not opened; not first-party.

#### From the lesson 15 brief

All opened 2026-11-12.

- [Article: "Beyond permission prompts: making Claude Code more secure and autonomous" by David Dworken and Oliver Weller-Davies (Anthropic Engineering, 20 Oct 2025)](https://www.anthropic.com/engineering/claude-code-sandboxing)
  Approval fatigue named and defined; sandboxing "safely reduces permission prompts by 84%" (internal usage, method not described); filesystem and network isolation as boundaries that replace prompts. Use for: lesson 15 (approval fatigue), lesson 5 (sandboxes). Vendor engineering blog. Fills the security.md gap "no verified source on approval fatigue".
- [Docs: "Moderation & Guardrailing" (Mistral Docs, undated, footer © 2026)](https://docs.mistral.ai/studio-api/safety-moderation)
  `mistral-moderation-2603`, 11 categories, raw-text and chat endpoints, per-request `guardrails` field (input moderation only, 403 on trigger), category thresholds. Use for: lesson 15, Mistral-native guardrail. Older URLs (`/capabilities/guardrailing`, `/studio/safety-moderation`) appear in search; not opened.
- [Docs: "Guardrails" (OpenAI Agents SDK for Python, undated, no version shown)](https://openai.github.io/openai-agents-python/guardrails/)
  Input, output and tool guardrails; tripwires; parallel versus blocking input guardrails. Use for: lesson 15 (where guardrails sit in a harness). Second-vendor view the harness cluster lacked.
- [Docs: "Human-in-the-loop" (OpenAI Agents SDK for Python, undated, no version shown)](https://openai.github.io/openai-agents-python/human_in_the_loop/)
  `needs_approval` per tool (static or per call, fails closed), interruptions, approve/reject, serialised run state, no exactly-once guarantee, idempotency keys. Use for: lesson 15 (approval-gate mechanics). Fills the security.md gap on approval-step design (mechanics only, not which actions to gate).
- [Law, specific article: Article 14 "Human oversight" in Regulation (EU) 2024/1689, consolidated 27 Jul 2026](https://eur-lex.europa.eu/legal-content/EN/TXT/?uri=CELEX:02024R1689-20260727) — already in RESOURCES.md as the AI Act; add a pointer to Article 14 for lesson 15 (automation bias, override, stop).

Seen in search results only, not opened, not cited: third-party coverage of the sandboxing post (Medium, Develeap, InfoQ and others) and a DEV Community article on Mistral moderation (secondary or vendor commentary).

#### From the lesson 16 brief

All opened 2026-11-12.

- [Glossary: "public cloud" and "private cloud" by NIST CSRC, from NIST SP 800-145 "The NIST Definition of Cloud Computing" by Peter Mell and Tim Grance (Sept 2011)](https://csrc.nist.gov/glossary/term/private_cloud). Also https://csrc.nist.gov/glossary/term/public_cloud. The SP 800-145 PDF itself could not be read (binary).
- [Glossary: "air gap" by NIST CSRC, from CNSSI 4009-2022 / IETF RFC 4949](https://csrc.nist.gov/glossary/term/air_gap).
- [Docs: "Regional inference" by Mistral AI (Mistral Docs, undated)](https://docs.mistral.ai/studio/regional-inference). EU/US endpoints, 1.1x, control-plane caveat, unsupported features.
- [Docs: "Zero data retention" by Mistral AI (Mistral Docs, undated)](https://docs.mistral.ai/admin/monitor-comply/zero-data-retention). Eligibility and exclusions.
- [Docs: "Cloud Deployments" by Mistral AI (Mistral Docs, undated)](https://docs.mistral.ai/inference/deployment/cloud-deployments). Provider list only.
- [Model card and LICENSE: "Mistral-Large-4-1T-A52B" by Mistral AI (Hugging Face, no date on card; licence attribution "2026 - Mistral")](https://huggingface.co/mistralai/Mistral-Large-4-1T-A52B). Licence text: https://huggingface.co/mistralai/Mistral-Large-4-1T-A52B/raw/main/LICENSE.
- [Docs: "Data protection", "Protect your data using Amazon VPC and AWS PrivateLink", "Data retention" by AWS (Amazon Bedrock User Guide, undated)](https://docs.aws.amazon.com/bedrock/latest/userguide/data-protection.html). Also https://docs.aws.amazon.com/bedrock/latest/userguide/usingVPC.html and https://docs.aws.amazon.com/bedrock/latest/userguide/data-retention.html. Vendor docs, used as the one documented example of a cloud-provider endpoint.
- [Docs: "Text Generation Inference" by Hugging Face (undated)](https://huggingface.co/docs/text-generation-inference/index). Maintenance-mode notice.
- [Docs: vLLM stable landing page by the vLLM project (dated 9 Apr 2026)](https://docs.vllm.ai/en/stable/). Feature list.
- [Law: "Regulation (EU) 2022/2554 on digital operational resilience for the financial sector (DORA)" by European Parliament and Council (OJ L 333, 27 Dec 2022; applies from 17 Jan 2025)](https://eur-lex.europa.eu/eli/reg/2022/2554/oj). Articles 28(8), 30(2)(b), 64 read.

Rejected: third-party summaries of regional inference and of the Large 4 licence found in search (scalevise.com, the-decoder.com, aiweekly.co, letsdatascience.com and similar). Not opened as sources; the primary pages were read instead.

#### From the lesson 17 brief

All opened 2026-11-12.

- VOPT, VAPC, VPCD, VDIS, VARG, VBEN, VBSV, VMET (vLLM docs pages listed in the source keys; resolves the serving-cluster gaps "vLLM benchmarking and metrics docs pages" and "automatic prefix caching pages"). Community-maintained project docs; dates as shown on each page.
- DBX: Databricks/MosaicML engineering blog, 12 Oct 2023, named authors. Vendor engineering post with methods and tables, not marketing; numbers are on A100 with MPT-7B and 2023 software. Use for definitions (MBU, prefill compute-bound vs decode memory-bound) rather than current figures.
- L4: NVIDIA product page. Spec sheet, vendor-published; use only the spec values; note sparsity footnote on TFLOPS.
- M7B and M3-8B: Hugging Face model pages under the `mistralai` organisation (licence, size, config).
- LL: Little (2011), Operations Research, via RePEc (abstract) and the INFORMS-permitted reprint (full text).
- Rejected: a web search on Ministral 3 surfaced third-party hosts (friendli.ai, developersdigest.tech, digitalocean tutorial) and a non-official "skilledu" repo; not used. The UMass course-site PDF of LL was binary and unreadable; the reprint was used instead.

#### From the lesson 18 brief

All opened on 2026-11-12.

- [Paper: "FrugalGPT: How to Use Large Language Models While Reducing Cost and Improving Performance" by Lingjiao Chen, Matei Zaharia, James Zou (arXiv v1 9 May 2023; no venue listed)](https://arxiv.org/abs/2305.05176). Three cost strategies; LLM cascade. Abstract only read.
- [Docs: "Automatic Prefix Caching" by the vLLM project (stable docs, undated)](https://docs.vllm.ai/en/stable/features/automatic_prefix_caching.html). Fills the serving-cluster gap "automatic prefix caching page not opened": APC shortens prefill, not decode.
- [Docs: "Latency optimization" by OpenAI (OpenAI API docs, undated)](https://developers.openai.com/api/docs/guides/latency-optimization). Fills the gap "no source on latency engineering": seven principles; output tokens dominate latency. Vendor docs, used for engineering guidance only.
- [Docs: "Priority Tier" by Mistral AI (Mistral Docs, undated)](https://docs.mistral.ai/inference/priority-tier). 1.75x multiplier applied after the cache discount; 99.5% uptime SLA.
- [Docs: "Chat Completion" API reference by Mistral AI (Mistral Docs, undated)](https://docs.mistral.ai/api/endpoint/chat). `max_tokens` definition.
- Update for RESOURCES.md Gaps: on 2026-11-12 the pricing page fetch returned identifiers `mistral-large-4-0`, `mistral-small-4-0-26-03`, `ministral-3-8b-25-12`, `ministral-3-3b-25-12`, `ministral-3-14b-25-12`. These may be page slugs rather than API model names; confirm in the API reference.

#### From the lesson 19 brief

All opened 2026-11-12.

- [Docs: "Optimizing LLM Accuracy" (OpenAI API docs, undated)](https://developers.openai.com/api/docs/guides/optimizing-llm-accuracy) — two axes (context vs LLM optimization), start with prompting, when to fine-tune. Use for: lesson 19 (primary), lesson 6.
- [Docs: "Model optimization" (OpenAI API docs, undated)](https://developers.openai.com/api/docs/guides/model-optimization) — evals + prompting + fine-tuning loop; SFT/DPO use cases; notice that OpenAI is winding down its fine-tuning platform. Use for: lesson 19, lesson 20.
- [Docs: "Fine-tuning" (Mistral Docs, deprecated, undated)](https://docs.mistral.ai/resources/deprecated/finetuning) — prompting vs fine-tuning benefits, use cases incl. distillation; marked deprecated. Use for: lesson 19 as Mistral's last published guidance.
- [Docs: "Fine-tuning API (legacy)" (Mistral Docs, deprecated, undated)](https://docs.mistral.ai/resources/deprecated/customization) — "a system prompt is the best solution" for some applications. Use for: lesson 19.
- [Announcement: "Introducing Forge" (Mistral AI, 17 Mar 2026)](https://mistral.ai/news/forge/) — Mistral's custom-training offer (pre-training, post-training, RL). Vendor marketing; use only as "what Mistral sells". Use for: lesson 19, interview prep.
- [Paper: "Fine-Tuning or Retrieval? Comparing Knowledge Injection in LLMs" by Ovadia, Brief, Mishaeli, Elisha (arXiv 2312.05934, v3 30 Jan 2024)](https://arxiv.org/abs/2312.05934) — RAG beats unsupervised fine-tuning for knowledge. Use for: lessons 6, 19.
- [Paper: "Does Fine-Tuning LLMs on New Knowledge Encourage Hallucinations?" by Gekhman et al. (arXiv 2405.05904, v3 1 Oct 2024)](https://arxiv.org/abs/2405.05904) — fine-tuning on new facts is slow and raises hallucination. Use for: lessons 11, 19.
- [Paper: "Distilling the Knowledge in a Neural Network" by Hinton, Vinyals, Dean (arXiv 1503.02531, 9 Mar 2015)](https://arxiv.org/abs/1503.02531) — origin of distillation. Use for: lesson 19 (definition only).
- [Paper: "LoRA: Low-Rank Adaptation of Large Language Models" by Hu et al. (arXiv 2106.09685, v2 16 Oct 2021)](https://arxiv.org/abs/2106.09685) — parameter-efficient fine-tuning. Use for: lesson 19.
- [Docs: "Prompt engineering overview" (Anthropic, Claude platform docs, undated)](https://platform.claude.com/docs/en/build-with-claude/prompt-engineering/overview) — criteria and evals before prompting; some criteria are better met by a different model. Use for: lesson 19.

Opened and not recommended: `https://mistral.ai/pricing` (marketing; no fine-tuning or Forge price; unversioned Large price conflicts with docs). Search results only, not opened or cited: VentureBeat on Forge, third-party deprecation trackers, DataCamp and Humanloop distillation tutorials.

#### From the lesson 20 brief

- [Book chapter: "Canarying Releases" by Alec Warner and Štěpán Davidovič, with Alex Hidalgo, Betsy Beyer, Kyle Smith, Matt Duftler (*The Site Reliability Workbook*, ch. 16, Google / O'Reilly, 2018)](https://sre.google/workbook/canarying-releases/). Opened 2026-11-12. Canary vs control, before/after pitfall, metric selection, size and duration, rollback. Use for: lesson 20 (primary), lesson 9 (gates).
- [Book chapter: "Postmortem Culture: Learning from Failure" by John Lunney and Sue Lueder (*Site Reliability Engineering*, ch. 15, Google / O'Reilly, 2017 on page)](https://sre.google/sre-book/postmortem-culture/). Opened 2026-11-12. Definition, triggers, blameless principle. Use for: lesson 20.
- [Book chapter: "Postmortem Culture: Learning from Failure" by Daniel Rogers, Murali Suriar, Sue Lueder, Pranjal Deo, Divya Sudhakar, with Gary O'Connor and Dave Rensin (*The Site Reliability Workbook*, ch. 10, Google / O'Reilly, 2018)](https://sre.google/workbook/postmortem-culture/). Opened 2026-11-12. Good vs bad postmortem examples, action items with owners and priorities. Use for: lesson 20 (template).
- [Article: "A postmortem of three recent issues" by Sam McAllister (Anthropic Engineering, 17 Sep 2025)](https://www.anthropic.com/engineering/a-postmortem-of-three-recent-issues). Opened 2026-11-12. Real LLM quality regression from infrastructure bugs; why evals missed it; privacy limits on debugging. Vendor self-report. Use for: lessons 20, 12, 9.
- [Docs: "Model lifecycle policy" (Mistral Docs, undated)](https://docs.mistral.ai/models/model-lifecycle). Opened 2026-11-12. Stages, alias types, silent-update warning, pin `major.minor`, deprecation notice, 404 after retirement. Also served at https://docs.mistral.ai/inference/model-lifecycle (search result, not opened). Fills part of the "Mistral-specific" gaps. Use for: lessons 20, 10, 16.
- Not opened (403): OpenAI "Expanding on what we missed with sycophancy" (see Open questions 6).

#### From the lesson 21 brief

None. All [R] pages are already in RESOURCES.md or earlier briefs; re-opened only to re-date product facts.

## Wisdom (Communities)

- [MLOps Community](https://mlops.community)
  Slack, meetups, virtual talks, podcast, newsletter; the site states "90,000+ developers" in one place and "over 70,000" in another. Join the Slack through https://gatewaze.mlops.community/?mode=slack (sign-up form). Active: the events calendar (https://home.mlops.community/public/events) lists weekly "Coding Agents Lunch & Learn" sessions and reading groups through 13 Nov 2026 and a showcase on 8 Dec 2026. Use for: practitioner war stories on monitoring, evals and agents in production.

- [vLLM Slack](https://slack.vllm.ai)
  Developer Slack for vLLM, listed on the official contact page (https://docs.vllm.ai/en/latest/community/contact_us.html). The link redirects to a sign-up form at https://inviter.co/vllm-slack; choose Slack and submit. The same page lists a user forum at https://discuss.vllm.ai and GitHub Issues. Use for: serving and self-deployment questions.

- [llm-d Slack](https://llm-d.ai/slack)
  Slack for the llm-d project (CNCF sandbox since 2026-03; v1.0 released 2026-10). The page gives a direct `join.slack.com` invite to the `llm-d` workspace. Also a Google Group (https://groups.google.com/g/llm-d-contributors), a public calendar (https://red.ht/llm-d-public-calendar), and a contributor standup every other Wednesday at 12:30 PM ET. Use for: Kubernetes-native distributed inference.

- [Course community: "AI Evals For Engineers & PMs" by Hamel Husain and Shreya Shankar (Maven)](https://maven.com/parlance-labs/evals)
  Paid cohort course, $4,500. The community is a private Discord for enrolled students ("Lifetime Access To Discord Community"), plus 10+ hours of live office hours. Cohorts listed: 10 Oct to 21 Nov 2026 (running now) and 30 Jan to 27 Mar 2027. Join by enrolling; there is no free route in. Use for: eval practice and judge-validation questions, if the learner enrols.

- [AI Engineer conference talks](https://www.ai.engineer)
  Conference series; talks are published on YouTube (https://www.youtube.com/@aiDotEngineer) and with transcripts at https://aie.ai.engineer/talks. Active: Code Summit 10 to 12 Nov 2026 in San Francisco, Europe 17 to 19 Feb 2027 in London, World's Fair 29 Jun to 1 Jul 2027 in San Francisco. No membership; watch the recordings or attend. Use for: current practitioner talks on agents, evals and harnesses.

- [Latent Space](https://www.latent.space)
  "The AI Engineer publication": newsletter, podcast, daily AI News. Active: posts dated 12 Nov 2026. Subscribe free at `/subscribe/`; paid tier exists. Community page (https://www.latent.space/p/community) gives a Discord invite (https://discord.gg/xJJMRaWCRt), a weekly paper club (Wednesdays 12 PM Pacific, https://lu.ma/llm-paper-club) and an events calendar (https://lu.ma/ls). Use for: staying current, interviews with practitioners.

No community opt-out recorded.

## Gaps

### Seeded but not kept (could not be opened by the verifiers; a human can promote them)

- OpenAI, "A practical guide to building agents" (PDF): URL resolves but the text could not be read; title and date unconfirmed.
- OpenAI, "Why language models hallucinate" (blog, Sep 2025): HTTP 403. Replaced by the underlying paper, arXiv 2509.04664.
- OpenAI post on retiring SWE-bench Verified (Feb 2026): HTTP 403; the seeded title looks wrong. Epoch AI's review stands in for it.
- GAIA leaderboard, iso.org page for ISO/IEC 42001, opentelemetry.io GenAI page (now a "moved" stub): replaced by other confirmed pages.

### Known limits on kept entries

- Lenny's Newsletter "Advanced evals" is paywalled after step 2. _Evals for AI Engineers_: retailer dates differ (12 Oct to 17 Nov 2026); table of contents unconfirmed.
- OWASP Top 10 PDFs (Agentic 2026, LLM 2026) downloaded but were not readable; the ordered LLM01–LLM10 list for 2026 is unverified.
- Mistral prices: docs list Mistral Large 4 at $0.7 / $2.1 per million tokens; the marketing page quotes an unversioned "Mistral Large" at $0.5 / $1.5. Use the docs figure and re-read before teaching. API model identifiers unconfirmed. Details: `.work/sources/mistral-wisdom.md` (Pricing notes).
- Mistral job posting: read from the Ashby feed for the USA variant (published 2026-07-10), joined from fragments. Check the live page before quoting. Details: `.work/sources/mistral-wisdom.md` (Role notes).
- Mistral Agents API docs page says it is about to be deprecated; Managed Agents / Agents SDK are in public preview.
- Arize Phoenix is Elastic License 2.0, not open source. OTel GenAI conventions are status Development, no releases.
- EU AI Act dates after Regulation (EU) 2026/1744: GPAI and penalties dates were not re-read.
- Community activity inside gated Slacks and Discords was not observed.


### Harness, workflows, context

- No verified non-Anthropic vendor guide: with the OpenAI guide unconfirmed, 8 of 12 verified entries are Anthropic. Lessons 1 and 4 would benefit from a second vendor's view of workflows vs agents and guardrails.
- Sandboxes: no dedicated high-trust source on sandbox design (isolation levels, network egress, credential handling). Covered only in passing by the Managed Agents and code-execution-with-MCP posts.
- MCP governance and changelog: the spec page opened does not state who maintains the protocol or what changed in revision 2026-07-28. A changelog or governance page should be verified before lesson 5 makes claims on either.
- No peer-reviewed or independent empirical source in this cluster: everything is vendor engineering blogs or practitioner essays. Claims about harness impact on performance have no independent measurement here (the benchmarks cluster may cover it).
- 12-factor agents has had no commit since Sep 2025; treat as a stable essay, not a maintained reference.

### Evaluation

- CI gates for agent evals (lesson 9): no source in this cluster treats gating in depth. The FAQ gives the principles (small curated regression set, deterministic checks, production failures fed back into the CI set) and the Anthropic post gives capability vs regression suites and pass^k, but nothing covers thresholds, flaky-trial handling, cost budgets per pipeline run, or a worked CI configuration.
- Statistical treatment of eval results (sample sizes, confidence intervals on pass rates, judge error correction): only touched on in the FAQ.
- A fully open, book-length reference: the Shankar and Husain book is new and its contents were not readable; the Lenny's piece is paid.
- Multi-turn conversation evaluation and agent trajectory grading have no dedicated primary source here beyond sections of the FAQ and the Anthropic post.

### Benchmarks

- Model cards and system cards: the cluster has no source on how to read a vendor model card (which benchmarks are reported, with which harness, thinking budget and number of runs). Lesson 10 needs at least one current card from each of two or three vendors, plus a neutral guide to reading them. None was seeded or verified here.
- Contamination, primary source: the only primary account of SWE-bench Verified contamination is the OpenAI post that could not be opened. Epoch's review is a sound stand-in but is second-hand on the audit numbers.
- Statistical reading of leaderboards: no general source on confidence intervals, run-to-run variance and sample size for evals. The Anthropic infrastructure-noise post and the Terminal-Bench confidence intervals cover it only by example.
- GAIA is covered by the 2023 paper alone; no verified current leaderboard or saturation analysis.
- Artificial Analysis: funding and commercial relationships are not stated on the methodology pages, so its independence is unconfirmed.
- Terminal-Bench 3.x and 4.x: no paper or changelog was verified describing what changed after 2.0.

### Hallucination and RAG

- Abstention-aware scoring in practice: the Kalai et al. paper makes the argument, but nothing in this cluster is a worked, practitioner-level guide to building a scoring rule with penalties for wrong answers and credit for "I don't know", or to choosing a confidence threshold. Lesson 11 needs either the full text of 2509.04664 (not just the abstract) or an additional source.
- Plain-language version of the hallucination argument: the OpenAI blog post would fill this, but it was not machine-verifiable (403).
- Hallucination detection grounded in retrieved context (groundedness or citation checking in a RAG pipeline, as opposed to SelfCheckGPT's reference-free approach or FActScore's Wikipedia-based one): no dedicated source.
- Production RAG operations: no source on index freshness, access control on retrieved documents, retrieval evaluation metrics (recall@k, nDCG) or cost and latency. Barnett et al. gives a failure taxonomy only.
- Independent evidence for retrieval techniques: the only source on hybrid search and reranking is a vendor post (Anthropic) reporting its own numbers.
- Recency: "Lost in the Middle" (2023) and the original RAG paper (2020) predate current long-context models; no source in this cluster tests whether position effects still hold on 2026 models.
- Independent validation of LLM-judged RAG metrics: Ragas is reference-free and self-reported; no source here measures how well its scores agree with human labels in production settings.

### Monitoring, auditability, governance

- No stable, versioned OpenTelemetry GenAI convention exists to pin to (Development status, no release, schema URL "TODO"). Lesson 12 should teach the concepts and warn that attribute names can change.
- No date for the OTel move, and no official OpenTelemetry blog post about it, was confirmed on a primary source.
- ISO/IEC 42001 life-cycle stage on iso.org unconfirmed; the standard text is paywalled, so there is no free primary text to assign as reading.
- EU AI Act: the full amended Article 113 was read through the amending act, not through the consolidated text (page too long to reach Article 113). GPAI and penalties dates need one direct check. No official Commission timeline page was verified.
- No high-trust, vendor-neutral source on agent audit logging (what to record, retention, tamper evidence) was in the seed list. The AI Act's record-keeping article (Article 12) and deployer log-retention duty are the nearest primary text, but were not opened in this pass.
- No NIST profile specific to AI agents was found on the pages opened.

### Security

- The two OWASP PDFs could not be read with the tools available. Missing from primary source: the full ordered 2026 LLM01 to LLM10 list, the version numbers of both documents, and all mitigation text. Someone needs to open the PDFs before a lesson quotes them.
- Lesson 15, guardrails: no verified primary source on how guardrails (input and output classifiers, tool-call policies) are built and where they fail. The cluster only has Willison's statement that they are not dependable.
- Lesson 15, human-in-the-loop: no verified source on designing approval steps (which actions to gate, approval fatigue). The Rule of Two and ASI09 state the problem but give no design guidance.
- No verified benchmark source for measuring injection resistance. AgentDojo is named in the CaMeL abstract but was not opened.
- Unverified lead: OWASP "Agent Control Standard (ACS)" (https://genai.owasp.org/resource/agent-control-standard-acs/, 1 Sep 2026; repo https://github.com/GenAI-Security-Project/agent-control-standard). The resource page was opened: it describes an open standard for middleware hooks and runtime policy enforcement across agent frameworks. The specification itself was not opened, no version is shown and human approval is not mentioned. Check before using in lesson 15.
- Unverified lead: Microsoft `agent-governance-toolkit` and the OWASP `secure-agent-playbook` repo map controls to ASI01 to ASI10. Seen in search results only (the playbook page was opened only to confirm the ASI titles).

### Serving, hosting, scaling, cost

- Capacity planning (lesson 17): no source here gives a worked sizing method (tokens per second per GPU, concurrency, queueing, headroom). DistServe gives the goodput concept only. A vendor-neutral benchmark method or the vLLM benchmarking and metrics docs pages should be found and opened.
- vLLM production pages: deployment (Kubernetes, Helm, production-stack), Prometheus metrics, and automatic prefix caching pages were not opened; paths unconfirmed.
- Hosting topologies (lesson 16): nothing compares managed API vs cloud-provider endpoint vs self-hosted vs on-prem on cost, data residency and operations. All sources here are self-hosting or provider-API specific.
- Latency engineering (lesson 18): no source on TTFT vs tokens-per-second measurement, streaming, or batch API discounts. Provider batch-pricing pages were not checked.
- Pricing pages: the per-model price tables for Mistral, Anthropic and OpenAI were not opened; the caching docs give multipliers or caps, not prices. Needed for worked cost examples.
- Self-hosted prefix caching: no verified source links provider prompt caching to engine-level prefix caching beyond the SGLang paper.
- Routing: RouteLLM is a 2024 research result on a strong/weak pair. No verified production account of model routing or cascades.

### Mistral-specific

- No dated source for the Agents API v1 retirement. The docs say it is "about to be deprecated" without a date.
- No verified API identifiers for Mistral Large 4 and Small 4.
- The $0.5 / $1.5 versus $0.7 / $2.1 "Mistral Large" price conflict is unresolved.
- EUR prices were not read (the toggle exists).
- No Mistral docs page on prompt caching was found from the docs home page; only the cached-input price column. The serving cluster asks for one.
- Mistral's current self-deployment guidance for Large 4 and Small 4 on vLLM (hardware, flags) was not found; the vLLM page uses 2024 models.
- No independent, non-vendor account of the AI Deployment Strategist role or of AI Studio in production was found.
- Activity inside the gated Slack and Discord communities (vLLM, llm-d, MLOps Community, Latent Space, the evals course) could not be observed.
- Posting variants other than the USA one were not opened, so regional differences in the role (for example years of experience) are unverified.
