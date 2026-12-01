# learnzone

My self-study corner. Each **track** is a folder of short courses built with the `/teach` method (`.claude/skills/teach/`): predict first, learn, practise with a quiz and a small exercise, then say it out loud.

Every course folder follows the same layout: `MISSION.md` (why I'm learning it), `RESOURCES.md`, `NOTES.md`, `learning-records/`, `lessons/*.html`, `exercises/`, `reference/*.html` (cheat sheets) and `assets/`.

## Tracks

| Track | Status | What it is | Start here |
|---|---|---|---|
| [LLM101](LLM101/) | ✅ 20 topics · 41 lessons | ML-engineering interview prep: architecture, training, evaluation, distributed training, tokenization, quantization, RAG | [LLM101/index.html](LLM101/index.html) |
| [AGENTS101](AGENTS101/) | ✅ 21 lessons · 10 labs | Shipping AI agents to production: discovery, harness, evals, security, serving, cost, LLMOps | [AGENTS101/index.html](AGENTS101/index.html) |
| Rust | 🔜 planned | A systems language for writing fast, safe ML tooling | — |
| NLP | 🔜 planned | The language-processing foundations from before LLMs | — |
| nanochat | 🔜 planned | Build and train my own small ChatGPT-style LLM end to end | — |
| Semantic chunking | 🔜 planned | Split documents by meaning, not by character count | — |

Run any exercise from the repo root: `uv run python learnzone/<track>/<topic>/exercises/<file>.py`

---

## What's next

### 🦀 Rust

**Why:** most fast ML infrastructure is now written in Rust: Hugging Face `tokenizers`, `safetensors`, `candle`, `polars`, and the BPE tokenizer in nanochat. Being able to read and write it means I can open those black boxes and write my own Python extensions when NumPy is too slow.

**What I want to be able to do:**
- Read ownership, borrowing and lifetimes without fighting the compiler
- Use the core toolkit: `cargo`, `Result`/`Option`, traits, iterators, `Vec`/`HashMap`
- Write a small CLI, then a Python extension module with `pyo3` + `maturin`, called through `uv`

**Capstone:** port the LLM101 BPE trainer ([18-bpe-tokenization](LLM101/18-bpe-tokenization/)) to Rust, call it from Python, and benchmark it against the NumPy version.

### 📚 NLP

**Why:** LLM101 starts at the transformer. Classic NLP is the ground underneath it: how text becomes features, why embeddings work, and which simple baselines a big model still has to beat.

**What I want to be able to do:**
- Text preprocessing: normalization, tokenization, stemming vs lemmatization
- Bag-of-words, TF-IDF and BM25 (the sparse half of hybrid search in [20-rag](LLM101/20-rag/))
- n-gram language models and perplexity (links to [13-evaluation](LLM101/13-evaluation/))
- Word embeddings: word2vec, GloVe, and the analogy arithmetic
- Classic tasks: classification, NER, POS tagging, sequence labelling with RNNs/LSTMs
- Sentence embeddings and contrastive training (the bridge to semantic chunking)

**Capstone:** a text classifier on the same dataset three ways (TF-IDF + logistic regression, averaged word2vec, a small fine-tuned transformer), comparing accuracy, cost and failure cases.

### 🤖 nanochat: build my own LLM

**Why:** LLM101 taught each piece on its own. This track puts them together: tokenizer → pretraining → mid-training → SFT → RL → eval → chat UI, on a budget I can actually afford.

**What I want to be able to do:**
- Train a BPE tokenizer on a real corpus ([18-bpe-tokenization](LLM101/18-bpe-tokenization/))
- Write a GPT from scratch: RoPE, RMSNorm, attention with KV cache ([04](LLM101/04-transformers/), [06](LLM101/06-rmsnorm-swiglu/), [07](LLM101/07-rope-nope-embeddings/), [01](LLM101/01-kv-caching/))
- Pretrain with a compute-optimal token budget ([09-pretraining-vs-finetuning](LLM101/09-pretraining-vs-finetuning/))
- Run it on rented GPUs with data parallelism ([14-data-parallel](LLM101/14-data-parallel/))
- SFT on conversations, then a simple RL step ([10-rlhf](LLM101/10-rlhf/), [11-dpo](LLM101/11-dpo/))
- Evaluate it honestly: loss curves, benchmarks, a chat vibe check ([13-evaluation](LLM101/13-evaluation/))

**Primary source:** Andrej Karpathy's [nanochat](https://github.com/karpathy/nanochat), which builds the full pipeline in one small, readable repo.

**Capstone:** a model I trained myself, served behind a small chat UI, with a write-up of cost, loss curves and what I'd change.

### ✂️ Semantic chunking

**Why:** chunking is the step in RAG that most often decides retrieval quality, and fixed-size chunks cut ideas in half. [20-rag](LLM101/20-rag/) covered the pipeline. This track goes deep on that one step.

**What I want to be able to do:**
- Compare the strategies: fixed-size with overlap, recursive/structural (headings, paragraphs), embedding-based semantic splits, LLM-proposed splits
- Implement the classic semantic chunker: embed sentences, measure the similarity drop between neighbours, split at the breakpoints
- Handle the hard cases: tables, code, lists, very short and very long sections
- Add context to each chunk (late chunking, contextual retrieval) so it still makes sense on its own
- Measure it: recall@k and MRR on a labelled question set ([20-rag lesson 0002](LLM101/20-rag/lessons/0002-making-rag-good.html))

**Capstone:** a chunking benchmark on my own documents: four chunkers, one eval set, one table of results and a recommendation.

---

## Suggested order

1. **Semantic chunking**: smallest, builds directly on 20-rag, quick win
2. **NLP**: fills in the foundations under embeddings and retrieval
3. **Rust**: runs in parallel as a "different muscle" track
4. **nanochat**: the capstone that uses everything above

To start a track: create its folder here, `cd` into it, and run `/teach <topic>`.
