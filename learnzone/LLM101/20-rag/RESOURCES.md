# RAG Resources

## Knowledge

- [Paper: Lewis et al., "Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks" (NeurIPS 2020)](https://arxiv.org/abs/2005.11401)
  Names RAG: parametric memory plus a dense Wikipedia index (DPR retriever, 100-word chunks, ~21M, FAISS HNSW). Index swap updates knowledge (70%/68% matching vs 12%/4% mismatched). Use for: why RAG, provenance, updating knowledge. Fetched via ar5iv; read abstract and summary-level details, not the full paper.
- [Paper: Karpukhin et al., "Dense Passage Retrieval for Open-Domain Question Answering" (EMNLP 2020)](https://arxiv.org/abs/2004.04906)
  Dual-encoder dense retriever, dot-product similarity, 100-word passages (21,015,324), beats BM25 by 9-19% absolute top-20; indexing cost figures. Use for: bi-encoder retrieval, dense vs BM25.
- [Paper: Malkov & Yashunin, "Efficient and robust approximate nearest neighbor search using Hierarchical Navigable Small World graphs" (2016)](https://arxiv.org/abs/1603.09320)
  HNSW: multi-layer proximity graph, logarithmic scaling claim. Only the abstract was read. Use for: ANN explanation.
- [Paper: Cormack, Clarke & Buttcher, "Reciprocal Rank Fusion outperforms Condorcet and individual Rank Learning Methods" (SIGIR 2009)](http://cormack.uwaterloo.ca/cormacksigir09-rrf.pdf)
  Two-page paper: formula, k = 60 fixed in a pilot and "not critical", beats Condorcet, CombMNZ and best single system by 4-5% on average. Read in full. Use for: rank fusion.
- [Blog: Anthropic, "Introducing Contextual Retrieval"](https://www.anthropic.com/engineering/contextual-retrieval)
  BM25 plus embeddings plus rank fusion plus re-ranking; failure rates 5.7% to 3.7% / 2.9% / 1.9%; top-20 over top-10/5; "under 200,000 tokens, skip RAG". Use for: practical improvements, RAG vs long context.
- [Docs: Sentence-Transformers, "Retrieve & Re-Rank"](https://www.sbert.net/examples/sentence_transformer/applications/retrieve_rerank/README.html)
  Bi-encoder vs cross-encoder, two-stage pipeline. Use for: re-ranking.
- [Paper: Gao et al., "Precise Zero-Shot Dense Retrieval without Relevance Labels" (HyDE, 2022)](https://arxiv.org/abs/2212.10496)
  Query rewriting by hypothetical documents. Only the abstract was read.
- [Paper: Es et al., "Ragas: Automated Evaluation of Retrieval Augmented Generation" (2023)](https://arxiv.org/abs/2309.15217)
  Reference-free faithfulness, answer relevance, context relevance. Use for: evaluating generation.
- [Paper: Liu et al., "Lost in the Middle: How Language Models Use Long Contexts" (TACL 2023)](https://arxiv.org/abs/2307.03172)
  Position effects with 10/20/30 documents; closed-book 56.1% for GPT-3.5-Turbo. Use for: context ordering, failure modes.
- [Paper: Ovadia et al., "Fine-Tuning or Retrieval? Comparing Knowledge Injection in LLMs" (2023)](https://arxiv.org/abs/2312.05934)
  RAG consistently outperforms unsupervised fine-tuning for knowledge. Abstract only. Use for: RAG vs fine-tuning.

## Wisdom (Communities)

- [r/LocalLLaMA](https://www.reddit.com/r/LocalLLaMA/)
  Practitioners building local RAG stacks. Use for: embedding model and chunking war stories.
- [r/MachineLearning](https://www.reddit.com/r/MachineLearning/)
  Moderated, research-leaning. Use for: discussing retrieval papers and evaluation.
- [Hugging Face Forums](https://discuss.huggingface.co/)
  Use for: embedding and re-ranker model questions.

## Gaps

- No fetched source for chunk-size / overlap rules of thumb (the "10-20% overlap" figure in lesson 01 is flagged as unsourced).
- HNSW, Lewis and DPR numbers were read from ar5iv text via a summarising fetch tool, not directly from the PDFs: re-check before quoting in writing.
- Query rewriting of chat follow-ups is stated as common practice without a source.
- Fine-tuning for behaviour/format (vs facts) is a rule of thumb without a source.
- No source on vector-database internals (IVF, product quantization) beyond HNSW.
