# LLM101

ML-engineering interview prep, built with the `/teach` method. Open `index.html` in a browser.

Each topic folder holds `MISSION.md`, `RESOURCES.md`, `NOTES.md`, `learning-records/`, `lessons/`, `exercises/`, `reference/` and topic-specific `assets/`. Shared stylesheet and quiz widget: `assets/`.

Run an exercise from the repo root: `uv run python learnzone/LLM101/<topic>/exercises/<file>.py`


## Architecture

| # | Topic | Lessons | Exercises |
|---|---|---|---|
| 01 | [KV Caching](01-kv-caching/) | [0001](01-kv-caching/lessons/0001-why-cache-k-and-v.html)<br>[0002](01-kv-caching/lessons/0002-prefill-and-decode.html)<br>[0003](01-kv-caching/lessons/0003-kv-cache-memory.html) | `l0001_cache_equivalence.py`<br>`l0002_prefill_decode.py`<br>`l0003_kv_memory.py` |
| 02 | [Attention: MQA, GQA, MLA](02-attention-mqa-gqa-mla/) | [0001](02-attention-mqa-gqa-mla/lessons/0001-mha-mqa-gqa.html)<br>[0002](02-attention-mqa-gqa-mla/lessons/0002-mla-latent-attention.html) | `l0001_gqa_forward.py`<br>`l0002_mla_absorption.py` |
| 03 | [Linear Attention (KDA)](03-linear-attention-kda/) | [0001](03-linear-attention-kda/lessons/0001-linear-attention-as-an-rnn.html)<br>[0002](03-linear-attention-kda/lessons/0002-gating-delta-rule-and-kda.html) | `l0001_parallel_vs_recurrent.py`<br>`l0002_delta_rule_step.py` |
| 04 | [Transformers](04-transformers/) | [0001](04-transformers/lessons/0001-one-decoder-block.html)<br>[0002](04-transformers/lessons/0002-counting-parameters-and-flops.html) | `l0001_decoder_forward.py`<br>`l0002_param_flop_calculator.py` |
| 05 | [FlashAttention](05-flashattention/) | [0001](05-flashattention/lessons/0001-why-attention-is-memory-bound.html)<br>[0002](05-flashattention/lessons/0002-tiling-and-online-softmax.html) | `l0001_hbm_bytes.py`<br>`l0002_online_softmax_attention.py` |
| 06 | [RMSNorm, SwiGLU](06-rmsnorm-swiglu/) | [0001](06-rmsnorm-swiglu/lessons/0001-layernorm-vs-rmsnorm.html)<br>[0002](06-rmsnorm-swiglu/lessons/0002-swiglu-and-the-two-thirds-rule.html) | `l0001_layernorm_vs_rmsnorm.py`<br>`l0002_swiglu_ffn.py` |
| 07 | [RoPE / NoPE embeddings](07-rope-nope-embeddings/) | [0001](07-rope-nope-embeddings/lessons/0001-rope-rotate-q-and-k.html)<br>[0002](07-rope-nope-embeddings/lessons/0002-nope-and-stretching-rope.html) | `l0001_rope_relative.py`<br>`l0002_position_interpolation.py` |
| 08 | [Dense vs Mixture of Experts](08-dense-vs-moe/) | [0001](08-dense-vs-moe/lessons/0001-the-moe-layer.html)<br>[0002](08-dense-vs-moe/lessons/0002-making-moe-work.html) | `l0001_top2_moe.py`<br>`l0002_switch_balance_loss.py` |

## Training

| # | Topic | Lessons | Exercises |
|---|---|---|---|
| 09 | [Pretraining vs finetuning](09-pretraining-vs-finetuning/) | [0001](09-pretraining-vs-finetuning/lessons/0001-pretraining.html)<br>[0002](09-pretraining-vs-finetuning/lessons/0002-finetuning.html) | `l0001_chinchilla_loss.py`<br>`l0002_lora_sft.py` |
| 10 | [RLHF](10-rlhf/) | [0001](10-rlhf/lessons/0001-three-stages-and-bradley-terry.html)<br>[0002](10-rlhf/lessons/0002-the-rl-step-kl-and-ppo.html) | `l0001_bradley_terry.py`<br>`l0002_kl_reward_and_ppo.py` |
| 11 | [DPO](11-dpo/) | [0001](11-dpo/lessons/0001-from-rlhf-to-dpo.html)<br>[0002](11-dpo/lessons/0002-dpo-in-practice.html) | `l0001_dpo_loss.py`<br>`l0002_dpo_gradient_weights.py` |
| 12 | [KL Divergence](12-kl-divergence/) | [0001](12-kl-divergence/lessons/0001-kl-definition-and-direction.html)<br>[0002](12-kl-divergence/lessons/0002-kl-in-llm-training.html) | `l0001_kl_cross_entropy.py`<br>`l0002_kl_estimators.py` |

## Evaluation

| # | Topic | Lessons | Exercises |
|---|---|---|---|
| 13 | [How to evaluate a model](13-evaluation/) | [0001](13-evaluation/lessons/0001-automatic-evaluation.html)<br>[0002](13-evaluation/lessons/0002-evals-from-real-failures.html) | `l0001_perplexity_passk.py`<br>`l0002_elo_bootstrap.py` |

## Distributed training

| # | Topic | Lessons | Exercises |
|---|---|---|---|
| 14 | [Data Parallel](14-data-parallel/) | [0001](14-data-parallel/lessons/0001-replicate-split-average.html)<br>[0002](14-data-parallel/lessons/0002-making-dp-efficient.html) | `l0001_dp_equals_big_batch.py`<br>`l0002_ring_all_reduce.py` |
| 15 | [Tensor Parallel](15-tensor-parallel/) | [0001](15-tensor-parallel/lessons/0001-split-a-matmul.html)<br>[0002](15-tensor-parallel/lessons/0002-attention-and-communication.html) | `l0001_shard_mlp.py`<br>`l0002_shard_attention.py` |
| 16 | [Pipeline Parallel](16-pipeline-parallel/) | [0001](16-pipeline-parallel/lessons/0001-split-the-model-pipeline-it.html)<br>[0002](16-pipeline-parallel/lessons/0002-one-forward-one-backward.html) | `l0001_gpipe_schedule.py`<br>`l0002_one_f_one_b.py` |
| 17 | [FSDP (ZeRO)](17-fsdp-zero/) | [0001](17-fsdp-zero/lessons/0001-where-training-memory-goes.html)<br>[0002](17-fsdp-zero/lessons/0002-how-fsdp-runs.html) | `l0001_zero_memory.py`<br>`l0002_sharded_sgd.py` |

## Other

| # | Topic | Lessons | Exercises |
|---|---|---|---|
| 18 | [BPE (tokenization)](18-bpe-tokenization/) | [0001](18-bpe-tokenization/lessons/0001-why-subword-and-bpe-training.html)<br>[0002](18-bpe-tokenization/lessons/0002-encoding-and-quirks.html) | `l0001_train_bpe.py`<br>`l0002_encode_decode.py` |
| 19 | [Quantization](19-quantization/) | [0001](19-quantization/lessons/0001-number-formats-and-int8.html)<br>[0002](19-quantization/lessons/0002-quantizing-llms.html) | `l0001_int8_quantization.py`<br>`l0002_group_int4_smoothquant.py` |
| 20 | [RAG](20-rag/) | [0001](20-rag/lessons/0001-the-rag-pipeline.html)<br>[0002](20-rag/lessons/0002-making-rag-good.html) | `l0001_chunk_and_retrieve.py`<br>`l0002_retrieval_metrics.py` |
