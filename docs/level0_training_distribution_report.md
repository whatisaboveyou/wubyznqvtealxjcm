# Level0 Training Data Distribution Report

This report is generated from `docs/level0_training_manifest.jsonl` and the current `tasks/level0` five-file directories.

## Summary

- task_records: 1661
- case_records: 33220
- optional_input_case_count: 4167
- weak_unique_shape_tasks_le_3: 0
- same_task_shape_signature_reuse_tasks: 32
- same_task_shape_signature_reuse_extra_cases: 144
- same_source_shape_signature_reuse_groups: 45
- same_source_shape_signature_reuse_extra_cases: 144
- dominant_source_symbol_share: 0.120409
- dominant_category_share: 0.213727

## Source Symbols

| source_symbol | tasks | cases | pinned refs |
|---|---:|---:|---|
| `bsa_sparse_attention_v3` | 200 | 4000 | `MindIE-SD@3c29c510eeb4, vllm-ascend@a63d03fc42aa` |
| `eplb_greedy` | 200 | 4000 | `MindIE-SD@3c29c510eeb4, vllm-ascend@a63d03fc42aa` |
| `npu_rms_norm_dynamic_quant` | 200 | 4000 | `vllm-ascend@a63d03fc42aa` |
| `npu_hamming_dist_top_k` | 200 | 4000 | `vllm-ascend@a63d03fc42aa` |
| `npu_ngram_spec_decode` | 200 | 4000 | `vllm-ascend@a63d03fc42aa` |
| `bgmv_expand` | 140 | 2800 | `vllm-ascend@a63d03fc42aa` |
| `sgmv_expand` | 125 | 2500 | `vllm-ascend@a63d03fc42aa` |
| `causal_conv1d_fn` | 114 | 2280 | `vllm-ascend@a63d03fc42aa` |
| `indexer_compress_epilog_v2` | 105 | 2100 | `vllm-ascend@a63d03fc42aa` |
| `sgmv_shrink` | 90 | 1800 | `vllm-ascend@a63d03fc42aa` |
| `kv_compress_epilog` | 74 | 1480 | `vllm-ascend@a63d03fc42aa` |
| `legacy` | 13 | 260 | `local legacy` |

## Categories

| category | tasks | cases |
|---|---:|---:|
| `LoraServing` | 355 | 7100 |
| `DiffusionSparseAttention` | 200 | 4000 |
| `MoeScheduler` | 200 | 4000 |
| `NormalizationFusion` | 200 | 4000 |
| `RetrievalSampling` | 200 | 4000 |
| `SamplerSpecDecode` | 200 | 4000 |
| `DsaSparseIndex` | 179 | 3580 |
| `StateSpaceGdn` | 114 | 2280 |
| `LinearAttentionStateUpdate` | 3 | 60 |
| `LoRA` | 3 | 60 |
| `SequenceScan` | 2 | 40 |
| `Attention` | 1 | 20 |
| `LocalSequenceMixing` | 1 | 20 |
| `LinearAttention` | 1 | 20 |
| `FusedComposite` | 1 | 20 |
| `MoEFusion` | 1 | 20 |

## DTypes

| dtype | count |
|---|---:|
| `int32` | 64690 |
| `float32` | 29217 |
| `float16` | 16913 |
| `bfloat16` | 16809 |
| `uint8` | 12000 |
| `null` | 8651 |
| `int8` | 4000 |
| `int64` | 60 |

## Attr Keys

| attr | count | value classes |
|---|---:|---|
| `scale` | 5920 | `float:4047, int:1873` |
| `slice_offset` | 5340 | `int:5340` |
| `slice_size` | 5340 | `int:5340` |
| `chunk_size` | 4020 | `int:4020` |
| `epsilon` | 4020 | `float:4020` |
| `pool_size` | 4000 | `int:4000` |
| `sparsity` | 4000 | `float:3667, int:333` |
| `input_layout` | 4000 | `int:4000` |
| `protect_first_frame` | 4000 | `int:4000` |
| `txt_len` | 4000 | `int:4000` |
| `algorithm_type` | 4000 | `int:4000` |
| `world_size` | 4000 | `int:4000` |
| `expert_num` | 4000 | `int:4000` |
| `max_move` | 4000 | `int:4000` |
| `redundant` | 4000 | `int:4000` |
| `smooth_scale_present` | 4000 | `int:4000` |
| `beta_present` | 4000 | `int:4000` |
| `max_seq_len` | 4000 | `int:4000` |
| `sink` | 4000 | `int:4000` |
| `recent` | 4000 | `int:4000` |
| `support_offload` | 4000 | `int:4000` |
| `topN` | 4000 | `int:4000` |
| `vocab_size` | 4000 | `int:4000` |
| `min_n` | 4000 | `int:4000` |
| `max_n` | 4000 | `int:4000` |
| `k` | 4000 | `int:4000` |
| `layout` | 3580 | `int:3580` |
| `quant_mode` | 3420 | `int:3420` |
| `round_scale_flag` | 3420 | `int:3420` |
| `quant_group_size` | 3420 | `int:3420` |
| `activation` | 2280 | `int:2280` |
| `pad_slot_id` | 2280 | `int:2280` |
| `zero_length_segment_policy` | 1800 | `int:1800` |
| `adapter_index_policy` | 1800 | `int:1800` |
| `block_size` | 20 | `int:20` |
| `kernel_size` | 20 | `int:20` |

## Shape Rank Patterns

| input rank pattern | cases |
|---|---:|
| `2,1,1,1` | 6403 |
| `2,3,1,1,2` | 4300 |
| `2,2` | 4000 |
| `3,3,1` | 3580 |
| `4,4,4,4,1,1` | 3000 |
| `2,2,2,1,2,2,2` | 3000 |
| `2,3,1,2` | 2832 |
| `3,2,1,3,1,1,1` | 1710 |
| `4,4,4,null,1,1` | 1000 |
| `2,2,2,1,null,null,null` | 1000 |
| `2,1,null,1` | 796 |
| `2,1,1,null` | 597 |
| `3,2,null,null,null,null,null` | 570 |
| `2,1,null,null` | 204 |
| `4,4,4` | 40 |
| `3,2,1` | 20 |
| `3,3` | 20 |
| `4,4,4,3` | 20 |
| `4,4,4,3,4` | 20 |
| `4,4,4,3,3,4` | 20 |
| `3,3,3,1` | 20 |
| `3,3,2` | 20 |
| `2,2,2` | 20 |
| `2,3,1` | 12 |
| `2,4,1,2` | 8 |
| `2,4,1` | 8 |

## Shape Signature Stats

| metric | value |
|---|---:|
| `min` | 4 |
| `median` | 20 |
| `p10` | 20.0 |
| `p90` | 20.0 |
| `max` | 20 |
| `weak_tasks_le_3` | 0 |
