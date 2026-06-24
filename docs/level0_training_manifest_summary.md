# Level0 Training Manifest Summary

This manifest is a conservative filter over `tasks/level0`; it does not replace the benchmark task layout.

Canonical task IDs use `stable_sha256_permutation_no_raw_shape_name` so manifest-only consumers can avoid raw shape-bearing task names.

## Tier Counts

| tier | count |
|---|---:|
| training_ready | 1648 |
| legacy_reference | 13 |

## Source Symbol Counts

| source_symbol | count |
|---|---:|
| bsa_sparse_attention_v3 | 200 |
| eplb_greedy | 200 |
| npu_rms_norm_dynamic_quant | 200 |
| npu_hamming_dist_top_k | 200 |
| npu_ngram_spec_decode | 200 |
| bgmv_expand | 140 |
| sgmv_expand | 125 |
| causal_conv1d_fn | 114 |
| indexer_compress_epilog_v2 | 105 |
| sgmv_shrink | 90 |
| kv_compress_epilog | 74 |
| legacy | 13 |

## Source Family Counts

| source_family | count |
|---|---:|
| lora_serving | 355 |
| DiffusionSparseAttention | 200 |
| MoeScheduler | 200 |
| NormalizationFusion | 200 |
| RetrievalSampling | 200 |
| SamplerSpecDecode | 200 |
| DsaSparseIndex | 179 |
| StateSpaceGdn | 114 |
| legacy_reference | 13 |

## Default Training Source Allowlist

| source_symbol | current_count |
|---|---:|
| bgmv_expand | 140 |
| bsa_sparse_attention_v3 | 200 |
| causal_conv1d_fn | 114 |
| eplb_greedy | 200 |
| indexer_compress_epilog_v2 | 105 |
| kv_compress_epilog | 74 |
| legacy | 13 |
| npu_hamming_dist_top_k | 200 |
| npu_ngram_spec_decode | 200 |
| npu_rms_norm_dynamic_quant | 200 |
| sgmv_expand | 125 |
| sgmv_shrink | 90 |

## Reserved Semantic-Review Source Symbols

These symbols are recognized as future candidates only. They must stay out of the default training set until a review promotes them into the training-ready allowlist.

| source_symbol | current_count |
|---|---:|
| DiTBlockCache | 0 |
| KvCacheAffinityPolicy | 0 |
| PrefixCacheExecutor | 0 |
| W4A4MXFP4DualQuantLinear | 0 |
| W4A4QuantLinear | 0 |
| W8A8MXFP8QuantLinear | 0 |
| W8A8QuantLinear | 0 |
| W8A8TimeStepQuantLinear | 0 |
| npu_dispatch_ffn_combine | 0 |
| npu_kv_quant_sparse_attn_sharedkv | 0 |
| npu_lightning_indexer | 0 |
| npu_quant_lightning_indexer | 0 |
| npu_recurrent_gated_delta_rule | 0 |
| triton_split_qkv_rmsnorm_mrope | 0 |

## Pinned Upstream Source Refs

| repo | url | commit |
|---|---|---|
| `vllm-ascend` | `https://github.com/vllm-project/vllm-ascend.git` | `a63d03fc42aa87f0466c74966e62726b2dd4d800` |
| `MindIE-SD` | `https://github.com/Ascend/MindIE-SD.git` | `3c29c510eeb406e4e66ec5a58e60d94a63d3ae42` |

Every non-legacy record keeps both human-readable `upstream_anchors` and machine-checkable `upstream_anchor_refs` with repo, URL, commit, and path.

## Guidance

- Use only records with `training_ready=true` for training data by default.
- Reserved semantic-review symbols must be promoted through source review before they can appear in the default `tasks/level0` training set.
- Prefer `canonical_task_id` for training/evaluation views that should not expose raw shape-bearing task names.
- Use `source_family` for source-family balancing and split checks before reading the heavier policy file.
- `reference_scope` distinguishes CPU/local golden coverage from real Ascend hardware truth.
- `hardware_aligned=false` means the record has not yet been proven against NPU execution.
- Require `upstream_anchor_refs` for non-legacy materialized records; bare anchor paths alone are not enough for traceability.
- Tasks requiring upstream-semantic review are pruned from the default `tasks/level0` training set until promoted.
- Cross-directory duplicate signatures have been pruned from `tasks/level0`.
