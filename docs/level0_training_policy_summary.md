# Level0 Training Policy Summary

This policy converts expert review guidance into training-time filters, weights, and split hints.

## Counts

- records: 1661
- default training mainset records: 1330
- source share cap: 0.10
- general category share cap: 0.18
- LoRA serving share cap: 0.18
- cross-source holdout: causal_conv1d_fn, kv_compress_epilog
- canonical id strategy: `stable_sha256_permutation_no_raw_shape_name`
- reviewed source symbols: 12

## Task Split Counts

| split | count |
|---|---:|
| `train` | 1330 |
| `eval_cross_source` | 188 |
| `eval_intra_source` | 143 |

## Reviewed Source Allowlist

| source_symbol |
|---|
| `bgmv_expand` |
| `bsa_sparse_attention_v3` |
| `causal_conv1d_fn` |
| `eplb_greedy` |
| `indexer_compress_epilog_v2` |
| `kv_compress_epilog` |
| `legacy` |
| `npu_hamming_dist_top_k` |
| `npu_ngram_spec_decode` |
| `npu_rms_norm_dynamic_quant` |
| `sgmv_expand` |
| `sgmv_shrink` |

## Source Split Counts

| source_symbol | train | eval_intra_source | eval_cross_source | intra_share |
|---|---:|---:|---:|---:|
| `bsa_sparse_attention_v3` | 183 | 17 | 0 | 0.0850 |
| `eplb_greedy` | 179 | 21 | 0 | 0.1050 |
| `npu_rms_norm_dynamic_quant` | 180 | 20 | 0 | 0.1000 |
| `npu_hamming_dist_top_k` | 177 | 23 | 0 | 0.1150 |
| `npu_ngram_spec_decode` | 182 | 18 | 0 | 0.0900 |
| `bgmv_expand` | 124 | 16 | 0 | 0.1143 |
| `sgmv_expand` | 116 | 9 | 0 | 0.0720 |
| `causal_conv1d_fn` | 0 | 0 | 114 | 0.0000 |
| `indexer_compress_epilog_v2` | 92 | 13 | 0 | 0.1238 |
| `sgmv_shrink` | 85 | 5 | 0 | 0.0556 |
| `kv_compress_epilog` | 0 | 0 | 74 | 0.0000 |
| `legacy` | 12 | 1 | 0 | 0.0769 |

## Sample Weight Distribution

| weight | count |
|---:|---:|
| 0.05361 | 183 |
| 0.053905 | 182 |
| 0.054293 | 325 |
| 0.054504 | 180 |
| 0.054808 | 179 |
| 0.055428 | 177 |
| 0.106638 | 92 |
| 1.0 | 330 |
| 1.8 | 13 |

## Default Mainset Weighted Source Shares

| source_symbol | raw_share | weighted_share | cap |
|---|---:|---:|---:|
| `bsa_sparse_attention_v3` | 0.1204 | 0.1000 | 0.10 |
| `eplb_greedy` | 0.1204 | 0.1000 | 0.10 |
| `npu_rms_norm_dynamic_quant` | 0.1204 | 0.1000 | 0.10 |
| `npu_hamming_dist_top_k` | 0.1204 | 0.1000 | 0.10 |
| `npu_ngram_spec_decode` | 0.1204 | 0.1000 | 0.10 |
| `bgmv_expand` | 0.0843 | 0.0686 | 0.10 |
| `sgmv_expand` | 0.0753 | 0.0642 | 0.10 |
| `causal_conv1d_fn` | 0.0686 | 0.0000 | 0.10 |
| `indexer_compress_epilog_v2` | 0.0632 | 0.1000 | 0.10 |
| `sgmv_shrink` | 0.0542 | 0.0470 | 0.10 |
| `kv_compress_epilog` | 0.0446 | 0.0000 | 0.10 |
| `legacy` | 0.0078 | 0.2202 | 1.80 |

Legacy is intentionally excluded from the non-legacy source share cap. Its larger effective share reflects the configured local-golden upsampling weight, not a source-cap failure.

## Default Mainset Weighted Category Shares

| category | raw_share | weighted_share | cap |
|---|---:|---:|---:|
| `LoraServing` | 0.2137 | 0.1799 | 0.18 |
| `DiffusionSparseAttention` | 0.1204 | 0.1000 | 0.18 |
| `MoeScheduler` | 0.1204 | 0.1000 | 0.18 |
| `NormalizationFusion` | 0.1204 | 0.1000 | 0.18 |
| `RetrievalSampling` | 0.1204 | 0.1000 | 0.18 |
| `SamplerSpecDecode` | 0.1204 | 0.1000 | 0.18 |
| `DsaSparseIndex` | 0.1078 | 0.1000 | 0.18 |
| `StateSpaceGdn` | 0.0686 | 0.0000 | 0.18 |
| `LinearAttentionStateUpdate` | 0.0018 | 0.0550 | 0.18 |
| `LoRA` | 0.0018 | 0.0367 | 0.18 |
| `SequenceScan` | 0.0012 | 0.0367 | 0.18 |
| `Attention` | 0.0006 | 0.0183 | 0.18 |
| `LocalSequenceMixing` | 0.0006 | 0.0183 | 0.18 |
| `LinearAttention` | 0.0006 | 0.0183 | 0.18 |
| `FusedComposite` | 0.0006 | 0.0183 | 0.18 |
| `MoEFusion` | 0.0006 | 0.0183 | 0.18 |

## Training Notes

| note | count |
|---|---:|
| `preserve_hardware_aligned_false` | 1661 |
| `downweight_materialized_golden_wrapper` | 1648 |
| `cap_source_symbol_share` | 1000 |
| `cap_lora_serving_share` | 355 |

## Recommended Use

- Use `default_training_filter.include_by_default=true` records for the default training mainset.
- Require `reviewed_source_symbol=true` and `task_split=train` for default training mainset inclusion.
- Preserve `risk_fields` in prompts or metadata.
- Require `risk_fields.upstream_anchor_refs` for non-legacy records so source traceability includes repo URL, commit, and path.
- Use `canonical_task_id` for evaluations that should not rely on long semantic task names.
- Do not sort canonical evaluation prompts by raw task name or manifest order; the canonical IDs are a stable hash permutation to avoid source-family runs.
- Use `task_split=eval_cross_source` for OOD source-family evaluation.
- Downweight materialized `golden.py` wrappers and upweight legacy local references.
- Keep `reference_scope=local_legacy_golden` visible for legacy records; they are independent local references, not the same evidence type as materialized `cpu_reference` wrappers.
