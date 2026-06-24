# Level0 Training Prompt Export Summary

This prompt export is a training view over the benchmark task directories. It does not replace the original CANN Bench five-file layout.

## Export Settings

- schema_version: `level0_review_prompt_v1`
- prompt_name_view: `canonical`
- jsonl: `docs/level0_training_prompt_sample.jsonl`
- selection_profile: `review_or_custom_export`
- selected_records: 12
- policy_records: 1661
- include_by_default_policy_records: 1330
- default_training_mainset_policy_records: 1330
- selected_records_all_include_by_default: `false`
- selected_records_all_task_split_train: `false`
- default_training_mainset_only: `false`
- complete_default_training_mainset: `false`
- sample_per_source: 1
- limit: 0
- include_splits: `all`
- prompt_contains_all_required_files: `true`
- raw_task_absent_in_canonical_user_prompts: `true`
- risk_fields_present_in_all_records: `true`
- risk_fields_visible_in_user_prompts: `true`
- prompt_file_weights_match_targets: `true`
- usage_boundary_targets_present: `true`

## Prompt Contract

- The user prompt contains `desc.md`, `proto.yaml`, `cases.yaml`, `cases.csv`, and `golden.py` as explicit file sections.
- The default canonical view renders file paths under `tasks/level0/<canonical_task_id>/...` and replaces exact raw task-name mentions inside prompt file content.
- The assistant target is compact JSON containing `verdict`, `training_usage_boundary`, `risk_fields`, `file_weights`, `share_controls`, `task_split`, and case-level holdout hints.
- `risk_fields.upstream_anchor_refs` carries repo, URL, commit, and path for non-legacy upstream-derived records.
- Review/custom exports may intentionally include eval holdouts; only the `default_training_mainset` profile is expected to have all selected records marked `include_by_default=true`.
- For the default training mainset, export with `--default-training-mainset --sample-per-source 0`; the exporter rejects sampling or limiting in this mode so the mainset cannot be silently truncated.
- Full export command:

```bash
PYTHONDONTWRITEBYTECODE=1 $LEVEL0_PYTHON scripts/export_level0_training_prompts.py \
  --jsonl-out /tmp/level0_training_prompts.review.jsonl \
  --summary-out /tmp/level0_training_prompt_summary.md
```

```bash
PYTHONDONTWRITEBYTECODE=1 $LEVEL0_PYTHON scripts/export_level0_training_prompts.py \
  --default-training-mainset \
  --sample-per-source 0 \
  --jsonl-out /tmp/level0_training_prompts.train.jsonl \
  --summary-out /tmp/level0_training_prompt_train_summary.md
```

```bash
PYTHONDONTWRITEBYTECODE=1 $LEVEL0_PYTHON scripts/audit_level0_training_artifacts.py --strict \
  --default-training-prompt-export /tmp/level0_training_prompts.train.jsonl
```

## Prompt Size

- min_prompt_chars: 20272
- max_prompt_chars: 33528
- avg_prompt_chars: 25307.7
- min_target_chars: 2561
- max_target_chars: 3725
- avg_target_chars: 3402.2

## Source Coverage

| source_symbol | records |
|---|---:|
| `eplb_greedy` | 1 |
| `kv_compress_epilog` | 1 |
| `npu_ngram_spec_decode` | 1 |
| `indexer_compress_epilog_v2` | 1 |
| `bsa_sparse_attention_v3` | 1 |
| `bgmv_expand` | 1 |
| `sgmv_shrink` | 1 |
| `npu_rms_norm_dynamic_quant` | 1 |
| `causal_conv1d_fn` | 1 |
| `npu_hamming_dist_top_k` | 1 |
| `sgmv_expand` | 1 |
| `legacy` | 1 |

## Split Coverage

| task_split | records |
|---|---:|
| `train` | 9 |
| `eval_cross_source` | 2 |
| `eval_intra_source` | 1 |

## Selected Canonical IDs

| canonical_task_id | source_symbol | split |
|---|---|---|
| `task_000001` | `eplb_greedy` | `train` |
| `task_000002` | `kv_compress_epilog` | `eval_cross_source` |
| `task_000003` | `npu_ngram_spec_decode` | `train` |
| `task_000004` | `indexer_compress_epilog_v2` | `eval_intra_source` |
| `task_000005` | `bsa_sparse_attention_v3` | `train` |
| `task_000006` | `bgmv_expand` | `train` |
| `task_000011` | `sgmv_shrink` | `train` |
| `task_000013` | `npu_rms_norm_dynamic_quant` | `train` |
| `task_000014` | `causal_conv1d_fn` | `eval_cross_source` |
| `task_000017` | `npu_hamming_dist_top_k` | `train` |
| `task_000022` | `sgmv_expand` | `train` |
| `task_000051` | `legacy` | `train` |
