# Level0 Materialized Reference Semantics

This note records the semantic contract for the default `tasks/level0`
materialized training set. It is intentionally conservative: the current
verifier proves that each task wrapper is deterministic and agrees with the
independent CPU reference in `tasks/level0/verify_level0_cases.py`; it does not
prove bit-for-bit equivalence with Ascend hardware.

## Current Scope

The default Level0 tree contains 1661 task directories:

| tier | dirs | use |
|---|---:|---|
| training_ready | 1648 | Materialized wrappers with explicit CPU references. |
| legacy_reference | 13 | Original Level0 tasks with local golden references. |

The materialized training-ready set currently covers these source symbols:

| source symbol | dirs | upstream anchor checked | CPU reference coverage | residual risk |
|---|---:|---|---|---|
| `bsa_sparse_attention_v3` | 200 | `MindIE-SD/mindiesd/layers/flash_attn/sparse_flash_attn_rf_v3.py`, `vllm-ascend/csrc/torch_binding.cpp`, `vllm-ascend/csrc/torch_binding_meta.cpp` | CPU attention with generated block mask applied to the attention scores, `pool_size`, `sparsity`, `scale`, canonical `input_layout=0`, `protect_first_frame`, `txt_len`, and int32 `latent_shape_q/k` hints for first-frame mask protection. | RFv3 fused-kernel side effects and layout-1 behavior remain hardware-alignment work. |
| `eplb_greedy` | 200 | `MindIE-SD/mindiesd/eplb/greedy_algorithm.py`, `vllm-ascend/csrc/torch_binding.cpp`, `vllm-ascend/csrc/torch_binding_meta.cpp` | Greedy device-load ordering with `algorithm_type`, `world_size`, `expert_num`, `max_move`, `redundant`; even `algorithm_type` values choose heaviest-device-first CPU ordering and odd values choose lightest-device-first. | Distributed placement side effects are approximated. |
| `npu_rms_norm_dynamic_quant` | 200 | `csrc/torch_binding.cpp`, `csrc/torch_binding_meta.cpp` | RMSNorm over last dim, optional `smooth_scale`, optional `beta`, `epsilon`, int8 dynamic quant and scale output. | Uses PyTorch round/clamp; exact NPU rounding mode is not proven. |
| `npu_hamming_dist_top_k` | 200 | `vllm_ascend/attention/kvcomp_attn/attention_utils.py`, `csrc/torch_binding.cpp`, `csrc/torch_binding_meta.cpp` | Byte-wise Hamming distance, `topN` output width, `seq_len`, `block_table`, `mask`, `indices`, `sink`, `recent`, `chunk_size`, offload rope cache fallback. | Sparse attention integration side effects and hardware tie-breaking are not proven. |
| `npu_ngram_spec_decode` | 200 | `csrc/torch_binding.cpp`, `csrc/torch_binding_meta.cpp` | Token mutation and draft-token generation with `vocab_size`, `min_n`, `max_n`, `k`; `all_rejected` cases force `discard_request_mask` to nonzero. | Speculative decoding sampler integration is approximated. |
| `bgmv_expand` | 140 | `vllm_ascend/lora/lora_ops.py`, `csrc/torch_binding.cpp`, `csrc/torch_binding_meta.cpp` | Per-token LoRA B projection into `y`, adapter id skip for invalid ids, `slice_offset`, `slice_size`. | Does not execute AscendC kernel; assumes host-side tensor layout matches generated cases. |
| `sgmv_expand` | 125 | `vllm_ascend/lora/lora_ops.py`, `csrc/torch_binding.cpp`, `csrc/torch_binding_meta.cpp` | Segment-wise LoRA B projection by `seq_len` and `lora_indices`, `slice_offset`, `slice_size`. | Does not model stream scheduling or hardware accumulation order. |
| `causal_conv1d_fn` | 114 | `vllm_ascend/_310p/ops/causal_conv1d.py`, `csrc/torch_binding.cpp` | Causal grouped 1D convolution, optional bias, SiLU activation, cache update through `cache_indices`, `pad_slot_id` skip. | Varlen `query_start_loc` and `has_initial_state` are approximated by generated case structure rather than fully mirroring the upstream Python implementation. |
| `indexer_compress_epilog_v2` | 105 | `vllm_ascend/device/device_op.py`, `csrc/torch_binding.cpp`, `csrc/torch_binding_meta.cpp` | Slot scatter into cache, `layout`, per-group quant/dequant approximation, rounded scale flag. | Actual fused fp8 scale-cache behavior is approximated. |
| `sgmv_shrink` | 90 | `vllm_ascend/lora/lora_ops.py`, `csrc/torch_binding.cpp` | Segment-wise LoRA A projection by `seq_len`, `scale`, adapter index policies used by generated cases, zero-length segment policy. | Extra generated policies are benchmark-side stress controls, not upstream API flags. |
| `kv_compress_epilog` | 74 | `vllm_ascend/device/device_op.py`, `csrc/torch_binding.cpp`, `csrc/torch_binding_meta.cpp` | Slot scatter into KV cache, `layout`, `quant_group_size`, `quant_mode`, `round_scale_flag`. | Actual compressed cache packing and hardware rounding are approximated. |

`docs/level0_training_manifest.jsonl` carries the same risk boundary per task:

| field | meaning |
|---|---|
| `reference_scope` | `cpu_reference` for materialized wrappers, `local_legacy_golden` for original local tasks. |
| `hardware_aligned` | `false` until an Ascend/NPU execution check records the same public cases. |
| `semantic_risk` | Short per-symbol warning for downstream training filters and reviewers. |
| `upstream_anchors` | Source files inspected while deriving the CPU reference contract. |
| `upstream_anchor_refs` | Machine-checkable repo, URL, commit, and file path for each non-legacy anchor. |

The `upstream_anchors` paths remain readable hints, while
`upstream_anchor_refs` pins the inspected source snapshots:

| repo | URL | commit |
|---|---|---|
| `vllm-ascend` | `https://github.com/vllm-project/vllm-ascend.git` | `a63d03fc42aa87f0466c74966e62726b2dd4d800` |
| `MindIE-SD` | `https://github.com/Ascend/MindIE-SD.git` | `3c29c510eeb406e4e66ec5a58e60d94a63d3ae42` |

The training-artifact audit rejects non-legacy records that only carry bare
paths without the pinned repo URL, commit, and file path metadata.

## Required Gates

Before treating a Level0 snapshot as training-ready, run all of these from the
repository root in WSL. Set `LEVEL0_PYTHON` to a Python interpreter with
`torch` installed when the default `python3` is not sufficient:

```bash
LEVEL0_PYTHON=${LEVEL0_PYTHON:-python3}
$LEVEL0_PYTHON scripts/audit_level0_quality.py --strict
PYTHONDONTWRITEBYTECODE=1 $LEVEL0_PYTHON tasks/level0/verify_level0_cases.py
PYTHONDONTWRITEBYTECODE=1 $LEVEL0_PYTHON scripts/export_level0_training_prompts.py \
  --jsonl-out docs/level0_training_prompt_sample.jsonl \
  --summary-out docs/level0_training_prompt_summary.md \
  --sample-per-source 1 \
  --name-view canonical
PYTHONDONTWRITEBYTECODE=1 $LEVEL0_PYTHON scripts/export_level0_training_prompts.py \
  --default-training-mainset \
  --sample-per-source 0 \
  --jsonl-out /tmp/level0_training_prompts.train.jsonl \
  --summary-out /tmp/level0_training_prompt_train_summary.md \
  --name-view canonical
PYTHONDONTWRITEBYTECODE=1 $LEVEL0_PYTHON scripts/build_level0_training_distribution_report.py
PYTHONDONTWRITEBYTECODE=1 $LEVEL0_PYTHON scripts/audit_level0_training_artifacts.py --strict \
  --default-training-prompt-export /tmp/level0_training_prompts.train.jsonl
scripts/check_level0_training_ready.sh
scripts/run_claude_level0_review.sh
```

The strict audit now checks:

| gate | required result |
|---|---|
| five-file layout | every task dir has `cases.csv`, `cases.yaml`, `desc.md`, `golden.py`, `proto.yaml` |
| no staging bank | no `cann_extreme_training_bank` under `tasks/level0` |
| no materialized marker | zero `.materialized_from_level0_bank` files |
| no duplicate cases | `duplicate_case_dirs = 0` |
| no weak shape collapse | `weak_case_dirs_ignore_first_dim_le_3 = 0` |
| no cross-dir duplicate signature | `duplicate_signature_groups = 0` |
| reference coverage | `reference_unready_dirs = 0` |
| attr coverage | `unhandled_attr_dirs = 0` |
| wrapper import | `entrypoint_import_failures = 0` |
| independent entrypoint | `entrypoint_name_mismatches = 0` |
| runtime metadata | `materialized_metadata_failures = 0` |
| scalar attr schema | `proto_attr_type_mismatch_dirs = 0` |
| SGMV segment controls | `segment_value_mismatch_dirs = 0` |

The training-artifact audit checks the layer above the raw task layout:
`tasks/level0`, `docs/level0_training_manifest.jsonl`,
`docs/level0_training_policy.jsonl`, `docs/level0_training_prompt_sample.jsonl`,
the complete default training prompt export, and the latest verifier log must
agree on task membership, case counts, risk fields, source/category caps, case
splits, wrapper/legacy file weights, prompt file hashes, and canonical id
anti-leakage controls. Canonical IDs must be a stable hash permutation rather
than manifest/source order, and the audit rejects long source/category runs when
records are sorted by canonical id.
`docs/level0_training_distribution_report.md` records the source/category,
dtype, attr, optional-input, and shape-signature distribution used for the
training-data review.

Before pushing a refreshed snapshot, run `scripts/check_level0_training_ready.sh`.
It checks the latest successful Claude review age, regenerates the review prompt
sample and complete default training prompt export, and reruns the strict
structure/training-artifact gates. Use `--full-verify` when `tasks/level0` task
content changed and the verifier log needs to be refreshed.

## What The Verifier Proves

`tasks/level0/verify_level0_cases.py` creates deterministic CPU tensors from
each public case and compares the task `golden.py` output against an independent
CPU implementation keyed by `SOURCE_SYMBOL`.

It proves:

- output shape, dtype, finiteness, determinism, and value agreement with the CPU
  reference for all public cases;
- `golden.py` wrappers can load the shared materialized runtime;
- generated attrs are actually consumed by the registered CPU reference.

It does not prove:

- exact AscendC kernel equivalence;
- exact NPU rounding behavior for fp8/int8 paths;
- scheduling, stream, or cache side effects outside the generated tensor inputs;
- private hidden case behavior beyond the published `cases.yaml` shapes and
  attrs.

## Hardware Probe Log

Current hardware alignment status on 2026-06-18:

| target | result |
|---|---|
| local WSL venv | `torch 2.12.0+cpu`; `torch_npu` is not installed. |
| local `npu-smi` | no `npu-smi` binary/output available. |
| `ssh magicserver` | reachable as `featurize`; reports `torch 2.2.2+cu121`, no `npu-smi`, and no `torch_npu`. |

Because no Ascend/NPU execution path was available in this run, every manifest
record keeps `hardware_aligned=false`.

## Diversity Status

The current default set is structurally valid and less imbalanced than the
1270-dir snapshot. The latest promotion adds 391 more
non-LoRA/non-StateSpace tasks selected by the cross-directory signature gate,
exhausting the remaining non-duplicate bank candidates for
`npu_rms_norm_dynamic_quant`, `npu_hamming_dist_top_k`,
`npu_ngram_spec_decode`, `eplb_greedy`, and `bsa_sparse_attention_v3`.
It brings `lora_serving_share` to about 0.2137,
`lora_plus_state_space_share` to about 0.2824, and
`dominant_source_symbol_share` to about 0.1204:

| group | dirs |
|---|---:|
| `LoraServing` | 355 |
| `DiffusionSparseAttention` | 200 |
| `MoeScheduler` | 200 |
| `NormalizationFusion` | 200 |
| `RetrievalSampling` | 200 |
| `SamplerSpecDecode` | 200 |
| `DsaSparseIndex` | 179 |
| `StateSpaceGdn` | 114 |
| all other categories | 13 |

This imbalance is visible in `scripts/audit_level0_quality.py` as:

- `lora_serving_share`
- `lora_plus_state_space_share`
- `dominant_source_symbol_share`
- `dominant_category_share`

New non-LoRA task promotion should require the same evidence as the current
training-ready set: explicit source-symbol CPU reference, attr coverage in the
strict audit, all-case verifier pass, and a fresh Claude review.
