# DsaSparseIndexKvCompressEpilogMixedPrefillDecodeSlotMajorQuantRoundTieFp8E4m3fnMediumT360Bs16 Operator API

## Overview

Materialized Level0 task from `vllm-ascend` `kv_compress_epilog`.

## Source Semantics

- Family: `dsa_sparse_index`
- Source path: `upstream/vllm-ascend/vllm_ascend/device/device_op.py`
- Sequence/layout/edge: `mixed_prefill_decode` / `slot_major` / `quant_round_tie`

## Contract

- Inputs: `kv_compress_cache[Slots,Groups,D], x[T,Groups,D], slot_mapping[T], quant_group_size`
- Outputs: `kv_compress_cache_mutated_inplace[Slots,Groups,D]`

## Case Strategy

20 public cases vary quant_round_tie, slot_major, and mixed_prefill_decode while exercising contract fields [round_scale_flag, quant_group_size, kv_compress_cache, x]. Include a small readable case where values are exactly half-way between quant bins; round_scale_flag changes updated quant cache values; values land exactly halfway between quant bins and round_scale_flag controls the stored int8 value. The reference must numerically check outputs [kv_compress_cache_mutated_inplace[Slots,Groups,D]], not only the primary tensor.

## Golden Code

See `golden.py` in this directory.
