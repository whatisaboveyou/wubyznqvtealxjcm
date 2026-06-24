# DsaSparseIndexKvCompressEpilogMixedPrefillDecodeSlotMajorDuplicateSlotMappingFp8E4m3fnPrimeT215Bs32 Operator API

## Overview

Materialized Level0 task from `vllm-ascend` `kv_compress_epilog`.

## Source Semantics

- Family: `dsa_sparse_index`
- Source path: `upstream/vllm-ascend/vllm_ascend/device/device_op.py`
- Sequence/layout/edge: `mixed_prefill_decode` / `slot_major` / `duplicate_slot_mapping`

## Contract

- Inputs: `kv_compress_cache[Slots,Groups,D], x[T,Groups,D], slot_mapping[T], quant_group_size`
- Outputs: `kv_compress_cache_mutated_inplace[Slots,Groups,D]`

## Case Strategy

20 public cases vary duplicate_slot_mapping, slot_major, and mixed_prefill_decode while exercising contract fields [slot_mapping]. Include a small readable case where slot_mapping contains duplicate slot ids; mutated cache slot contents follow deterministic duplicate handling; two tokens map to the same compression slot and the mutated in-place cache must follow deterministic overwrite semantics. The reference must numerically check outputs [kv_compress_cache_mutated_inplace[Slots,Groups,D]], not only the primary tensor.

## Golden Code

See `golden.py` in this directory.
