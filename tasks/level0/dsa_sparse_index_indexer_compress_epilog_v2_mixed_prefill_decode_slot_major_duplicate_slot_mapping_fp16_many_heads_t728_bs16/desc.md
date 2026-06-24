# DsaSparseIndexIndexerCompressEpilogV2MixedPrefillDecodeSlotMajorDuplicateSlotMappingFp16ManyHeadsT728Bs16 Operator API

## Overview

Materialized Level0 task from `vllm-ascend` `indexer_compress_epilog_v2`.

## Source Semantics

- Family: `dsa_sparse_index`
- Source path: `upstream/vllm-ascend/vllm_ascend/attention/dsa_v1.py`
- Sequence/layout/edge: `mixed_prefill_decode` / `slot_major` / `duplicate_slot_mapping`

## Contract

- Inputs: `indexer_compress_cache[Slots,Group,D], x[T,Group,D], slot_mapping[T]`
- Outputs: `indexer_compress_cache_mutated_inplace[Slots,Group,D]`

## Case Strategy

20 public cases vary duplicate_slot_mapping, slot_major, and mixed_prefill_decode while exercising contract fields [slot_mapping]. Include a small readable case where slot_mapping contains duplicate slot ids; mutated cache slot contents follow deterministic duplicate handling; two tokens map to the same compression slot and the mutated in-place cache must follow deterministic overwrite semantics. The reference must numerically check outputs [indexer_compress_cache_mutated_inplace[Slots,Group,D]], not only the primary tensor.

## Golden Code

See `golden.py` in this directory.
