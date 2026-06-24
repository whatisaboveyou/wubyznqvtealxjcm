# DsaSparseIndexIndexerCompressEpilogV2MixedPrefillDecodeSlotMajorTailBlockFp16ManyHeadsT372Bs16 Operator API

## Overview

Materialized Level0 task from `vllm-ascend` `indexer_compress_epilog_v2`.

## Source Semantics

- Family: `dsa_sparse_index`
- Source path: `upstream/vllm-ascend/vllm_ascend/attention/dsa_v1.py`
- Sequence/layout/edge: `mixed_prefill_decode` / `slot_major` / `tail_block`

## Contract

- Inputs: `indexer_compress_cache[Slots,Group,D], x[T,Group,D], slot_mapping[T]`
- Outputs: `indexer_compress_cache_mutated_inplace[Slots,Group,D]`

## Case Strategy

20 public cases vary tail_block, slot_major, and mixed_prefill_decode while exercising contract fields [x, slot_mapping, indexer_compress_cache]. Include a small readable case where tokens % block_size != 0; only valid tail x rows write through slot_mapping; the final compression block is partial and only valid x rows write their mapped cache slots. The reference must numerically check outputs [indexer_compress_cache_mutated_inplace[Slots,Group,D]], not only the primary tensor.

## Golden Code

See `golden.py` in this directory.
