# DsaSparseIndexKvCompressEpilogSingleTokenSlotMajorTailBlockFp8E4m3fnManyHeadsT1302Bs8 Operator API

## Overview

Materialized Level0 task from `vllm-ascend` `kv_compress_epilog`.

## Source Semantics

- Family: `dsa_sparse_index`
- Source path: `upstream/vllm-ascend/vllm_ascend/device/device_op.py`
- Sequence/layout/edge: `single_token` / `slot_major` / `tail_block`

## Contract

- Inputs: `kv_compress_cache[Slots,Groups,D], x[T,Groups,D], slot_mapping[T], quant_group_size`
- Outputs: `kv_compress_cache_mutated_inplace[Slots,Groups,D]`

## Case Strategy

20 public cases vary tail_block, slot_major, and single_token while exercising contract fields [x, slot_mapping, kv_compress_cache]. Include a small readable case where tokens % block_size != 0; only valid tail x rows write through slot_mapping; the final compression block is partial and only valid x rows write their mapped cache slots. The reference must numerically check outputs [kv_compress_cache_mutated_inplace[Slots,Groups,D]], not only the primary tensor.

## Golden Code

See `golden.py` in this directory.
