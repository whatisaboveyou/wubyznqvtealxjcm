# LoraServingSgmvExpandPrefillAdapterMajorEmptySegmentFp32WideBatchT209H192R32O200A3Off150 Operator API

## Overview

Materialized Level0 task from `vllm-ascend` `sgmv_expand`.

## Source Semantics

- Family: `lora_serving`
- Source path: `upstream/vllm-ascend/csrc/torch_binding.cpp`
- Sequence/layout/edge: `prefill` / `adapter_major` / `empty_segment`

## Contract

- Inputs: `x[T,R], weight[N,O,R], lora_indices[Segments], seq_len[Segments], y[T,O]`
- Outputs: `y_mutated_or_out[T,O]`

## Case Strategy

20 public cases vary empty_segment, adapter_major, and prefill while exercising contract fields [seq_len, lora_indices, y]. Include a small readable case where seq_len contains a zero-length segment; lora_indices for adjacent non-empty segments remain isolated; a segment has seq_len zero and lora_indices for neighboring segments must not leak across the empty interval. The reference must numerically check outputs [y_mutated_or_out[T,O]], not only the primary tensor.

## Golden Code

See `golden.py` in this directory.
