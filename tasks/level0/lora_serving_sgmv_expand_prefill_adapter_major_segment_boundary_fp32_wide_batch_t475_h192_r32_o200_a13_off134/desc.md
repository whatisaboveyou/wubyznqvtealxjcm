# LoraServingSgmvExpandPrefillAdapterMajorSegmentBoundaryFp32WideBatchT475H192R32O200A13Off134 Operator API

## Overview

Materialized Level0 task from `vllm-ascend` `sgmv_expand`.

## Source Semantics

- Family: `lora_serving`
- Source path: `upstream/vllm-ascend/csrc/torch_binding.cpp`
- Sequence/layout/edge: `prefill` / `adapter_major` / `segment_boundary`

## Contract

- Inputs: `x[T,R], weight[N,O,R], lora_indices[Segments], seq_len[Segments], y[T,O]`
- Outputs: `y_mutated_or_out[T,O]`

## Case Strategy

20 public cases vary segment_boundary, adapter_major, and prefill while exercising contract fields [seq_len, lora_indices]. Include a small readable case where seq_len contains adjacent unequal segments; segment boundary token uses only its own lora_indices entry; SGMV seq_len boundaries split contiguous token segments and a boundary token must not leak into the next adapter segment. The reference must numerically check outputs [y_mutated_or_out[T,O]], not only the primary tensor.

## Golden Code

See `golden.py` in this directory.
