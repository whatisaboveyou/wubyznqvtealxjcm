# LoraServingSgmvExpandPrefillSegmentMajorSliceOffsetBoundaryFp32WideBatchT524H256R48O264A8Off132 Operator API

## Overview

Materialized Level0 task from `vllm-ascend` `sgmv_expand`.

## Source Semantics

- Family: `lora_serving`
- Source path: `upstream/vllm-ascend/csrc/torch_binding.cpp`
- Sequence/layout/edge: `prefill` / `segment_major` / `slice_offset_boundary`

## Contract

- Inputs: `x[T,R], weight[N,O,R], lora_indices[Segments], seq_len[Segments], y[T,O]`
- Outputs: `y_mutated_or_out[T,O]`

## Case Strategy

20 public cases vary slice_offset_boundary, segment_major, and prefill while exercising contract fields [slice_offset, slice_size, lora_indices, seq_len, y]. Include a small readable case where slice_offset + slice_size == output_dim; indices or lora_indices vary adapters while y_out preserves values outside the slice; slice_offset plus slice_size lands exactly on the output slice boundary for LoRA expand. The reference must numerically check outputs [y_mutated_or_out[T,O]], not only the primary tensor.

## Golden Code

See `golden.py` in this directory.
