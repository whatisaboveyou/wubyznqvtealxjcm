# LoraServingBgmvExpandDecodeAdapterMajorSliceOffsetZeroFp32WideBatchT1061H128R64O128A7Off0 Operator API

## Overview

Materialized Level0 task from `vllm-ascend` `bgmv_expand`.

## Source Semantics

- Family: `lora_serving`
- Source path: `upstream/vllm-ascend/csrc/torch_binding.cpp`
- Sequence/layout/edge: `decode` / `adapter_major` / `slice_offset_zero`

## Contract

- Inputs: `x[T,R], weight[N,O,R], indices[T], y[T,O]`
- Outputs: `y_out[T,O]`

## Case Strategy

20 public cases vary slice_offset_zero, adapter_major, and decode while exercising contract fields [slice_offset, slice_size, indices, y]. Include a small readable case where slice_offset == 0 and slice_size < output_dim; the untouched tail of y_out remains bit-identical to y; decode LoRA expand writes a prefix slice starting at zero while preserving the untouched output tail. The reference must numerically check outputs [y_out[T,O]], not only the primary tensor.

## Golden Code

See `golden.py` in this directory.
