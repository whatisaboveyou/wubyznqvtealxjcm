# LoraServingBgmvExpandDecodeAdapterMajorSliceTailBf16WideBatchT167H128R24O128A12Off96 Operator API

## Overview

Materialized Level0 task from `vllm-ascend` `bgmv_expand`.

## Source Semantics

- Family: `lora_serving`
- Source path: `upstream/vllm-ascend/csrc/torch_binding.cpp`
- Sequence/layout/edge: `decode` / `adapter_major` / `slice_tail`

## Contract

- Inputs: `x[T,R], weight[N,O,R], indices[T], y[T,O]`
- Outputs: `y_out[T,O]`

## Case Strategy

20 public cases vary slice_tail, adapter_major, and decode while exercising contract fields [slice_offset, slice_size, y]. Include a small readable case where slice_size is smaller than output_dim; only the selected output tail slice changes; slice_size covers a final partial output slice and y_out must preserve values outside the slice. The reference must numerically check outputs [y_out[T,O]], not only the primary tensor.

## Golden Code

See `golden.py` in this directory.
