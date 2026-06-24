# LoraServingBgmvExpandDecodeSegmentMajorAdapterIndexRepeatBf16WideBatchT438H128R24O128A2Off64 Operator API

## Overview

Materialized Level0 task from `vllm-ascend` `bgmv_expand`.

## Source Semantics

- Family: `lora_serving`
- Source path: `upstream/vllm-ascend/csrc/torch_binding.cpp`
- Sequence/layout/edge: `decode` / `segment_major` / `adapter_index_repeat`

## Contract

- Inputs: `x[T,R], weight[N,O,R], indices[T], y[T,O]`
- Outputs: `y_out[T,O]`

## Case Strategy

20 public cases vary adapter_index_repeat, segment_major, and decode while exercising contract fields [indices, weight, y]. Include a small readable case where indices contain repeated and interleaved adapter ids; each token gathers its own LoRA-B weight before accumulating into y_out; decode batch repeats one adapter id while interleaving a different adapter, so bgmv_expand must gather per-token LoRA-B weights from indices. The reference must numerically check outputs [y_out[T,O]], not only the primary tensor.

## Golden Code

See `golden.py` in this directory.
