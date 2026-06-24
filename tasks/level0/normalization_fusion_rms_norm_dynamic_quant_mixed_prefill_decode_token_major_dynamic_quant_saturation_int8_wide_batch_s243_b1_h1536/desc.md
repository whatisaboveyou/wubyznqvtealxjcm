# NormalizationFusionRmsNormDynamicQuantMixedPrefillDecodeTokenMajorDynamicQuantSaturationInt8WideBatchS243B1H1536 Operator API

## Overview

Materialized Level0 task from `vllm-ascend` `npu_rms_norm_dynamic_quant`.

## Source Semantics

- Family: `normalization_fusion`
- Source path: `upstream/vllm-ascend/csrc/torch_binding.cpp`
- Sequence/layout/edge: `mixed_prefill_decode` / `token_major` / `dynamic_quant_saturation`

## Contract

- Inputs: `x[T,D], gamma[D], smooth_scale[D]?, beta[D]?`
- Outputs: `y_out[T,D], scale_out[T]`

## Case Strategy

20 public cases vary dynamic_quant_saturation, token_major, and mixed_prefill_decode while exercising contract fields [epsilon, smooth_scale_present]. Include a small readable case where normalized values exceed int8 range before scaling; scale_out records the clipping boundary; RMSNorm output scale reaches an int8 clamp boundary and scale_out must record the clipped dynamic range. The reference must numerically check outputs [y_out[T,D], scale_out[T]], not only the primary tensor.

## Golden Code

See `golden.py` in this directory.
