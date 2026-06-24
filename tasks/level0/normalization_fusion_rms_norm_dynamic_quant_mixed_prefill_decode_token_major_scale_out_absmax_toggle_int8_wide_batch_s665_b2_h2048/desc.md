# NormalizationFusionRmsNormDynamicQuantMixedPrefillDecodeTokenMajorScaleOutAbsmaxToggleInt8WideBatchS665B2H2048 Operator API

## Overview

Materialized Level0 task from `vllm-ascend` `npu_rms_norm_dynamic_quant`.

## Source Semantics

- Family: `normalization_fusion`
- Source path: `upstream/vllm-ascend/csrc/torch_binding.cpp`
- Sequence/layout/edge: `mixed_prefill_decode` / `token_major` / `scale_out_absmax_toggle`

## Contract

- Inputs: `x[T,D], gamma[D], smooth_scale[D]?, beta[D]?`
- Outputs: `y_out[T,D], scale_out[T]`

## Case Strategy

20 public cases vary scale_out_absmax_toggle, token_major, and mixed_prefill_decode while exercising contract fields [x, gamma, smooth_scale, beta, scale_out]. Include a small readable case where per-token absmax differs after gamma/smooth_scale/beta; scale_out changes while output signs remain comparable; scale_out follows the per-token absmax after gamma/smooth_scale/beta and changes independently from y_out sign patterns. The reference must numerically check outputs [y_out[T,D], scale_out[T]], not only the primary tensor.

## Golden Code

See `golden.py` in this directory.
