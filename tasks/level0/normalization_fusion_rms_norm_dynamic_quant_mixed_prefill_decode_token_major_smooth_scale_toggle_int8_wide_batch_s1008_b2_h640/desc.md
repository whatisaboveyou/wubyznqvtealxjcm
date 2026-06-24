# NormalizationFusionRmsNormDynamicQuantMixedPrefillDecodeTokenMajorSmoothScaleToggleInt8WideBatchS1008B2H640 Operator API

## Overview

Materialized Level0 task from `vllm-ascend` `npu_rms_norm_dynamic_quant`.

## Source Semantics

- Family: `normalization_fusion`
- Source path: `upstream/vllm-ascend/csrc/torch_binding.cpp`
- Sequence/layout/edge: `mixed_prefill_decode` / `token_major` / `smooth_scale_toggle`

## Contract

- Inputs: `x[T,D], gamma[D], smooth_scale[D]?, beta[D]?`
- Outputs: `y_out[T,D], scale_out[T]`

## Case Strategy

20 public cases vary smooth_scale_toggle, token_major, and mixed_prefill_decode while exercising contract fields [smooth_scale_present]. Include a small readable case where smooth_scale_present toggles while beta_present is fixed; scale_out changes but RMS statistic is unchanged; smooth_scale switches on/off while beta stays fixed so scale_out and y_out expose the quantization path. The reference must numerically check outputs [y_out[T,D], scale_out[T]], not only the primary tensor.

## Golden Code

See `golden.py` in this directory.
