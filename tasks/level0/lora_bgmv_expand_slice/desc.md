# LoraBgmvExpandSlice Operator API

## Overview

Adapter-indexed LoRA B projection and slice accumulation derived from `vllm-ascend` `bgmv_expand`.

Level0 is a special marker, not a difficulty tier.

## Formula

```text
y_out = base_y
if lora_indices[b] >= 0:
    y_out[b, slice_offset:slice_offset+slice_size] += x[b] @ lora_b_weight[lora_indices[b]].T
```

## Shape Rule

`x` is `[B,R]`, `lora_b_weight` is `[N,S,R]` or `[N,1,S,R]`, `lora_indices` is `[B]`, and `base_y` is `[B,O]` with `slice_offset + S <= O`.

## Interface

```python
cann_bench.lora_bgmv_expand_slice(...)
```

| Input | Type | Description |
|---|---|---|
| x | Tensor | Low-rank LoRA buffer `[B,R]`. |
| lora_b_weight | Tensor | Per-adapter LoRA B weights `[N,S,R]` or `[N,1,S,R]`. |
| lora_indices | Tensor | Adapter id per token; negative id leaves the row unchanged. |
| base_y | Tensor | Base output tensor `[B,O]`. |

| Attr | Type | Default | Description |
|---|---|---|---|
| slice_offset | int | 0 | Start column to update. |
| slice_size | int | 0 | Number of columns to update; 0 infers from weight. |

## Golden Code

See `golden.py` in this directory.
