# LoraServingBgmvExpand Operator API

## Overview

Adapter-indexed LoRA B slice accumulation for decode serving, materialized from
the Level0 training bank's LoRA serving `bgmv_expand` candidate.

Level0 is a special marker, not a difficulty tier.

## Formula

```text
y_out = y
if indices[t] >= 0:
    y_out[t, slice_offset:slice_offset+slice_size] +=
        x[t] @ weight[indices[t], :slice_size, :].T
```

Rows with negative adapter ids preserve `y` exactly. Columns outside the update
slice are also preserved exactly.

## Shape Rule

`x` is `[T,R]`, `weight` is `[N,S,R]`, `indices` is `[T]`, and `y` is `[T,O]`.
The updated slice is `[slice_offset, slice_offset + slice_size)`, where
`slice_size` defaults to `S` when passed as `0`.

## Interface

```python
cann_bench.lora_serving_bgmv_expand(...)
```

| Input | Type | Description |
|---|---|---|
| x | Tensor | Low-rank LoRA token buffer `[T,R]`. |
| weight | Tensor | Adapter-indexed LoRA B weights `[N,S,R]`. |
| indices | Tensor | Adapter id per token; negative id leaves the row unchanged. |
| y | Tensor | Existing output tensor `[T,O]` that receives the slice update. |

| Attr | Type | Default | Description |
|---|---|---|---|
| slice_offset | int | 0 | Start column to update. |
| slice_size | int | 0 | Number of columns to update; `0` infers from `weight.shape[1]`. |

## Golden Code

See `golden.py` in this directory.
