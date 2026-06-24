# LoraBgmvShrink Operator API

## Overview

Adapter-indexed LoRA A projection derived from `vllm-ascend` `bgmv_shrink`.

Level0 is a special marker, not a difficulty tier.

## Formula

```text
if lora_indices[b] >= 0:
    y[b, r] = scale * sum_k x[b, k] * lora_a_weight[lora_indices[b], r, k]
else:
    y[b, r] = 0
```

## Shape Rule

`x` is `[B,K]`, `lora_a_weight` is `[N,R,K]` or `[N,1,R,K]`, and `lora_indices` is `[B]`.

## Interface

```python
cann_bench.lora_bgmv_shrink(...)
```

| Input | Type | Description |
|---|---|---|
| x | Tensor | Token hidden states `[B,K]`. |
| lora_a_weight | Tensor | Per-adapter LoRA A weights `[N,R,K]` or `[N,1,R,K]`. |
| lora_indices | Tensor | Adapter id per token; negative id skips the token. |

| Attr | Type | Default | Description |
|---|---|---|---|
| scale | float | 1.0 | Multiplicative LoRA scaling. |

## Golden Code

See `golden.py` in this directory.
