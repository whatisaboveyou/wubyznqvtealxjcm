# BlockwiseSoftmaxAttention Operator API

## Overview

Causal softmax attention inside fixed-size blocks.

Level0 is a special marker, not a difficulty tier.

## Formula

```text
causal softmax attention restricted to the current block
```

## Shape Rule

q/k [B,T,H,K], v [B,T,H,V], block_size positive.

## Interface

```python
cann_bench.blockwise_softmax_attention(...)
```

| Input | Type | Description |
|---|---|---|
| q | Tensor | Query tensor. |
| k | Tensor | Key tensor. |
| v | Tensor | Value tensor. |

| Attr | Type | Default | Description |
|---|---|---|---|
| block_size | int | 4 | Local causal block size. |
| scale | float | -1.0 | If <=0 use 1/sqrt(K). |

## Golden Code

```python
import math

import torch


def blockwise_softmax_attention(q, k, v, block_size: int = 4, scale: float = -1.0):
    dtype = q.dtype
    q = q.float(); k = k.float(); v = v.float()
    scale_value = 1.0 / math.sqrt(q.shape[-1]) if scale is None or scale <= 0 else float(scale)
    outs = []
    for t in range(q.shape[1]):
        start = (t // int(block_size)) * int(block_size)
        scores = torch.einsum('bhk,bshk->bhs', q[:, t] * scale_value, k[:, start:t+1])
        probs = torch.softmax(scores, dim=-1)
        outs.append(torch.einsum('bhs,bshv->bhv', probs, v[:, start:t+1]))
    return torch.stack(outs, dim=1).to(dtype)

```
