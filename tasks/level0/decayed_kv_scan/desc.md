# DecayedKvScan Operator API

## Overview

Linear attention state scan with multiplicative decay.

Level0 is a special marker, not a difficulty tier.

## Formula

```text
S_t = decay_t * S_{t-1} + k_t v_t^T; o_t = scale * q_t^T S_t
```

## Shape Rule

q/k [B,T,H,K], v [B,T,H,V], decay [B,T,H] in [0,1].

## Interface

```python
cann_bench.decayed_kv_scan(...)
```

| Input | Type | Description |
|---|---|---|
| q | Tensor | Query tensor. |
| k | Tensor | Key tensor. |
| v | Tensor | Value tensor. |
| decay | Tensor | State decay [B,T,H]. |

| Attr | Type | Default | Description |
|---|---|---|---|
| scale | float | -1.0 | If <=0 use 1/sqrt(K). |

## Golden Code

```python
import math

import torch


def decayed_kv_scan(q, k, v, decay, scale: float = -1.0):
    dtype = q.dtype
    q = q.float(); k = k.float(); v = v.float(); decay = decay.float()
    scale_value = 1.0 / math.sqrt(q.shape[-1]) if scale is None or scale <= 0 else float(scale)
    state = torch.zeros(q.shape[0], q.shape[2], q.shape[3], v.shape[-1], dtype=torch.float32, device=q.device)
    outs = []
    for t in range(q.shape[1]):
        state = state * decay[:, t].view(q.shape[0], q.shape[2], 1, 1) + k[:, t].unsqueeze(-1) * v[:, t].unsqueeze(-2)
        outs.append(torch.einsum('bhk,bhkv->bhv', q[:, t] * scale_value, state))
    return torch.stack(outs, dim=1).to(dtype), state.to(dtype)

```
