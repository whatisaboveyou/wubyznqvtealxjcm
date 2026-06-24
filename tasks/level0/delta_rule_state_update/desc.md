# DeltaRuleStateUpdate Operator API

## Overview

Delta-rule state update without forget gate.

Level0 is a special marker, not a difficulty tier.

## Formula

```text
u_t = beta_t * (v_t - k_t^T S_{t-1}); S_t = S_{t-1} + k_t u_t^T
```

## Shape Rule

q/k [B,T,H,K], v [B,T,H,V], beta [B,T,H], initial_state [B,H,K,V].

## Interface

```python
cann_bench.delta_rule_state_update(...)
```

| Input | Type | Description |
|---|---|---|
| q | Tensor | Query tensor. |
| k | Tensor | Key tensor. |
| v | Tensor | Value tensor. |
| beta | Tensor | Delta write gate. |
| initial_state | Tensor | Initial state. |

| Attr | Type | Default | Description |
|---|---|---|---|
| scale | float | -1.0 | If <=0 use 1/sqrt(K). |

## Golden Code

```python
import math

import torch


def delta_rule_state_update(q, k, v, beta, initial_state, scale: float = -1.0):
    dtype = q.dtype
    q = q.float(); k = k.float(); v = v.float(); beta = beta.float(); state = initial_state.float().clone()
    scale_value = 1.0 / math.sqrt(q.shape[-1]) if scale is None or scale <= 0 else float(scale)
    outs = []
    for t in range(q.shape[1]):
        pred = torch.einsum('bhkv,bhk->bhv', state, k[:, t])
        delta = (v[:, t] - pred) * beta[:, t].unsqueeze(-1)
        state = state + k[:, t].unsqueeze(-1) * delta.unsqueeze(-2)
        outs.append(torch.einsum('bhk,bhkv->bhv', q[:, t] * scale_value, state))
    return torch.stack(outs, dim=1).to(dtype), state.to(dtype)

```
