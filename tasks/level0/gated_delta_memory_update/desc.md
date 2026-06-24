# GatedDeltaMemoryUpdate Operator API

## Overview

Flash Linear Attention inspired gated delta recurrent memory update.

Level0 is a special marker, not a difficulty tier.

## Formula

```text
S_t = exp(g_t) * S_{t-1}; u_t = beta_t * (v_t - k_t^T S_t); S_t = S_t + k_t u_t^T; o_t = scale * q_t^T S_t
```

## Shape Rule

q/k [B,T,H,K], v [B,T,H,V], beta/g [B,T,H], initial_state [B,H,K,V].

## Interface

```python
cann_bench.gated_delta_memory_update(...)
```

| Input | Type | Description |
|---|---|---|
| q | Tensor | Query tensor [B,T,H,K]. |
| k | Tensor | Key tensor [B,T,H,K]. |
| v | Tensor | Value tensor [B,T,H,V]. |
| beta | Tensor | Write gate [B,T,H]. |
| g | Tensor | Log-space forget gate [B,T,H]. |
| initial_state | Tensor | Initial recurrent state [B,H,K,V]. |

| Attr | Type | Default | Description |
|---|---|---|---|
| scale | float | -1.0 | If <=0 use 1/sqrt(K). |

## Golden Code

```python
import math

import torch


def gated_delta_memory_update(q, k, v, beta, g, initial_state, scale: float = -1.0):
    input_dtype = q.dtype
    q_f = q.to(torch.float32)
    k_f = k.to(torch.float32)
    v_f = v.to(torch.float32)
    beta_f = beta.to(torch.float32)
    g_f = g.to(torch.float32)
    state = initial_state.to(torch.float32).clone()
    scale_value = 1.0 / math.sqrt(q.shape[-1]) if scale is None or scale <= 0 else float(scale)
    bsz, seq, heads, _ = q_f.shape
    outputs = []
    for t in range(seq):
        head_outputs = []
        for h in range(heads):
            decay = torch.exp(g_f[:, t, h]).view(bsz, 1, 1)
            state[:, h] = state[:, h] * decay
            pred = torch.einsum('bkv,bk->bv', state[:, h], k_f[:, t, h])
            delta = (v_f[:, t, h] - pred) * beta_f[:, t, h].unsqueeze(-1)
            state[:, h] = state[:, h] + k_f[:, t, h].unsqueeze(-1) * delta.unsqueeze(-2)
            out = torch.einsum('bk,bkv->bv', q_f[:, t, h] * scale_value, state[:, h])
            head_outputs.append(out)
        outputs.append(torch.stack(head_outputs, dim=1))
    return torch.stack(outputs, dim=1).to(input_dtype), state.to(input_dtype)

```
