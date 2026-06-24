# ChunkedDecaySum Operator API

## Overview

Chunk-local decayed prefix sum.

Level0 is a special marker, not a difficulty tier.

## Formula

```text
acc_t = exp(g_t) * acc_{t-1} + x_t, reset at chunk boundaries
```

## Shape Rule

x [B,T,D], g [B,T,D], chunk_size positive.

## Interface

```python
cann_bench.chunked_decay_sum(...)
```

| Input | Type | Description |
|---|---|---|
| x | Tensor | Input sequence. |
| g | Tensor | Log-space per-element decay. |

| Attr | Type | Default | Description |
|---|---|---|---|
| chunk_size | int | 4 | Reset interval for the scan. |

## Golden Code

```python
import torch


def chunked_decay_sum(x, g, chunk_size: int = 4):
    dtype = x.dtype
    state = torch.zeros(x.shape[0], x.shape[2], dtype=torch.float32, device=x.device)
    outs = []
    for t in range(x.shape[1]):
        if t % int(chunk_size) == 0:
            state.zero_()
        state = torch.exp(g[:, t].float()) * state + x[:, t].float()
        outs.append(state.clone())
    return torch.stack(outs, dim=1).to(dtype)

```
