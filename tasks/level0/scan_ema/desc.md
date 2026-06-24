# ScanEma Operator API

## Overview

Elementwise exponential moving average scan.

Level0 is a special marker, not a difficulty tier.

## Formula

```text
y_t = alpha_t * y_{t-1} + (1 - alpha_t) * x_t
```

## Shape Rule

x [B,T,D], alpha [B,T,1], initial_state [B,D].

## Interface

```python
cann_bench.scan_ema(...)
```

| Input | Type | Description |
|---|---|---|
| x | Tensor | Input sequence. |
| alpha | Tensor | EMA coefficient [B,T,1]. |
| initial_state | Tensor | Initial EMA state [B,D]. |

| Attr | Type | Default | Description |
|---|---|---|---|
| - | - | - | No attributes. |

## Golden Code

```python
import torch


def scan_ema(x, alpha, initial_state):
    dtype = x.dtype
    state = initial_state.float().clone()
    outs = []
    for t in range(x.shape[1]):
        a = alpha[:, t].float()
        state = a * state + (1.0 - a) * x[:, t].float()
        outs.append(state)
    return torch.stack(outs, dim=1).to(dtype), state.to(dtype)

```
