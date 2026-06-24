# RmsGateFusion Operator API

## Overview

RMS normalization fused with residual add and gate.

Level0 is a special marker, not a difficulty tier.

## Formula

```text
y = ((x + residual) / rms(x + residual)) * sigmoid(gate) * gamma
```

## Shape Rule

x/residual/gate [B,T,D], gamma [D].

## Interface

```python
cann_bench.rms_gate_fusion(...)
```

| Input | Type | Description |
|---|---|---|
| x | Tensor | Input tensor. |
| residual | Tensor | Residual tensor. |
| gate | Tensor | Gate logits. |
| gamma | Tensor | RMS scale. |

| Attr | Type | Default | Description |
|---|---|---|---|
| epsilon | float | 1e-06 | RMSNorm epsilon. |

## Golden Code

```python
import torch


def rms_gate_fusion(x, residual, gate, gamma, epsilon: float = 1e-6):
    dtype = x.dtype
    z = (x + residual).float()
    rms = torch.rsqrt(torch.mean(z * z, dim=-1, keepdim=True) + float(epsilon))
    y = z * rms * torch.sigmoid(gate.float()) * gamma.float()
    return y.to(dtype)

```
