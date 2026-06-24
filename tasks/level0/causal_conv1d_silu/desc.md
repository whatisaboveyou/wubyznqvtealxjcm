# CausalConv1dSilu Operator API

## Overview

Depthwise causal 1D convolution with SiLU activation.

Level0 is a special marker, not a difficulty tier.

## Formula

```text
y_t = silu(sum_i x_{t-i} * weight_i + bias)
```

## Shape Rule

x [B,T,C], weight [C,K], bias [C].

## Interface

```python
cann_bench.causal_conv1d_silu(...)
```

| Input | Type | Description |
|---|---|---|
| x | Tensor | Input sequence [B,T,C]. |
| weight | Tensor | Depthwise weights [C,K]. |
| bias | Tensor | Channel bias [C]. |

| Attr | Type | Default | Description |
|---|---|---|---|
| kernel_size | int | required | Causal kernel size. |

## Golden Code

```python
import torch


def causal_conv1d_silu(x, weight, bias, kernel_size: int):
    dtype = x.dtype
    x_f = x.float(); w = weight.float(); b = bias.float()
    outs = []
    for t in range(x.shape[1]):
        acc = b.view(1, -1).expand(x.shape[0], -1).clone()
        for i in range(int(kernel_size)):
            src = t - i
            if src >= 0:
                acc = acc + x_f[:, src, :] * w[:, i].view(1, -1)
        outs.append(torch.nn.functional.silu(acc))
    return torch.stack(outs, dim=1).to(dtype)

```
