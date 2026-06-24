# WeightedRouterSum Operator API

## Overview

Small MoE-style weighted router sum.

Level0 is a special marker, not a difficulty tier.

## Formula

```text
y = tokens + weights @ expert_values
```

## Shape Rule

tokens [N,D], weights [N,E], expert_values [E,D].

## Interface

```python
cann_bench.weighted_router_sum(...)
```

| Input | Type | Description |
|---|---|---|
| tokens | Tensor | Token features [N,D]. |
| weights | Tensor | Router weights [N,E]. |
| expert_values | Tensor | Expert residual values [E,D]. |

| Attr | Type | Default | Description |
|---|---|---|---|
| - | - | - | No attributes. |

## Golden Code

```python
import torch


def weighted_router_sum(tokens, weights, expert_values):
    dtype = tokens.dtype
    routed = torch.matmul(weights.float(), expert_values.float())
    return (tokens.float() + routed).to(dtype)

```
