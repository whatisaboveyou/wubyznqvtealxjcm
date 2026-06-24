#!/usr/bin/python3
# coding=utf-8

import torch


def lora_serving_bgmv_expand(
    x,
    weight,
    indices,
    y,
    slice_offset: int = 0,
    slice_size: int = 0,
):
    weight_f = weight.float()
    x_f = x.float()
    offset = int(slice_offset)
    size = int(slice_size) if int(slice_size) > 0 else int(weight.shape[1])
    if weight.dim() != 3:
        raise ValueError("weight must have shape [num_adapters, slice_size, rank]")
    if offset < 0 or offset + size > y.shape[1]:
        raise ValueError("slice range must be inside y")
    if size != weight.shape[1]:
        raise ValueError("slice_size must match weight output dimension")

    out = y.float().clone()
    for t in range(x_f.shape[0]):
        adapter = int(indices[t].item())
        if adapter < 0:
            continue
        update = torch.matmul(x_f[t], weight_f[adapter, :size].transpose(0, 1))
        out[t, offset:offset + size] += update
    return out.to(y.dtype)
