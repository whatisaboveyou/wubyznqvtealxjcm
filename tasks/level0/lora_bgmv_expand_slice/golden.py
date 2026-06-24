#!/usr/bin/python3
# coding=utf-8

# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software; you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------

import torch


def _as_3d_lora_weight(weight):
    if weight.dim() == 4:
        if weight.shape[1] != 1:
            raise ValueError('4D LoRA weight must have shape [num_loras, 1, hidden_out, hidden_in]')
        return weight[:, 0]
    if weight.dim() != 3:
        raise ValueError('LoRA weight must be 3D or 4D')
    return weight


def lora_bgmv_expand_slice(x, lora_b_weight, lora_indices, base_y, slice_offset: int = 0, slice_size: int = 0):
    weight = _as_3d_lora_weight(lora_b_weight).float()
    x_f = x.float()
    offset = int(slice_offset)
    size = int(slice_size) if int(slice_size) > 0 else int(weight.shape[1])
    if offset < 0 or offset + size > base_y.shape[1]:
        raise ValueError('slice range must be inside base_y')
    if size != weight.shape[1]:
        raise ValueError('slice_size must match lora_b_weight output dimension')
    y = base_y.float().clone()
    for b in range(x_f.shape[0]):
        adapter = int(lora_indices[b].item())
        if adapter < 0:
            continue
        update = torch.matmul(x_f[b], weight[adapter].transpose(0, 1))
        y[b, offset:offset + size] += update
    return y.to(base_y.dtype)
