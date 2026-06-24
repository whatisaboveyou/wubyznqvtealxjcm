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


def lora_bgmv_shrink(x, lora_a_weight, lora_indices, scale: float = 1.0):
    weight = _as_3d_lora_weight(lora_a_weight).float()
    x_f = x.float()
    batch = x_f.shape[0]
    rank = weight.shape[1]
    y = torch.zeros((batch, rank), dtype=torch.float32, device=x.device)
    for b in range(batch):
        adapter = int(lora_indices[b].item())
        if adapter < 0:
            continue
        y[b] = torch.matmul(x_f[b], weight[adapter].transpose(0, 1)) * float(scale)
    return y
