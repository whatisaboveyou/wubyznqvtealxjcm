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

import math

import torch


def blockwise_softmax_attention(q, k, v, block_size: int = 4, scale: float = -1.0):
    dtype = q.dtype
    q = q.float(); k = k.float(); v = v.float()
    scale_value = 1.0 / math.sqrt(q.shape[-1]) if scale is None or scale <= 0 else float(scale)
    outs = []
    for t in range(q.shape[1]):
        start = (t // int(block_size)) * int(block_size)
        scores = torch.einsum('bhk,bshk->bhs', q[:, t] * scale_value, k[:, start:t+1])
        probs = torch.softmax(scores, dim=-1)
        outs.append(torch.einsum('bhs,bshv->bhv', probs, v[:, start:t+1]))
    return torch.stack(outs, dim=1).to(dtype)
