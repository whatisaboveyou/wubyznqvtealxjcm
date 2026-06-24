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
