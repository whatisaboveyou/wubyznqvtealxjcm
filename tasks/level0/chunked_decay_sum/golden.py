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
