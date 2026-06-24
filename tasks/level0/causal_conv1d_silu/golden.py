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
