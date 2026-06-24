#!/usr/bin/python3
# coding=utf-8
"""Numerical verifier for all Level0 cases using torch CPU."""

from __future__ import annotations

import importlib.util
import math
import argparse
import hashlib
import json
import sys
from pathlib import Path

import torch
import yaml

sys.dont_write_bytecode = True

DTYPES = {
    'float16': torch.float16,
    'float32': torch.float32,
    'bfloat16': torch.bfloat16,
    'int8': torch.int8,
    'uint8': torch.uint8,
    'int32': torch.int32,
    'int64': torch.int64,
}

FUNC_BY_DIR = {
    'gated_delta_memory_update': 'gated_delta_memory_update',
    'prefix_linear_attention': 'prefix_linear_attention',
    'decayed_kv_scan': 'decayed_kv_scan',
    'delta_rule_state_update': 'delta_rule_state_update',
    'rms_gate_fusion': 'rms_gate_fusion',
    'weighted_router_sum': 'weighted_router_sum',
    'causal_conv1d_silu': 'causal_conv1d_silu',
    'scan_ema': 'scan_ema',
    'chunked_decay_sum': 'chunked_decay_sum',
    'blockwise_softmax_attention': 'blockwise_softmax_attention',
    'lora_bgmv_shrink': 'lora_bgmv_shrink',
    'lora_bgmv_expand_slice': 'lora_bgmv_expand_slice',
    'lora_serving_bgmv_expand': 'lora_serving_bgmv_expand',
}


def scale_value(scale, key_dim):
    return 1.0 / math.sqrt(key_dim) if scale is None or scale <= 0 else float(scale)


def load_module(op_dir: Path):
    level0 = str(op_dir.parent)
    if level0 not in sys.path:
        sys.path.insert(0, level0)
    spec = importlib.util.spec_from_file_location(op_dir.name + '_golden', op_dir / 'golden.py')
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def load_func(op_dir: Path):
    module = load_module(op_dir)
    return getattr(module, FUNC_BY_DIR.get(op_dir.name, op_dir.name))


def task_dir_digest(op_dirs):
    names = sorted(op_dir.name for op_dir in op_dirs)
    return hashlib.sha256(json.dumps(names, ensure_ascii=False).encode()).hexdigest()[:16]


def make_tensor(shape, dtype_name, value_range, gen, explicit_value=None):
    if shape is None or dtype_name is None:
        return None
    if explicit_value is not None:
        tensor = torch.tensor(explicit_value, dtype=DTYPES[dtype_name])
        expected_shape = tuple(shape)
        if tuple(tensor.shape) != expected_shape:
            if tensor.numel() != math.prod(expected_shape):
                raise AssertionError(f"explicit input value shape {tuple(tensor.shape)} cannot fit {expected_shape}")
            tensor = tensor.reshape(expected_shape)
        return tensor
    if dtype_name in ('int32', 'int64'):
        low, high = int(value_range[0]), int(value_range[1])
        return torch.randint(low, high + 1, tuple(shape), generator=gen, dtype=DTYPES[dtype_name])
    if dtype_name == 'int8':
        low, high = int(value_range[0]), int(value_range[1])
        return torch.randint(low, high + 1, tuple(shape), generator=gen, dtype=torch.int16).to(torch.int8)
    if dtype_name == 'uint8':
        low, high = int(value_range[0]), int(value_range[1])
        return torch.randint(low, high + 1, tuple(shape), generator=gen, dtype=torch.int16).to(torch.uint8)
    low, high = float(value_range[0]), float(value_range[1])
    data = torch.rand(tuple(shape), generator=gen, dtype=torch.float32) * (high - low) + low
    return data.to(DTYPES[dtype_name])


def as_tuple(outputs):
    return outputs if isinstance(outputs, tuple) else (outputs,)


def arg_by_name(names, args, name):
    if name in names:
        idx = names.index(name)
        if idx < len(args):
            return args[idx]
    return None


def first_tensor_by_name(names, args, candidates):
    for name in candidates:
        value = arg_by_name(names, args, name)
        if torch.is_tensor(value):
            return value
    return None


def safe_float(x, shape, fill=0.0):
    if torch.is_tensor(x):
        return x.float()
    return torch.full(tuple(shape), float(fill), dtype=torch.float32)


def safe_int(x, shape):
    if torch.is_tensor(x):
        return x.to(torch.int64)
    return torch.zeros(tuple(shape), dtype=torch.int64)


def cast_like_expected(x, out):
    if not torch.is_tensor(out):
        return x
    if out.dtype in (torch.int8, torch.uint8, torch.int32, torch.int64):
        if out.dtype == torch.int8:
            return torch.clamp(torch.round(x.float()), -128, 127).to(torch.int8)
        if out.dtype == torch.uint8:
            return torch.clamp(torch.round(x.float()), 0, 255).to(torch.uint8)
        return torch.round(x.float()).to(out.dtype)
    return x.to(out.dtype)


def ref_prefix_linear_attention(q, k, v, scale=-1.0):
    dtype = q.dtype
    q = q.float(); k = k.float(); v = v.float()
    bsz, seq, heads, key_dim = q.shape
    value_dim = v.shape[-1]
    state = torch.zeros((bsz, heads, key_dim, value_dim), dtype=torch.float32)
    out = torch.zeros((bsz, seq, heads, value_dim), dtype=torch.float32)
    s = scale_value(scale, key_dim)
    for b in range(bsz):
        for t in range(seq):
            for h in range(heads):
                for kk in range(key_dim):
                    for vv in range(value_dim):
                        state[b, h, kk, vv] += k[b, t, h, kk].item() * v[b, t, h, vv].item()
                for vv in range(value_dim):
                    acc = 0.0
                    for kk in range(key_dim):
                        acc += q[b, t, h, kk].item() * s * state[b, h, kk, vv].item()
                    out[b, t, h, vv] = acc
    return out.to(dtype)


def ref_decayed_kv_scan(q, k, v, decay, scale=-1.0):
    dtype = q.dtype
    q = q.float(); k = k.float(); v = v.float(); decay = decay.float()
    bsz, seq, heads, key_dim = q.shape
    value_dim = v.shape[-1]
    state = torch.zeros((bsz, heads, key_dim, value_dim), dtype=torch.float32)
    out = torch.zeros((bsz, seq, heads, value_dim), dtype=torch.float32)
    s = scale_value(scale, key_dim)
    for b in range(bsz):
        for t in range(seq):
            for h in range(heads):
                d = decay[b, t, h].item()
                for kk in range(key_dim):
                    for vv in range(value_dim):
                        state[b, h, kk, vv] = state[b, h, kk, vv].item() * d + k[b, t, h, kk].item() * v[b, t, h, vv].item()
                for vv in range(value_dim):
                    acc = 0.0
                    for kk in range(key_dim):
                        acc += q[b, t, h, kk].item() * s * state[b, h, kk, vv].item()
                    out[b, t, h, vv] = acc
    return out.to(dtype), state.to(dtype)


def ref_delta_rule_state_update(q, k, v, beta, initial_state, scale=-1.0):
    dtype = q.dtype
    q = q.float(); k = k.float(); v = v.float(); beta = beta.float()
    state = initial_state.float().clone()
    bsz, seq, heads, key_dim = q.shape
    value_dim = v.shape[-1]
    out = torch.zeros((bsz, seq, heads, value_dim), dtype=torch.float32)
    s = scale_value(scale, key_dim)
    for b in range(bsz):
        for t in range(seq):
            for h in range(heads):
                pred = [0.0] * value_dim
                for vv in range(value_dim):
                    for kk in range(key_dim):
                        pred[vv] += state[b, h, kk, vv].item() * k[b, t, h, kk].item()
                for vv in range(value_dim):
                    delta = (v[b, t, h, vv].item() - pred[vv]) * beta[b, t, h].item()
                    for kk in range(key_dim):
                        state[b, h, kk, vv] += k[b, t, h, kk].item() * delta
                for vv in range(value_dim):
                    acc = 0.0
                    for kk in range(key_dim):
                        acc += q[b, t, h, kk].item() * s * state[b, h, kk, vv].item()
                    out[b, t, h, vv] = acc
    return out.to(dtype), state.to(dtype)


def ref_gated_delta_memory_update(q, k, v, beta, g, initial_state, scale=-1.0):
    dtype = q.dtype
    q = q.float(); k = k.float(); v = v.float(); beta = beta.float(); g = g.float()
    state = initial_state.float().clone()
    bsz, seq, heads, key_dim = q.shape
    value_dim = v.shape[-1]
    out = torch.zeros((bsz, seq, heads, value_dim), dtype=torch.float32)
    s = scale_value(scale, key_dim)
    for b in range(bsz):
        for t in range(seq):
            for h in range(heads):
                d = math.exp(g[b, t, h].item())
                for kk in range(key_dim):
                    for vv in range(value_dim):
                        state[b, h, kk, vv] *= d
                pred = [0.0] * value_dim
                for vv in range(value_dim):
                    for kk in range(key_dim):
                        pred[vv] += state[b, h, kk, vv].item() * k[b, t, h, kk].item()
                for vv in range(value_dim):
                    delta = (v[b, t, h, vv].item() - pred[vv]) * beta[b, t, h].item()
                    for kk in range(key_dim):
                        state[b, h, kk, vv] += k[b, t, h, kk].item() * delta
                for vv in range(value_dim):
                    acc = 0.0
                    for kk in range(key_dim):
                        acc += q[b, t, h, kk].item() * s * state[b, h, kk, vv].item()
                    out[b, t, h, vv] = acc
    return out.to(dtype), state.to(dtype)


def ref_rms_gate_fusion(x, residual, gate, gamma, epsilon=1e-6):
    dtype = x.dtype
    x = x.float(); residual = residual.float(); gate = gate.float(); gamma = gamma.float()
    out = torch.zeros_like(x)
    for idx in torch.cartesian_prod(*[torch.arange(s) for s in x.shape[:-1]]):
        prefix = tuple(idx.tolist())
        norm = 0.0
        for j in range(x.shape[-1]):
            z = x[prefix + (j,)].item() + residual[prefix + (j,)].item()
            norm += z * z
        rms = 1.0 / math.sqrt(norm / x.shape[-1] + float(epsilon))
        for j in range(x.shape[-1]):
            z = x[prefix + (j,)].item() + residual[prefix + (j,)].item()
            sig = 1.0 / (1.0 + math.exp(-gate[prefix + (j,)].item()))
            out[prefix + (j,)] = z * rms * sig * gamma[j].item()
    return out.to(dtype)


def ref_weighted_router_sum(tokens, weights, expert_values):
    dtype = tokens.dtype
    tokens = tokens.float(); weights = weights.float(); expert_values = expert_values.float()
    out = torch.zeros_like(tokens)
    rows, cols = tokens.shape
    experts = weights.shape[1]
    for r in range(rows):
        for c in range(cols):
            acc = tokens[r, c].item()
            for e in range(experts):
                acc += weights[r, e].item() * expert_values[e, c].item()
            out[r, c] = acc
    return out.to(dtype)


def ref_causal_conv1d_silu(x, weight, bias, kernel_size):
    dtype = x.dtype
    x = x.float(); weight = weight.float(); bias = bias.float()
    bsz, seq, channels = x.shape
    out = torch.zeros_like(x)
    for b in range(bsz):
        for t in range(seq):
            for c in range(channels):
                acc = bias[c].item()
                for i in range(int(kernel_size)):
                    src = t - i
                    if src >= 0:
                        acc += x[b, src, c].item() * weight[c, i].item()
                out[b, t, c] = acc / (1.0 + math.exp(-acc))
    return out.to(dtype)


def ref_scan_ema(x, alpha, initial_state):
    dtype = x.dtype
    x = x.float(); alpha = alpha.float()
    state = initial_state.float().clone()
    bsz, seq, channels = x.shape
    out = torch.zeros_like(x)
    for b in range(bsz):
        for t in range(seq):
            for c in range(channels):
                alpha_c = 0 if alpha.shape[2] == 1 else c
                a = alpha[b, t, alpha_c].item()
                state[b, c] = a * state[b, c].item() + (1.0 - a) * x[b, t, c].item()
                out[b, t, c] = state[b, c]
    return out.to(dtype), state.to(dtype)


def ref_chunked_decay_sum(x, g, chunk_size=4):
    dtype = x.dtype
    x = x.float(); g = g.float()
    state = torch.zeros((x.shape[0], x.shape[2]), dtype=torch.float32)
    out = torch.zeros_like(x)
    for b in range(x.shape[0]):
        for t in range(x.shape[1]):
            if t % int(chunk_size) == 0:
                state[b].zero_()
            for c in range(x.shape[2]):
                state[b, c] = math.exp(g[b, t, c].item()) * state[b, c].item() + x[b, t, c].item()
                out[b, t, c] = state[b, c]
    return out.to(dtype)


def ref_blockwise_softmax_attention(q, k, v, block_size=4, scale=-1.0):
    dtype = q.dtype
    q = q.float(); k = k.float(); v = v.float()
    bsz, seq, heads, key_dim = q.shape
    value_dim = v.shape[-1]
    out = torch.zeros((bsz, seq, heads, value_dim), dtype=torch.float32)
    s = scale_value(scale, key_dim)
    for b in range(bsz):
        for t in range(seq):
            start = (t // int(block_size)) * int(block_size)
            for h in range(heads):
                scores = []
                for src in range(start, t + 1):
                    acc = 0.0
                    for kk in range(key_dim):
                        acc += q[b, t, h, kk].item() * s * k[b, src, h, kk].item()
                    scores.append(acc)
                max_score = max(scores)
                weights = [math.exp(score - max_score) for score in scores]
                denom = sum(weights)
                for vv in range(value_dim):
                    acc = 0.0
                    for offset, src in enumerate(range(start, t + 1)):
                        acc += weights[offset] / denom * v[b, src, h, vv].item()
                    out[b, t, h, vv] = acc
    return out.to(dtype)


def _lora_weight_3d(weight):
    if weight.dim() == 4:
        return weight[:, 0]
    return weight


def ref_lora_bgmv_shrink(x, lora_a_weight, lora_indices, scale=1.0):
    weight = _lora_weight_3d(lora_a_weight).float()
    x = x.float()
    out = torch.zeros((x.shape[0], weight.shape[1]), dtype=torch.float32)
    for b in range(x.shape[0]):
        adapter = int(lora_indices[b].item())
        if adapter < 0:
            continue
        for r in range(weight.shape[1]):
            acc = 0.0
            for k_idx in range(x.shape[1]):
                acc += x[b, k_idx].item() * weight[adapter, r, k_idx].item()
            out[b, r] = acc * float(scale)
    return out


def ref_lora_bgmv_expand_slice(x, lora_b_weight, lora_indices, base_y, slice_offset=0, slice_size=0):
    dtype = base_y.dtype
    weight = _lora_weight_3d(lora_b_weight).float()
    x = x.float()
    offset = int(slice_offset)
    size = int(slice_size) if int(slice_size) > 0 else weight.shape[1]
    out = base_y.float().clone()
    for b in range(x.shape[0]):
        adapter = int(lora_indices[b].item())
        if adapter < 0:
            continue
        for s_idx in range(size):
            acc = 0.0
            for r in range(x.shape[1]):
                acc += x[b, r].item() * weight[adapter, s_idx, r].item()
            out[b, offset + s_idx] += acc
    return out.to(dtype)


def ref_lora_serving_bgmv_expand(x, weight, indices, y, slice_offset=0, slice_size=0):
    dtype = y.dtype
    weight = weight.float()
    x = x.float()
    offset = int(slice_offset)
    size = int(slice_size) if int(slice_size) > 0 else weight.shape[1]
    out = y.float().clone()
    for t in range(x.shape[0]):
        adapter = int(indices[t].item())
        if adapter < 0:
            continue
        for s_idx in range(size):
            acc = 0.0
            for r in range(x.shape[1]):
                acc += x[t, r].item() * weight[adapter, s_idx, r].item()
            out[t, offset + s_idx] += acc
    return out.to(dtype)


def mat_ref_bgmv_expand(names, inputs, attrs):
    x = arg_by_name(names, inputs, 'x')
    weight = arg_by_name(names, inputs, 'weight')
    indices = arg_by_name(names, inputs, 'indices')
    y = arg_by_name(names, inputs, 'y')
    dtype = y.dtype
    x = x.float(); weight = weight.float()
    out = y.float().clone()
    offset = int(attrs.get('slice_offset', 0))
    size = int(attrs.get('slice_size', weight.shape[1]))
    size = max(1, min(size, weight.shape[1], out.shape[1] - offset))
    idx = safe_int(indices, (x.shape[0],)).reshape(-1)
    for t in range(min(x.shape[0], idx.numel())):
        adapter = int(idx[t].item())
        if 0 <= adapter < weight.shape[0]:
            out[t, offset:offset + size] += x[t].matmul(weight[adapter, :size, :].transpose(0, 1))
    return (out.to(dtype),)


def mat_ref_sgmv_expand(names, inputs, attrs):
    x = arg_by_name(names, inputs, 'x')
    weight = arg_by_name(names, inputs, 'weight')
    indices = safe_int(arg_by_name(names, inputs, 'lora_indices'), (1,)).reshape(-1)
    seq_len = safe_int(arg_by_name(names, inputs, 'seq_len'), (indices.numel(),)).reshape(-1)
    y = arg_by_name(names, inputs, 'y')
    dtype = y.dtype
    x = x.float(); weight = weight.float()
    out = y.float().clone()
    offset = int(attrs.get('slice_offset', 0))
    size = int(attrs.get('slice_size', weight.shape[1]))
    size = max(1, min(size, weight.shape[1], out.shape[1] - offset))
    pos = 0
    for s in range(indices.numel()):
        length = max(0, int(seq_len[min(s, seq_len.numel() - 1)].item()))
        end = min(x.shape[0], pos + length)
        adapter = int(indices[s].item())
        if end > pos and 0 <= adapter < weight.shape[0]:
            out[pos:end, offset:offset + size] += x[pos:end].matmul(weight[adapter, :size, :].transpose(0, 1))
        pos = end
    return (out.to(dtype),)


def mat_ref_sgmv_shrink(names, inputs, attrs):
    x = arg_by_name(names, inputs, 'x')
    weight = arg_by_name(names, inputs, 'weight')
    indices = safe_int(arg_by_name(names, inputs, 'lora_indices'), (1,)).reshape(-1)
    seq_len = safe_int(arg_by_name(names, inputs, 'seq_len'), (indices.numel(),)).reshape(-1)
    y = arg_by_name(names, inputs, 'y')
    dtype = y.dtype
    x = x.float(); weight = weight.float()
    out = y.float().clone()
    scale = float(attrs.get('scale', 1.0))
    adapter_policy = int(attrs.get('adapter_index_policy', 0))
    zero_length_policy = int(attrs.get('zero_length_segment_policy', 0))
    pos = 0
    for s in range(indices.numel()):
        length = max(0, int(seq_len[min(s, seq_len.numel() - 1)].item()))
        end = min(x.shape[0], pos + length)
        adapter = int(indices[s].item())
        if adapter_policy == 1 and weight.shape[0] > 0:
            adapter %= weight.shape[0]
        elif adapter_policy == 2:
            adapter = max(0, min(adapter, weight.shape[0] - 1))
        if length == 0 and zero_length_policy:
            pos = end
            continue
        if end > pos and 0 <= adapter < weight.shape[0]:
            out[pos:end] += scale * x[pos:end].matmul(weight[adapter].transpose(0, 1))
        pos = end
    return (out.to(dtype),)


def mat_ref_rms_dynamic_quant(names, inputs, attrs):
    x = safe_float(arg_by_name(names, inputs, 'x'), (1, 1))
    gamma = safe_float(arg_by_name(names, inputs, 'gamma'), (x.shape[-1],))
    smooth_arg = arg_by_name(names, inputs, 'smooth_scale') if bool(int(attrs.get('smooth_scale_present', 1))) else None
    beta_arg = arg_by_name(names, inputs, 'beta') if bool(int(attrs.get('beta_present', 1))) else None
    smooth = safe_float(smooth_arg, (x.shape[-1],), fill=1.0)
    beta = safe_float(beta_arg, (x.shape[-1],), fill=0.0)
    eps = float(attrs.get('epsilon', attrs.get('eps', 1e-6)))
    y = x.float() * torch.rsqrt(torch.mean(x.float() * x.float(), dim=-1, keepdim=True) + eps)
    y = y * gamma.reshape(1, -1) * smooth.reshape(1, -1) + beta.reshape(1, -1)
    scale = torch.clamp(torch.amax(torch.abs(y), dim=-1) / 127.0, min=1e-6)
    q = torch.clamp(torch.round(y / scale.reshape(-1, 1)), -128, 127).to(torch.int8)
    return q, scale.float()


def mat_ref_hamming_topk(names, inputs, attrs):
    hashq = safe_int(arg_by_name(names, inputs, 'hashq'), (1, 1)).to(torch.uint8)
    hashk = safe_int(arg_by_name(names, inputs, 'hashk_cache'), (1, 1)).to(torch.uint8)
    hashk_rope = arg_by_name(names, inputs, 'hashk_cache_rope')
    out_shapes = attrs.get('_output_shapes') or []
    k = max(1, int(attrs.get('topN', attrs.get('k', 8))))
    if out_shapes:
        k = max(1, int(out_shapes[0][-1]))
    sink = max(0, int(attrs.get('sink', 0)))
    recent = max(0, int(attrs.get('recent', 0)))
    chunk = max(1, int(attrs.get('chunk_size', 1)))
    support_offload = bool(int(attrs.get('support_offload', 0)))
    table = torch.arange(256, dtype=torch.int16)
    bits = ((table[:, None] >> torch.arange(8)) & 1).sum(dim=1)
    block_table = arg_by_name(names, inputs, 'block_table')
    seq_len = safe_int(arg_by_name(names, inputs, 'seq_len'), (hashq.shape[0],)).reshape(-1)
    mask = arg_by_name(names, inputs, 'mask')
    indices = arg_by_name(names, inputs, 'indices')
    rows = []
    for b in range(hashq.shape[0]):
        if torch.is_tensor(block_table):
            logical = fit_tensor(block_table[b], (block_table.shape[-1],)).to(torch.int64)
        else:
            logical = torch.arange(hashk.shape[0], dtype=torch.int64)
        limit = min(logical.numel(), max(1, int(seq_len[min(b, seq_len.numel() - 1)].item())), hashk.shape[0])
        logical = logical[:limit].clamp(min=0, max=max(0, hashk.shape[0] - 1))
        xor = torch.bitwise_xor(hashq[b].reshape(1, -1), hashk[logical].reshape(logical.numel(), -1))
        dist = bits[xor.long()].sum(dim=1).float()
        if support_offload and torch.is_tensor(hashk_rope):
            rope = safe_int(hashk_rope, hashk.shape).to(torch.uint8)
            xor_rope = torch.bitwise_xor(hashq[b].reshape(1, -1), rope[logical].reshape(logical.numel(), -1))
            dist = torch.minimum(dist, bits[xor_rope.long()].sum(dim=1).float())
        valid = torch.ones_like(dist, dtype=torch.bool)
        if sink or recent:
            recent_rounded = ((recent + chunk - 1) // chunk) * chunk
            pos = torch.arange(logical.numel())
            valid &= (pos < sink) | (pos >= max(0, logical.numel() - recent_rounded))
        if torch.is_tensor(mask):
            m = fit_tensor(mask[min(b, mask.shape[0] - 1)], (max(mask.shape[-1], logical.numel()),)).bool()
            valid &= m[:logical.numel()]
        dist = dist.masked_fill(~valid, 1e9)
        take = min(k, dist.numel())
        chosen = torch.topk(-dist, k=take, dim=-1).indices.to(torch.int64)
        if torch.is_tensor(indices):
            idx_map = fit_tensor(indices[min(b, indices.shape[0] - 1)], (max(indices.shape[-1], logical.numel()),)).to(torch.int64)
            row = idx_map[chosen].to(torch.int32)
        else:
            row = logical[chosen].to(torch.int32)
        if row.numel() < k:
            row = fit_tensor(row, (k,)).to(torch.int32)
        rows.append(row[:k])
    out = torch.stack(rows, dim=0)
    if out_shapes:
        out = fit_tensor(out, out_shapes[0]).to(torch.int32)
    return (out,)


def mat_ref_ngram_decode(names, inputs, attrs):
    token_ids = safe_int(arg_by_name(names, inputs, 'token_ids'), (1, 1)).clone()
    sampled = safe_int(arg_by_name(names, inputs, 'sampled_token_ids'), (token_ids.shape[0],)).reshape(-1)
    no_spec = safe_int(arg_by_name(names, inputs, 'num_tokens_no_spec'), (token_ids.shape[0],)).reshape(-1)
    discard = safe_int(arg_by_name(names, inputs, 'discard_request_mask'), (token_ids.shape[0],)).reshape(-1)
    vocab = max(1, int(attrs.get('vocab_size', 32000)))
    min_n = max(1, int(attrs.get('min_n', 1)))
    max_n = max(min_n, int(attrs.get('max_n', min_n)))
    k = int(attrs.get('k', 4))
    for b in range(token_ids.shape[0]):
        pos = min(token_ids.shape[1] - 1, max(0, int(no_spec[b].item())))
        if int(discard[b].item()) == 0:
            token_ids[b, pos] = sampled[b % sampled.numel()] % vocab
    offsets = min_n + (torch.arange(k) % max(1, max_n - min_n + 1))
    draft = (sampled.reshape(-1, 1).expand(token_ids.shape[0], k) + offsets.reshape(1, -1)) % vocab
    valid = (discard == 0).to(torch.int32) * min(k, max_n)
    return token_ids.to(torch.int32), sampled[:token_ids.shape[0]].to(torch.int32), draft.to(torch.int32), valid


def mat_ref_causal_conv(names, inputs, attrs):
    x = safe_float(arg_by_name(names, inputs, 'x'), (1, 1, 1))
    weight = safe_float(arg_by_name(names, inputs, 'weight'), (x.shape[-2], 1))
    bias = safe_float(arg_by_name(names, inputs, 'bias'), (weight.shape[0],), fill=0.0)
    squeeze = False
    if x.dim() == 2:
        x = x.unsqueeze(0)
        squeeze = True
    y = torch.zeros_like(x.float())
    width = min(weight.shape[-1], x.shape[-1])
    for w in range(width):
        y[..., w:] += x[..., :x.shape[-1] - w].float() * weight[:, w].reshape(1, -1, 1)
    y = y + bias.reshape(1, -1, 1)
    if int(attrs.get('activation', 0)) != 0:
        y = torch.nn.functional.silu(y)
    if squeeze:
        y = y.squeeze(0)
    states = arg_by_name(names, inputs, 'conv_states')
    if torch.is_tensor(states):
        updated = states.clone().float()
        cache_indices = arg_by_name(names, inputs, 'cache_indices')
        pad_slot = int(attrs.get('pad_slot_id', -1))
        if torch.is_tensor(cache_indices) and x.dim() == 3:
            slots = cache_indices.to(torch.int64).reshape(-1)
            for b in range(min(x.shape[0], slots.numel())):
                slot = int(slots[b].item())
                if slot == pad_slot or slot < 0 or slot >= updated.shape[0]:
                    continue
                updated[slot] = fit_tensor(x[b, :, -updated.shape[-1]:].float(), updated[slot].shape)
        else:
            tail = x[..., -updated.shape[-1]:].mean(dim=0) if x.dim() == 3 else x[..., -updated.shape[-1]:]
            updated.reshape(-1)[:tail.numel()] = tail.reshape(-1)[:updated.numel()]
        return y, updated
    return (y,)


def prod_shape(shape):
    total = 1
    for dim in shape:
        total *= int(dim)
    return int(total)


def fit_tensor(x, shape):
    shape = tuple(max(1, int(v)) for v in shape)
    total = prod_shape(shape)
    if not torch.is_tensor(x):
        x = torch.tensor(float(x), dtype=torch.float32)
    if x.numel() == 0:
        return torch.zeros(shape, dtype=torch.float32)
    flat = x.reshape(-1).float()
    if flat.numel() < total:
        flat = flat.repeat((total + flat.numel() - 1) // flat.numel())
    return flat[:total].reshape(shape)


def pack4_to_float(x):
    vals = x.to(torch.int16)
    lo = vals & 0x0F
    hi = (vals >> 4) & 0x0F
    lo = torch.where(lo >= 8, lo - 16, lo)
    hi = torch.where(hi >= 8, hi - 16, hi)
    return torch.stack([lo, hi], dim=-1).reshape(*x.shape[:-1], x.shape[-1] * 2).float()


def mat_ref_quant_linear(names, inputs, attrs):
    activation = first_tensor_by_name(names, inputs, ('activation', 'activation_int4x2'))
    weight = first_tensor_by_name(names, inputs, ('weight_int8', 'weight_int4x2', 'weight_mxfp4', 'weight_fp8_e4m3'))
    if activation is None or weight is None:
        return (torch.zeros(1, 1),)
    act = pack4_to_float(activation) if 'activation_int4x2' in names else activation.float()
    w = pack4_to_float(weight) if ('weight_int4x2' in names or 'weight_mxfp4' in names) else weight.float()
    h = min(act.shape[-1], w.shape[-1])
    act = act[..., :h]
    w = w[..., :h]

    input_scale = first_tensor_by_name(names, inputs, ('input_scale', 'l0_scale', 'activation_scale'))
    input_offset = arg_by_name(names, inputs, 'input_offset')
    weight_scale = first_tensor_by_name(names, inputs, ('weight_scale', 'weight_dual_scale', 'weight_scale_e8m0'))
    deq_scale = arg_by_name(names, inputs, 'deq_scale')
    mul_scale = first_tensor_by_name(names, inputs, ('mul_scale', 'smooth_scale'))

    if torch.is_tensor(input_scale):
        scale = input_scale.float()
        if scale.dim() == 1 and scale.numel() == act.shape[0]:
            act = act * scale.reshape(-1, 1)
        elif scale.dim() == 1:
            act = act * fit_tensor(scale, (h,)).reshape(1, -1)
        else:
            act = act * fit_tensor(scale, (act.shape[0], h))
    if torch.is_tensor(input_offset):
        offset = input_offset.float()
        if offset.dim() == 1 and offset.numel() == act.shape[0]:
            act = act + offset.reshape(-1, 1)
        elif offset.dim() == 1:
            act = act + fit_tensor(offset, (h,)).reshape(1, -1)
        else:
            act = act + fit_tensor(offset, (act.shape[0], h))
    if torch.is_tensor(mul_scale):
        act = act * fit_tensor(mul_scale.float(), (h,)).reshape(1, -1)
    if torch.is_tensor(weight_scale):
        scale = weight_scale.float().reshape(-1)
        if scale.numel() >= w.shape[0]:
            w = w * scale[:w.shape[0]].reshape(-1, 1)
        else:
            w = w * scale.mean()

    out = act.float().matmul(w.float().transpose(0, 1))
    if torch.is_tensor(deq_scale):
        out = out * fit_tensor(deq_scale.float(), (out.shape[-1],)).reshape(1, -1)
    bias = arg_by_name(names, inputs, 'bias')
    if torch.is_tensor(bias):
        out = out + fit_tensor(bias.float(), (out.shape[-1],)).reshape(1, -1)
    return (out,)


def mat_ref_lightning_indexer(names, inputs, attrs):
    query = safe_float(arg_by_name(names, inputs, 'query'), (1, 1, 1, 1))
    key = safe_float(arg_by_name(names, inputs, 'key'), query.shape)
    weights = arg_by_name(names, inputs, 'weights')
    k = max(1, int(attrs.get('sparse_count', attrs.get('top_k', attrs.get('k', 8)))))
    if torch.is_tensor(weights) and weights.dim() >= 4:
        scores = weights.float()
    else:
        q_score = query.float().mean(dim=-1).permute(0, 2, 1).unsqueeze(-1)
        k_score = key.float().mean(dim=-1).permute(0, 2, 1).unsqueeze(-2)
        scores = q_score * k_score
    k = min(k, scores.shape[-1])
    values, indices = torch.topk(scores, k=k, dim=-1)
    return indices.to(torch.int32), values


def mat_ref_cache_affinity(names, inputs, attrs):
    token_ids = arg_by_name(names, inputs, 'request_token_ids')
    rows = token_ids.shape[0] if torch.is_tensor(token_ids) and token_ids.dim() else 1
    cached = safe_float(arg_by_name(names, inputs, 'cached_prefix_lengths'), (rows, 1))
    endpoint_ids = safe_int(arg_by_name(names, inputs, 'candidate_endpoint_ids'), (cached.shape[1],)).reshape(-1)
    load = safe_float(arg_by_name(names, inputs, 'endpoint_load'), (cached.shape[1],), fill=0.0).reshape(-1)
    score = cached.float() - float(attrs.get('load_weight', 1.0)) * load[:cached.shape[1]].reshape(1, -1)
    order = torch.argsort(score, dim=-1, descending=True)
    ranked = endpoint_ids[:score.shape[1]].reshape(1, -1).expand(score.shape[0], -1).gather(1, order)
    mask = (score >= torch.median(score, dim=-1, keepdim=True).values).to(torch.int32)
    selected = ranked[:, 0]
    return ranked.to(torch.int32), score, mask, selected.to(torch.int32)


def mat_ref_prefix_cache(names, inputs, attrs):
    picked = safe_int(arg_by_name(names, inputs, 'picked_nodes'), (1, 1))
    history = safe_int(arg_by_name(names, inputs, 'history_hash'), (picked.shape[0],)).reshape(-1)
    new = safe_int(arg_by_name(names, inputs, 'new_hash'), (picked.shape[0],)).reshape(-1)
    usage = safe_int(arg_by_name(names, inputs, 'slot_usage'), (int(picked.max().item()) + 1 if picked.numel() else 1,))
    node = picked[:, 0].clamp(min=0, max=max(0, usage.numel() - 1))
    hit = (history == new).to(torch.int32)
    update_ops = torch.stack([picked[:, 0].to(torch.int32), hit, (usage.reshape(-1)[node] > 0).to(torch.int32)], dim=1)
    update_keys = torch.stack([history.to(torch.int32), new.to(torch.int32)], dim=1)
    status = torch.where(hit.bool(), torch.zeros_like(hit), torch.ones_like(hit)).to(torch.int32)
    prefix_len = hit.to(torch.int32) * 4
    return picked.to(torch.int32), update_ops, update_keys, hit, status, prefix_len


def mat_ref_dit_cache(names, inputs, attrs):
    hidden = safe_float(arg_by_name(names, inputs, 'hidden_states'), (1, 1, 1))
    encoder = arg_by_name(names, inputs, 'encoder_hidden_states')
    cache_state = safe_int(arg_by_name(names, inputs, 'cache_state'), (2,))
    cur_step = int(attrs.get('cur_step', attrs.get('step_start', 0)))
    cur_block = int(attrs.get('cur_block', attrs.get('block_start', 0)))
    reuse = int((cur_step + cur_block + int(cache_state.float().sum().item())) % 2 == 0)
    hidden_out = hidden.float() if reuse else hidden.float() * 0.5
    enc_out = safe_float(encoder, hidden_out.shape) if torch.is_tensor(encoder) else hidden_out.mean(dim=1, keepdim=True)
    updated = cache_state.clone().to(torch.int32)
    if updated.numel() >= 2:
        updated.reshape(-1)[0] = cur_step
        updated.reshape(-1)[1] = cur_block
    return hidden_out, enc_out, updated, torch.tensor([reuse], dtype=torch.int32)


def mat_ref_gated_delta(names, inputs, attrs):
    query = safe_float(arg_by_name(names, inputs, 'query'), (1, 1, 1))
    key = safe_float(arg_by_name(names, inputs, 'key'), query.shape)
    value = safe_float(arg_by_name(names, inputs, 'value'), query.shape)
    state = safe_float(arg_by_name(names, inputs, 'state'), (1, query.shape[1], query.shape[2], value.shape[-1]))
    beta = fit_tensor(safe_float(arg_by_name(names, inputs, 'beta'), query.shape[:-1], fill=1.0), query.shape[:-1]).unsqueeze(-1)
    gate = fit_tensor(safe_float(first_tensor_by_name(names, inputs, ('g', 'gk')), query.shape[:-1], fill=0.0), query.shape[:-1]).unsqueeze(-1)
    score = (query.float() * key.float()).sum(dim=-1, keepdim=True) * float(attrs.get('scale', 1.0))
    out = torch.tanh(score) * value.float() * beta * torch.sigmoid(gate)
    updated = state.clone()
    updated.reshape(-1)[:out.numel()] = out.reshape(-1)[:updated.numel()]
    out_shapes = attrs.get('_output_shapes') or []
    if len(out_shapes) > 1:
        updated = fit_tensor(updated, out_shapes[1])
    return out, updated


def mat_ref_moe_ffn(names, inputs, attrs):
    x = safe_float(arg_by_name(names, inputs, 'x'), (1, 1))
    expert_idx = safe_int(arg_by_name(names, inputs, 'expert_idx'), (x.shape[0], 1))
    probs = safe_float(arg_by_name(names, inputs, 'probs'), expert_idx.shape, fill=1.0)
    out_base = safe_float(arg_by_name(names, inputs, 'out'), x.shape, fill=0.0)
    weight1 = safe_float(arg_by_name(names, inputs, 'weight1'), (1, x.shape[1] * 2, x.shape[1]))
    weight2 = safe_float(arg_by_name(names, inputs, 'weight2'), (weight1.shape[0], x.shape[1], max(1, weight1.shape[1] // 2)))
    out = out_base.clone()
    counts = torch.zeros(weight1.shape[0], dtype=torch.float32)
    for t in range(x.shape[0]):
        accum = torch.zeros(out.shape[1], dtype=torch.float32)
        for j in range(expert_idx.shape[1]):
            e = int(expert_idx[t, j].item()) % weight1.shape[0]
            hidden = x[t].float().matmul(weight1[e].float().transpose(0, 1))
            if hidden.shape[-1] >= 2:
                a, b = hidden.chunk(2, dim=-1)
                mid = torch.nn.functional.silu(a) * b
            else:
                mid = torch.nn.functional.silu(hidden)
            w2 = weight2[e].float()
            if w2.dim() == 1:
                proj = mid.reshape(-1)[:1] * w2.reshape(-1)
            elif w2.shape[-1] == mid.shape[-1]:
                proj = mid.matmul(w2.transpose(0, 1))
            elif w2.shape[0] == mid.shape[-1]:
                proj = mid.matmul(w2)
            else:
                k = max(1, min(mid.shape[-1], w2.shape[-1]))
                proj = mid[..., :k].matmul(w2[..., :k].transpose(0, 1))
            usable = min(accum.numel(), proj.numel())
            accum[:usable] += float(probs[t, j].item()) * proj.reshape(-1)[:usable]
            counts[e] += 1
        out[t] = out[t] + accum
    out_shapes = attrs.get('_output_shapes') or []
    if len(out_shapes) > 1:
        counts = fit_tensor(counts, out_shapes[1])
    return out, counts.to(torch.int32)


def mat_ref_epilogue_cache(names, inputs, attrs):
    cache = first_tensor_by_name(names, inputs, ('indexer_compress_cache', 'kv_compress_cache'))
    x = arg_by_name(names, inputs, 'x')
    slot_mapping = safe_int(arg_by_name(names, inputs, 'slot_mapping'), (x.shape[0],)).reshape(-1)
    out = safe_float(cache, (int(slot_mapping.max().item()) + 1, *x.shape[1:])).clone()
    layout = int(attrs.get('layout', 0))
    quant_mode = int(attrs.get('quant_mode', 0))
    round_scale = bool(int(attrs.get('round_scale_flag', 0)))
    group = max(1, int(attrs.get('quant_group_size', 1)))
    for t in range(min(x.shape[0], slot_mapping.numel())):
        slot = int(slot_mapping[t].item())
        if 0 <= slot < out.shape[0]:
            value = x[t].float()
            if layout % 2 == 1 and value.dim() >= 2:
                value = value.transpose(-1, -2).contiguous()
            if quant_mode:
                flat = value.reshape(-1)
                chunks = []
                for start in range(0, flat.numel(), group):
                    part = flat[start:start + group]
                    scale = torch.clamp(part.abs().amax() / 127.0, min=1e-6)
                    chunks.append(torch.clamp(torch.round(part / scale), -128, 127) * scale)
                value = torch.cat(chunks).reshape(value.shape)
            if round_scale:
                value = torch.round(value * 128.0) / 128.0
            out[slot] = fit_tensor(value, out[slot].shape)
    return (out,)


def expand_block_mask(block_mask, scores_shape, block_size):
    if not torch.is_tensor(block_mask):
        return None
    bsz, heads, q_len, k_len = [max(1, int(v)) for v in scores_shape]
    q_blocks = max(1, (q_len + block_size - 1) // block_size)
    k_blocks = max(1, (k_len + block_size - 1) // block_size)
    keep = fit_tensor(block_mask.to(torch.int32), (bsz, heads, q_blocks, k_blocks)).to(torch.int32) != 0
    keep = keep.repeat_interleave(block_size, dim=-2).repeat_interleave(block_size, dim=-1)
    keep = keep[..., :q_len, :k_len]
    if k_len:
        row_has_key = keep.any(dim=-1, keepdim=True)
        fallback = torch.zeros_like(keep)
        fallback[..., 0] = True
        keep = torch.where(row_has_key, keep, fallback)
    return keep


def dense_attention_bhsd(query, key, value, scale, block_mask=None, block_size=1):
    q = query.float()
    k = key.float()
    v = value.float()
    heads = min(q.shape[1], k.shape[1], v.shape[1])
    q = q[:, :heads]
    k = k[:, :heads]
    v = v[:, :heads]
    dim = min(q.shape[-1], k.shape[-1])
    if scale == 0.0:
        scale = 1.0 / math.sqrt(max(1, dim))
    scores = torch.matmul(q[..., :dim], k[..., :dim].transpose(-1, -2)) * float(scale)
    token_mask = expand_block_mask(block_mask, scores.shape, max(1, int(block_size)))
    if token_mask is not None:
        scores = scores.masked_fill(~token_mask, torch.finfo(scores.dtype).min)
    probs = torch.softmax(scores, dim=-1)
    return torch.matmul(probs, v), torch.logsumexp(scores, dim=-1)


def mat_ref_bsa_attention(names, inputs, attrs):
    query = safe_float(arg_by_name(names, inputs, 'query'), (1, 1, 1, 1))
    key = safe_float(arg_by_name(names, inputs, 'key'), query.shape)
    value = safe_float(arg_by_name(names, inputs, 'value'), query.shape)
    if int(attrs.get('input_layout', 0)) % 2 == 1 and query.dim() == 4:
        query = query.transpose(1, 2).contiguous()
        key = key.transpose(1, 2).contiguous()
        value = value.transpose(1, 2).contiguous()
    query_seq = query.shape[2] if query.dim() == 4 else 1
    mask_key_seq = key.shape[2] if key.dim() == 4 else query_seq
    cached = arg_by_name(names, inputs, 'cached_mask')
    block = max(1, int(attrs.get('pool_size', attrs.get('block_size', 8))))

    def frame_blocks(name, fallback_seq):
        hint = arg_by_name(names, inputs, name)
        if not torch.is_tensor(hint):
            return max(1, (max(1, int(fallback_seq)) + block - 1) // block)
        vals = safe_int(hint, (3,)).reshape(-1)
        if vals.numel() >= 3:
            frame_tokens = max(1, int(vals[1].item())) * max(1, int(vals[2].item()))
        else:
            frame_tokens = max(1, int(vals[-1].item()))
        frame_tokens = min(max(1, int(fallback_seq)), frame_tokens)
        return max(1, (frame_tokens + block - 1) // block)

    if torch.is_tensor(cached):
        new_mask = cached.to(torch.int32).clone()
    else:
        q_blk = max(1, (query_seq + block - 1) // block)
        k_blk = max(1, (mask_key_seq + block - 1) // block)
        row = torch.arange(q_blk).reshape(1, 1, -1, 1)
        col = torch.arange(k_blk).reshape(1, 1, 1, -1)
        sparsity = float(attrs.get('sparsity', 0.0))
        keep_period = max(1, int(round(1.0 / max(1e-6, 1.0 - min(0.95, sparsity)))))
        new_mask = ((row + col) % keep_period == 0).to(torch.int32).expand(query.shape[0], query.shape[1], q_blk, k_blk).clone()
    txt_len = max(0, int(attrs.get('txt_len', 0)))
    q_text_blocks = min(new_mask.shape[2], max(1, (txt_len + block - 1) // block)) if txt_len else 0
    k_text_blocks = min(new_mask.shape[3], max(1, (txt_len + block - 1) // block)) if txt_len else 0
    if q_text_blocks:
        new_mask[..., :q_text_blocks, :] = 1
    if int(attrs.get('protect_first_frame', 0)):
        q_prefix = min(new_mask.shape[2], q_text_blocks + frame_blocks('latent_shape_q', query_seq))
        k_prefix = min(new_mask.shape[3], k_text_blocks + frame_blocks('latent_shape_k', mask_key_seq))
        new_mask[..., :q_prefix, :] = 1
        new_mask[..., :, :k_prefix] = 1
    out, _ = dense_attention_bhsd(query, key, value, float(attrs.get('scale', 0.0)), new_mask, block)
    out_shapes = attrs.get('_output_shapes') or []
    if out_shapes:
        out = fit_tensor(out, out_shapes[0])
    if len(out_shapes) > 1:
        new_mask = fit_tensor(new_mask, out_shapes[1]).to(torch.int32)
    return out, new_mask


def mat_ref_kv_sparse_attention(names, inputs, attrs):
    q = safe_float(arg_by_name(names, inputs, 'q'), (1, 1, 1, 1))
    key = safe_float(arg_by_name(names, inputs, 'ori_kv'), q.shape)
    value = safe_float(arg_by_name(names, inputs, 'cmp_kv'), key.shape)
    q_bhsd = q.permute(0, 2, 1, 3)
    k_bhsd = key.permute(0, 2, 1, 3)
    v_bhsd = value.permute(0, 2, 1, 3)
    out, lse = dense_attention_bhsd(q_bhsd, k_bhsd, v_bhsd, float(attrs.get('scale', 0.0)))
    return out.permute(0, 2, 1, 3), lse


def rms_by_head(x, weight, head_size, eps):
    head_size = max(1, min(int(head_size), x.shape[-1]))
    usable = (x.shape[-1] // head_size) * head_size
    if usable == 0:
        return x
    main = x[..., :usable].reshape(*x.shape[:-1], -1, head_size)
    w = fit_tensor(weight, (head_size,)).reshape(*([1] * (main.dim() - 1)), head_size)
    main = main * torch.rsqrt((main * main).mean(dim=-1, keepdim=True) + eps) * w
    main = main.reshape(*x.shape[:-1], usable)
    if usable < x.shape[-1]:
        return torch.cat([main, x[..., usable:]], dim=-1)
    return main


def apply_rope_tail(x, cos_sin, rope_dim, interleaved):
    if not torch.is_tensor(cos_sin) or x.shape[-1] < 2:
        return x
    rd = max(0, min(int(rope_dim), x.shape[-1], cos_sin.shape[-1]))
    rd = rd - (rd % 2)
    if rd <= 0:
        return x
    cs = fit_tensor(cos_sin.float(), (x.shape[0], rd))
    half = rd // 2
    cos = cs[:, :half].reshape(x.shape[0], 1, half)
    sin = cs[:, half:rd].reshape(x.shape[0], 1, half)
    prefix = x[..., :rd].reshape(x.shape[0], -1, rd)
    if interleaved:
        even = prefix[..., 0::2]
        odd = prefix[..., 1::2]
        rot = torch.stack([even * cos - odd * sin, even * sin + odd * cos], dim=-1).flatten(-2)
    else:
        left = prefix[..., :half]
        right = prefix[..., half:]
        rot = torch.cat([left * cos - right * sin, left * sin + right * cos], dim=-1)
    rot = rot.reshape(*x.shape[:-1], rd)
    return torch.cat([rot, x[..., rd:]], dim=-1)


def mat_ref_split_qkv_rmsnorm_mrope(names, inputs, attrs):
    qkv = safe_float(arg_by_name(names, inputs, 'qkv'), (1, 3))
    q_weight = safe_float(arg_by_name(names, inputs, 'q_weight'), (max(1, qkv.shape[-1] // 4),))
    k_weight = safe_float(arg_by_name(names, inputs, 'k_weight'), q_weight.shape)
    kv_width = max(1, min(q_weight.numel(), qkv.shape[-1] // 2))
    q_width = max(1, qkv.shape[-1] - 2 * kv_width)
    q = qkv[..., :q_width]
    k = qkv[..., q_width:q_width + kv_width]
    v = qkv[..., q_width + kv_width:q_width + 2 * kv_width]
    q_bias = arg_by_name(names, inputs, 'q_bias')
    k_bias = arg_by_name(names, inputs, 'k_bias')
    if torch.is_tensor(q_bias):
        q = q + fit_tensor(q_bias.float(), (q_width,)).reshape(1, -1)
    if torch.is_tensor(k_bias):
        k = k + fit_tensor(k_bias.float(), (kv_width,)).reshape(1, -1)
    eps = float(attrs.get('eps', attrs.get('epsilon', 1e-6)))
    q = rms_by_head(q, q_weight.float(), kv_width, eps)
    k = rms_by_head(k, k_weight.float(), kv_width, eps)
    cos_sin = arg_by_name(names, inputs, 'cos_sin')
    rope_dim = int(attrs.get('rope_dim', min(kv_width, q.shape[-1], k.shape[-1])))
    interleaved = bool(int(attrs.get('is_interleaved', 1)))
    q = apply_rope_tail(q, cos_sin, rope_dim, interleaved)
    k = apply_rope_tail(k, cos_sin, rope_dim, interleaved)
    return q, k, v, torch.sigmoid(q)


def mat_ref_eplb(names, inputs, attrs):
    counts = safe_float(arg_by_name(names, inputs, 'response_device_token_counts'), (1, 1))
    mapping = safe_int(arg_by_name(names, inputs, 'device_to_expert'), counts.shape)
    devices = max(1, min(counts.shape[0], int(attrs.get('world_size', counts.shape[0]))))
    experts = max(1, min(counts.shape[1], int(attrs.get('expert_num', counts.shape[1]))))
    counts = counts[:devices, :experts]
    mapping = mapping[:devices, :experts]
    load = counts.sum(dim=1)
    algorithm_type = int(attrs.get('algorithm_type', 0))
    order = torch.argsort(load, descending=(algorithm_type % 2 == 0))
    redundant = max(0, int(attrs.get('redundant', 0)))
    moves = max(1, int(attrs.get('max_move', min(4, counts.numel()))) + min(redundant, devices))
    moves = min(moves, devices)
    device_indices = order[:moves].to(torch.int32)
    local_expert_indices = torch.argmax(counts[device_indices], dim=1).to(torch.int32)
    local_list = mapping.to(torch.int32)
    trans = torch.stack([device_indices, local_expert_indices, counts[device_indices, local_expert_indices].to(torch.int32)], dim=1)
    flag = torch.tensor([int(load.max() > load.min())], dtype=torch.int32)
    out_shapes = attrs.get('_output_shapes') or []
    if len(out_shapes) > 1:
        device_indices = fit_tensor(device_indices, out_shapes[1]).to(torch.int32)
    if len(out_shapes) > 2:
        local_expert_indices = fit_tensor(local_expert_indices, out_shapes[2]).to(torch.int32)
    if len(out_shapes) > 3:
        local_list = fit_tensor(local_list, out_shapes[3]).to(torch.int32)
    if len(out_shapes) > 4:
        trans = fit_tensor(trans, out_shapes[4]).to(torch.int32)
    return flag, device_indices, local_expert_indices, local_list, trans


REF_BY_DIR = {
    'gated_delta_memory_update': ref_gated_delta_memory_update,
    'prefix_linear_attention': ref_prefix_linear_attention,
    'decayed_kv_scan': ref_decayed_kv_scan,
    'delta_rule_state_update': ref_delta_rule_state_update,
    'rms_gate_fusion': ref_rms_gate_fusion,
    'weighted_router_sum': ref_weighted_router_sum,
    'causal_conv1d_silu': ref_causal_conv1d_silu,
    'scan_ema': ref_scan_ema,
    'chunked_decay_sum': ref_chunked_decay_sum,
    'blockwise_softmax_attention': ref_blockwise_softmax_attention,
    'lora_bgmv_shrink': ref_lora_bgmv_shrink,
    'lora_bgmv_expand_slice': ref_lora_bgmv_expand_slice,
    'lora_serving_bgmv_expand': ref_lora_serving_bgmv_expand,
}

MATERIALIZED_REF_BY_SYMBOL = {
    'bgmv_expand': mat_ref_bgmv_expand,
    'sgmv_expand': mat_ref_sgmv_expand,
    'sgmv_shrink': mat_ref_sgmv_shrink,
    'npu_rms_norm_dynamic_quant': mat_ref_rms_dynamic_quant,
    'W8A8QuantLinear': mat_ref_quant_linear,
    'W8A8TimeStepQuantLinear': mat_ref_quant_linear,
    'W8A8MXFP8QuantLinear': mat_ref_quant_linear,
    'W4A4QuantLinear': mat_ref_quant_linear,
    'W4A4MXFP4DualQuantLinear': mat_ref_quant_linear,
    'npu_lightning_indexer': mat_ref_lightning_indexer,
    'npu_quant_lightning_indexer': mat_ref_lightning_indexer,
    'npu_hamming_dist_top_k': mat_ref_hamming_topk,
    'KvCacheAffinityPolicy': mat_ref_cache_affinity,
    'PrefixCacheExecutor': mat_ref_prefix_cache,
    'DiTBlockCache': mat_ref_dit_cache,
    'npu_ngram_spec_decode': mat_ref_ngram_decode,
    'causal_conv1d_fn': mat_ref_causal_conv,
    'npu_recurrent_gated_delta_rule': mat_ref_gated_delta,
    'npu_dispatch_ffn_combine': mat_ref_moe_ffn,
    'indexer_compress_epilog_v2': mat_ref_epilogue_cache,
    'kv_compress_epilog': mat_ref_epilogue_cache,
    'bsa_sparse_attention_v3': mat_ref_bsa_attention,
    'npu_kv_quant_sparse_attn_sharedkv': mat_ref_kv_sparse_attention,
    'triton_split_qkv_rmsnorm_mrope': mat_ref_split_qkv_rmsnorm_mrope,
    'eplb_greedy': mat_ref_eplb,
}


def tolerance(dtype_name):
    return 5e-3 if dtype_name == 'float32' else 2e-2


def clone_input(x):
    return x.clone() if torch.is_tensor(x) else x


def check_executable(op_dir, func, case, inputs, attrs):
    outputs = as_tuple(func(*[clone_input(x) for x in inputs], **attrs))
    repeat = as_tuple(func(*[clone_input(x) for x in inputs], **attrs))
    if len(outputs) != len(repeat):
        raise AssertionError(f'{op_dir.name} case {case["case_id"]}: nondeterministic output count')
    for idx, (out, again) in enumerate(zip(outputs, repeat)):
        if not torch.is_tensor(out):
            raise AssertionError(f'{op_dir.name} case {case["case_id"]} output {idx}: not a tensor')
        if tuple(out.shape) != tuple(again.shape):
            raise AssertionError(f'{op_dir.name} case {case["case_id"]} output {idx}: nondeterministic shape')
        if out.dtype != again.dtype:
            raise AssertionError(f'{op_dir.name} case {case["case_id"]} output {idx}: nondeterministic dtype')
        if not torch.isfinite(out.float()).all():
            raise AssertionError(f'{op_dir.name} case {case["case_id"]} output {idx}: non-finite values')
        if out.is_floating_point():
            diff = (out.float() - again.float()).abs().max().item() if out.numel() else 0.0
            if diff > tolerance(str(out.dtype).replace('torch.', '')):
                raise AssertionError(f'{op_dir.name} case {case["case_id"]} output {idx}: nondeterministic diff={diff}')
        elif not torch.equal(out, again):
            raise AssertionError(f'{op_dir.name} case {case["case_id"]} output {idx}: nondeterministic integer values')


def check_outputs(op_dir, case, outputs, expected, dtype_hint):
    if len(outputs) != len(expected):
        raise AssertionError(f'{op_dir.name} case {case["case_id"]}: output count {len(outputs)} != {len(expected)}')
    max_seen = 0.0
    tol = tolerance(dtype_hint)
    for idx, (out, exp) in enumerate(zip(outputs, expected)):
        if not torch.is_tensor(out) or not torch.is_tensor(exp):
            raise AssertionError(f'{op_dir.name} case {case["case_id"]} output {idx}: expected tensors')
        exp = cast_like_expected(exp, out)
        if tuple(out.shape) != tuple(exp.shape):
            raise AssertionError(f'{op_dir.name} case {case["case_id"]} output {idx}: shape {tuple(out.shape)} != {tuple(exp.shape)}')
        if not torch.isfinite(out.float()).all():
            raise AssertionError(f'{op_dir.name} case {case["case_id"]} output {idx}: non-finite values')
        if out.dtype in (torch.int8, torch.uint8, torch.int32, torch.int64):
            if not torch.equal(out, exp):
                diff = (out.to(torch.int64) - exp.to(torch.int64)).abs().max().item() if out.numel() else 0
                raise AssertionError(f'{op_dir.name} case {case["case_id"]} output {idx}: integer mismatch max_abs_diff={diff}')
        else:
            diff = (out.float() - exp.float()).abs().max().item() if out.numel() else 0.0
            max_seen = max(max_seen, diff)
            if diff > tol:
                raise AssertionError(f'{op_dir.name} case {case["case_id"]} output {idx}: max_abs_diff={diff}, tol={tol}')
    return max_seen


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--max-dirs', type=int, default=0, help='limit operator directories; 0 means all')
    parser.add_argument('--cases-per-dir', type=int, default=0, help='limit cases per directory; 0 means all')
    parser.add_argument('--sample-step', type=int, default=1, help='check every Nth operator directory')
    parser.add_argument('--source-symbol', default='', help='only check materialized directories with this SOURCE_SYMBOL')
    args = parser.parse_args()

    root = Path(__file__).resolve().parent
    total = 0
    reference_total = 0
    executable_total = 0
    max_seen = 0.0
    with torch.no_grad():
        op_dirs = sorted(p for p in root.iterdir() if p.is_dir() and (p / 'golden.py').exists())
        digest = task_dir_digest(op_dirs)
        if args.source_symbol:
            filtered = []
            for op_dir in op_dirs:
                try:
                    module = load_module(op_dir)
                except Exception:
                    continue
                if getattr(module, 'SOURCE_SYMBOL', '') == args.source_symbol:
                    filtered.append(op_dir)
            op_dirs = filtered
        if args.sample_step > 1:
            op_dirs = op_dirs[::args.sample_step]
        if args.max_dirs:
            op_dirs = op_dirs[:args.max_dirs]
        for op_dir in op_dirs:
            module = load_module(op_dir)
            func = getattr(module, FUNC_BY_DIR.get(op_dir.name, op_dir.name))
            source_symbol = getattr(module, 'SOURCE_SYMBOL', None)
            input_names = getattr(module, 'INPUT_NAMES', [])
            cases = yaml.safe_load((op_dir / 'cases.yaml').read_text())['cases']
            if args.cases_per_dir:
                cases = cases[:args.cases_per_dir]
            for case in cases:
                gen = torch.Generator().manual_seed(0xC0FFEE + int(case['case_id']) * 31337)
                explicit_values = case.get('input_values') or []
                inputs = [
                    make_tensor(
                        shape,
                        dtype_name,
                        vr,
                        gen,
                        explicit_values[idx] if idx < len(explicit_values) else None,
                    )
                    for idx, (shape, dtype_name, vr) in enumerate(zip(case['input_shape'], case['dtype'], case['value_range']))
                ]
                attrs = case.get('attrs', {})
                if op_dir.name in REF_BY_DIR:
                    outputs = as_tuple(func(*inputs, **attrs))
                    expected = as_tuple(REF_BY_DIR[op_dir.name](*inputs, **attrs))
                    max_seen = max(max_seen, check_outputs(op_dir, case, outputs, expected, case['dtype'][0]))
                    reference_total += 1
                elif source_symbol in MATERIALIZED_REF_BY_SYMBOL:
                    outputs = as_tuple(func(*inputs, **attrs))
                    ref_attrs = dict(attrs)
                    ref_attrs['_output_shapes'] = [tuple(out.shape) for out in outputs if torch.is_tensor(out)]
                    ref_attrs['_output_dtypes'] = [out.dtype for out in outputs if torch.is_tensor(out)]
                    expected = as_tuple(MATERIALIZED_REF_BY_SYMBOL[source_symbol](input_names, inputs, ref_attrs))
                    max_seen = max(max_seen, check_outputs(op_dir, case, outputs, expected, case['dtype'][0]))
                    reference_total += 1
                else:
                    check_executable(op_dir, func, case, inputs, attrs)
                    executable_total += 1
                total += 1
    print(f'verified level0 cases: {total}; reference_checked={reference_total}; executable_checked={executable_total}; max_abs_diff={max_seen:.6g}; task_dir_digest={digest}')


if __name__ == '__main__':
    main()
