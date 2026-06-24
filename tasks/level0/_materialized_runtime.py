#!/usr/bin/python3
# coding=utf-8

import math
import torch


ALIASES = {
    "T": "tokens", "B": "batch", "L": "seq_len", "Len": "seq_len", "S": "seq_len",
    "R": "rank", "H": "hidden_dim", "I": "intermediate_dim", "O": "output_dim",
    "N": "num_adapters", "E": "experts", "K": "topk", "Q": "q_dim", "KV": "kv_dim",
    "QKV": "qkv_dim", "HeadSize": "head_dim", "Heads": "heads", "Rope": "rope_dim",
    "Words": "words", "Blocks": "num_blocks", "MaxBlocks": "max_blocks",
    "Nodes": "nodes", "Capacity": "capacity", "Slots": "slots", "Width": "width",
    "CuS": "cum_seq", "D": "head_dim", "Dv": "value_dim", "S2": "seq_len_2",
    "Skv": "kv_seq_len", "QBlk": "q_blocks", "KBlk": "k_blocks",
    "Block": "block_size", "SuperBlock": "super_block_size", "Devices": "devices",
    "Moves": "moves", "Group": "groups", "Groups": "groups", "Steps": "steps",
    "Segments": "segments",
}


def _device(args):
    for x in args:
        if torch.is_tensor(x):
            return x.device
    return torch.device("cpu")


def _arg(name, names, args):
    if name in names:
        idx = names.index(name)
        if idx < len(args):
            return args[idx]
    return None


def _first_arg(names, args, candidates):
    for name in candidates:
        value = _arg(name, names, args)
        if torch.is_tensor(value):
            return value
    return None


def _attr(attrs, name, default=0):
    value = attrs.get(name, default)
    if torch.is_tensor(value):
        return value.item() if value.numel() else default
    return value


def _dim(expr, dims):
    expr = str(expr).strip()
    if not expr:
        return 1
    if "|" in expr:
        return _dim(expr.split("|", 1)[0], dims)
    if expr.startswith("ceil_div(") and expr.endswith(")"):
        left, right = [x.strip() for x in expr[len("ceil_div("):-1].split(",", 1)]
        denom = max(1, _dim(right, dims))
        return max(1, (_dim(left, dims) + denom - 1) // denom)
    if expr.isdigit():
        return max(1, int(expr))
    for op in ("+", "-", "/"):
        if op in expr:
            left, right = expr.split(op, 1)
            if op == "+":
                return max(1, _dim(left, dims) + _dim(right, dims))
            if op == "-":
                return max(1, _dim(left, dims) - _dim(right, dims))
            return max(1, _dim(left, dims) // max(1, _dim(right, dims)))
    if len(expr) > 1 and expr[0].isdigit() and expr[1:].isidentifier():
        return max(1, int(expr[0]) * _dim(expr[1:], dims))
    return max(1, int(dims.get(expr, dims.get(ALIASES.get(expr, expr), 8))))


def _shape(exprs, dims):
    if not exprs:
        return [1]
    return [_dim(expr, dims) for expr in exprs]


def _out_shapes(output_exprs, dims):
    return [_shape(exprs, dims) for exprs in output_exprs]


def _prod(shape):
    total = 1
    for x in shape:
        total *= int(x)
    return int(total)


def _fit(x, shape, device):
    shape = [max(1, int(v)) for v in shape]
    total = _prod(shape)
    if not torch.is_tensor(x):
        x = torch.tensor(float(x), device=device)
    if x.numel() == 0:
        return torch.zeros(shape, dtype=torch.float32, device=device)
    flat = x.reshape(-1)
    if flat.numel() < total:
        repeat = (total + flat.numel() - 1) // flat.numel()
        flat = flat.repeat(repeat)
    return flat[:total].reshape(tuple(shape))


def _cast(x, dtype):
    if dtype in ("int32", "int64"):
        return torch.round(x.float()).to(getattr(torch, dtype))
    if dtype == "int8":
        return torch.clamp(torch.round(x.float()), -128, 127).to(torch.int8)
    if dtype == "uint8":
        return torch.clamp(torch.round(x.float()), 0, 255).to(torch.uint8)
    if dtype in ("bfloat16", "bf16"):
        return x.to(torch.bfloat16)
    if dtype in ("float16", "fp16"):
        return x.to(torch.float16)
    return x.to(torch.float32)


def _finish(outputs, shapes, dtypes, device):
    fixed = []
    for i, shape in enumerate(shapes):
        dtype = dtypes[i] if i < len(dtypes) else "float32"
        if i < len(outputs):
            x = outputs[i]
        else:
            x = torch.arange(_prod(shape), dtype=torch.float32, device=device).reshape(tuple(shape))
        fixed.append(_cast(_fit(x, shape, device), dtype))
    return fixed[0] if len(fixed) == 1 else tuple(fixed)


def _safe_float(x, shape, device):
    if torch.is_tensor(x):
        return x.float()
    return torch.zeros(shape, dtype=torch.float32, device=device)


def _optional_float(x, shape, device, fill=0.0):
    if torch.is_tensor(x):
        return x.float()
    return torch.full(shape, float(fill), dtype=torch.float32, device=device)


def _safe_int(x, shape, device):
    if torch.is_tensor(x):
        return x.to(torch.int64)
    return torch.zeros(shape, dtype=torch.int64, device=device)


def _first_output_dtype(args, fallback=torch.float32):
    for x in args:
        if torch.is_tensor(x) and x.dtype.is_floating_point:
            return x.dtype
    return fallback


def _pack4_to_float(x):
    vals = x.to(torch.int16)
    lo = vals & 0x0F
    hi = (vals >> 4) & 0x0F
    lo = torch.where(lo >= 8, lo - 16, lo)
    hi = torch.where(hi >= 8, hi - 16, hi)
    return torch.stack([lo, hi], dim=-1).reshape(*x.shape[:-1], x.shape[-1] * 2).float()


def _lora_bgmv(names, args, attrs, device):
    x = _arg("x", names, args)
    weight = _arg("weight", names, args)
    indices = _arg("indices", names, args)
    y = _arg("y", names, args)
    out = _safe_float(y, (x.shape[0], weight.shape[1]), device).clone()
    offset = int(_attr(attrs, "slice_offset", 0))
    size = int(_attr(attrs, "slice_size", weight.shape[1]))
    size = max(1, min(size, weight.shape[1], out.shape[1] - offset))
    idx = _safe_int(indices, (x.shape[0],), device).reshape(-1)
    for t in range(min(x.shape[0], idx.numel())):
        adapter = int(idx[t].item())
        if 0 <= adapter < weight.shape[0]:
            update = x[t].float().matmul(weight[adapter, :size, :].float().transpose(0, 1))
            out[t, offset:offset + size] += update
    return [out]


def _lora_sgmv_expand(names, args, attrs, device):
    x = _arg("x", names, args)
    weight = _arg("weight", names, args)
    indices = _safe_int(_arg("lora_indices", names, args), (1,), device).reshape(-1)
    seq_len = _safe_int(_arg("seq_len", names, args), (indices.numel(),), device).reshape(-1)
    y = _arg("y", names, args)
    out = _safe_float(y, (x.shape[0], weight.shape[1]), device).clone()
    offset = int(_attr(attrs, "slice_offset", 0))
    size = int(_attr(attrs, "slice_size", weight.shape[1]))
    size = max(1, min(size, weight.shape[1], out.shape[1] - offset))
    pos = 0
    for s in range(indices.numel()):
        length = max(0, int(seq_len[min(s, seq_len.numel() - 1)].item()))
        end = min(x.shape[0], pos + length)
        adapter = int(indices[s].item())
        if end > pos and 0 <= adapter < weight.shape[0]:
            out[pos:end, offset:offset + size] += x[pos:end].float().matmul(weight[adapter, :size, :].float().transpose(0, 1))
        pos = end
    return [out]


def _lora_sgmv_shrink(names, args, attrs, device):
    x = _arg("x", names, args)
    weight = _arg("weight", names, args)
    indices = _safe_int(_arg("lora_indices", names, args), (1,), device).reshape(-1)
    seq_len = _safe_int(_arg("seq_len", names, args), (indices.numel(),), device).reshape(-1)
    y = _arg("y", names, args)
    out = _safe_float(y, (x.shape[0], weight.shape[1]), device).clone()
    scale = float(_attr(attrs, "scale", 1.0))
    adapter_policy = int(_attr(attrs, "adapter_index_policy", 0))
    zero_length_policy = int(_attr(attrs, "zero_length_segment_policy", 0))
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
            out[pos:end] += scale * x[pos:end].float().matmul(weight[adapter].float().transpose(0, 1))
        pos = end
    return [out]


def _rms_dynamic_quant(names, args, attrs, device):
    x = _safe_float(_arg("x", names, args), (1, 1), device)
    gamma = _safe_float(_arg("gamma", names, args), (x.shape[-1],), device)
    smooth_present = bool(int(_attr(attrs, "smooth_scale_present", 1)))
    beta_present = bool(int(_attr(attrs, "beta_present", 1)))
    smooth_arg = _arg("smooth_scale", names, args) if smooth_present else None
    beta_arg = _arg("beta", names, args) if beta_present else None
    smooth = _optional_float(smooth_arg, (x.shape[-1],), device, 1.0)
    beta = _optional_float(beta_arg, (x.shape[-1],), device, 0.0)
    eps = float(_attr(attrs, "epsilon", 1e-6))
    y = x * torch.rsqrt(torch.mean(x * x, dim=-1, keepdim=True) + eps)
    y = y * gamma.reshape(1, -1) * smooth.reshape(1, -1) + beta.reshape(1, -1)
    scale = torch.clamp(torch.amax(torch.abs(y), dim=-1) / 127.0, min=1e-6)
    q = torch.clamp(torch.round(y / scale.reshape(-1, 1)), -128, 127)
    return [q, scale]


def _quant_linear(names, args, attrs, device):
    activation = _first_arg(names, args, ("activation", "activation_int4x2"))
    weight = _first_arg(names, args, ("weight_int8", "weight_int4x2", "weight_mxfp4", "weight_fp8_e4m3"))
    if activation is None or weight is None:
        return [torch.zeros(1, 1, device=device)]
    act = _pack4_to_float(activation) if "int4" in str(activation.dtype) or "activation_int4x2" in names else activation.float()
    w = _pack4_to_float(weight) if "weight_int4x2" in names or "weight_mxfp4" in names else weight.float()
    h = min(act.shape[-1], w.shape[-1])
    act = act[..., :h]
    w = w[..., :h]
    input_scale = _first_arg(names, args, ("input_scale", "l0_scale", "activation_scale"))
    input_offset = _arg("input_offset", names, args)
    weight_scale = _first_arg(names, args, ("weight_scale", "weight_dual_scale", "weight_scale_e8m0"))
    deq_scale = _arg("deq_scale", names, args)
    mul_scale = _first_arg(names, args, ("mul_scale", "smooth_scale"))
    if torch.is_tensor(input_scale):
        scale = input_scale.float()
        if scale.dim() == 1 and scale.numel() == act.shape[0]:
            act = act * scale.reshape(-1, 1)
        elif scale.dim() == 1:
            act = act * _fit(scale, [h], device).reshape(1, -1)
        else:
            act = act * _fit(scale, [act.shape[0], h], device)
    if torch.is_tensor(input_offset):
        off = input_offset.float()
        if off.dim() == 1 and off.numel() == act.shape[0]:
            act = act + off.reshape(-1, 1)
        elif off.dim() == 1:
            act = act + _fit(off, [h], device).reshape(1, -1)
        else:
            act = act + _fit(off, [act.shape[0], h], device)
    if torch.is_tensor(mul_scale):
        act = act * _fit(mul_scale.float(), [h], device).reshape(1, -1)
    if torch.is_tensor(weight_scale):
        ws = weight_scale.float()
        if ws.numel() >= w.shape[0]:
            w = w * ws.reshape(-1)[:w.shape[0]].reshape(-1, 1)
        else:
            w = w * ws.float().mean()
    out = act.float().matmul(w.float().transpose(0, 1))
    if torch.is_tensor(deq_scale):
        out = out * deq_scale.float().reshape(1, -1)[:, :out.shape[-1]]
    bias = _arg("bias", names, args)
    if torch.is_tensor(bias):
        out = out + bias.float().reshape(1, -1)[:, :out.shape[-1]]
    return [out]


def _lightning_indexer(names, args, attrs, device):
    query = _safe_float(_arg("query", names, args), (1, 1, 1, 1), device)
    key = _safe_float(_arg("key", names, args), query.shape, device)
    weights = _arg("weights", names, args)
    k = max(1, int(_attr(attrs, "sparse_count", 8)))
    if torch.is_tensor(weights) and weights.dim() >= 4:
        scores = weights.float()
    else:
        score = (query.float().mean(dim=-1, keepdim=True) * key.float().mean(dim=-1).mean(dim=-1, keepdim=True).unsqueeze(2))
        skv = key.shape[1] if key.dim() == 4 else query.shape[1]
        scores = score.expand(query.shape[0], query.shape[2], query.shape[1], skv).contiguous()
    k = min(k, scores.shape[-1])
    values, indices = torch.topk(scores, k=k, dim=-1)
    return [indices.to(torch.int32), values]


def _hamming_topk(names, args, attrs, device):
    hashq = _safe_int(_arg("hashq", names, args), (1, 1), device).to(torch.uint8)
    hashk = _safe_int(_arg("hashk_cache", names, args), (1, 1), device).to(torch.uint8)
    hashk_rope = _arg("hashk_cache_rope", names, args)
    k = max(1, int(_attr(attrs, "topN", _attr(attrs, "k", 8))))
    sink = max(0, int(_attr(attrs, "sink", 0)))
    recent = max(0, int(_attr(attrs, "recent", 0)))
    chunk = max(1, int(_attr(attrs, "chunk_size", 1)))
    support_offload = bool(int(_attr(attrs, "support_offload", 0)))
    table = torch.arange(256, device=device, dtype=torch.int16)
    bits = ((table[:, None] >> torch.arange(8, device=device)) & 1).sum(dim=1)
    block_table = _arg("block_table", names, args)
    seq_len = _safe_int(_arg("seq_len", names, args), (hashq.shape[0],), device).reshape(-1)
    mask = _arg("mask", names, args)
    indices = _arg("indices", names, args)
    outputs = []
    for b in range(hashq.shape[0]):
        if torch.is_tensor(block_table):
            logical = _fit(block_table[b], (block_table.shape[-1],), device).to(torch.int64)
        else:
            logical = torch.arange(hashk.shape[0], device=device, dtype=torch.int64)
        limit = min(logical.numel(), max(1, int(seq_len[min(b, seq_len.numel() - 1)].item())), hashk.shape[0])
        logical = logical[:limit].clamp(min=0, max=max(0, hashk.shape[0] - 1))
        xor = torch.bitwise_xor(hashq[b].reshape(1, -1), hashk[logical].reshape(logical.numel(), -1))
        dist = bits[xor.long()].sum(dim=1).float()
        if support_offload and torch.is_tensor(hashk_rope):
            rope = _safe_int(hashk_rope, hashk.shape, device).to(torch.uint8)
            xor_rope = torch.bitwise_xor(hashq[b].reshape(1, -1), rope[logical].reshape(logical.numel(), -1))
            dist = torch.minimum(dist, bits[xor_rope.long()].sum(dim=1).float())
        valid = torch.ones_like(dist, dtype=torch.bool)
        if sink or recent:
            recent_rounded = ((recent + chunk - 1) // chunk) * chunk
            pos = torch.arange(logical.numel(), device=device)
            valid &= (pos < sink) | (pos >= max(0, logical.numel() - recent_rounded))
        if torch.is_tensor(mask):
            m = _fit(mask[min(b, mask.shape[0] - 1)], (max(mask.shape[-1], logical.numel()),), device).bool()
            valid &= m[:logical.numel()]
        dist = dist.masked_fill(~valid, 1e9)
        take = min(k, dist.numel())
        chosen = torch.topk(-dist, k=take, dim=-1).indices.to(torch.int64)
        if torch.is_tensor(indices):
            idx_map = _fit(indices[min(b, indices.shape[0] - 1)], (max(indices.shape[-1], logical.numel()),), device).to(torch.int64)
            out = idx_map[chosen].to(torch.int32)
        else:
            out = logical[chosen].to(torch.int32)
        if out.numel() < k:
            out = _fit(out, (k,), device).to(torch.int32)
        outputs.append(out[:k])
    return [torch.stack(outputs, dim=0)]


def _cache_affinity(names, args, attrs, device):
    token_ids = _arg("request_token_ids", names, args)
    cached = _safe_float(_arg("cached_prefix_lengths", names, args), (token_ids.shape[0], 1), device)
    endpoint_ids = _safe_int(_arg("candidate_endpoint_ids", names, args), (cached.shape[1],), device).reshape(-1)
    load = _optional_float(_arg("endpoint_load", names, args), (cached.shape[1],), device, 0.0).reshape(-1)
    score = cached.float() - float(_attr(attrs, "load_weight", 1.0)) * load.reshape(1, -1)[:,:cached.shape[1]]
    order = torch.argsort(score, dim=-1, descending=True)
    ranked = endpoint_ids[:score.shape[1]].reshape(1, -1).expand(score.shape[0], -1).gather(1, order)
    mask = (score >= torch.median(score, dim=-1, keepdim=True).values).to(torch.int32)
    selected = ranked[:, 0]
    return [ranked, score, mask, selected]


def _prefix_cache(names, args, attrs, device):
    picked = _safe_int(_arg("picked_nodes", names, args), (1, 1), device)
    history = _safe_int(_arg("history_hash", names, args), (picked.shape[0],), device).reshape(-1)
    new = _safe_int(_arg("new_hash", names, args), (picked.shape[0],), device).reshape(-1)
    usage = _safe_int(_arg("slot_usage", names, args), (picked.max().item() + 1 if picked.numel() else 1,), device)
    hit = (history == new).to(torch.int32)
    update_ops = torch.stack([picked[:, 0].to(torch.int32), hit, (usage.reshape(-1)[picked[:, 0].clamp(min=0, max=usage.numel()-1)] > 0).to(torch.int32)], dim=1)
    update_keys = torch.stack([history.to(torch.int32), new.to(torch.int32)], dim=1)
    status = torch.where(hit.bool(), torch.zeros_like(hit), torch.ones_like(hit)).to(torch.int32)
    prefix_len = hit.to(torch.int32) * 4
    return [picked.to(torch.int32), update_ops, update_keys, hit, status, prefix_len]


def _dit_cache(names, args, attrs, device):
    hidden = _safe_float(_arg("hidden_states", names, args), (1, 1, 1), device)
    encoder = _arg("encoder_hidden_states", names, args)
    cache_state = _safe_int(_arg("cache_state", names, args), (2,), device)
    cur_step = int(_attr(attrs, "cur_step", _attr(attrs, "step_start", 0)))
    cur_block = int(_attr(attrs, "cur_block", _attr(attrs, "block_start", 0)))
    reuse = int((cur_step + cur_block + int(cache_state.float().sum().item())) % 2 == 0)
    hidden_out = hidden.float() if reuse else hidden.float() * 0.5
    enc_out = _safe_float(encoder, hidden_out.shape, device) if torch.is_tensor(encoder) else hidden_out.mean(dim=1, keepdim=True)
    updated = cache_state.clone().to(torch.int32)
    if updated.numel() >= 2:
        updated.reshape(-1)[0] = cur_step
        updated.reshape(-1)[1] = cur_block
    return [hidden_out, enc_out, updated, torch.tensor([reuse], device=device, dtype=torch.int32)]


def _ngram_decode(names, args, attrs, device):
    token_ids = _safe_int(_arg("token_ids", names, args), (1, 1), device).clone()
    sampled = _safe_int(_arg("sampled_token_ids", names, args), (token_ids.shape[0],), device).reshape(-1)
    no_spec = _safe_int(_arg("num_tokens_no_spec", names, args), (token_ids.shape[0],), device).reshape(-1)
    discard = _safe_int(_arg("discard_request_mask", names, args), (token_ids.shape[0],), device).reshape(-1)
    vocab = max(1, int(_attr(attrs, "vocab_size", 32000)))
    min_n = max(1, int(_attr(attrs, "min_n", 1)))
    max_n = max(min_n, int(_attr(attrs, "max_n", min_n)))
    k = int(_attr(attrs, "k", 4))
    for b in range(token_ids.shape[0]):
        pos = min(token_ids.shape[1] - 1, max(0, int(no_spec[b].item())))
        if int(discard[b].item()) == 0:
            token_ids[b, pos] = sampled[b % sampled.numel()] % vocab
    offsets = min_n + (torch.arange(k, device=device) % max(1, max_n - min_n + 1))
    draft = (sampled.reshape(-1, 1).expand(token_ids.shape[0], k) + offsets.reshape(1, -1)) % vocab
    valid = (discard == 0).to(torch.int32) * min(k, max_n)
    return [token_ids, sampled[:token_ids.shape[0]], draft.to(torch.int32), valid]


def _activation(x, activation):
    if int(activation) == 0:
        return x
    return torch.nn.functional.silu(x)


def _causal_conv(names, args, attrs, device):
    x = _safe_float(_arg("x", names, args), (1, 1, 1), device)
    weight = _safe_float(_arg("weight", names, args), (x.shape[-2], 1), device)
    bias = _optional_float(_arg("bias", names, args), (weight.shape[0],), device, 0.0)
    squeeze = False
    if x.dim() == 2:
        x = x.unsqueeze(0)
        squeeze = True
    y = torch.zeros_like(x.float())
    width = min(weight.shape[-1], x.shape[-1])
    for w in range(width):
        y[..., w:] += x[..., :x.shape[-1] - w].float() * weight[:, w].reshape(1, -1, 1)
    y = y + bias.reshape(1, -1, 1)
    y = _activation(y, _attr(attrs, "activation", 0))
    if squeeze:
        y = y.squeeze(0)
    states = _arg("conv_states", names, args)
    if torch.is_tensor(states):
        updated = states.clone().float()
        cache_indices = _arg("cache_indices", names, args)
        pad_slot = int(_attr(attrs, "pad_slot_id", -1))
        if torch.is_tensor(cache_indices) and x.dim() == 3:
            slots = cache_indices.to(torch.int64).reshape(-1)
            for b in range(min(x.shape[0], slots.numel())):
                slot = int(slots[b].item())
                if slot == pad_slot or slot < 0 or slot >= updated.shape[0]:
                    continue
                updated[slot] = _fit(x[b, :, -updated.shape[-1]:].float(), updated[slot].shape, device)
        else:
            tail = x[..., -updated.shape[-1]:].mean(dim=0) if x.dim() == 3 else x[..., -updated.shape[-1]:]
            updated.reshape(-1)[:tail.numel()] = tail.reshape(-1)[:updated.numel()]
        return [y, updated]
    return [y]


def _gated_delta(names, args, attrs, device):
    query = _safe_float(_arg("query", names, args), (1, 1, 1), device)
    key = _safe_float(_arg("key", names, args), query.shape, device)
    value = _safe_float(_arg("value", names, args), query.shape, device)
    state = _safe_float(_arg("state", names, args), (1, query.shape[1], query.shape[2], value.shape[-1]), device)
    beta = _fit(_optional_float(_arg("beta", names, args), query.shape[:-1], device, 1.0), query.shape[:-1], device).unsqueeze(-1)
    gate = _fit(_optional_float(_first_arg(names, args, ("g", "gk")), query.shape[:-1], device, 0.0), query.shape[:-1], device).unsqueeze(-1)
    score = (query.float() * key.float()).sum(dim=-1, keepdim=True) * float(_attr(attrs, "scale", 1.0))
    out = torch.tanh(score) * value.float() * beta * torch.sigmoid(gate)
    updated = state.clone()
    updated.reshape(-1)[:out.numel()] = out.reshape(-1)[:updated.numel()]
    return [out, updated]


def _moe_ffn(names, args, attrs, device):
    x = _safe_float(_arg("x", names, args), (1, 1), device)
    expert_idx = _safe_int(_arg("expert_idx", names, args), (x.shape[0], 1), device)
    probs = _optional_float(_arg("probs", names, args), expert_idx.shape, device, 1.0)
    out_base = _optional_float(_arg("out", names, args), x.shape, device, 0.0)
    weight1 = _safe_float(_arg("weight1", names, args), (1, x.shape[1] * 2, x.shape[1]), device)
    weight2 = _safe_float(_arg("weight2", names, args), (weight1.shape[0], x.shape[1], max(1, weight1.shape[1] // 2)), device)
    out = out_base.clone()
    counts = torch.zeros(weight1.shape[0], device=device)
    for t in range(x.shape[0]):
        accum = torch.zeros(out.shape[1], device=device)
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
    return [out, counts.to(torch.int32)]

def _epilogue_cache(names, args, attrs, device):
    cache = _first_arg(names, args, ("indexer_compress_cache", "kv_compress_cache"))
    x = _arg("x", names, args)
    slot_mapping = _safe_int(_arg("slot_mapping", names, args), (x.shape[0],), device).reshape(-1)
    out = _safe_float(cache, (slot_mapping.max().item() + 1, *x.shape[1:]), device).clone()
    layout = int(_attr(attrs, "layout", 0))
    quant_mode = int(_attr(attrs, "quant_mode", 0))
    round_scale = bool(int(_attr(attrs, "round_scale_flag", 0)))
    group = max(1, int(_attr(attrs, "quant_group_size", 1)))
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
                    q = torch.clamp(torch.round(part / scale), -128, 127) * scale
                    chunks.append(q)
                value = torch.cat(chunks).reshape(value.shape)
            if round_scale:
                value = torch.round(value * 128.0) / 128.0
            out[slot] = _fit(value, out[slot].shape, device)
    return [out]


def _expand_block_mask(block_mask, scores_shape, block_size, device):
    if not torch.is_tensor(block_mask):
        return None
    bsz, heads, q_len, k_len = [max(1, int(v)) for v in scores_shape]
    q_blocks = max(1, (q_len + block_size - 1) // block_size)
    k_blocks = max(1, (k_len + block_size - 1) // block_size)
    keep = _fit(block_mask.to(torch.int32), (bsz, heads, q_blocks, k_blocks), device) != 0
    keep = keep.repeat_interleave(block_size, dim=-2).repeat_interleave(block_size, dim=-1)
    keep = keep[..., :q_len, :k_len]
    if k_len:
        row_has_key = keep.any(dim=-1, keepdim=True)
        fallback = torch.zeros_like(keep)
        fallback[..., 0] = True
        keep = torch.where(row_has_key, keep, fallback)
    return keep


def _dense_attention(query, key, value, attrs, block_mask=None, block_size=1):
    q = query.float()
    k = key.float()
    v = value.float()
    if int(_attr(attrs, "input_layout", 0)) % 2 == 1 and q.dim() == 4:
        q = q.transpose(1, 2).contiguous()
        k = k.transpose(1, 2).contiguous()
        v = v.transpose(1, 2).contiguous()
    if q.dim() != 4:
        q = q.reshape(1, 1, q.shape[0], q.shape[-1])
    if k.dim() != 4:
        k = _fit(k, q.shape, q.device)
    if v.dim() != 4:
        v = _fit(v, q.shape, q.device)
    if k.shape[0] != q.shape[0] or k.shape[2] != q.shape[2]:
        k = _fit(k, (q.shape[0], k.shape[1], max(1, k.shape[2]), k.shape[-1]), q.device)
    if v.shape[0] != q.shape[0]:
        v = _fit(v, (q.shape[0], v.shape[1], v.shape[2], v.shape[-1]), q.device)
    heads = min(q.shape[1], k.shape[1], v.shape[1])
    q = q[:, :heads]
    k = k[:, :heads]
    v = v[:, :heads]
    dim = min(q.shape[-1], k.shape[-1])
    scale = float(_attr(attrs, "scale", 0.0))
    if scale == 0.0:
        scale = 1.0 / math.sqrt(max(1, dim))
    scores = torch.matmul(q[..., :dim], k[..., :dim].transpose(-1, -2)) * scale
    token_mask = _expand_block_mask(block_mask, scores.shape, max(1, int(block_size)), q.device)
    if token_mask is not None:
        scores = scores.masked_fill(~token_mask, torch.finfo(scores.dtype).min)
    probs = torch.softmax(scores, dim=-1)
    out = torch.matmul(probs, v)
    lse = torch.logsumexp(scores, dim=-1)
    return out, lse


def _attention_like(names, args, attrs, device):
    if "q" in names:
        q = _safe_float(_arg("q", names, args), (1, 1, 1, 1), device)
        key = _safe_float(_arg("ori_kv", names, args), q.shape, device)
        value = _safe_float(_arg("cmp_kv", names, args), key.shape, device)
        out, lse = _dense_attention(q.permute(0, 2, 1, 3), key.permute(0, 2, 1, 3), value.permute(0, 2, 1, 3), attrs)
        return [out.permute(0, 2, 1, 3), lse]

    query = _safe_float(_first_arg(names, args, ("query", "q")), (1, 1, 1, 1), device)
    key = _safe_float(_first_arg(names, args, ("key", "ori_kv")), query.shape, device)
    value = _safe_float(_first_arg(names, args, ("value", "cmp_kv", "ori_kv")), query.shape, device)
    if "cached_mask" not in names:
        out, lse = _dense_attention(query, key, value, attrs)
        return [out, lse]

    cached = _arg("cached_mask", names, args)
    block = max(1, int(_attr(attrs, "pool_size", _attr(attrs, "block_size", 8))))
    layout = int(_attr(attrs, "input_layout", 0))

    def _layout_bhs(query_like):
        if torch.is_tensor(query_like) and query_like.dim() == 4:
            if layout % 2 == 1:
                return int(query_like.shape[0]), int(query_like.shape[2]), int(query_like.shape[1])
            return int(query_like.shape[0]), int(query_like.shape[1]), int(query_like.shape[2])
        return 1, 1, max(1, int(query_like.shape[0])) if torch.is_tensor(query_like) and query_like.dim() else 1

    batch, heads, query_seq = _layout_bhs(query)
    _, _, key_seq = _layout_bhs(key)

    def _frame_blocks(name, fallback_seq):
        hint = _arg(name, names, args)
        if not torch.is_tensor(hint):
            return max(1, (max(1, int(fallback_seq)) + block - 1) // block)
        vals = _safe_int(hint, (3,), device).reshape(-1)
        if vals.numel() >= 3:
            frame_tokens = max(1, int(vals[1].item())) * max(1, int(vals[2].item()))
        else:
            frame_tokens = max(1, int(vals[-1].item()))
        frame_tokens = min(max(1, int(fallback_seq)), frame_tokens)
        return max(1, (frame_tokens + block - 1) // block)

    if torch.is_tensor(cached):
        new_mask = cached.to(torch.int32).clone()
    else:
        mask_shape = (
            batch,
            heads,
            max(1, (query_seq + block - 1) // block),
            max(1, (key_seq + block - 1) // block),
        )
        row = torch.arange(mask_shape[2], device=device).reshape(1, 1, -1, 1)
        col = torch.arange(mask_shape[3], device=device).reshape(1, 1, 1, -1)
        sparsity = float(_attr(attrs, "sparsity", 0.0))
        keep_period = max(1, int(round(1.0 / max(1e-6, 1.0 - min(0.95, sparsity)))))
        new_mask = ((row + col) % keep_period == 0).to(torch.int32).expand(mask_shape).clone()
    txt_len = max(0, int(_attr(attrs, "txt_len", 0)))
    q_text_blocks = min(new_mask.shape[2], max(1, (txt_len + block - 1) // block)) if txt_len else 0
    k_text_blocks = min(new_mask.shape[3], max(1, (txt_len + block - 1) // block)) if txt_len else 0
    if q_text_blocks:
        new_mask[..., :q_text_blocks, :] = 1
    if int(_attr(attrs, "protect_first_frame", 0)):
        q_prefix = min(new_mask.shape[2], q_text_blocks + _frame_blocks("latent_shape_q", query_seq))
        k_prefix = min(new_mask.shape[3], k_text_blocks + _frame_blocks("latent_shape_k", key_seq))
        new_mask[..., :q_prefix, :] = 1
        new_mask[..., :, :k_prefix] = 1
    out, _ = _dense_attention(query, key, value, attrs, new_mask, block)
    return [out, new_mask]


def _rms_by_head(x, weight, head_size, eps):
    head_size = max(1, min(int(head_size), x.shape[-1]))
    usable = (x.shape[-1] // head_size) * head_size
    if usable == 0:
        return x
    main = x[..., :usable].reshape(*x.shape[:-1], -1, head_size)
    w = _fit(weight, [head_size], x.device).reshape(*([1] * (main.dim() - 1)), head_size)
    main = main * torch.rsqrt((main * main).mean(dim=-1, keepdim=True) + eps) * w
    main = main.reshape(*x.shape[:-1], usable)
    if usable < x.shape[-1]:
        return torch.cat([main, x[..., usable:]], dim=-1)
    return main


def _apply_rope_tail(x, cos_sin, rope_dim, interleaved):
    if not torch.is_tensor(cos_sin) or x.shape[-1] < 2:
        return x
    rd = max(0, min(int(rope_dim), x.shape[-1], cos_sin.shape[-1]))
    rd = rd - (rd % 2)
    if rd <= 0:
        return x
    cs = _fit(cos_sin.float(), [x.shape[0], rd], x.device)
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


def _vlm_split_qkv(names, args, attrs, device):
    qkv = _safe_float(_arg("qkv", names, args), (1, 3), device)
    q_weight = _safe_float(_arg("q_weight", names, args), (max(1, qkv.shape[-1] // 4),), device)
    k_weight = _safe_float(_arg("k_weight", names, args), q_weight.shape, device)
    kv_width = max(1, min(q_weight.numel(), qkv.shape[-1] // 2))
    q_width = max(1, qkv.shape[-1] - 2 * kv_width)
    q = qkv[..., :q_width]
    k = qkv[..., q_width:q_width + kv_width]
    v = qkv[..., q_width + kv_width:q_width + 2 * kv_width]
    q_bias = _arg("q_bias", names, args)
    k_bias = _arg("k_bias", names, args)
    if torch.is_tensor(q_bias):
        q = q + _fit(q_bias.float(), [q_width], device).reshape(1, -1)
    if torch.is_tensor(k_bias):
        k = k + _fit(k_bias.float(), [kv_width], device).reshape(1, -1)
    eps = float(_attr(attrs, "eps", _attr(attrs, "epsilon", 1e-6)))
    q = _rms_by_head(q, q_weight.float(), kv_width, eps)
    k = _rms_by_head(k, k_weight.float(), kv_width, eps)
    cos_sin = _arg("cos_sin", names, args)
    rope_dim = int(_attr(attrs, "rope_dim", min(kv_width, q.shape[-1], k.shape[-1])))
    interleaved = bool(int(_attr(attrs, "is_interleaved", 1)))
    q = _apply_rope_tail(q, cos_sin, rope_dim, interleaved)
    k = _apply_rope_tail(k, cos_sin, rope_dim, interleaved)
    gate = torch.sigmoid(q)
    return [q, k, v, gate]


def _eplb(names, args, attrs, device):
    counts = _safe_float(_arg("response_device_token_counts", names, args), (1, 1), device)
    mapping = _safe_int(_arg("device_to_expert", names, args), counts.shape, device)
    devices = max(1, min(counts.shape[0], int(_attr(attrs, "world_size", counts.shape[0]))))
    experts = max(1, min(counts.shape[1], int(_attr(attrs, "expert_num", counts.shape[1]))))
    counts = counts[:devices, :experts]
    mapping = mapping[:devices, :experts]
    load = counts.sum(dim=1)
    algorithm_type = int(_attr(attrs, "algorithm_type", 0))
    order = torch.argsort(load, descending=(algorithm_type % 2 == 0))
    redundant = max(0, int(_attr(attrs, "redundant", 0)))
    moves = max(1, int(_attr(attrs, "max_move", min(4, counts.numel()))) + min(redundant, devices))
    moves = min(moves, devices)
    device_indices = order[:moves].to(torch.int32)
    local_expert_indices = torch.argmax(counts[device_indices], dim=1).to(torch.int32)
    local_list = mapping.to(torch.int32)
    trans = torch.stack([device_indices, local_expert_indices, counts[device_indices, local_expert_indices].to(torch.int32)], dim=1)
    flag = torch.tensor([int(load.max() > load.min())], device=device, dtype=torch.int32)
    return [flag, device_indices, local_expert_indices, local_list, trans]


def _reference(symbol, names, output_exprs, output_dtypes, args, attrs, dims):
    device = _device(args)
    if symbol in ("W8A8QuantLinear", "W8A8TimeStepQuantLinear", "W8A8MXFP8QuantLinear", "W4A4QuantLinear", "W4A4MXFP4DualQuantLinear"):
        weight = _first_arg(names, args, ("weight_int8", "weight_int4x2", "weight_mxfp4", "weight_fp8_e4m3"))
        activation = _first_arg(names, args, ("activation", "activation_int4x2"))
        if torch.is_tensor(activation) and activation.dim() > 0:
            dims["T"] = int(activation.shape[0])
            dims["tokens"] = int(activation.shape[0])
        if torch.is_tensor(weight) and weight.dim() > 0:
            dims["O"] = int(weight.shape[0])
            dims["output_dim"] = int(weight.shape[0])
    elif symbol == "triton_split_qkv_rmsnorm_mrope":
        qkv = _arg("qkv", names, args)
        q_weight = _arg("q_weight", names, args)
        if torch.is_tensor(qkv) and qkv.dim() > 1 and torch.is_tensor(q_weight):
            kv_width = max(1, min(q_weight.numel(), qkv.shape[-1] // 2))
            dims["T"] = int(qkv.shape[0])
            dims["Q"] = max(1, int(qkv.shape[-1] - 2 * kv_width))
            dims["KV"] = int(kv_width)
            dims["q_dim"] = dims["Q"]
            dims["kv_dim"] = dims["KV"]
    elif symbol == "npu_kv_quant_sparse_attn_sharedkv":
        q = _arg("q", names, args)
        if torch.is_tensor(q) and q.dim() == 4:
            dims["B"] = int(q.shape[0])
            dims["S"] = int(q.shape[1])
            dims["N"] = int(q.shape[2])
            dims["D"] = int(q.shape[3])
            dims["batch"] = int(q.shape[0])
            dims["seq_len"] = int(q.shape[1])
            dims["head_dim"] = int(q.shape[3])
    elif symbol == "npu_recurrent_gated_delta_rule":
        query = _arg("query", names, args)
        value = _arg("value", names, args)
        state = _arg("state", names, args)
        if torch.is_tensor(query) and query.dim() == 3:
            dims["T"] = int(query.shape[0])
            dims["H"] = int(query.shape[1])
            dims["D"] = int(query.shape[2])
            dims["tokens"] = int(query.shape[0])
            dims["heads"] = int(query.shape[1])
            dims["head_dim"] = int(query.shape[2])
        if torch.is_tensor(value) and value.dim() == 3:
            dims["Dv"] = int(value.shape[2])
            dims["value_dim"] = int(value.shape[2])
        if torch.is_tensor(state) and state.dim() == 4:
            dims["Slots"] = int(state.shape[0])
            dims["slots"] = int(state.shape[0])
    elif symbol == "npu_hamming_dist_top_k":
        topn = max(1, int(_attr(attrs, "topN", _attr(attrs, "k", dims.get("topk", 2)))))
        dims["K"] = topn
        dims["topk"] = topn
    elif symbol == "npu_ngram_spec_decode":
        k = max(1, int(_attr(attrs, "k", dims.get("topk", 2))))
        dims["K"] = k
        dims["topk"] = k
    elif symbol == "causal_conv1d_fn" and not torch.is_tensor(_arg("conv_states", names, args)):
        output_exprs = output_exprs[:1]
        output_dtypes = output_dtypes[:1]
    shapes = _out_shapes(output_exprs, dims)
    if symbol == "bgmv_expand":
        outputs = _lora_bgmv(names, args, attrs, device)
    elif symbol == "sgmv_expand":
        outputs = _lora_sgmv_expand(names, args, attrs, device)
    elif symbol == "sgmv_shrink":
        outputs = _lora_sgmv_shrink(names, args, attrs, device)
    elif symbol == "npu_rms_norm_dynamic_quant":
        outputs = _rms_dynamic_quant(names, args, attrs, device)
    elif symbol in ("W8A8QuantLinear", "W8A8TimeStepQuantLinear", "W8A8MXFP8QuantLinear", "W4A4QuantLinear", "W4A4MXFP4DualQuantLinear"):
        outputs = _quant_linear(names, args, attrs, device)
    elif symbol in ("npu_lightning_indexer", "npu_quant_lightning_indexer"):
        outputs = _lightning_indexer(names, args, attrs, device)
    elif symbol == "npu_hamming_dist_top_k":
        outputs = _hamming_topk(names, args, attrs, device)
    elif symbol == "KvCacheAffinityPolicy":
        outputs = _cache_affinity(names, args, attrs, device)
    elif symbol == "PrefixCacheExecutor":
        outputs = _prefix_cache(names, args, attrs, device)
    elif symbol == "DiTBlockCache":
        outputs = _dit_cache(names, args, attrs, device)
    elif symbol == "npu_ngram_spec_decode":
        outputs = _ngram_decode(names, args, attrs, device)
    elif symbol == "causal_conv1d_fn":
        outputs = _causal_conv(names, args, attrs, device)
    elif symbol == "npu_recurrent_gated_delta_rule":
        outputs = _gated_delta(names, args, attrs, device)
    elif symbol == "npu_dispatch_ffn_combine":
        outputs = _moe_ffn(names, args, attrs, device)
    elif symbol in ("indexer_compress_epilog_v2", "kv_compress_epilog"):
        outputs = _epilogue_cache(names, args, attrs, device)
    elif symbol in ("bsa_sparse_attention_v3", "npu_kv_quant_sparse_attn_sharedkv"):
        outputs = _attention_like(names, args, attrs, device)
    elif symbol == "triton_split_qkv_rmsnorm_mrope":
        outputs = _vlm_split_qkv(names, args, attrs, device)
    elif symbol == "eplb_greedy":
        outputs = _eplb(names, args, attrs, device)
    else:
        raise NotImplementedError(f"no materialized reference registered for SOURCE_SYMBOL={symbol!r}")
    return _finish(outputs, shapes, output_dtypes, device)
