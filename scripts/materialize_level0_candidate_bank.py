#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Materialize Level0 candidate-bank JSONL records into benchmark task folders."""

from __future__ import annotations

import argparse
import csv
import json
import re
import shutil
from collections import defaultdict
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
BANK = ROOT / "tasks" / "level0" / "cann_extreme_training_bank" / "cann_extreme_5000.jsonl"
LEVEL0 = ROOT / "tasks" / "level0"


def snake(text: str) -> str:
    text = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", text)
    text = re.sub(r"[^a-zA-Z0-9]+", "_", text)
    text = re.sub(r"_+", "_", text).strip("_").lower()
    return text or "task"


def camel(text: str) -> str:
    return "".join(part.capitalize() for part in snake(text).split("_"))


def clean_symbol(symbol: str) -> str:
    sym = snake(symbol)
    for prefix in ("npu_", "triton_"):
        if sym.startswith(prefix):
            return sym[len(prefix):]
    return sym


def shape_suffix(plan: dict[str, Any]) -> str:
    keys = [
        ("tokens", "t"),
        ("seq_len", "s"),
        ("requests", "b"),
        ("batch", "b"),
        ("hidden_dim", "h"),
        ("heads", "heads"),
        ("head_dim", "hd"),
        ("rank", "r"),
        ("output_dim", "o"),
        ("num_adapters", "a"),
        ("experts", "e"),
        ("endpoints", "ep"),
        ("num_blocks", "nb"),
        ("block_size", "bs"),
        ("partial_dim", "pd"),
        ("slice_offset", "off"),
        ("slice_size", "ss"),
    ]
    parts = []
    for key, short in keys:
        if key in plan:
            parts.append(f"{short}{plan[key]}")
    return "_".join(parts[:6])


def task_name(record: dict[str, Any], seen: dict[str, int]) -> str:
    variant = record.get("variant", {})
    base_parts = [
        snake(record.get("architecture_family", "")),
        clean_symbol(record.get("source", {}).get("symbol", "")),
        snake(str(variant.get("sequence", ""))),
        snake(str(variant.get("layout", ""))),
        snake(str(variant.get("edge", ""))),
        snake(str(variant.get("dtype", ""))),
        snake(str(variant.get("scale", ""))),
        shape_suffix(record.get("shape_plan", {})),
    ]
    name = "_".join(p for p in base_parts if p)
    name = re.sub(r"_+", "_", name).strip("_")[:160]
    seen[name] += 1
    if seen[name] > 1:
        name = f"{name}_v{seen[name]:03d}"
    return name


DIM_ALIASES = {
    "T": "tokens",
    "B": "batch",
    "L": "seq_len",
    "Len": "seq_len",
    "S": "seq_len",
    "R": "rank",
    "H": "hidden_dim",
    "I": "intermediate_dim",
    "O": "output_dim",
    "N": "num_adapters",
    "E": "experts",
    "K": "topk",
    "Q": "q_dim",
    "KV": "kv_dim",
    "QKV": "qkv_dim",
    "HeadSize": "head_dim",
    "Heads": "heads",
    "Rope": "rope_dim",
    "Words": "words",
    "Blocks": "num_blocks",
    "MaxBlocks": "max_blocks",
    "Nodes": "nodes",
    "Capacity": "capacity",
    "Slots": "slots",
    "Width": "width",
    "CuS": "cum_seq",
    "D": "head_dim",
    "Dv": "value_dim",
    "S2": "seq_len_2",
    "Skv": "kv_seq_len",
    "QBlk": "q_blocks",
    "KBlk": "k_blocks",
    "Block": "block_size",
    "SuperBlock": "super_block_size",
    "Devices": "devices",
    "Moves": "moves",
    "Group": "groups",
    "Groups": "groups",
    "Steps": "steps",
    "Segments": "segments",
}


DEFAULT_DIMS = {
    "tokens": 17,
    "batch": 2,
    "seq_len": 16,
    "rank": 8,
    "hidden_dim": 32,
    "intermediate_dim": 64,
    "output_dim": 32,
    "num_adapters": 3,
    "experts": 4,
    "topk": 2,
    "q_dim": 64,
    "kv_dim": 32,
    "qkv_dim": 128,
    "head_dim": 32,
    "heads": 2,
    "rope_dim": 32,
    "words": 4,
    "num_blocks": 32,
    "max_blocks": 8,
    "nodes": 16,
    "capacity": 32,
    "slots": 8,
    "width": 4,
    "cum_seq": 64,
    "endpoints": 4,
    "requests": 4,
    "block_size": 4,
    "super_block_size": 32,
    "slice_size": 16,
    "slice_offset": 0,
    "value_dim": 32,
    "seq_len_2": 16,
    "kv_seq_len": 16,
    "q_blocks": 4,
    "k_blocks": 4,
    "devices": 4,
    "moves": 4,
    "groups": 2,
    "steps": 4,
    "segments": 4,
}


def dims_for(record: dict[str, Any], case_idx: int) -> dict[str, int]:
    plan = {k: int(v) for k, v in record.get("shape_plan", {}).items() if isinstance(v, int)}
    dims = dict(DEFAULT_DIMS)
    dims.update(plan)
    if "requests" in plan:
        dims["batch"] = plan["requests"]
    if "endpoints" in plan:
        dims["experts"] = plan["endpoints"]
    if "num_adapters" in plan:
        dims["num_adapters"] = plan["num_adapters"]
    if "slice_size" in plan:
        dims["output_dim"] = max(dims.get("output_dim", 1), plan["slice_offset"] + plan["slice_size"])
    if "heads" in plan and "head_dim" in plan:
        dims["q_dim"] = plan["heads"] * plan["head_dim"]
        dims["kv_dim"] = max(plan["head_dim"], plan.get("num_kv_heads", 1) * plan["head_dim"])
        dims["qkv_dim"] = dims["q_dim"] + 2 * dims["kv_dim"]
        dims["value_dim"] = plan.get("value_dim", plan["head_dim"])
        dims["q_blocks"] = max(1, dims.get("seq_len", 16) // max(1, dims.get("block_size", 4)))
        dims["k_blocks"] = max(1, dims.get("kv_seq_len", dims.get("seq_len", 16)) // max(1, dims.get("block_size", 4)))
    jitter = (case_idx % 5) - 2
    for key in ("tokens", "seq_len", "batch", "requests", "num_blocks"):
        if key in dims:
            dims[key] = max(1, dims[key] + jitter)
    dims["max_blocks"] = max(dims.get("max_blocks", 8), min(32, dims.get("num_blocks", 32)))
    dims["capacity"] = max(dims.get("capacity", 32), dims.get("nodes", 16) * 2)
    dims["cum_seq"] = max(dims.get("cum_seq", 64), dims.get("batch", 2) * dims.get("seq_len", 16))
    return dims


def eval_dim(expr: str, dims: dict[str, int]) -> int:
    expr = expr.strip()
    if not expr:
        return 1
    if "|" in expr:
        return eval_dim(expr.split("|", 1)[0], dims)
    if expr.startswith("ceil_div(") and expr.endswith(")"):
        inside = expr[len("ceil_div("):-1]
        left, right = [p.strip() for p in inside.split(",", 1)]
        denom = max(1, eval_dim(right, dims))
        return max(1, (eval_dim(left, dims) + denom - 1) // denom)
    if expr.isdigit():
        return max(1, int(expr))
    if "+" in expr:
        left, right = expr.split("+", 1)
        return max(1, eval_dim(left, dims) + eval_dim(right, dims))
    if "-" in expr:
        left, right = expr.split("-", 1)
        return max(1, eval_dim(left, dims) - eval_dim(right, dims))
    if "/" in expr:
        left, right = expr.split("/", 1)
        return max(1, eval_dim(left, dims) // max(1, eval_dim(right, dims)))
    match = re.fullmatch(r"(\d+)([A-Za-z_][A-Za-z0-9_]*)", expr)
    if match:
        return max(1, int(match.group(1)) * eval_dim(match.group(2), dims))
    key = DIM_ALIASES.get(expr, snake(expr))
    return max(1, int(dims.get(key, DEFAULT_DIMS.get(key, 8))))


def split_dims(text: str) -> list[str]:
    dims = []
    start = 0
    depth = 0
    for i, ch in enumerate(text):
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth = max(0, depth - 1)
        elif ch == "," and depth == 0:
            dims.append(text[start:i].strip())
            start = i + 1
    dims.append(text[start:].strip())
    return [d for d in dims if d]


def parse_input(spec: str) -> tuple[str, list[str] | None, bool]:
    left = spec.split("|", 1)[0].strip()
    optional = "?" in left
    name = left.split("[", 1)[0].replace("?", "").strip()
    if "[" not in left or "]" not in left:
        return name, None, optional
    inside = left.split("[", 1)[1].split("]", 1)[0]
    return name, split_dims(inside), optional


SCALAR_INPUTS = {
    "block_size",
    "chunk_size",
    "cur_block",
    "cur_step",
    "expert_num",
    "global_timestep",
    "local_expert_count",
    "local_expert_start",
    "max_move",
    "quant_group_size",
    "redundant",
    "txt_len",
    "topn",
    "world_size",
}


def infer_bare_tensor_dims(name: str) -> list[str] | None:
    n = snake(name)
    if n in SCALAR_INPUTS:
        return None
    if n in ("q_bias", "k_bias"):
        return ["HeadSize"]
    if n == "bias":
        return ["O"]
    if n in ("actual_seq_lengths_query", "actual_seq_lengths_key", "actual_seq_lengths"):
        return ["B+1"]
    if n == "block_table":
        return ["B", "MaxBlocks"]
    return None


def input_specs(record: dict[str, Any]) -> list[tuple[str, list[str] | None, bool]]:
    specs = []
    for spec in record.get("operator_contract", {}).get("inputs", []):
        name, dims_expr, optional = parse_input(spec)
        if dims_expr is None:
            dims_expr = infer_bare_tensor_dims(name)
        specs.append((name, dims_expr, optional))
    return specs


def attr_names(record: dict[str, Any]) -> list[str]:
    names = list(record.get("operator_contract", {}).get("attrs", []))
    for name, dims_expr, _optional in input_specs(record):
        if dims_expr is None and name not in names:
            names.append(name)
    return names


def attr_type(name: str) -> str:
    n = snake(name)
    if (
        n.endswith("_present")
        or n.endswith("_flag")
        or n.endswith("_policy")
        or n.endswith("_mode")
        or n in {"layout", "input_layout", "algorithm_type", "support_offload", "protect_first_frame"}
    ):
        return "int"
    if any(k in n for k in ("eps", "epsilon", "scale", "weight", "sparsity", "ratio", "credit", "limit")):
        return "float"
    return "int"


def attr_value(name: str, dims: dict[str, int]) -> int | float:
    n = snake(name)
    if n in ("eps", "epsilon"):
        return 1e-6
    if "slice_offset" in n:
        return int(dims.get("slice_offset", 0))
    if "slice_size" in n:
        return int(dims.get("slice_size", dims.get("output_dim", 16)))
    if "block_size" in n:
        return int(dims.get("block_size", 4))
    if n in ("topn", "k") or "top" in n or "sparse_count" in n:
        return int(dims.get("topk", 2))
    if "local_expert_start" in n:
        return 0
    if "local_expert_count" in n:
        return int(dims.get("experts", 4))
    if n in ("world_size",):
        return int(dims.get("devices", 4))
    if n in ("expert_num",):
        return int(dims.get("experts", 4))
    if n in ("max_move",):
        return int(dims.get("moves", 4))
    if n in ("txt_len",):
        return max(1, int(dims.get("seq_len", 16)) // 4)
    if n in ("cur_step", "cur_block", "global_timestep"):
        return 1
    if attr_type(name) == "float":
        if "load_weight" in n:
            return 1.0
        if "scale" in n:
            return 1.0
        if "ratio" in n:
            return 0.5
        return 0.0
    return 1


def dtype_for_input(name: str, variant_dtype: str) -> str:
    n = snake(name)
    parts = set(n.split("_"))
    if (
        parts & {"id", "ids", "idx", "index", "indices", "len", "length", "num", "count", "table", "mask", "slot", "block", "node", "nodes", "token", "tokens"}
        or n.endswith("_hash")
        or n in {"history_hash", "new_hash", "token_ids", "request_token_ids", "candidate_endpoint_ids"}
    ):
        if "hash" in parts or n.endswith("_hash"):
            return "uint8"
        return "int32"
    if any(k in n for k in ("int4", "mxfp", "fp8")):
        return "uint8"
    if any(k in n for k in ("scale", "prob", "score", "load", "beta", "alpha", "gamma", "bias")):
        return "float32"
    if variant_dtype in ("bf16", "bfloat16"):
        return "bfloat16"
    if variant_dtype in ("fp16", "float16"):
        return "float16"
    if variant_dtype in ("fp32", "float32"):
        return "float32"
    if variant_dtype in ("int8", "uint8", "int32", "int64"):
        return variant_dtype
    return "float32"


def dtype_for_output(name: str, variant_dtype: str) -> str:
    n = snake(name)
    parts = set(n.split("_"))
    if parts & {"idx", "index", "indices", "id", "ids", "len", "count", "mask", "code", "ops", "endpoint", "flag", "decision"}:
        return "int32"
    if "scale" in n or "score" in n:
        return "float32"
    if n in ("output", "out") and variant_dtype in ("int4", "mxfp4", "mxfp8", "fp8_e4m3fn", "fp8_e5m2", "int8"):
        return "float32"
    if "y_out" in n and variant_dtype == "int8":
        return "int8"
    if "quant" in n or n == "y":
        return "int8" if "quant" in n and "scale" not in n else dtype_for_input(name, variant_dtype)
    return dtype_for_input(name, variant_dtype)


def case_specs(record: dict[str, Any], case_count: int = 20) -> list[dict[str, Any]]:
    variant_dtype = str(record.get("variant", {}).get("dtype", "fp32"))
    inputs = input_specs(record)
    tensor_inputs = [x for x in inputs if x[1] is not None]
    cases = []
    op_name = camel(record["_task_name"])
    for i in range(1, case_count + 1):
        dims = dims_for(record, i)
        shapes, dtypes, ranges = [], [], []
        for name, dims_expr, optional in tensor_inputs:
            if optional and i % 4 == 0:
                shapes.append(None)
                dtypes.append(None)
                ranges.append(None)
                continue
            shapes.append([eval_dim(expr, dims) for expr in dims_expr or []])
            dtype = dtype_for_input(name, variant_dtype)
            dtypes.append(dtype)
            if dtype in ("int32", "int64"):
                high = max(1, dims.get("experts", dims.get("num_adapters", 8)) - 1)
                ranges.append([-1 if any(k in snake(name) for k in ("indices", "idx", "id")) else 0, high])
            elif dtype == "uint8":
                ranges.append([0, 255])
            elif dtype == "int8":
                ranges.append([-8, 8])
            else:
                ranges.append([-0.25, 0.25])
        attrs = {name: attr_value(name, dims) for name in attr_names(record)}
        cases.append({
            "operator": op_name,
            "case_id": i,
            "input_shape": shapes,
            "dtype": dtypes,
            "attrs": attrs,
            "value_range": ranges,
            "note": snake(record.get("variant", {}).get("edge", "candidate")) + f"-case-{i}",
        })
    return cases


def yaml_scalar(value: Any) -> str:
    if isinstance(value, dict):
        return "{" + ", ".join(f"{json.dumps(k)}: {yaml_scalar(v)}" for k, v in value.items()) + "}"
    if isinstance(value, list):
        return "[" + ", ".join(yaml_scalar(v) for v in value) + "]"
    if isinstance(value, float):
        text = f"{value:.10f}".rstrip("0").rstrip(".")
        return text if text and text != "-0" else "0"
    return json.dumps(value)


def write_cases_yaml(path: Path, cases: list[dict[str, Any]]) -> None:
    lines = ["cases:"]
    for case in cases:
        lines.append(f"- operator: {case['operator']}")
        lines.append(f"  case_id: {case['case_id']}")
        for key in ("input_shape", "dtype", "attrs", "value_range"):
            lines.append(f"  {key}: {yaml_scalar(case[key])}")
        if "input_values" in case:
            lines.append(f"  input_values: {yaml_scalar(case['input_values'])}")
        lines.append(f"  note: {yaml_scalar(case['note'])}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_cases_csv(path: Path, cases: list[dict[str, Any]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        has_input_values = any("input_values" in case for case in cases)
        fieldnames = ["operator", "case_id", "input_shape", "dtype", "attrs", "value_range"]
        if has_input_values:
            fieldnames.append("input_values")
        fieldnames.append("note")
        writer = csv.DictWriter(f, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        for case in cases:
            row = {
                "operator": case["operator"],
                "case_id": case["case_id"],
                "input_shape": json.dumps(case["input_shape"]),
                "dtype": json.dumps(case["dtype"]),
                "attrs": json.dumps(case["attrs"]),
                "value_range": json.dumps(case["value_range"]),
                "note": case["note"],
            }
            if has_input_values:
                row["input_values"] = json.dumps(case.get("input_values"))
            writer.writerow(row)


GOLDEN_RUNTIME = r'''#!/usr/bin/python3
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
    pos = 0
    for s in range(indices.numel()):
        length = max(0, int(seq_len[min(s, seq_len.numel() - 1)].item()))
        end = min(x.shape[0], pos + length)
        adapter = int(indices[s].item())
        if end > pos and 0 <= adapter < weight.shape[0]:
            out[pos:end] += scale * x[pos:end].float().matmul(weight[adapter].float().transpose(0, 1))
        pos = end
    return [out]


def _rms_dynamic_quant(names, args, attrs, device):
    x = _safe_float(_arg("x", names, args), (1, 1), device)
    gamma = _safe_float(_arg("gamma", names, args), (x.shape[-1],), device)
    smooth = _optional_float(_arg("smooth_scale", names, args), (x.shape[-1],), device, 1.0)
    beta = _optional_float(_arg("beta", names, args), (x.shape[-1],), device, 0.0)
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
    weight_scale = _first_arg(names, args, ("weight_scale", "weight_dual_scale"))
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
    k = max(1, int(_attr(attrs, "topN", _attr(attrs, "k", 8))))
    table = torch.arange(256, device=device, dtype=torch.int16)
    bits = ((table[:, None] >> torch.arange(8, device=device)) & 1).sum(dim=1)
    dist = []
    for b in range(hashq.shape[0]):
        xor = torch.bitwise_xor(hashq[b].reshape(1, -1), hashk.reshape(hashk.shape[0], -1))
        dist.append(bits[xor.long()].sum(dim=1))
    dist = torch.stack(dist, dim=0).float()
    mask = _arg("mask", names, args)
    if torch.is_tensor(mask):
        m = _fit(mask, dist.shape, device).bool()
        dist = dist.masked_fill(~m, 1e9)
    k = min(k, dist.shape[-1])
    return [torch.topk(-dist, k=k, dim=-1).indices.to(torch.int32)]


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
    k = int(_attr(attrs, "k", 4))
    for b in range(token_ids.shape[0]):
        pos = min(token_ids.shape[1] - 1, max(0, int(no_spec[b].item())))
        if int(discard[b].item()) == 0:
            token_ids[b, pos] = sampled[b % sampled.numel()]
    draft = sampled.reshape(-1, 1).expand(token_ids.shape[0], k) + torch.arange(k, device=device).reshape(1, -1)
    valid = (discard == 0).to(torch.int32) * k
    return [token_ids, sampled[:token_ids.shape[0]], draft.to(torch.int32), valid]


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
    if squeeze:
        y = y.squeeze(0)
    states = _arg("conv_states", names, args)
    if torch.is_tensor(states):
        updated = states.clone().float()
        tail = x[..., -updated.shape[-1]:].mean(dim=0) if x.dim() == 3 else x[..., -updated.shape[-1]:]
        updated.reshape(-1)[:tail.numel()] = tail.reshape(-1)[:updated.numel()]
        return [y, updated]
    return [y]


def _gated_delta(names, args, attrs, device):
    query = _safe_float(_arg("query", names, args), (1, 1, 1), device)
    key = _safe_float(_arg("key", names, args), query.shape, device)
    value = _safe_float(_arg("value", names, args), query.shape, device)
    state = _safe_float(_arg("state", names, args), (1, query.shape[1], query.shape[2], value.shape[-1]), device)
    beta = _optional_float(_arg("beta", names, args), query.shape[:-1], device, 1.0).unsqueeze(-1)
    gate = _optional_float(_first_arg(names, args, ("g", "gk")), query.shape[:-1], device, 0.0).unsqueeze(-1)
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

def _epilogue_cache(names, args, device):
    cache = _first_arg(names, args, ("indexer_compress_cache", "kv_compress_cache"))
    x = _arg("x", names, args)
    slot_mapping = _safe_int(_arg("slot_mapping", names, args), (x.shape[0],), device).reshape(-1)
    out = _safe_float(cache, (slot_mapping.max().item() + 1, *x.shape[1:]), device).clone()
    for t in range(min(x.shape[0], slot_mapping.numel())):
        slot = int(slot_mapping[t].item())
        if 0 <= slot < out.shape[0]:
            out[slot] = _fit(x[t].float(), out[slot].shape, device)
    return [out]


def _attention_like(names, args, device):
    query = _safe_float(_first_arg(names, args, ("query", "q")), (1, 1, 1, 1), device)
    key = _safe_float(_first_arg(names, args, ("key", "ori_kv")), query.shape, device)
    value = _safe_float(_first_arg(names, args, ("value", "cmp_kv", "ori_kv")), query.shape, device)
    signal = query.float().mean(dim=-1, keepdim=True) * key.float().mean()
    out_shape = list(query.shape[:-1]) + [value.shape[-1] if value.dim() else query.shape[-1]]
    base = _fit(value.float(), out_shape, device)
    out = base + _fit(signal, out_shape, device)
    if query.dim() == 4 and value.dim() == 4:
        out = _fit(out, query.shape[:-1] + (value.shape[-1],), device)
    lse = query.float().mean(dim=-1)
    mask_shape = (query.shape[0], query.shape[1], max(1, query.shape[2] // 4), max(1, key.shape[2] // 4)) if query.dim() == 4 else (1, 1)
    new_mask = torch.arange(_prod(mask_shape), device=device).reshape(mask_shape) % 2
    return [out, lse, new_mask]


def _vlm_split_qkv(names, args, attrs, device):
    qkv = _safe_float(_arg("qkv", names, args), (1, 3), device)
    q_weight = _safe_float(_arg("q_weight", names, args), (max(1, qkv.shape[-1] // 3),), device)
    k_weight = _safe_float(_arg("k_weight", names, args), q_weight.shape, device)
    third = max(1, qkv.shape[-1] // 3)
    q = qkv[..., :third]
    k = qkv[..., third:2 * third]
    v = qkv[..., 2 * third:]
    eps = float(_attr(attrs, "eps", _attr(attrs, "epsilon", 1e-6)))
    qw = _fit(q_weight, [q.shape[-1]], device).reshape(1, -1)
    kw = _fit(k_weight, [k.shape[-1]], device).reshape(1, -1)
    q = q * torch.rsqrt((q * q).mean(dim=-1, keepdim=True) + eps) * qw
    k = k * torch.rsqrt((k * k).mean(dim=-1, keepdim=True) + eps) * kw
    cos_sin = _arg("cos_sin", names, args)
    if torch.is_tensor(cos_sin):
        rope = cos_sin.float().mean(dim=-1, keepdim=True)
        q = q + rope[:, :1]
        k = k + rope[:, :1]
    gate = torch.sigmoid(q.mean(dim=-1, keepdim=True)).expand_as(q)
    return [q, k, v, gate]


def _eplb(names, args, attrs, device):
    counts = _safe_float(_arg("response_device_token_counts", names, args), (1, 1), device)
    mapping = _safe_int(_arg("device_to_expert", names, args), counts.shape, device)
    load = counts.sum(dim=1)
    order = torch.argsort(load, descending=True)
    moves = max(1, int(_attr(attrs, "max_move", min(4, counts.numel()))))
    device_indices = order[:moves].to(torch.int32)
    local_expert_indices = torch.argmax(counts[device_indices], dim=1).to(torch.int32)
    local_list = mapping.to(torch.int32)
    trans = torch.stack([device_indices, local_expert_indices, counts[device_indices, local_expert_indices].to(torch.int32)], dim=1)
    flag = torch.tensor([int(load.max() > load.min())], device=device, dtype=torch.int32)
    return [flag, device_indices, local_expert_indices, local_list, trans]


def _generic(names, args, attrs, shapes, device):
    tensors = [x for x in args if torch.is_tensor(x)]
    signal = torch.tensor(0.0, device=device)
    for i, x in enumerate(tensors):
        signal = signal + x.float().mean() * (i + 1)
    outputs = []
    for i, shape in enumerate(shapes):
        base = torch.arange(_prod(shape), dtype=torch.float32, device=device).reshape(tuple(shape))
        outputs.append(torch.sin(base * 0.013 + signal + i))
    return outputs


def _reference(symbol, names, output_exprs, output_dtypes, args, attrs, dims):
    device = _device(args)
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
        outputs = _epilogue_cache(names, args, device)
    elif symbol in ("bsa_sparse_attention_v3", "npu_kv_quant_sparse_attn_sharedkv"):
        outputs = _attention_like(names, args, device)
    elif symbol == "triton_split_qkv_rmsnorm_mrope":
        outputs = _vlm_split_qkv(names, args, attrs, device)
    elif symbol == "eplb_greedy":
        outputs = _eplb(names, args, attrs, device)
    else:
        outputs = _generic(names, args, attrs, shapes, device)
    return _finish(outputs, shapes, output_dtypes, device)

'''


def dim_block(arg_index: int, dim_exprs: list[str]) -> str:
    lines = [
        f"    if len(args) > {arg_index} and torch.is_tensor(args[{arg_index}]):\n",
    ]
    for i, expr in enumerate(dim_exprs):
        lines.append(f"        if args[{arg_index}].dim() > {i}:\n")
        lines.append(f"            dims[{expr!r}] = int(args[{arg_index}].shape[{i}])\n")
        alias = DIM_ALIASES.get(expr)
        if alias:
            lines.append(f"            dims[{alias!r}] = int(args[{arg_index}].shape[{i}])\n")
    return "".join(lines)


def shape_expr_code(dim_exprs: list[str], fallback_dims: dict[str, int]) -> str:
    parts = []
    for expr in dim_exprs:
        value = eval_dim(expr, fallback_dims)
        parts.append(f"max(1, int(dims.get({expr!r}, dims.get({DIM_ALIASES.get(expr, snake(expr))!r}, {value}))))")
    return "[" + ", ".join(parts) + "]"


def output_block(idx: int, out_name: str, shape_code: str, dtype: str) -> str:
    if dtype in ("int32", "int64"):
        return f"    outputs.append(_make_int({shape_code}, device).to(torch.{dtype}))\n"
    if dtype in ("int8", "uint8"):
        lo = "-64" if dtype == "int8" else "0"
        return f"    outputs.append(torch.clamp(_make_int({shape_code}, device, modulo=127) + {lo}, {-128 if dtype == 'int8' else 0}, {127 if dtype == 'int8' else 255}).to(torch.{dtype}))\n"
    torch_dtype = "bfloat16" if dtype in ("bf16", "bfloat16") else dtype
    return f"    outputs.append((_make_float({shape_code}, torch.{torch_dtype}, device, {idx + 1}.0) + signal.to(torch.{torch_dtype})).to(torch.{torch_dtype}))\n"


def write_golden(path: Path, record: dict[str, Any], cases: list[dict[str, Any]]) -> None:
    out_specs = record.get("operator_contract", {}).get("outputs", [])
    dims = dims_for(record, 1)
    dim_blocks = []
    tensor_inputs = [x for x in input_specs(record) if x[1] is not None]
    for arg_index, (_name, dim_exprs, _optional) in enumerate(tensor_inputs):
        if dim_exprs is not None:
            dim_blocks.append(dim_block(arg_index, dim_exprs))
    variant_dtype = str(record.get("variant", {}).get("dtype", "fp32"))
    output_exprs = []
    output_dtypes = []
    for idx, spec in enumerate(out_specs or ["out[T,H]"]):
        name, dims_expr, _optional = parse_input(spec)
        if dims_expr is None:
            dims_expr = ["1"]
        output_exprs.append(dims_expr)
        output_dtypes.append(dtype_for_output(name, variant_dtype))
    code = GOLDEN_RUNTIME + "\n"
    code += f"SOURCE_SYMBOL = {json.dumps(record.get('source', {}).get('symbol', ''), ensure_ascii=False)}\n"
    code += f"INPUT_NAMES = {json.dumps([name for name, _dims, _optional in tensor_inputs], ensure_ascii=False)}\n"
    code += f"OUTPUT_EXPRS = {json.dumps(output_exprs, ensure_ascii=False)}\n"
    code += f"OUTPUT_DTYPES = {json.dumps(output_dtypes, ensure_ascii=False)}\n\n"
    code += f"def {record['_task_name']}(*args, **attrs):\n"
    code += f"    dims = dict({dims!r})\n"
    code += "".join(dim_blocks)
    code += "    return _reference(SOURCE_SYMBOL, INPUT_NAMES, OUTPUT_EXPRS, OUTPUT_DTYPES, args, attrs, dims)\n"
    path.write_text(code, encoding="utf-8")


def write_proto(path: Path, record: dict[str, Any], cases: list[dict[str, Any]]) -> None:
    op_name = camel(record["_task_name"])
    contract = record.get("operator_contract", {})
    variant = record.get("variant", {})
    inputs = []
    attrs = []
    tensor_idx = 0
    case_attrs = cases[0].get("attrs", {})
    for raw_spec, (name, dims_expr, optional) in zip(contract.get("inputs", []), input_specs(record)):
        if dims_expr is None:
            attrs.append((name, attr_type(name), case_attrs.get(name, attr_value(name, dims_for(record, 1))), f"Scalar contract field from source spec: {raw_spec}"))
        else:
            dtype = cases[0]["dtype"][tensor_idx]
            tensor_idx += 1
            inputs.append((name, dtype or "float32", f"Source contract input {raw_spec}", optional))
    for name in contract.get("attrs", []):
        if name not in {item[0] for item in attrs}:
            attrs.append((name, attr_type(name), case_attrs.get(name, attr_value(name, dims_for(record, 1))), f"Attribute from source contract: {name}"))
    outputs = []
    for spec in contract.get("outputs", []):
        name, _dims, _optional = parse_input(spec)
        outputs.append((name, dtype_for_output(name, str(variant.get("dtype", "fp32"))), f"Source contract output {spec}"))
    schema_args = [f"Tensor {name}" for name, *_ in inputs] + [f"{typ} {name}={json.dumps(default)}" for name, typ, default, _desc in attrs]
    if len(outputs) == 1:
        ret = f"Tensor {outputs[0][0]}"
    else:
        ret = "(" + ", ".join(f"Tensor {name}" for name, *_ in outputs) + ")"
    lines = [
        "operator:",
        f"  name: {op_name}",
        f"  category: {camel(record.get('architecture_family', 'Candidate'))}",
        "  difficulty: L0",
        f"  formula: {json.dumps(record.get('source', {}).get('block', record.get('title', 'candidate-bank task')))}",
        f"  description: {json.dumps(record.get('public_case_strategy', record.get('title', 'Candidate-bank materialized task')))}",
        f"  shape_support: {json.dumps('; '.join(contract.get('inputs', [])))}",
    ]
    if attrs:
        lines.append("  attrs:")
        for name, typ, default, desc in attrs:
            lines += [
                f"  - name: {name}",
                f"    type: {typ}",
                f"    default: {default}",
                f"    description: {json.dumps(desc)}",
                "    required: false",
            ]
    else:
        lines.append("  attrs: []")
    lines.append("  inputs:")
    for name, dtype, desc, optional in inputs:
        lines += [
            f"  - name: {name}",
            f"    description: {json.dumps(desc)}",
            "    dtype:",
            f"    - {dtype}",
        ]
        if optional:
            lines += [
                "    required: false",
                "    nullable: true",
            ]
    lines.append("  outputs:")
    for name, dtype, desc in outputs or [("out", "float32", "Generated output")]:
        lines += [
            f"  - name: {name}",
            f"    description: {json.dumps(desc)}",
            "    dtype:",
            f"    - {dtype}",
        ]
    lines.append(f"  schema: {record['_task_name']}({', '.join(schema_args)}) -> {ret}")
    lines.append("  note: Materialized from the Level0 training bank with semantic, non-hash task naming.")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_desc(path: Path, record: dict[str, Any]) -> None:
    src = record.get("source", {})
    variant = record.get("variant", {})
    body = f"""# {camel(record['_task_name'])} Operator API

## Overview

Materialized Level0 task from `{src.get('repo', 'unknown')}` `{src.get('symbol', 'unknown')}`.

## Source Semantics

- Family: `{record.get('architecture_family', 'unknown')}`
- Source path: `{src.get('path', 'unknown')}`
- Sequence/layout/edge: `{variant.get('sequence', 'n/a')}` / `{variant.get('layout', 'n/a')}` / `{variant.get('edge', 'n/a')}`

## Contract

- Inputs: `{', '.join(record.get('operator_contract', {}).get('inputs', []))}`
- Outputs: `{', '.join(record.get('operator_contract', {}).get('outputs', []))}`

## Case Strategy

{record.get('public_case_strategy', record.get('hidden_case_strategy', 'Materialized from candidate-bank shape and metadata contract.'))}

## Golden Code

See `golden.py` in this directory.
"""
    path.write_text(body, encoding="utf-8")


def materialize(limit: int, force: bool) -> int:
    records = []
    with BANK.open(encoding="utf-8") as f:
        for bank_line, line in enumerate(f, 1):
            if line.strip():
                rec = json.loads(line)
                rec["_bank_line"] = bank_line
                records.append(rec)
            if len(records) >= limit:
                break
    seen: defaultdict[str, int] = defaultdict(int)
    made = 0
    manifest = []
    for rec in records:
        name = task_name(rec, seen)
        rec["_task_name"] = name
        out_dir = LEVEL0 / name
        if out_dir.exists():
            if not force:
                continue
            shutil.rmtree(out_dir)
        out_dir.mkdir(parents=True)
        cases = case_specs(rec)
        write_cases_yaml(out_dir / "cases.yaml", cases)
        write_cases_csv(out_dir / "cases.csv", cases)
        write_golden(out_dir / "golden.py", rec, cases)
        write_proto(out_dir / "proto.yaml", rec, cases)
        write_desc(out_dir / "desc.md", rec)
        (out_dir / ".materialized_from_level0_bank").write_text("level0_candidate_bank\n", encoding="utf-8")
        manifest.append({
            "task_name": name,
            "operator_name": camel(name),
            "bank_line": rec.get("_bank_line"),
            "architecture_family": rec.get("architecture_family"),
            "source": rec.get("source"),
            "variant": rec.get("variant"),
            "shape_plan": rec.get("shape_plan"),
            "operator_contract": rec.get("operator_contract"),
            "case_count": len(cases),
        })
        made += 1
    manifest_path = LEVEL0 / "cann_extreme_training_bank" / f"materialized_level0_{limit}_manifest.jsonl"
    with manifest_path.open("w", encoding="utf-8") as f:
        for row in manifest:
            f.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    return made


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=4000)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    made = materialize(args.limit, args.force)
    print(f"materialized {made} Level0 tasks")


if __name__ == "__main__":
    main()
