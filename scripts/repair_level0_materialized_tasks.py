#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Repair materialized Level0 tasks into normal per-operator task folders."""

from __future__ import annotations

import csv
import json
import shutil
from collections import defaultdict
from pathlib import Path
from typing import Any

import yaml


ROOT = Path(__file__).resolve().parents[1]
LEVEL0 = ROOT / "tasks" / "level0"
BANK_DIR = LEVEL0 / "cann_extreme_training_bank"
MAX_TENSOR_ELEMS = 1_500_000
LEGACY_DIRS = {
    "gated_delta_memory_update",
    "prefix_linear_attention",
    "decayed_kv_scan",
    "delta_rule_state_update",
    "rms_gate_fusion",
    "weighted_router_sum",
    "causal_conv1d_silu",
    "scan_ema",
    "chunked_decay_sum",
    "blockwise_softmax_attention",
    "lora_bgmv_shrink",
    "lora_bgmv_expand_slice",
    "lora_serving_bgmv_expand",
}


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
            lines.append(f"  {key}: {yaml_scalar(case.get(key))}")
        if "input_values" in case:
            lines.append(f"  input_values: {yaml_scalar(case.get('input_values'))}")
        lines.append(f"  note: {yaml_scalar(case.get('note'))}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_cases_csv(path: Path, cases: list[dict[str, Any]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        has_input_values = any("input_values" in case for case in cases)
        fieldnames = ["operator", "case_id", "input_shape", "dtype", "attrs", "value_range"]
        if has_input_values:
            fieldnames.append("input_values")
        fieldnames.append("note")
        writer = csv.DictWriter(
            f,
            fieldnames=fieldnames,
            lineterminator="\n",
        )
        writer.writeheader()
        for case in cases:
            row = {
                "operator": case["operator"],
                "case_id": case["case_id"],
                "input_shape": json.dumps(case.get("input_shape")),
                "dtype": json.dumps(case.get("dtype")),
                "attrs": json.dumps(case.get("attrs", {}), sort_keys=True),
                "value_range": json.dumps(case.get("value_range")),
                "note": case.get("note", ""),
            }
            if has_input_values:
                row["input_values"] = json.dumps(case.get("input_values"))
            writer.writerow(row)


def case_key(case: dict[str, Any]) -> str:
    def normalize(value: Any) -> Any:
        if isinstance(value, dict):
            return {k: normalize(v) for k, v in value.items()}
        if isinstance(value, list):
            return [normalize(v) for v in value]
        if isinstance(value, float) and value.is_integer():
            return int(value)
        return value

    return json.dumps(
        {
            "input_shape": normalize(case.get("input_shape")),
            "dtype": normalize(case.get("dtype")),
            "attrs": normalize(case.get("attrs", {})),
            "input_values": normalize(case.get("input_values")),
        },
        sort_keys=True,
        default=str,
    )


def vary_attrs(attrs: dict[str, Any], case_id: int, duplicate_idx: int) -> dict[str, Any]:
    out = dict(attrs)
    stride = case_id + duplicate_idx * 11

    if "cur_step" in out:
        out["cur_step"] = max(0, int(out.get("cur_step") or 0) + stride)
    if "cur_block" in out:
        out["cur_block"] = max(0, int(out.get("cur_block") or 0) + duplicate_idx + (case_id % 5))

    if "block_start" in out or "block_end" in out:
        start = max(0, int(out.get("block_start", 0)) + duplicate_idx)
        end = max(start, int(out.get("block_end", start)) + duplicate_idx + (case_id % 3))
        out["block_start"] = start
        out["block_end"] = end

    for key in [k for k in out if k.lower() in {"k", "topn", "top_k", "topk", "sparse_count"}]:
        out[key] = max(1, int(out.get(key) or 1) + (case_id % 4))

    if "scale" in out and isinstance(out["scale"], (int, float)):
        out["scale"] = round(float(out["scale"]) * (1.0 + 0.01 * (case_id % 7)), 6)
    if "epsilon" in out and isinstance(out["epsilon"], (int, float)):
        out["epsilon"] = max(1e-6, float(out["epsilon"]) * (1.0 + 0.01 * duplicate_idx))

    if case_key({"input_shape": [], "dtype": [], "attrs": out}) == case_key({"input_shape": [], "dtype": [], "attrs": attrs}):
        for key, value in list(out.items()):
            if isinstance(value, int) and "offset" not in key.lower() and "size" not in key.lower():
                out[key] = max(0, value + stride)
                break
            if isinstance(value, float):
                out[key] = round(value + 0.001 * stride, 6)
                break
    return out


def bump_shapes(shapes: list[Any], duplicate_idx: int) -> list[Any]:
    if duplicate_idx <= 0 or not shapes:
        return shapes
    out = json.loads(json.dumps(shapes))
    first_shape = next((s for s in out if isinstance(s, list) and s), None)
    if not first_shape:
        return out
    base_batch = first_shape[0]
    if not isinstance(base_batch, int):
        return out
    for shape in out:
        if isinstance(shape, list) and shape and shape[0] == base_batch:
            shape[0] = max(1, base_batch + duplicate_idx)
    return out


def product(shape: list[int]) -> int:
    total = 1
    for dim in shape:
        total *= max(1, int(dim))
    return total


def cap_shape(shape: Any) -> Any:
    if not isinstance(shape, list):
        return shape
    out = [max(1, int(dim)) for dim in shape]
    if len(out) >= 4:
        out[0] = min(out[0], 4)
        out[1] = min(out[1], 8)
        out[2] = min(out[2], 1024)
        out[3] = min(out[3], 128)
    elif len(out) == 3:
        out[0] = min(out[0], 8)
        out[1] = min(out[1], 2048)
        out[2] = min(out[2], 1024)
    elif len(out) == 2:
        out[0] = min(out[0], 4096)
        out[1] = min(out[1], 2048)
    elif len(out) == 1:
        out[0] = min(out[0], 4096)

    while product(out) > MAX_TENSOR_ELEMS:
        idx = max(range(len(out)), key=lambda i: out[i])
        out[idx] = max(1, (out[idx] + 1) // 2)
    return out


def cap_shapes(shapes: list[Any]) -> list[Any]:
    return [cap_shape(shape) for shape in shapes]


def force_shape_variant(shapes: list[Any], case_id: int, collision_idx: int) -> list[Any]:
    if not shapes:
        return shapes
    out = json.loads(json.dumps(shapes))
    first_shape = next((s for s in out if isinstance(s, list) and s), None)
    if not first_shape or not isinstance(first_shape[0], int):
        return out
    old = first_shape[0]
    new = max(1, old + case_id + collision_idx * 37)
    for shape in out:
        if isinstance(shape, list) and shape and shape[0] == old:
            shape[0] = new
    return cap_shapes(out)


def repair_cases(cases: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], int]:
    seen: defaultdict[str, int] = defaultdict(int)
    repaired: list[dict[str, Any]] = []
    duplicate_count = 0
    for idx, original in enumerate(cases, start=1):
        case = dict(original)
        case["case_id"] = idx
        case["input_shape"] = cap_shapes(case.get("input_shape") or [])
        key = case_key(case)
        duplicate_idx = seen[key]
        seen[key] += 1
        if duplicate_idx:
            duplicate_count += 1
            case["attrs"] = vary_attrs(case.get("attrs", {}) or {}, idx, duplicate_idx)
            case["input_shape"] = bump_shapes(case.get("input_shape") or [], duplicate_idx)
        note = str(case.get("note", "materialized")).split("-repaired-", 1)[0]
        case["note"] = f"{note}-repaired-{idx}"
        repaired.append(case)

    final_seen: dict[str, int] = {}
    for case in repaired:
        key = case_key(case)
        collision_idx = 0
        while key in final_seen:
            collision_idx += 1
            case["input_shape"] = force_shape_variant(case.get("input_shape") or [], int(case["case_id"]), collision_idx)
            case["attrs"] = vary_attrs(case.get("attrs", {}) or {}, int(case["case_id"]), collision_idx)
            key = case_key(case)
        final_seen[key] = int(case["case_id"])
    return repaired, duplicate_count


def main() -> None:
    if BANK_DIR.exists():
        shutil.rmtree(BANK_DIR)

    repaired_dirs = 0
    duplicate_cases = 0
    markers_removed = 0
    materialized_dirs = sorted(
        p for p in LEVEL0.iterdir()
        if p.is_dir() and p.name not in LEGACY_DIRS and (p / "golden.py").exists()
    )
    for op_dir in materialized_dirs:
        marker = op_dir / ".materialized_from_level0_bank"
        cases_path = op_dir / "cases.yaml"
        if not cases_path.exists():
            continue
        payload = yaml.safe_load(cases_path.read_text(encoding="utf-8")) or {}
        cases = payload.get("cases", payload if isinstance(payload, list) else [])
        cases, duplicates = repair_cases(cases)
        write_cases_yaml(cases_path, cases)
        write_cases_csv(op_dir / "cases.csv", cases)
        if marker.exists():
            marker.unlink()
            markers_removed += 1
        repaired_dirs += 1
        duplicate_cases += duplicates

    print(
        json.dumps(
            {
                "repaired_dirs": repaired_dirs,
                "duplicate_cases_rewritten": duplicate_cases,
                "markers_removed": markers_removed,
                "bank_removed": not BANK_DIR.exists(),
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
