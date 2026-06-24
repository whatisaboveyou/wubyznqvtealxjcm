#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Increase intra-task case diversity for materialized LoRA expand tasks."""

from __future__ import annotations

import csv
import json
import re
from copy import deepcopy
from pathlib import Path
from typing import Any

import yaml


LEVEL0 = Path("tasks/level0")
SOURCE_RE = re.compile(r'SOURCE_SYMBOL = "([^"]+)"')
TARGETS = {"bgmv_expand", "sgmv_expand"}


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


def bounded_delta(base: int, case_id: int, span: int = 4) -> int:
    step = max(1, base // 16)
    delta = (case_id % (2 * span + 1)) - span
    return max(1, base + delta * step)


def segment_lengths(total: int, segments: int, case_id: int, require_empty: bool) -> list[int]:
    segments = max(1, segments)
    zero_pos = (case_id - 1) % segments if require_empty and segments > 1 else -1
    active = segments - 1 if zero_pos >= 0 else segments
    base = total // active
    rem = total % active
    out: list[int] = []
    active_i = 0
    for segment in range(segments):
        if segment == zero_pos:
            out.append(0)
        else:
            out.append(base + (1 if active_i < rem else 0))
            active_i += 1
    return out


def lora_indices(segments: int, adapters: int, case_id: int, allow_invalid: bool) -> list[int]:
    adapters = max(1, adapters)
    out = [(case_id + segment) % adapters for segment in range(max(1, segments))]
    if allow_invalid and len(out) > 2:
        out[(case_id // 2) % len(out)] = -1
    return out


def apply_sgmv_segment_values(case: dict[str, Any]) -> dict[str, Any]:
    shapes = case.get("input_shape") or []
    if len(shapes) < 4 or not all(isinstance(shapes[idx], list) and shapes[idx] for idx in (0, 1, 2, 3)):
        return case
    case_id = int(case.get("case_id", 1))
    note = str(case.get("note", ""))
    total = max(1, int(shapes[0][0]))
    require_empty = "empty_segment" in note
    segments = max(1, int(shapes[3][0]))
    if require_empty:
        segments = max(2, segments)
    shapes[2][0] = segments
    shapes[3][0] = segments
    adapters = max(1, int(shapes[1][0]))
    indices = lora_indices(segments, adapters, case_id, "invalid_adapter" in note)
    lengths = segment_lengths(total, segments, case_id, require_empty)

    values = list(case.get("input_values") or [])
    while len(values) < len(shapes):
        values.append(None)
    values[2] = indices
    values[3] = lengths
    case["input_values"] = values

    value_range = list(case.get("value_range") or [])
    while len(value_range) < len(shapes):
        value_range.append([0, 1])
    value_range[2] = [min(indices), max(indices)]
    value_range[3] = [min(lengths), max(lengths)]
    case["value_range"] = value_range
    return case


def update_lora_expand_case(case: dict[str, Any], symbol: str) -> dict[str, Any]:
    out = deepcopy(case)
    shapes = out.get("input_shape") or []
    if len(shapes) < 5 and symbol == "sgmv_expand":
        return out
    if len(shapes) < 4 and symbol == "bgmv_expand":
        return out
    if not (isinstance(shapes[0], list) and isinstance(shapes[1], list)):
        return out

    case_id = int(out.get("case_id", 1))
    rank = int(shapes[0][1])
    output_dim = int(shapes[1][1])
    new_rank = bounded_delta(rank, case_id, span=3)
    new_output_dim = bounded_delta(output_dim, case_id + 2, span=2)

    shapes[0][1] = new_rank
    shapes[1][1] = new_output_dim
    shapes[1][2] = new_rank
    if symbol == "bgmv_expand":
        shapes[3][1] = new_output_dim
    else:
        if isinstance(shapes[2], list) and isinstance(shapes[3], list):
            segments = max(1, int(shapes[2][0]) + ((case_id % 5) - 2))
            shapes[2][0] = segments
            shapes[3][0] = segments
        shapes[4][1] = new_output_dim

    attrs = dict(out.get("attrs") or {})
    base_offset = int(attrs.get("slice_offset", 0))
    if symbol == "bgmv_expand":
        new_offset = 0 if base_offset == 0 else min(base_offset + ((case_id % 3) - 1), new_output_dim - 1)
    else:
        new_offset = min(max(0, base_offset + ((case_id % 5) - 2)), new_output_dim - 1)
    max_size = max(1, new_output_dim - new_offset)
    new_size = min(max_size, max(1, int(attrs.get("slice_size", max_size)) + ((case_id % 7) - 3)))
    attrs["slice_offset"] = new_offset
    attrs["slice_size"] = new_size
    out["attrs"] = attrs
    out["input_shape"] = shapes
    out["note"] = str(out.get("note", "lora-expand")).split("-lora-diverse-", 1)[0] + f"-lora-diverse-{case_id}"
    if symbol == "sgmv_expand":
        out = apply_sgmv_segment_values(out)
    return out


def main() -> None:
    changed_dirs = 0
    changed_cases = 0
    for golden in sorted(LEVEL0.glob("*/golden.py")):
        text = golden.read_text(encoding="utf-8", errors="ignore")
        match = SOURCE_RE.search(text)
        if not match or match.group(1) not in TARGETS:
            continue
        symbol = match.group(1)
        op_dir = golden.parent
        payload = yaml.safe_load((op_dir / "cases.yaml").read_text(encoding="utf-8")) or {}
        cases = list(payload.get("cases", []))
        updated = [update_lora_expand_case(case, symbol) for case in cases]
        if updated != cases:
            write_cases_yaml(op_dir / "cases.yaml", updated)
            write_cases_csv(op_dir / "cases.csv", updated)
            changed_dirs += 1
            changed_cases += len(cases)
    print({"changed_dirs": changed_dirs, "changed_cases": changed_cases})


if __name__ == "__main__":
    main()
