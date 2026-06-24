#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Repair SGMV LoRA cases so segment controls cover the full token range."""

from __future__ import annotations

import copy
import argparse
import json
import re
from pathlib import Path
from typing import Any

import yaml

from repair_level0_materialized_tasks import write_cases_csv, write_cases_yaml


ROOT = Path(__file__).resolve().parents[1]
LEVEL0 = ROOT / "tasks" / "level0"
SOURCE_RE = re.compile(r'SOURCE_SYMBOL = "([^"]+)"')
TARGETS = {"sgmv_expand", "sgmv_shrink"}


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


def repair_case(case: dict[str, Any], op_dir_name: str) -> dict[str, Any]:
    out = copy.deepcopy(case)
    shapes = out.get("input_shape") or []
    if len(shapes) < 4 or not all(isinstance(shapes[idx], list) and shapes[idx] for idx in (0, 1, 2, 3)):
        return out

    case_id = int(out.get("case_id", 1))
    total = max(1, int(shapes[0][0]))
    note = str(out.get("note", ""))
    semantic_text = f"{op_dir_name} {note}"
    require_empty = "empty_segment" in semantic_text
    segments = max(1, int(shapes[3][0]))
    if require_empty:
        segments = max(2, segments)
    shapes[2][0] = segments
    shapes[3][0] = segments
    adapters = max(1, int(shapes[1][0]))
    indices = lora_indices(segments, adapters, case_id, "invalid_adapter" in semantic_text)
    lengths = segment_lengths(total, segments, case_id, require_empty)

    input_values = list(out.get("input_values") or [])
    while len(input_values) < len(shapes):
        input_values.append(None)
    input_values[2] = indices
    input_values[3] = lengths

    value_range = list(out.get("value_range") or [])
    while len(value_range) < len(shapes):
        value_range.append([0, 1])
    value_range[2] = [min(indices), max(indices)]
    value_range[3] = [min(lengths), max(lengths)]

    out["input_shape"] = shapes
    out["input_values"] = input_values
    out["value_range"] = value_range
    if "segment-values" not in note:
        out["note"] = f"{note}-segment-values"
    return out


def source_symbol(golden: Path) -> str:
    match = SOURCE_RE.search(golden.read_text(encoding="utf-8", errors="ignore"))
    return match.group(1) if match else ""


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rewrite-csv", action="store_true", help="rewrite SGMV cases.csv even when YAML content is unchanged")
    args = parser.parse_args()

    changed_dirs = 0
    changed_cases = 0
    rewritten_csv_dirs = 0
    scanned_dirs = 0
    by_symbol: dict[str, int] = {}
    examples: list[str] = []

    for golden in sorted(LEVEL0.glob("*/golden.py")):
        symbol = source_symbol(golden)
        if symbol not in TARGETS:
            continue
        scanned_dirs += 1
        op_dir = golden.parent
        payload = yaml.safe_load((op_dir / "cases.yaml").read_text(encoding="utf-8")) or {}
        cases = list(payload.get("cases", []))
        updated = [repair_case(case, op_dir.name) for case in cases]
        if updated != cases or args.rewrite_csv:
            write_cases_yaml(op_dir / "cases.yaml", updated)
            write_cases_csv(op_dir / "cases.csv", updated)
            if updated != cases:
                changed_dirs += 1
                changed_cases += len(cases)
                by_symbol[symbol] = by_symbol.get(symbol, 0) + 1
                if len(examples) < 20:
                    examples.append(op_dir.name)
            elif args.rewrite_csv:
                rewritten_csv_dirs += 1

    report = {
        "scanned_dirs": scanned_dirs,
        "changed_dirs": changed_dirs,
        "changed_cases": changed_cases,
        "rewritten_csv_dirs": rewritten_csv_dirs,
        "changed_dirs_by_symbol": by_symbol,
        "examples": examples,
    }
    print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
