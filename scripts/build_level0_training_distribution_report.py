#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Build an auditable distribution report for Level0 training data."""

from __future__ import annotations

import argparse
import json
import statistics
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import yaml


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def load_cases(task_dir: Path) -> list[dict[str, Any]]:
    payload = yaml.safe_load((task_dir / "cases.yaml").read_text(encoding="utf-8")) or {}
    return list(payload.get("cases", payload if isinstance(payload, list) else []))


def as_counter_dict(counter: Counter[Any], limit: int | None = None) -> dict[str, int]:
    items = counter.most_common(limit)
    return {str(key): int(value) for key, value in items}


def flatten_dtype(value: Any) -> list[str]:
    if isinstance(value, list):
        out: list[str] = []
        for item in value:
            out.extend(flatten_dtype(item))
        return out
    return ["null" if value is None else str(value)]


def shape_signature(case: dict[str, Any], *, ignore_first_dim: bool) -> str:
    def norm_shape(shape: Any) -> Any:
        if isinstance(shape, list):
            out = list(shape)
            if ignore_first_dim and out:
                out[0] = "*"
            return out
        return shape

    return json.dumps(
        {
            "input_shape": [norm_shape(shape) for shape in case.get("input_shape") or []],
            "dtype": case.get("dtype"),
            "attrs": case.get("attrs", {}),
            "input_values": case.get("input_values"),
        },
        ensure_ascii=False,
        sort_keys=True,
        default=str,
    )


def shape_rank_pattern(case: dict[str, Any]) -> str:
    ranks = []
    for shape in case.get("input_shape") or []:
        if shape is None:
            ranks.append("null")
        elif isinstance(shape, list):
            ranks.append(str(len(shape)))
        else:
            ranks.append("scalar")
    return ",".join(ranks)


def attr_value_class(value: Any) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "bool"
    if isinstance(value, int):
        return "int"
    if isinstance(value, float):
        return "float"
    if isinstance(value, str):
        return "str"
    if isinstance(value, list):
        return "list"
    if isinstance(value, dict):
        return "dict"
    return type(value).__name__


def percentile(values: list[int], pct: int) -> float:
    if not values:
        return 0.0
    if len(values) == 1:
        return float(values[0])
    return float(statistics.quantiles(values, n=100, method="inclusive")[pct - 1])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="tasks/level0")
    parser.add_argument("--manifest", default="docs/level0_training_manifest.jsonl")
    parser.add_argument("--json-out", default="docs/level0_training_distribution_report.json")
    parser.add_argument("--md-out", default="docs/level0_training_distribution_report.md")
    args = parser.parse_args()

    root = Path(args.root)
    manifest = load_jsonl(Path(args.manifest))

    tier_counts = Counter(record.get("tier") for record in manifest)
    source_counts = Counter(record.get("source_symbol") for record in manifest)
    family_counts = Counter(record.get("source_family") for record in manifest)
    category_counts = Counter(record.get("category") for record in manifest)
    reference_scope_counts = Counter(record.get("reference_scope") for record in manifest)
    hardware_aligned_counts = Counter(str(record.get("hardware_aligned")).lower() for record in manifest)

    dtype_counts: Counter[str] = Counter()
    attr_key_counts: Counter[str] = Counter()
    attr_value_class_counts: defaultdict[str, Counter[str]] = defaultdict(Counter)
    shape_rank_counts: Counter[str] = Counter()
    task_unique_shape_counts: list[int] = []
    optional_input_case_count = 0
    case_count_total = 0
    source_shape_signature_counts: Counter[str] = Counter()
    source_case_counts: Counter[str] = Counter()
    category_case_counts: Counter[str] = Counter()
    same_task_shape_reuse_tasks = 0
    same_task_shape_reuse_extra_cases = 0

    for record in manifest:
        task = str(record["task"])
        cases = load_cases(root / task)
        unique_sigs = set()
        for case in cases:
            case_count_total += 1
            source_case_counts[str(record.get("source_symbol"))] += 1
            category_case_counts[str(record.get("category"))] += 1
            for dtype in flatten_dtype(case.get("dtype")):
                dtype_counts[dtype] += 1
            input_shapes = case.get("input_shape") or []
            input_dtypes = case.get("dtype") or []
            if any(item is None for item in input_shapes) or any(item is None for item in input_dtypes):
                optional_input_case_count += 1
            attrs = case.get("attrs") or {}
            for key, value in attrs.items():
                attr_key_counts[str(key)] += 1
                attr_value_class_counts[str(key)][attr_value_class(value)] += 1
            shape_rank_counts[shape_rank_pattern(case)] += 1
            sig = shape_signature(case, ignore_first_dim=True)
            unique_sigs.add(sig)
            source_shape_signature_counts[f"{record.get('source_symbol')}::{sig}"] += 1
        shape_reuse_extra = len(cases) - len(unique_sigs)
        if shape_reuse_extra > 0:
            same_task_shape_reuse_tasks += 1
            same_task_shape_reuse_extra_cases += shape_reuse_extra
        task_unique_shape_counts.append(len(unique_sigs))

    weak_unique_shape_tasks = sum(value <= 3 for value in task_unique_shape_counts)
    same_source_shape_reuse_groups = sum(1 for count in source_shape_signature_counts.values() if count > 1)
    same_source_shape_reuse_extra_cases = sum(count - 1 for count in source_shape_signature_counts.values() if count > 1)
    source_ref_repos: defaultdict[str, set[str]] = defaultdict(set)
    for record in manifest:
        for ref in record.get("upstream_anchor_refs") or []:
            source_ref_repos[str(record.get("source_symbol"))].add(
                f"{ref.get('repo')}@{str(ref.get('commit', ''))[:12]}"
            )

    report = {
        "task_records": len(manifest),
        "case_records": case_count_total,
        "tier_counts": as_counter_dict(tier_counts),
        "source_symbol_counts": as_counter_dict(source_counts),
        "source_family_counts": as_counter_dict(family_counts),
        "category_counts": as_counter_dict(category_counts),
        "reference_scope_counts": as_counter_dict(reference_scope_counts),
        "hardware_aligned_counts": as_counter_dict(hardware_aligned_counts),
        "source_case_counts": as_counter_dict(source_case_counts),
        "category_case_counts": as_counter_dict(category_case_counts),
        "dtype_counts": as_counter_dict(dtype_counts),
        "attr_key_counts": as_counter_dict(attr_key_counts),
        "attr_value_class_counts": {
            key: as_counter_dict(counter) for key, counter in sorted(attr_value_class_counts.items())
        },
        "shape_rank_pattern_counts": as_counter_dict(shape_rank_counts, 40),
        "optional_input_case_count": optional_input_case_count,
        "same_task_shape_signature_reuse_tasks": same_task_shape_reuse_tasks,
        "same_task_shape_signature_reuse_extra_cases": same_task_shape_reuse_extra_cases,
        "unique_shape_signatures_ignore_first_dim": {
            "min": min(task_unique_shape_counts, default=0),
            "median": statistics.median(task_unique_shape_counts) if task_unique_shape_counts else 0,
            "p10": percentile(task_unique_shape_counts, 10),
            "p90": percentile(task_unique_shape_counts, 90),
            "max": max(task_unique_shape_counts, default=0),
            "weak_tasks_le_3": weak_unique_shape_tasks,
        },
        "same_source_shape_signature_reuse_groups": same_source_shape_reuse_groups,
        "same_source_shape_signature_reuse_extra_cases": same_source_shape_reuse_extra_cases,
        "dominant_source_symbol_share": round(max(source_counts.values(), default=0) / max(1, len(manifest)), 6),
        "dominant_category_share": round(max(category_counts.values(), default=0) / max(1, len(manifest)), 6),
        "source_ref_repos": {key: sorted(values) for key, values in sorted(source_ref_repos.items())},
    }

    Path(args.json_out).write_text(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    lines = [
        "# Level0 Training Data Distribution Report",
        "",
        "This report is generated from `docs/level0_training_manifest.jsonl` and the current `tasks/level0` five-file directories.",
        "",
        "## Summary",
        "",
        f"- task_records: {report['task_records']}",
        f"- case_records: {report['case_records']}",
        f"- optional_input_case_count: {optional_input_case_count}",
        f"- weak_unique_shape_tasks_le_3: {weak_unique_shape_tasks}",
        f"- same_task_shape_signature_reuse_tasks: {same_task_shape_reuse_tasks}",
        f"- same_task_shape_signature_reuse_extra_cases: {same_task_shape_reuse_extra_cases}",
        f"- same_source_shape_signature_reuse_groups: {same_source_shape_reuse_groups}",
        f"- same_source_shape_signature_reuse_extra_cases: {same_source_shape_reuse_extra_cases}",
        f"- dominant_source_symbol_share: {report['dominant_source_symbol_share']:.6f}",
        f"- dominant_category_share: {report['dominant_category_share']:.6f}",
        "",
        "## Source Symbols",
        "",
        "| source_symbol | tasks | cases | pinned refs |",
        "|---|---:|---:|---|",
    ]
    for source, count in source_counts.most_common():
        refs = ", ".join(report["source_ref_repos"].get(str(source), [])) or "local legacy"
        lines.append(f"| `{source}` | {count} | {source_case_counts.get(source, 0)} | `{refs}` |")
    lines.extend(["", "## Categories", "", "| category | tasks | cases |", "|---|---:|---:|"])
    for category, count in category_counts.most_common():
        lines.append(f"| `{category}` | {count} | {category_case_counts.get(category, 0)} |")
    lines.extend(["", "## DTypes", "", "| dtype | count |", "|---|---:|"])
    for dtype, count in dtype_counts.most_common():
        lines.append(f"| `{dtype}` | {count} |")
    lines.extend(["", "## Attr Keys", "", "| attr | count | value classes |", "|---|---:|---|"])
    for key, count in attr_key_counts.most_common():
        value_classes = ", ".join(
            f"{name}:{value}" for name, value in attr_value_class_counts[key].most_common()
        )
        lines.append(f"| `{key}` | {count} | `{value_classes}` |")
    lines.extend(["", "## Shape Rank Patterns", "", "| input rank pattern | cases |", "|---|---:|"])
    for pattern, count in shape_rank_counts.most_common(40):
        lines.append(f"| `{pattern}` | {count} |")
    lines.extend(
        [
            "",
            "## Shape Signature Stats",
            "",
            "| metric | value |",
            "|---|---:|",
        ]
    )
    for key, value in report["unique_shape_signatures_ignore_first_dim"].items():
        lines.append(f"| `{key}` | {value} |")

    Path(args.md_out).write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({"json": args.json_out, "markdown": args.md_out, "task_records": len(manifest)}, indent=2))


if __name__ == "__main__":
    main()
