#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Repair proto.yaml scalar attr types that conflict with case attr semantics."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import yaml


ROOT = Path(__file__).resolve().parents[1]
LEVEL0 = ROOT / "tasks" / "level0"
SWITCH_SUFFIXES = ("_present", "_flag")


def switch_attr(name: str) -> bool:
    return name.endswith(SWITCH_SUFFIXES)


def case_values(op_dir: Path, attr_name: str) -> list[Any]:
    payload = yaml.safe_load((op_dir / "cases.yaml").read_text(encoding="utf-8")) or {}
    values = []
    for case in payload.get("cases", []):
        attrs = case.get("attrs") or {}
        if attr_name in attrs:
            values.append(attrs[attr_name])
    return values


def integer_switch_values(values: list[Any]) -> bool:
    return bool(values) and all(isinstance(value, int) and not isinstance(value, bool) for value in values)


def normalize_schema_attr(schema: str, attr_name: str) -> str:
    schema = re.sub(rf"\bfloat\s+{re.escape(attr_name)}=", f"int {attr_name}=", schema)
    return re.sub(rf"({re.escape(attr_name)}=)(-?\d+)\.0\b", r"\1\2", schema)


def repair_proto(op_dir: Path) -> tuple[bool, list[str]]:
    proto_path = op_dir / "proto.yaml"
    proto = yaml.safe_load(proto_path.read_text(encoding="utf-8")) or {}
    attrs = ((proto.get("operator") or {}).get("attrs") or [])
    targets = []
    for attr in attrs:
        name = attr.get("name")
        if not name or not switch_attr(name) or attr.get("type") != "float":
            continue
        values = case_values(op_dir, name)
        if integer_switch_values(values):
            targets.append(name)
    if not targets:
        return False, []

    lines = proto_path.read_text(encoding="utf-8").splitlines()
    current_attr = ""
    changed = False
    out = []
    for line in lines:
        stripped = line.strip()
        if stripped.startswith("- name: "):
            current_attr = stripped.split(":", 1)[1].strip()
        elif not line.startswith(" ") and stripped:
            current_attr = ""
        if current_attr in targets and stripped == "type: float":
            indent = line[: len(line) - len(line.lstrip())]
            line = f"{indent}type: int"
            changed = True
        elif current_attr in targets and stripped.startswith("default: "):
            raw = stripped.split(":", 1)[1].strip()
            if re.fullmatch(r"-?\d+\.0", raw):
                indent = line[: len(line) - len(line.lstrip())]
                line = f"{indent}default: {raw[:-2]}"
                changed = True
        elif stripped.startswith("schema: "):
            updated = line
            for target in targets:
                updated = normalize_schema_attr(updated, target)
            if updated != line:
                line = updated
                changed = True
        out.append(line)

    if changed:
        proto_path.write_text("\n".join(out) + "\n", encoding="utf-8")
    return changed, targets


def main() -> None:
    changed_dirs = 0
    changed_attrs = 0
    by_attr: dict[str, int] = {}
    examples: list[str] = []
    for op_dir in sorted(path for path in LEVEL0.iterdir() if path.is_dir()):
        if not (op_dir / "proto.yaml").exists() or not (op_dir / "cases.yaml").exists():
            continue
        changed, attrs = repair_proto(op_dir)
        if not changed:
            continue
        changed_dirs += 1
        changed_attrs += len(attrs)
        for attr in attrs:
            by_attr[attr] = by_attr.get(attr, 0) + 1
        if len(examples) < 20:
            examples.append(op_dir.name)
    print(json.dumps({
        "changed_dirs": changed_dirs,
        "changed_attrs": changed_attrs,
        "changed_attrs_by_name": by_attr,
        "examples": examples,
    }, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
