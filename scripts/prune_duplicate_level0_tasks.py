#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Prune Level0 task directories marked duplicate by the training manifest."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="tasks/level0")
    parser.add_argument("--manifest", default="docs/level0_training_manifest.jsonl")
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()

    root = Path(args.root).resolve()
    manifest = Path(args.manifest)
    records = []
    with manifest.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                records.append(json.loads(line))

    duplicate_tasks = sorted(
        record["task"]
        for record in records
        if record.get("duplicate_signature") or record.get("tier") == "reference_ready_duplicate"
    )
    targets = [root / name for name in duplicate_tasks]
    for target in targets:
        resolved = target.resolve()
        if root not in resolved.parents:
            raise SystemExit(f"refusing to remove outside root: {resolved}")
        if not target.is_dir():
            raise SystemExit(f"duplicate task directory not found: {target}")

    print(json.dumps({"duplicate_task_dirs": len(targets), "root": str(root), "apply": args.apply}, indent=2))
    if not args.apply:
        return

    for target in targets:
        shutil.rmtree(target)


if __name__ == "__main__":
    main()
