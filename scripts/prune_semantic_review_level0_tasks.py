#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Remove Level0 task dirs that are not approved for default training use."""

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
    records = [json.loads(line) for line in manifest.read_text(encoding="utf-8").splitlines() if line.strip()]
    targets = sorted(root / record["task"] for record in records if not record.get("training_ready"))
    for target in targets:
        resolved = target.resolve()
        if root not in resolved.parents:
            raise SystemExit(f"refusing to remove outside root: {resolved}")
        if not target.is_dir():
            raise SystemExit(f"semantic-review task directory not found: {target}")

    print(json.dumps({"semantic_review_task_dirs": len(targets), "root": str(root), "apply": args.apply}, indent=2))
    if not args.apply:
        return
    for target in targets:
        shutil.rmtree(target)


if __name__ == "__main__":
    main()
