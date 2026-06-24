#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Deduplicate materialized Level0 golden runtimes.

The materialized tasks share the same helper runtime and differ only in
SOURCE_SYMBOL, input/output metadata, base dims, and wrapper function name.
This script extracts the shared runtime once into tasks/level0/_materialized_runtime.py
and rewrites each materialized golden.py into a small wrapper.
"""

from __future__ import annotations

import re
from pathlib import Path


LEVEL0 = Path("tasks/level0")
RUNTIME = LEVEL0 / "_materialized_runtime.py"
SOURCE_RE = re.compile(r"^SOURCE_SYMBOL = ", re.MULTILINE)


WRAPPER_HEADER = """#!/usr/bin/python3
# coding=utf-8

import sys
from pathlib import Path

import torch

_LEVEL0 = Path(__file__).resolve().parents[1]
if str(_LEVEL0) not in sys.path:
    sys.path.insert(0, str(_LEVEL0))

from _materialized_runtime import _reference

"""


def split_runtime(text: str, path: Path) -> tuple[str, str]:
    match = SOURCE_RE.search(text)
    if not match:
        raise RuntimeError(f"{path} does not look like a materialized golden.py")
    return text[: match.start()].rstrip() + "\n", text[match.start() :]


def main() -> None:
    materialized = []
    for path in sorted(LEVEL0.glob("*/golden.py")):
        text = path.read_text()
        if "SOURCE_SYMBOL = " in text and "def _reference(" in text:
            materialized.append(path)

    if not materialized:
        raise SystemExit("no materialized golden.py files found")

    runtime, _tail = split_runtime(materialized[0].read_text(), materialized[0])
    if "def _reference(" not in runtime:
        raise RuntimeError("shared runtime extraction failed")
    RUNTIME.write_text(runtime, encoding="utf-8")

    changed = 0
    for path in materialized:
        _runtime, tail = split_runtime(path.read_text(), path)
        slim = WRAPPER_HEADER + tail
        if path.read_text() != slim:
            path.write_text(slim, encoding="utf-8")
            changed += 1

    print({"runtime": str(RUNTIME), "materialized": len(materialized), "changed": changed})


if __name__ == "__main__":
    main()
