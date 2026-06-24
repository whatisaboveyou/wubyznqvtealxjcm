#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Promote selected training-ready Level0 bank records into task dirs."""

from __future__ import annotations

import argparse
import copy
import json
import shutil
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import materialize_level0_candidate_bank as materializer
from audit_level0_quality import case_key, load_cases
from repair_level0_materialized_tasks import repair_cases
from slim_materialized_golden import SOURCE_RE, WRAPPER_HEADER


TRAINING_READY_SYMBOLS = {
    "bgmv_expand",
    "sgmv_expand",
    "sgmv_shrink",
    "npu_rms_norm_dynamic_quant",
    "npu_hamming_dist_top_k",
    "causal_conv1d_fn",
    "indexer_compress_epilog_v2",
    "kv_compress_epilog",
    "npu_ngram_spec_decode",
    "eplb_greedy",
    "bsa_sparse_attention_v3",
}


def parse_plan(text: str) -> dict[str, int]:
    plan: dict[str, int] = {}
    for item in text.split(","):
        item = item.strip()
        if not item:
            continue
        symbol, raw_count = item.split("=", 1)
        symbol = symbol.strip()
        if symbol not in TRAINING_READY_SYMBOLS:
            raise SystemExit(f"{symbol} is not in the training-ready symbol allowlist")
        count = int(raw_count)
        if count < 0:
            raise SystemExit(f"negative count for {symbol}")
        plan[symbol] = count
    return plan


def existing_case_signatures(root: Path) -> set[str]:
    signatures = set()
    for op_dir in sorted(p for p in root.iterdir() if p.is_dir() and (p / "cases.yaml").exists()):
        for case in load_cases(op_dir / "cases.yaml"):
            signatures.add(case_key(case, ignore_first_dim=True))
    return signatures


def has_weak_case_diversity(cases: list[dict]) -> bool:
    if len(cases) < 10:
        return False
    return len({case_key(case, ignore_first_dim=True) for case in cases}) <= 3


def _set_rms_hidden(shapes: list[Any], hidden: int) -> list[Any]:
    out = copy.deepcopy(shapes)
    if out and isinstance(out[0], list) and len(out[0]) >= 2:
        out[0][-1] = hidden
    for idx in range(1, min(4, len(out))):
        if isinstance(out[idx], list) and out[idx]:
            out[idx][-1] = hidden
    return out


def _set_hamming_shape(shapes: list[Any], words: int, blocks: int) -> list[Any]:
    out = copy.deepcopy(shapes)
    batch = out[0][0] if out and isinstance(out[0], list) and out[0] else 1
    if len(out) > 0 and isinstance(out[0], list):
        out[0] = [batch, words]
    for idx in (1, 2):
        if len(out) > idx and isinstance(out[idx], list):
            out[idx] = [blocks, words]
    if len(out) > 3 and isinstance(out[3], list):
        out[3] = [batch]
    for idx in (4, 5, 6):
        if len(out) > idx and isinstance(out[idx], list):
            out[idx] = [batch, blocks]
    return out


def _set_epilog_shape(shapes: list[Any], group: int, dim: int) -> list[Any]:
    out = copy.deepcopy(shapes)
    slots = out[0][0] if out and isinstance(out[0], list) and out[0] else 8
    tokens = out[2][0] if len(out) > 2 and isinstance(out[2], list) and out[2] else 8
    if len(out) > 0 and isinstance(out[0], list) and len(out[0]) >= 3:
        out[0] = [slots, group, dim]
    if len(out) > 1 and isinstance(out[1], list) and len(out[1]) >= 3:
        out[1] = [min(tokens, 2048), group, dim]
    if len(out) > 2 and isinstance(out[2], list):
        out[2] = [min(tokens, 4096)]
    return out


def _set_ngram_shape(shapes: list[Any], batch: int, context_len: int) -> list[Any]:
    out = copy.deepcopy(shapes)
    if len(out) > 0 and isinstance(out[0], list):
        out[0] = [batch, context_len]
    for idx in (1, 2, 3):
        if len(out) > idx and isinstance(out[idx], list):
            out[idx] = [batch]
    return out


def _set_eplb_shape(shapes: list[Any], devices: int, experts: int) -> list[Any]:
    out = copy.deepcopy(shapes)
    for idx in (0, 1):
        if len(out) > idx and isinstance(out[idx], list):
            out[idx] = [devices, experts]
    return out


def _set_bsa_shape(shapes: list[Any], heads: int, seq_len: int, head_dim: int, block: int) -> list[Any]:
    out = copy.deepcopy(shapes)
    batch = out[0][0] if out and isinstance(out[0], list) and out[0] else 1
    value_dim = max(8, head_dim - (head_dim % 8))
    for idx in (0, 1):
        if len(out) > idx and isinstance(out[idx], list):
            out[idx] = [batch, heads, seq_len, head_dim]
    if len(out) > 2 and isinstance(out[2], list):
        out[2] = [batch, heads, seq_len, value_dim]
    q_blk = max(1, (seq_len + block - 1) // block)
    if len(out) > 3 and isinstance(out[3], list):
        out[3] = [batch, heads, q_blk, q_blk]
    return out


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


def apply_lora_segment_values(item: dict[str, Any], symbol: str) -> dict[str, Any]:
    if symbol not in {"sgmv_expand", "sgmv_shrink"}:
        return item
    shapes = item.get("input_shape") or []
    if len(shapes) < 4 or not all(isinstance(shapes[idx], list) and shapes[idx] for idx in (0, 1, 2, 3)):
        return item
    case_id = int(item.get("case_id", 1))
    note = str(item.get("note", ""))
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

    values = list(item.get("input_values") or [])
    while len(values) < len(shapes):
        values.append(None)
    values[2] = indices
    values[3] = lengths
    item["input_values"] = values

    value_range = list(item.get("value_range") or [])
    while len(value_range) < len(shapes):
        value_range.append([0, 1])
    value_range[2] = [min(indices), max(indices)]
    value_range[3] = [min(lengths), max(lengths)]
    item["value_range"] = value_range
    return item


def diversify_cases_for_promotion(cases: list[dict], symbol: str, bank_line: int) -> list[dict]:
    out = []
    for case in cases:
        item = copy.deepcopy(case)
        idx = int(item.get("case_id", 1))
        salt = bank_line * 17 + idx * 13
        shapes = item.get("input_shape") or []
        attrs = dict(item.get("attrs") or {})

        if symbol == "npu_rms_norm_dynamic_quant":
            hidden = 16 + ((bank_line * 977 + idx * 37) % 1536)
            shapes = _set_rms_hidden(shapes, hidden)
            if shapes and isinstance(shapes[0], list) and len(shapes[0]) >= 2:
                max_rows = max(1, 1_500_000 // max(1, hidden))
                shapes[0][0] = min(int(shapes[0][0]), max_rows)
            attrs["epsilon"] = round(1e-6 * (1 + (salt % 7)), 10)
            smooth_present = int(salt % 4 != 0)
            beta_present = int(salt % 5 != 0)
            attrs["smooth_scale_present"] = smooth_present
            attrs["beta_present"] = beta_present
            dtype = item.get("dtype") or []
            value_range = item.get("value_range") or []
            while len(shapes) < 4:
                shapes.append([hidden])
            while len(dtype) < 4:
                dtype.append("float32")
            while len(value_range) < 4:
                value_range.append([-0.25, 0.25])
            for opt_idx, present in ((2, smooth_present), (3, beta_present)):
                if present:
                    shapes[opt_idx] = [hidden]
                    dtype[opt_idx] = dtype[opt_idx] or "float32"
                    value_range[opt_idx] = value_range[opt_idx] or [-0.25, 0.25]
                else:
                    shapes[opt_idx] = None
                    dtype[opt_idx] = None
                    value_range[opt_idx] = None
            item["dtype"] = dtype
            item["value_range"] = value_range

        elif symbol == "npu_hamming_dist_top_k":
            words = 8
            blocks = 32
            if shapes and isinstance(shapes[0], list) and len(shapes[0]) >= 2:
                words = int(shapes[0][1])
            if len(shapes) > 1 and isinstance(shapes[1], list) and shapes[1]:
                blocks = int(shapes[1][0])
            words = max(2, min(32, words + (salt % 5) - 2))
            blocks = max(4, min(256, blocks + (salt % 29) - 14))
            shapes = _set_hamming_shape(shapes, words, blocks)
            attrs["topN"] = max(1, min(8, 1 + (salt % 8)))
            attrs["chunk_size"] = max(1, 1 + (salt % 7))
            attrs["sink"] = max(0, salt % 3)
            attrs["recent"] = max(0, (salt // 3) % 8)
            attrs["support_offload"] = int((salt // 5) % 2)
            attrs["max_seq_len"] = max(1, blocks + (salt % 11))

        elif symbol in {"indexer_compress_epilog_v2", "kv_compress_epilog"}:
            group = 2
            dim = 32
            if shapes and isinstance(shapes[0], list) and len(shapes[0]) >= 3:
                group = int(shapes[0][1])
                dim = int(shapes[0][2])
            group = max(1, min(16, group + (salt % 5) - 2))
            dim = max(8, min(256, dim + (salt % 31) - 15))
            shapes = _set_epilog_shape(shapes, group, dim)
            attrs["layout"] = salt % 4
            attrs["quant_mode"] = salt % 3
            attrs["round_scale_flag"] = (salt // 3) % 2
            attrs["quant_group_size"] = [1, 2, 4, 8][salt % 4]

        elif symbol == "npu_ngram_spec_decode":
            batch = max(1, min(8, 1 + (salt % 6)))
            context_len = max(4, min(256, 8 + (salt % 97)))
            shapes = _set_ngram_shape(shapes, batch, context_len)
            attrs["vocab_size"] = 1024 + (salt % 64000)
            attrs["min_n"] = 1 + (salt % 3)
            attrs["max_n"] = attrs["min_n"] + (salt % 4)
            attrs["k"] = max(1, min(8, 1 + ((salt // 5) % 8)))
            if "all_rejected" in str(item.get("note", "")):
                value_range = item.get("value_range") or []
                while len(value_range) < 4:
                    value_range.append([0, 3])
                value_range[3] = [1, 1]
                item["value_range"] = value_range

        elif symbol == "eplb_greedy":
            devices = max(2, min(16, 2 + (salt % 8)))
            experts = max(2, min(64, 4 + ((salt // 3) % 32)))
            shapes = _set_eplb_shape(shapes, devices, experts)
            attrs["world_size"] = devices
            attrs["expert_num"] = experts
            attrs["max_move"] = max(1, min(devices, 1 + ((salt // 7) % devices)))
            attrs["redundant"] = max(0, min(devices - 1, (salt // 11) % devices))
            attrs["algorithm_type"] = (salt % 4) + bank_line * 8
            dtype = item.get("dtype") or []
            value_range = item.get("value_range") or []
            while len(dtype) < 2:
                dtype.append("int32")
            while len(value_range) < 2:
                value_range.append([0, 3])
            dtype[1] = "int32"
            value_range[1] = [0, max(0, experts - 1)]
            item["dtype"] = dtype
            item["value_range"] = value_range

        elif symbol == "bsa_sparse_attention_v3":
            heads = max(1, min(8, 1 + (salt % 6)))
            seq_len = max(8, min(512, 16 + ((salt // 3) % 240)))
            head_dim = max(16, min(192, 16 + ((salt // 5) % 128)))
            block = [4, 8, 16, 32][salt % 4]
            shapes = _set_bsa_shape(shapes, heads, seq_len, head_dim, block)
            attrs["pool_size"] = block
            attrs["sparsity"] = round(min(0.9, 0.05 * (salt % 12)), 4)
            attrs["scale"] = 0.0 if salt % 3 == 0 else round(1.0 / max(1, head_dim) ** 0.5, 6)
            attrs["input_layout"] = 0
            attrs["protect_first_frame"] = (salt // 2) % 2
            dtype = item.get("dtype") or []
            value_range = item.get("value_range") or []
            while len(dtype) < 6:
                dtype.append("float32")
            while len(value_range) < 6:
                value_range.append([-0.25, 0.25])
            latent_hi = max(2, int(seq_len ** 0.5) + 2)
            for latent_idx in (4, 5):
                dtype[latent_idx] = "int32"
                value_range[latent_idx] = [1, latent_hi]
            item["dtype"] = dtype
            item["value_range"] = value_range

        item["input_shape"] = shapes
        item["attrs"] = attrs
        note = str(item.get("note", "materialized")).split("-promoted-", 1)[0]
        item["note"] = f"{note}-promoted-{bank_line}-{idx}"
        if symbol in {"sgmv_expand", "sgmv_shrink"}:
            item = apply_lora_segment_values(item, symbol)
        out.append(item)
    return out


def slim_golden(path: Path) -> None:
    text = path.read_text(encoding="utf-8")
    match = SOURCE_RE.search(text)
    if not match:
        raise RuntimeError(f"{path} does not look like a materialized golden.py")
    path.write_text(WRAPPER_HEADER + text[match.start() :], encoding="utf-8")


def write_task(out_dir: Path, record: dict, cases: list[dict], force: bool) -> None:
    if out_dir.exists():
        if not force:
            raise FileExistsError(out_dir)
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True)
    materializer.write_cases_yaml(out_dir / "cases.yaml", cases)
    materializer.write_cases_csv(out_dir / "cases.csv", cases)
    materializer.write_golden(out_dir / "golden.py", record, cases)
    slim_golden(out_dir / "golden.py")
    materializer.write_proto(out_dir / "proto.yaml", record, cases)
    materializer.write_desc(out_dir / "desc.md", record)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bank", required=True)
    parser.add_argument("--root", default="tasks/level0")
    parser.add_argument(
        "--plan",
        default="npu_rms_norm_dynamic_quant=160,npu_hamming_dist_top_k=80,indexer_compress_epilog_v2=40,kv_compress_epilog=40",
        help="comma-separated SOURCE_SYMBOL=count plan",
    )
    parser.add_argument("--apply", action="store_true")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    bank = Path(args.bank)
    root = Path(args.root)
    plan = parse_plan(args.plan)
    existing = existing_case_signatures(root)
    seen_names: defaultdict[str, int] = defaultdict(int)
    promoted = Counter()
    skipped = Counter()
    examples = []

    with bank.open(encoding="utf-8") as f:
        for bank_line, line in enumerate(f, 1):
            if all(promoted[symbol] >= count for symbol, count in plan.items()):
                break
            if not line.strip():
                continue
            record = json.loads(line)
            symbol = record.get("source", {}).get("symbol", "")
            if symbol not in plan or promoted[symbol] >= plan[symbol]:
                continue
            record["_bank_line"] = bank_line
            name = materializer.task_name(record, seen_names)
            record["_task_name"] = name
            out_dir = root / name
            if out_dir.exists() and not args.force:
                skipped[f"{symbol}:exists"] += 1
                continue
            cases, _duplicates = repair_cases(materializer.case_specs(record))
            cases = diversify_cases_for_promotion(cases, symbol, bank_line)
            if has_weak_case_diversity(cases):
                skipped[f"{symbol}:weak_cases"] += 1
                continue
            signatures = {case_key(case, ignore_first_dim=True) for case in cases}
            if signatures & existing:
                skipped[f"{symbol}:duplicate_signature"] += 1
                continue
            if args.apply:
                write_task(out_dir, record, cases, args.force)
            existing.update(signatures)
            promoted[symbol] += 1
            if len(examples) < 20:
                examples.append({"symbol": symbol, "bank_line": bank_line, "task": name})

    missing = {symbol: count - promoted[symbol] for symbol, count in plan.items() if promoted[symbol] < count}
    report = {
        "apply": args.apply,
        "root": str(root),
        "bank": str(bank),
        "plan": plan,
        "promoted": dict(promoted),
        "missing": missing,
        "skipped": dict(skipped),
        "examples": examples,
    }
    print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))
    if missing:
        raise SystemExit("promotion plan was not fully satisfied")


if __name__ == "__main__":
    main()
