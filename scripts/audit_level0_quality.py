#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Audit Level0 task structure, case diversity, and materialized quality risks."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import yaml

sys.dont_write_bytecode = True


REQUIRED = ("desc.md", "proto.yaml", "golden.py", "cases.yaml", "cases.csv")
SOURCE_RE = re.compile(r'SOURCE_SYMBOL = "([^"]+)"')
DEFAULT_LEVEL0_SOURCE_SYMBOLS = {
    "bgmv_expand",
    "bsa_sparse_attention_v3",
    "causal_conv1d_fn",
    "eplb_greedy",
    "indexer_compress_epilog_v2",
    "kv_compress_epilog",
    "npu_hamming_dist_top_k",
    "npu_ngram_spec_decode",
    "npu_rms_norm_dynamic_quant",
    "sgmv_expand",
    "sgmv_shrink",
}
RESERVED_SEMANTIC_REVIEW_SYMBOLS = {
    "DiTBlockCache",
    "KvCacheAffinityPolicy",
    "PrefixCacheExecutor",
    "W4A4MXFP4DualQuantLinear",
    "W4A4QuantLinear",
    "W8A8MXFP8QuantLinear",
    "W8A8QuantLinear",
    "W8A8TimeStepQuantLinear",
    "npu_dispatch_ffn_combine",
    "npu_kv_quant_sparse_attn_sharedkv",
    "npu_lightning_indexer",
    "npu_quant_lightning_indexer",
    "npu_recurrent_gated_delta_rule",
    "triton_split_qkv_rmsnorm_mrope",
}
HANDLED_SYMBOLS = DEFAULT_LEVEL0_SOURCE_SYMBOLS | RESERVED_SEMANTIC_REVIEW_SYMBOLS
VERIFIER_COVERED_SYMBOLS = set(HANDLED_SYMBOLS)
HANDLED_ATTRS_BY_SYMBOL = {
    "bgmv_expand": {"slice_offset", "slice_size", "scale", "max_rank"},
    "sgmv_expand": {"slice_offset", "slice_size", "scale", "max_rank"},
    "sgmv_shrink": {"scale", "max_rank", "adapter_index_policy", "zero_length_segment_policy"},
    "npu_rms_norm_dynamic_quant": {"epsilon", "eps", "smooth_scale_present", "beta_present"},
    "npu_hamming_dist_top_k": {"topN", "k", "max_seq_len", "sink", "recent", "support_offload", "chunk_size"},
    "causal_conv1d_fn": {"activation", "pad_slot_id"},
    "indexer_compress_epilog_v2": {"layout", "quant_mode", "round_scale_flag", "quant_group_size"},
    "kv_compress_epilog": {"layout", "quant_mode", "round_scale_flag", "quant_group_size"},
    "npu_ngram_spec_decode": {"vocab_size", "min_n", "max_n", "k"},
    "eplb_greedy": {"algorithm_type", "world_size", "expert_num", "max_move", "redundant"},
    "bsa_sparse_attention_v3": {"pool_size", "sparsity", "scale", "input_layout", "protect_first_frame", "txt_len"},
}


def product(shape: list[Any]) -> int:
    total = 1
    for dim in shape:
        total *= int(dim)
    return total


def case_key(case: dict[str, Any], *, ignore_first_dim: bool = False) -> str:
    def norm_shape(shape: Any) -> Any:
        if not isinstance(shape, list):
            return shape
        out = list(shape)
        if ignore_first_dim and out:
            out[0] = "*"
        return out

    return json.dumps(
        {
            "input_shape": [norm_shape(s) for s in case.get("input_shape") or []],
            "dtype": case.get("dtype"),
            "attrs": case.get("attrs", {}),
            "input_values": case.get("input_values"),
        },
        sort_keys=True,
        default=str,
    )


def load_cases(path: Path) -> list[dict[str, Any]]:
    payload = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    cases = payload.get("cases", payload if isinstance(payload, list) else [])
    return list(cases)


def load_golden(op_dir: Path, root: Path) -> tuple[Any | None, str | None]:
    root_str = str(root.resolve())
    if root_str not in sys.path:
        sys.path.insert(0, root_str)
    digest = hashlib.sha1(str(op_dir.resolve()).encode()).hexdigest()[:12]
    spec = importlib.util.spec_from_file_location(f"level0_audit_{op_dir.name}_{digest}", op_dir / "golden.py")
    if spec is None or spec.loader is None:
        return None, "cannot create import spec"
    module = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(module)
    except Exception as exc:  # pragma: no cover - message is audit output
        return None, f"{type(exc).__name__}: {exc}"
    return module, None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="tasks/level0")
    parser.add_argument("--json-out", default="")
    parser.add_argument("--strict", action="store_true")
    args = parser.parse_args()

    root = Path(args.root)
    dirs = sorted(p for p in root.iterdir() if p.is_dir() and p.name != "__pycache__")
    valid = []
    missing = []
    case_count_dist: Counter[int] = Counter()
    unique_key_dist: Counter[int] = Counter()
    unique_ignore_first_dist: Counter[int] = Counter()
    categories: Counter[str] = Counter()
    symbols: Counter[str] = Counter()
    generic_symbols = []
    reserved_symbol_dirs = []
    reference_unready_dirs = []
    extra_task_entries = []
    unhandled_attr_dirs = []
    entrypoint_import_failures = []
    entrypoint_name_mismatches = []
    materialized_metadata_failures = []
    proto_attr_type_mismatch_dirs = []
    duplicate_case_dirs = []
    weak_case_dirs = []
    segment_value_mismatch_dirs = []
    largest_cases = []
    cross_signatures: defaultdict[str, list[str]] = defaultdict(list)
    wrapper_line_counts = []

    for op_dir in dirs:
        if not all((op_dir / name).exists() for name in REQUIRED):
            missing.append(op_dir.name)
            continue
        valid.append(op_dir.name)
        extras = sorted(child.name for child in op_dir.iterdir() if child.name not in REQUIRED and child.name != "__pycache__")
        if extras:
            extra_task_entries.append({"dir": op_dir.name, "entries": extras})

        proto = yaml.safe_load((op_dir / "proto.yaml").read_text(encoding="utf-8")) or {}
        category = ((proto.get("operator") or {}).get("category") or "UNKNOWN")
        categories[category] += 1

        golden = (op_dir / "golden.py").read_text(encoding="utf-8", errors="ignore")
        source_match = SOURCE_RE.search(golden)
        symbol = source_match.group(1) if source_match else ""
        module, import_error = load_golden(op_dir, root)
        if import_error:
            entrypoint_import_failures.append({"dir": op_dir.name, "error": import_error})
        elif not hasattr(module, op_dir.name):
            entrypoint_name_mismatches.append(op_dir.name)
        if source_match and module is not None:
            missing_metadata = [
                name
                for name in ("SOURCE_SYMBOL", "INPUT_NAMES", "OUTPUT_EXPRS", "OUTPUT_DTYPES")
                if not hasattr(module, name)
            ]
            if missing_metadata:
                materialized_metadata_failures.append({"dir": op_dir.name, "missing": missing_metadata})
        if source_match:
            symbols[symbol] += 1
            if symbol not in HANDLED_SYMBOLS:
                generic_symbols.append(op_dir.name)
            if symbol in RESERVED_SEMANTIC_REVIEW_SYMBOLS:
                reserved_symbol_dirs.append({"dir": op_dir.name, "source_symbol": symbol})
            if symbol not in VERIFIER_COVERED_SYMBOLS:
                reference_unready_dirs.append(op_dir.name)
            wrapper_line_counts.append(sum(1 for _ in (op_dir / "golden.py").open(encoding="utf-8")))

        cases = load_cases(op_dir / "cases.yaml")
        proto_attrs = ((proto.get("operator") or {}).get("attrs") or [])
        for attr in proto_attrs:
            attr_name = attr.get("name")
            attr_type = attr.get("type")
            if not attr_name:
                continue
            raw_values = [(case.get("attrs") or {}).get(attr_name) for case in cases if attr_name in (case.get("attrs") or {})]
            values = [value for value in raw_values if value is not None]
            reasons = []
            if attr_name.endswith("_present") or attr_name.endswith("_flag"):
                if attr_type != "int":
                    reasons.append("switch attr must be typed int")
                if any(not isinstance(value, int) or isinstance(value, bool) for value in values):
                    reasons.append("switch attr cases must be integer 0/1-style values")
            elif attr_type == "int":
                bad_values = [
                    value
                    for value in values
                    if not isinstance(value, int) or isinstance(value, bool)
                ]
                if bad_values:
                    reasons.append("int attr has non-int case values")
            if reasons:
                proto_attr_type_mismatch_dirs.append({
                    "dir": op_dir.name,
                    "attr": attr_name,
                    "type": attr_type,
                    "values": values[:6],
                    "reason": "; ".join(reasons),
                })
        case_count_dist[len(cases)] += 1
        keys = [case_key(case) for case in cases]
        ignore_keys = [case_key(case, ignore_first_dim=True) for case in cases]
        unique_key_dist[len(set(keys))] += 1
        unique_ignore_first_dist[len(set(ignore_keys))] += 1
        if len(set(keys)) < len(keys):
            duplicate_case_dirs.append(op_dir.name)
        if len(set(ignore_keys)) <= 3 and len(cases) >= 10:
            weak_case_dirs.append(op_dir.name)
        if source_match:
            handled_attrs = HANDLED_ATTRS_BY_SYMBOL.get(symbol, set())
            unknown_attrs = sorted({key for case in cases for key in (case.get("attrs") or {}) if key not in handled_attrs})
            if unknown_attrs:
                unhandled_attr_dirs.append({"dir": op_dir.name, "symbol": symbol, "attrs": unknown_attrs})
        for key in set(ignore_keys):
            cross_signatures[key].append(op_dir.name)

        for case in cases:
            if symbol in {"sgmv_expand", "sgmv_shrink"}:
                shapes = case.get("input_shape") or []
                input_values = case.get("input_values") or []
                if len(shapes) < 4 or len(input_values) < 4:
                    segment_value_mismatch_dirs.append({"dir": op_dir.name, "case_id": case.get("case_id"), "reason": "missing input_values"})
                else:
                    x_shape = shapes[0] if isinstance(shapes[0], list) else []
                    idx_shape = shapes[2] if isinstance(shapes[2], list) else []
                    len_shape = shapes[3] if isinstance(shapes[3], list) else []
                    lora_indices = input_values[2]
                    seq_len = input_values[3]
                    reasons = []
                    if not isinstance(x_shape, list) or not x_shape:
                        reasons.append("missing x token dimension")
                    if not isinstance(idx_shape, list) or not idx_shape or not isinstance(len_shape, list) or not len_shape:
                        reasons.append("missing segment control shapes")
                    if not isinstance(lora_indices, list) or not isinstance(seq_len, list):
                        reasons.append("segment controls must be explicit lists")
                    if not reasons:
                        total_tokens = int(x_shape[0])
                        segments = int(len_shape[0])
                        if int(idx_shape[0]) != segments:
                            reasons.append("lora_indices and seq_len segment counts differ")
                        if len(lora_indices) != segments or len(seq_len) != segments:
                            reasons.append("explicit segment controls do not match segment shape")
                        if sum(int(v) for v in seq_len) != total_tokens:
                            reasons.append("seq_len does not cover all x tokens")
                        if "empty_segment" in op_dir.name and all(int(v) > 0 for v in seq_len):
                            reasons.append("empty_segment variant lacks a zero-length segment")
                    if reasons:
                        segment_value_mismatch_dirs.append({"dir": op_dir.name, "case_id": case.get("case_id"), "reason": "; ".join(reasons)})
            total = 0
            max_tensor = 0
            for shape in case.get("input_shape") or []:
                if isinstance(shape, list):
                    elems = product(shape)
                    total += elems
                    max_tensor = max(max_tensor, elems)
            largest_cases.append((max_tensor, total, op_dir.name, case.get("case_id"), case.get("input_shape")))

    duplicate_signature_groups = [names for names in cross_signatures.values() if len(names) > 1]
    largest_cases = sorted(largest_cases, reverse=True)[:20]
    digest = hashlib.sha256(json.dumps(sorted(valid), ensure_ascii=False).encode()).hexdigest()[:16]
    total_valid = max(1, len(valid))
    dominant_symbol_count = symbols.most_common(1)[0][1] if symbols else 0
    dominant_category_count = categories.most_common(1)[0][1] if categories else 0
    lora_serving_count = categories.get("LoraServing", 0)
    lora_and_state_count = lora_serving_count + categories.get("StateSpaceGdn", 0)
    report = {
        "root": str(root),
        "task_dir_digest": digest,
        "top_level_dirs": len(dirs),
        "valid_task_dirs": len(valid),
        "missing_required_dirs": len(missing),
        "missing_examples": missing[:20],
        "bank_exists": (root / "cann_extreme_training_bank").exists(),
        "materialized_markers": sum(1 for _ in root.glob("*/.materialized_from_level0_bank")),
        "case_count_distribution": sorted(case_count_dist.items()),
        "unique_case_key_distribution": sorted(unique_key_dist.items()),
        "unique_case_key_ignore_first_dim_distribution": sorted(unique_ignore_first_dist.items()),
        "duplicate_case_dirs": len(duplicate_case_dirs),
        "duplicate_case_examples": duplicate_case_dirs[:20],
        "weak_case_dirs_ignore_first_dim_le_3": len(weak_case_dirs),
        "weak_case_examples": weak_case_dirs[:20],
        "segment_value_mismatch_dirs": len(segment_value_mismatch_dirs),
        "segment_value_mismatch_examples": segment_value_mismatch_dirs[:20],
        "category_distribution": categories.most_common(),
        "source_symbol_distribution": symbols.most_common(),
        "dominant_source_symbol_share": round(dominant_symbol_count / total_valid, 4),
        "dominant_category_share": round(dominant_category_count / total_valid, 4),
        "lora_serving_share": round(lora_serving_count / total_valid, 4),
        "lora_plus_state_space_share": round(lora_and_state_count / total_valid, 4),
        "generic_symbol_dirs": len(generic_symbols),
        "generic_symbol_examples": generic_symbols[:20],
        "reserved_source_symbol_dirs": len(reserved_symbol_dirs),
        "reserved_source_symbol_examples": reserved_symbol_dirs[:20],
        "reserved_source_symbols": sorted(RESERVED_SEMANTIC_REVIEW_SYMBOLS),
        "reference_unready_dirs": len(reference_unready_dirs),
        "reference_unready_examples": reference_unready_dirs[:20],
        "extra_task_entry_dirs": len(extra_task_entries),
        "extra_task_entry_examples": extra_task_entries[:20],
        "unhandled_attr_dirs": len(unhandled_attr_dirs),
        "unhandled_attr_examples": unhandled_attr_dirs[:20],
        "entrypoint_import_failures": len(entrypoint_import_failures),
        "entrypoint_import_examples": entrypoint_import_failures[:20],
        "entrypoint_name_mismatches": len(entrypoint_name_mismatches),
        "entrypoint_name_mismatch_examples": entrypoint_name_mismatches[:20],
        "materialized_metadata_failures": len(materialized_metadata_failures),
        "materialized_metadata_failure_examples": materialized_metadata_failures[:20],
        "proto_attr_type_mismatch_dirs": len(proto_attr_type_mismatch_dirs),
        "proto_attr_type_mismatch_examples": proto_attr_type_mismatch_dirs[:20],
        "duplicate_signature_groups": len(duplicate_signature_groups),
        "largest_duplicate_signature_group": max((len(x) for x in duplicate_signature_groups), default=0),
        "materialized_wrapper_lines": {
            "count": len(wrapper_line_counts),
            "min": min(wrapper_line_counts) if wrapper_line_counts else 0,
            "max": max(wrapper_line_counts) if wrapper_line_counts else 0,
            "avg": round(sum(wrapper_line_counts) / len(wrapper_line_counts), 2) if wrapper_line_counts else 0,
        },
        "largest_cases": [
            {
                "max_tensor_elems": max_tensor,
                "total_input_elems": total,
                "dir": name,
                "case_id": case_id,
                "input_shape": shape,
            }
            for max_tensor, total, name, case_id, shape in largest_cases
        ],
    }

    text = json.dumps(report, ensure_ascii=False, indent=2)
    print(text)
    if args.json_out:
        Path(args.json_out).write_text(text + "\n", encoding="utf-8")

    if args.strict:
        failures = []
        if report["missing_required_dirs"]:
            failures.append("missing required task files")
        if report["bank_exists"]:
            failures.append("bank dir still exists")
        if report["materialized_markers"]:
            failures.append("materialized markers still exist")
        if report["duplicate_case_dirs"]:
            failures.append("duplicate case keys inside task dirs")
        if report["generic_symbol_dirs"]:
            failures.append("unknown SOURCE_SYMBOL fallback dirs")
        if report["reserved_source_symbol_dirs"]:
            failures.append("reserved semantic-review SOURCE_SYMBOL dirs present")
        if report["reference_unready_dirs"]:
            failures.append("materialized dirs without independent reference tier")
        if report["extra_task_entry_dirs"]:
            failures.append("task dirs contain files outside the five-file layout")
        if report["unhandled_attr_dirs"]:
            failures.append("materialized cases contain attrs not handled by their reference")
        if report["entrypoint_import_failures"]:
            failures.append("golden.py entrypoints fail to import")
        if report["entrypoint_name_mismatches"]:
            failures.append("golden.py missing directory-named entrypoint")
        if report["materialized_metadata_failures"]:
            failures.append("materialized wrappers missing runtime metadata")
        if report["proto_attr_type_mismatch_dirs"]:
            failures.append("proto attr types do not match case attr semantics")
        if report["segment_value_mismatch_dirs"]:
            failures.append("LoRA SGMV segment controls do not cover x tokens")
        if failures:
            raise SystemExit("quality audit failed: " + "; ".join(failures))


if __name__ == "__main__":
    main()
