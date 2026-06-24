#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Build a conservative training manifest for the default Level0 task set.

The default tasks/level0 tree keeps only legacy references and materialized
tasks that have an explicit training-ready reference tier. This manifest is not
a replacement task structure; it records the approved task dirs and the source
symbol distribution used by downstream training filters.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import yaml


SOURCE_RE = re.compile(r'SOURCE_SYMBOL = "([^"]+)"')
CANONICAL_ID_STRATEGY = "stable_sha256_permutation_no_raw_shape_name"
TRAINING_READY = {
    "bsa_sparse_attention_v3",
    "bgmv_expand",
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
RESERVED_SEMANTIC_REVIEW = {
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
VERIFIER_COVERED = TRAINING_READY | RESERVED_SEMANTIC_REVIEW
REFERENCE_SEMANTICS = {
    "bgmv_expand": {
        "reference_scope": "cpu_reference",
        "hardware_aligned": False,
        "semantic_risk": "LoRA B projection is checked against CPU math, not AscendC accumulation order.",
        "upstream_anchors": ["vllm_ascend/lora/lora_ops.py", "csrc/torch_binding.cpp", "csrc/torch_binding_meta.cpp"],
    },
    "sgmv_expand": {
        "reference_scope": "cpu_reference",
        "hardware_aligned": False,
        "semantic_risk": "Segmented LoRA B projection is checked against CPU math, not stream scheduling or hardware accumulation order.",
        "upstream_anchors": ["vllm_ascend/lora/lora_ops.py", "csrc/torch_binding.cpp", "csrc/torch_binding_meta.cpp"],
    },
    "sgmv_shrink": {
        "reference_scope": "cpu_reference",
        "hardware_aligned": False,
        "semantic_risk": "Segmented LoRA A projection is checked against CPU math; generated adapter policies are benchmark stress controls.",
        "upstream_anchors": ["vllm_ascend/lora/lora_ops.py", "csrc/torch_binding.cpp"],
    },
    "npu_rms_norm_dynamic_quant": {
        "reference_scope": "cpu_reference",
        "hardware_aligned": False,
        "semantic_risk": "RMSNorm dynamic quant uses PyTorch round/clamp; exact NPU int8 rounding is not proven.",
        "upstream_anchors": ["csrc/torch_binding.cpp", "csrc/torch_binding_meta.cpp"],
    },
    "npu_hamming_dist_top_k": {
        "reference_scope": "cpu_reference",
        "hardware_aligned": False,
        "semantic_risk": "Hamming top-k CPU tie-breaking and sparse-attention side effects are not proven against hardware.",
        "upstream_anchors": [
            "vllm_ascend/attention/kvcomp_attn/attention_utils.py",
            "csrc/torch_binding.cpp",
            "csrc/torch_binding_meta.cpp",
        ],
    },
    "causal_conv1d_fn": {
        "reference_scope": "cpu_reference",
        "hardware_aligned": False,
        "semantic_risk": "Causal conv covers activation and cache slots, but varlen query_start_loc/has_initial_state semantics are approximated.",
        "upstream_anchors": ["vllm_ascend/_310p/ops/causal_conv1d.py", "csrc/torch_binding.cpp"],
    },
    "indexer_compress_epilog_v2": {
        "reference_scope": "cpu_reference",
        "hardware_aligned": False,
        "semantic_risk": "Fused fp8 scale-cache behavior is approximated by CPU scatter and quant/dequant.",
        "upstream_anchors": ["vllm_ascend/device/device_op.py", "csrc/torch_binding.cpp", "csrc/torch_binding_meta.cpp"],
    },
    "kv_compress_epilog": {
        "reference_scope": "cpu_reference",
        "hardware_aligned": False,
        "semantic_risk": "Compressed KV cache packing and hardware rounding are approximated by CPU scatter and quant/dequant.",
        "upstream_anchors": ["vllm_ascend/device/device_op.py", "csrc/torch_binding.cpp", "csrc/torch_binding_meta.cpp"],
    },
    "npu_ngram_spec_decode": {
        "reference_scope": "cpu_reference",
        "hardware_aligned": False,
        "semantic_risk": "Speculative ngram draft generation is modeled with CPU token mutation and wraparound; sampler integration is not hardware-proven.",
        "upstream_anchors": ["csrc/torch_binding.cpp", "csrc/torch_binding_meta.cpp"],
    },
    "eplb_greedy": {
        "reference_scope": "cpu_reference",
        "hardware_aligned": False,
        "semantic_risk": "Greedy EPLB placement is modeled by CPU load ordering; distributed placement side effects are not hardware-proven.",
        "upstream_anchors": [
            "MindIE-SD/mindiesd/eplb/greedy_algorithm.py",
            "vllm-ascend/csrc/torch_binding.cpp",
            "vllm-ascend/csrc/torch_binding_meta.cpp",
        ],
    },
    "bsa_sparse_attention_v3": {
        "reference_scope": "cpu_reference",
        "hardware_aligned": False,
        "semantic_risk": "Generated block masks are applied to CPU attention scores; RFv3 fused-kernel side effects and layout-1 behavior are not hardware-proven.",
        "upstream_anchors": [
            "MindIE-SD/mindiesd/layers/flash_attn/sparse_flash_attn_rf_v3.py",
            "vllm-ascend/csrc/torch_binding.cpp",
            "vllm-ascend/csrc/torch_binding_meta.cpp",
        ],
    },
    "legacy": {
        "reference_scope": "local_legacy_golden",
        "hardware_aligned": False,
        "semantic_risk": "Original local golden reference; no current Ascend hardware run is recorded in this manifest.",
        "upstream_anchors": [],
    },
}
UPSTREAM_SOURCE_REFS = {
    "vllm-ascend": {
        "repo": "vllm-ascend",
        "url": "https://github.com/vllm-project/vllm-ascend.git",
        "commit": "a63d03fc42aa87f0466c74966e62726b2dd4d800",
    },
    "MindIE-SD": {
        "repo": "MindIE-SD",
        "url": "https://github.com/Ascend/MindIE-SD.git",
        "commit": "3c29c510eeb406e4e66ec5a58e60d94a63d3ae42",
    },
}


def case_signature(case: dict[str, Any]) -> str:
    def norm_shape(shape: Any) -> Any:
        if isinstance(shape, list) and shape:
            out = list(shape)
            out[0] = "*"
            return out
        return shape

    return json.dumps(
        {
            "shape": [norm_shape(s) for s in case.get("input_shape") or []],
            "dtype": case.get("dtype"),
            "attrs": case.get("attrs", {}),
            "input_values": case.get("input_values"),
        },
        sort_keys=True,
        default=str,
    )


def load_cases(op_dir: Path) -> list[dict[str, Any]]:
    payload = yaml.safe_load((op_dir / "cases.yaml").read_text(encoding="utf-8")) or {}
    return list(payload.get("cases", []))


def source_symbol(op_dir: Path) -> str:
    text = (op_dir / "golden.py").read_text(encoding="utf-8", errors="ignore")
    match = SOURCE_RE.search(text)
    return match.group(1) if match else "legacy"


def category(op_dir: Path) -> str:
    proto = yaml.safe_load((op_dir / "proto.yaml").read_text(encoding="utf-8")) or {}
    return ((proto.get("operator") or {}).get("category") or "UNKNOWN")


def canonical_task_ids(records: list[dict[str, Any]]) -> dict[str, str]:
    ordered = sorted(
        records,
        key=lambda record: (
            hashlib.sha256(f"canonical::{record['task']}".encode("utf-8")).hexdigest(),
            record["task"],
        ),
    )
    return {record["task"]: f"task_{idx:06d}" for idx, record in enumerate(ordered, 1)}


def source_family(symbol: str, category_name: str) -> str:
    if symbol in {"bgmv_expand", "sgmv_expand", "sgmv_shrink"}:
        return "lora_serving"
    if symbol == "legacy":
        return "legacy_reference"
    return category_name or symbol


def tier_for(symbol: str) -> str:
    if symbol == "legacy":
        return "legacy_reference"
    if symbol in TRAINING_READY:
        return "training_ready"
    if symbol in VERIFIER_COVERED:
        return "semantic_review"
    return "unknown_symbol"


def upstream_anchor_ref(anchor: str) -> dict[str, str]:
    if anchor.startswith("MindIE-SD/"):
        source = UPSTREAM_SOURCE_REFS["MindIE-SD"]
        path = anchor.removeprefix("MindIE-SD/")
    else:
        source = UPSTREAM_SOURCE_REFS["vllm-ascend"]
        path = anchor.removeprefix("vllm-ascend/")
    return {**source, "path": path, "anchor": anchor}


def upstream_anchor_refs(anchors: list[str]) -> list[dict[str, str]]:
    return [upstream_anchor_ref(anchor) for anchor in anchors]


def reference_semantics(symbol: str) -> dict[str, Any]:
    record = dict(REFERENCE_SEMANTICS.get(symbol, {
        "reference_scope": "unreviewed",
        "hardware_aligned": False,
        "semantic_risk": "No semantic reference review is recorded for this source symbol.",
        "upstream_anchors": [],
    }))
    record["upstream_anchor_refs"] = upstream_anchor_refs(list(record.get("upstream_anchors", [])))
    return record


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="tasks/level0")
    parser.add_argument("--jsonl-out", default="docs/level0_training_manifest.jsonl")
    parser.add_argument("--summary-out", default="docs/level0_training_manifest_summary.md")
    args = parser.parse_args()

    root = Path(args.root)
    records = []
    signature_seen: defaultdict[str, list[str]] = defaultdict(list)
    for op_dir in sorted(p for p in root.iterdir() if p.is_dir() and p.name != "__pycache__"):
        if not (op_dir / "golden.py").exists() or not (op_dir / "cases.yaml").exists():
            continue
        symbol = source_symbol(op_dir)
        cases = load_cases(op_dir)
        signatures = sorted({case_signature(case) for case in cases})
        for sig in signatures:
            signature_seen[f"{symbol}:{sig}"].append(op_dir.name)
        records.append(
            {
                "task": op_dir.name,
                "category": category(op_dir),
                "source_symbol": symbol,
                "tier": tier_for(symbol),
                "verifier_reference": symbol == "legacy" or symbol in VERIFIER_COVERED,
                "training_ready": symbol == "legacy" or symbol in TRAINING_READY,
                **reference_semantics(symbol),
                "case_count": len(cases),
                "unique_case_signatures_ignore_first_dim": len(signatures),
            }
        )

    duplicate_tasks = set()
    for names in signature_seen.values():
        if len(names) > 1:
            duplicate_tasks.update(names[1:])
    for record in records:
        if record["task"] in duplicate_tasks and record["tier"] != "legacy_reference":
            record["duplicate_signature"] = True
        else:
            record["duplicate_signature"] = False
    canonical_ids = canonical_task_ids(records)
    for record in records:
        record["canonical_task_id"] = canonical_ids[record["task"]]
        record["canonical_id_strategy"] = CANONICAL_ID_STRATEGY
        record["source_family"] = source_family(record["source_symbol"], record["category"])

    with Path(args.jsonl_out).open("w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")

    by_tier = Counter(r["tier"] for r in records)
    by_symbol = Counter(r["source_symbol"] for r in records)
    by_family = Counter(r["source_family"] for r in records)
    summary = [
        "# Level0 Training Manifest Summary",
        "",
        "This manifest is a conservative filter over `tasks/level0`; it does not replace the benchmark task layout.",
        "",
        f"Canonical task IDs use `{CANONICAL_ID_STRATEGY}` so manifest-only consumers can avoid raw shape-bearing task names.",
        "",
        "## Tier Counts",
        "",
        "| tier | count |",
        "|---|---:|",
    ]
    for tier, count in by_tier.most_common():
        summary.append(f"| {tier} | {count} |")
    summary += [
        "",
        "## Source Symbol Counts",
        "",
        "| source_symbol | count |",
        "|---|---:|",
    ]
    for symbol, count in by_symbol.most_common():
        summary.append(f"| {symbol} | {count} |")
    summary += [
        "",
        "## Source Family Counts",
        "",
        "| source_family | count |",
        "|---|---:|",
    ]
    for family, count in by_family.most_common():
        summary.append(f"| {family} | {count} |")
    summary += [
        "",
        "## Default Training Source Allowlist",
        "",
        "| source_symbol | current_count |",
        "|---|---:|",
    ]
    for symbol in sorted(TRAINING_READY | {"legacy"}):
        summary.append(f"| {symbol} | {by_symbol.get(symbol, 0)} |")
    summary += [
        "",
        "## Reserved Semantic-Review Source Symbols",
        "",
        "These symbols are recognized as future candidates only. They must stay out of the default training set until a review promotes them into the training-ready allowlist.",
        "",
        "| source_symbol | current_count |",
        "|---|---:|",
    ]
    for symbol in sorted(RESERVED_SEMANTIC_REVIEW):
        summary.append(f"| {symbol} | {by_symbol.get(symbol, 0)} |")
    summary += [
        "",
        "## Pinned Upstream Source Refs",
        "",
        "| repo | url | commit |",
        "|---|---|---|",
    ]
    for source in UPSTREAM_SOURCE_REFS.values():
        summary.append(f"| `{source['repo']}` | `{source['url']}` | `{source['commit']}` |")
    summary += [
        "",
        "Every non-legacy record keeps both human-readable `upstream_anchors` and machine-checkable `upstream_anchor_refs` with repo, URL, commit, and path.",
        "",
        "## Guidance",
        "",
        "- Use only records with `training_ready=true` for training data by default.",
        "- Reserved semantic-review symbols must be promoted through source review before they can appear in the default `tasks/level0` training set.",
        "- Prefer `canonical_task_id` for training/evaluation views that should not expose raw shape-bearing task names.",
        "- Use `source_family` for source-family balancing and split checks before reading the heavier policy file.",
        "- `reference_scope` distinguishes CPU/local golden coverage from real Ascend hardware truth.",
        "- `hardware_aligned=false` means the record has not yet been proven against NPU execution.",
        "- Require `upstream_anchor_refs` for non-legacy materialized records; bare anchor paths alone are not enough for traceability.",
        "- Tasks requiring upstream-semantic review are pruned from the default `tasks/level0` training set until promoted.",
        "- Cross-directory duplicate signatures have been pruned from `tasks/level0`.",
    ]
    Path(args.summary_out).write_text("\n".join(summary) + "\n", encoding="utf-8")
    print({"records": len(records), "tier_counts": dict(by_tier), "jsonl": args.jsonl_out, "summary": args.summary_out})


if __name__ == "__main__":
    main()
