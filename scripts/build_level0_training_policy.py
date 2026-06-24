#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Build training-use policy records for Level0 authoring data.

The policy is intentionally separate from the benchmark task layout. It turns
expert review guidance into machine-readable hints for downstream training:
file weights, source/category caps, risk-preserving fields, canonical names,
and deterministic train/eval split hints.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import yaml


FILE_WEIGHTS = {
    "desc.md": 0.8,
    "proto.yaml": 1.0,
    "cases.yaml": 1.2,
    "cases.csv": 1.0,
    "golden.py:materialized_wrapper": 0.4,
    "golden.py:legacy_local_reference": 1.5,
    "manifest:risk_fields": 1.0,
}

CANONICAL_ID_STRATEGY = "stable_sha256_permutation_no_raw_shape_name"
REVIEWED_SOURCE_SYMBOLS = (
    "bgmv_expand",
    "bsa_sparse_attention_v3",
    "causal_conv1d_fn",
    "eplb_greedy",
    "indexer_compress_epilog_v2",
    "kv_compress_epilog",
    "legacy",
    "npu_hamming_dist_top_k",
    "npu_ngram_spec_decode",
    "npu_rms_norm_dynamic_quant",
    "sgmv_expand",
    "sgmv_shrink",
)
DEFAULT_CROSS_SOURCE_HOLDOUT = {"causal_conv1d_fn", "kv_compress_epilog"}
SOURCE_SHARE_CAP = 0.10
CATEGORY_SHARE_CAP = 0.18
LORA_SERVING_SHARE_CAP = 0.18
LEGACY_WEIGHT = 1.8
MIN_SAMPLE_WEIGHT = 0.05


def stable_unit(text: str) -> float:
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
    return int(digest[:12], 16) / float(16**12)


def canonical_task_ids(manifest: list[dict[str, Any]]) -> dict[str, str]:
    """Assign stable canonical IDs without preserving manifest/source order."""

    ordered = sorted(
        manifest,
        key=lambda record: (
            hashlib.sha256(f"canonical::{record['task']}".encode("utf-8")).hexdigest(),
            record["task"],
        ),
    )
    return {record["task"]: f"task_{idx:06d}" for idx, record in enumerate(ordered, 1)}


def load_manifest(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def load_cases(task_dir: Path) -> list[dict[str, Any]]:
    payload = yaml.safe_load((task_dir / "cases.yaml").read_text(encoding="utf-8")) or {}
    return list(payload.get("cases", payload if isinstance(payload, list) else []))


def case_signature(case: dict[str, Any]) -> str:
    def norm_shape(shape: Any) -> Any:
        if isinstance(shape, list) and shape:
            out = list(shape)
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
        sort_keys=True,
        default=str,
    )


def source_family(symbol: str, category: str) -> str:
    if symbol in {"bgmv_expand", "sgmv_expand", "sgmv_shrink"}:
        return "lora_serving"
    if symbol == "legacy":
        return "legacy_reference"
    return category or symbol


def file_weights_for(record: dict[str, Any]) -> dict[str, float]:
    weights = {
        "desc.md": FILE_WEIGHTS["desc.md"],
        "proto.yaml": FILE_WEIGHTS["proto.yaml"],
        "cases.yaml": FILE_WEIGHTS["cases.yaml"],
        "cases.csv": FILE_WEIGHTS["cases.csv"],
        "manifest:risk_fields": FILE_WEIGHTS["manifest:risk_fields"],
    }
    if record.get("source_symbol") == "legacy":
        weights["golden.py"] = FILE_WEIGHTS["golden.py:legacy_local_reference"]
    else:
        weights["golden.py"] = FILE_WEIGHTS["golden.py:materialized_wrapper"]
    return weights


def default_mainset_candidate(record: dict[str, Any]) -> bool:
    return (
        bool(record.get("training_ready"))
        and record.get("source_symbol") in REVIEWED_SOURCE_SYMBOLS
        and record.get("task_split") == "train"
    )


def task_split_for(record: dict[str, Any], holdout_sources: set[str]) -> str:
    symbol = str(record["source_symbol"])
    task = str(record["task"])
    if symbol in holdout_sources:
        return "eval_cross_source"
    if stable_unit(f"intra::{symbol}::{task}") < 0.10:
        return "eval_intra_source"
    return "train"


def cap_sample_weights(manifest: list[dict[str, Any]]) -> dict[str, float]:
    weights = {
        record["task"]: (LEGACY_WEIGHT if record["source_symbol"] == "legacy" else 1.0)
        for record in manifest
    }
    capped_records = [record for record in manifest if default_mainset_candidate(record)]
    by_source: defaultdict[str, list[str]] = defaultdict(list)
    by_category: defaultdict[str, list[str]] = defaultdict(list)
    for record in capped_records:
        task = record["task"]
        by_source[record["source_symbol"]].append(task)
        by_category[record["category"]].append(task)

    for _ in range(200):
        changed = False
        total = max(1e-12, sum(weights[record["task"]] for record in capped_records))
        for symbol, tasks in by_source.items():
            if symbol == "legacy":
                continue
            subtotal = sum(weights[task] for task in tasks)
            share = subtotal / total
            if share > SOURCE_SHARE_CAP:
                factor = (SOURCE_SHARE_CAP / share) * 0.999
                for task in tasks:
                    weights[task] = max(MIN_SAMPLE_WEIGHT, weights[task] * factor)
                changed = True

        total = max(1e-12, sum(weights[record["task"]] for record in capped_records))
        for category, tasks in by_category.items():
            cap = LORA_SERVING_SHARE_CAP if category == "LoraServing" else CATEGORY_SHARE_CAP
            subtotal = sum(weights[task] for task in tasks)
            share = subtotal / total
            if share > cap:
                factor = (cap / share) * 0.999
                for task in tasks:
                    weights[task] = max(MIN_SAMPLE_WEIGHT, weights[task] * factor)
                changed = True

        if not changed:
            break
    return {task: math.floor(weight * 1_000_000) / 1_000_000 for task, weight in weights.items()}


def weighted_shares(manifest: list[dict[str, Any]], weights: dict[str, float], key: str) -> dict[str, float]:
    totals: defaultdict[str, float] = defaultdict(float)
    total = max(1e-12, sum(weights[record["task"]] for record in manifest))
    for record in manifest:
        totals[str(record[key])] += weights[record["task"]]
    return {name: value / total for name, value in totals.items()}


def split_cases(cases: list[dict[str, Any]], task: str) -> dict[str, Any]:
    counts = Counter()
    eval_case_ids: list[int] = []
    for case in cases:
        case_id = int(case.get("case_id", len(counts) + 1))
        key = case_signature(case)
        is_eval = stable_unit(f"shape::{key}") < 0.10
        split = "eval_shape_signature" if is_eval else "train"
        counts[split] += 1
        if is_eval:
            eval_case_ids.append(case_id)
    if not eval_case_ids and cases:
        # Force at least one case-level holdout per task without changing the
        # signature-based split order.
        chosen = min(cases, key=lambda c: stable_unit(f"fallback::{task}::{c.get('case_id')}"))
        eval_case_ids = [int(chosen.get("case_id", 1))]
        counts["train"] = max(0, counts["train"] - 1)
        counts["eval_shape_signature"] += 1
    return {"case_split_counts": dict(counts), "eval_case_ids": sorted(eval_case_ids)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", default="docs/level0_training_manifest.jsonl")
    parser.add_argument("--root", default="tasks/level0")
    parser.add_argument("--jsonl-out", default="docs/level0_training_policy.jsonl")
    parser.add_argument("--summary-out", default="docs/level0_training_policy_summary.md")
    parser.add_argument(
        "--cross-source-holdout",
        default=",".join(sorted(DEFAULT_CROSS_SOURCE_HOLDOUT)),
        help="comma-separated source symbols reserved for OOD evaluation",
    )
    args = parser.parse_args()

    manifest = load_manifest(Path(args.manifest))
    root = Path(args.root)
    source_counts = Counter(record["source_symbol"] for record in manifest)
    category_counts = Counter(record["category"] for record in manifest)
    total = max(1, len(manifest))
    holdout_sources = {item.strip() for item in args.cross_source_holdout.split(",") if item.strip()}
    task_splits = {record["task"]: task_split_for(record, holdout_sources) for record in manifest}
    manifest_with_splits = [dict(record, task_split=task_splits[record["task"]]) for record in manifest]
    sample_weights = cap_sample_weights(manifest_with_splits)
    default_mainset_records = [record for record in manifest_with_splits if default_mainset_candidate(record)]
    effective_source_shares = weighted_shares(default_mainset_records, sample_weights, "source_symbol")
    effective_category_shares = weighted_shares(default_mainset_records, sample_weights, "category")
    canonical_ids = canonical_task_ids(manifest)

    records: list[dict[str, Any]] = []
    warnings = Counter()
    split_counts = Counter()
    source_split_counts: defaultdict[str, Counter[str]] = defaultdict(Counter)
    weight_buckets = Counter()

    for record in manifest:
        task = record["task"]
        symbol = record["source_symbol"]
        category = record["category"]
        tier = record["tier"]
        task_dir = root / task
        cases = load_cases(task_dir)

        source_share = source_counts[symbol] / total
        category_share = category_counts[category] / total
        category_cap = LORA_SERVING_SHARE_CAP if category == "LoraServing" else CATEGORY_SHARE_CAP
        lora_share = category_share if category == "LoraServing" else 0.0
        effective_source_share = effective_source_shares.get(symbol, 0.0)
        effective_category_share = effective_category_shares.get(category, 0.0)
        effective_lora_share = effective_category_shares.get("LoraServing", 0.0)
        sample_weight = sample_weights[task]
        reviewed_source = symbol in REVIEWED_SOURCE_SYMBOLS

        task_split = task_splits[task]

        case_split = split_cases(cases, task)
        split_counts[task_split] += 1
        source_split_counts[symbol][task_split] += 1
        weight_buckets[str(sample_weight)] += 1
        include_by_default = bool(record.get("training_ready")) and reviewed_source and task_split == "train"

        use_profile = "main_training"
        if tier != "training_ready":
            use_profile = "legacy_reference_upweighted" if symbol == "legacy" else "review_only"
        elif record.get("hardware_aligned") is False:
            use_profile = "cpu_reference_training"

        warnings_for_task = []
        if category == "LoraServing":
            warnings_for_task.append("cap_lora_serving_share")
        elif effective_category_share > category_cap * 0.99:
            warnings_for_task.append("cap_category_share")
        if source_share > SOURCE_SHARE_CAP:
            warnings_for_task.append("cap_source_symbol_share")
        if symbol != "legacy" and effective_source_share > SOURCE_SHARE_CAP + 1e-5:
            warnings_for_task.append("source_symbol_cap_still_exceeded")
        if category == "LoraServing" and effective_lora_share > LORA_SERVING_SHARE_CAP + 1e-5:
            warnings_for_task.append("lora_serving_cap_still_exceeded")
        if not record.get("hardware_aligned"):
            warnings_for_task.append("preserve_hardware_aligned_false")
        if "wrapper" in use_profile or symbol != "legacy":
            warnings_for_task.append("downweight_materialized_golden_wrapper")
        for warning in warnings_for_task:
            warnings[warning] += 1

        records.append(
            {
                "canonical_task_id": canonical_ids[task],
                "canonical_id_strategy": CANONICAL_ID_STRATEGY,
                "task": task,
                "tier": tier,
                "training_ready": bool(record.get("training_ready")),
                "use_profile": use_profile,
                "source_symbol": symbol,
                "reviewed_source_symbol": reviewed_source,
                "source_family": source_family(symbol, category),
                "category": category,
                "default_training_filter": {
                    "include_by_default": include_by_default,
                    "training_ready": bool(record.get("training_ready")),
                    "reviewed_source_symbol": reviewed_source,
                    "task_split": task_split,
                    "default_train_split_required": "train",
                    "strict_audit_required": True,
                    "full_verifier_required": True,
                    "hardware_aligned": record.get("hardware_aligned"),
                },
                "task_split": task_split,
                "sample_weight": sample_weight,
                "share_controls": {
                    "raw_source_share": round(source_share, 6),
                    "effective_source_share": round(effective_source_share, 6),
                    "source_share_cap": SOURCE_SHARE_CAP,
                    "raw_category_share": round(category_share, 6),
                    "effective_category_share": round(effective_category_share, 6),
                    "category_share_cap": category_cap,
                    "raw_lora_serving_share": round(lora_share, 6) if category == "LoraServing" else None,
                    "effective_lora_serving_share": round(effective_lora_share, 6) if category == "LoraServing" else None,
                    "lora_serving_share_cap": LORA_SERVING_SHARE_CAP if category == "LoraServing" else None,
                },
                "file_weights": file_weights_for(record),
                "case_count": len(cases),
                **case_split,
                "risk_fields": {
                    "reference_scope": record.get("reference_scope"),
                    "hardware_aligned": record.get("hardware_aligned"),
                    "semantic_risk": record.get("semantic_risk"),
                    "upstream_anchors": record.get("upstream_anchors", []),
                    "upstream_anchor_refs": record.get("upstream_anchor_refs", []),
                },
                "training_notes": warnings_for_task,
            }
        )

    jsonl_out = Path(args.jsonl_out)
    jsonl_out.parent.mkdir(parents=True, exist_ok=True)
    jsonl_out.write_text(
        "\n".join(json.dumps(record, ensure_ascii=False, sort_keys=True) for record in records) + "\n",
        encoding="utf-8",
    )

    default_training_mainset_count = sum(
        1
        for record in records
        if bool((record.get("default_training_filter") or {}).get("include_by_default"))
    )

    summary = [
        "# Level0 Training Policy Summary",
        "",
        "This policy converts expert review guidance into training-time filters, weights, and split hints.",
        "",
        "## Counts",
        "",
        f"- records: {len(records)}",
        f"- default training mainset records: {default_training_mainset_count}",
        f"- source share cap: {SOURCE_SHARE_CAP:.2f}",
        f"- general category share cap: {CATEGORY_SHARE_CAP:.2f}",
        f"- LoRA serving share cap: {LORA_SERVING_SHARE_CAP:.2f}",
        f"- cross-source holdout: {', '.join(sorted(holdout_sources)) or 'none'}",
        f"- canonical id strategy: `{CANONICAL_ID_STRATEGY}`",
        f"- reviewed source symbols: {len(REVIEWED_SOURCE_SYMBOLS)}",
        "",
        "## Task Split Counts",
        "",
        "| split | count |",
        "|---|---:|",
    ]
    for split, count in split_counts.most_common():
        summary.append(f"| `{split}` | {count} |")
    summary.extend(["", "## Reviewed Source Allowlist", "", "| source_symbol |", "|---|"])
    for symbol in REVIEWED_SOURCE_SYMBOLS:
        summary.append(f"| `{symbol}` |")
    summary.extend(
        [
            "",
            "## Source Split Counts",
            "",
            "| source_symbol | train | eval_intra_source | eval_cross_source | intra_share |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for symbol, count in source_counts.most_common():
        counts = source_split_counts[symbol]
        train = counts.get("train", 0)
        intra = counts.get("eval_intra_source", 0)
        cross = counts.get("eval_cross_source", 0)
        intra_share = intra / max(1, count)
        summary.append(f"| `{symbol}` | {train} | {intra} | {cross} | {intra_share:.4f} |")
    summary.extend(["", "## Sample Weight Distribution", "", "| weight | count |", "|---:|---:|"])
    for weight, count in sorted(weight_buckets.items(), key=lambda item: float(item[0])):
        summary.append(f"| {weight} | {count} |")
    summary.extend(["", "## Default Mainset Weighted Source Shares", "", "| source_symbol | raw_share | weighted_share | cap |", "|---|---:|---:|---:|"])
    for symbol, count in source_counts.most_common():
        cap = SOURCE_SHARE_CAP if symbol != "legacy" else LEGACY_WEIGHT
        summary.append(
            f"| `{symbol}` | {count / total:.4f} | {effective_source_shares.get(symbol, 0.0):.4f} | {cap:.2f} |"
        )
    summary.extend(
        [
            "",
            "Legacy is intentionally excluded from the non-legacy source share cap. Its larger effective share reflects the configured local-golden upsampling weight, not a source-cap failure.",
        ]
    )
    summary.extend(["", "## Default Mainset Weighted Category Shares", "", "| category | raw_share | weighted_share | cap |", "|---|---:|---:|---:|"])
    for category, count in category_counts.most_common():
        cap = LORA_SERVING_SHARE_CAP if category == "LoraServing" else CATEGORY_SHARE_CAP
        summary.append(
            f"| `{category}` | {count / total:.4f} | {effective_category_shares.get(category, 0.0):.4f} | {cap:.2f} |"
        )
    summary.extend(["", "## Training Notes", "", "| note | count |", "|---|---:|"])
    for note, count in warnings.most_common():
        summary.append(f"| `{note}` | {count} |")
    summary.extend(
        [
            "",
            "## Recommended Use",
            "",
            "- Use `default_training_filter.include_by_default=true` records for the default training mainset.",
            "- Require `reviewed_source_symbol=true` and `task_split=train` for default training mainset inclusion.",
            "- Preserve `risk_fields` in prompts or metadata.",
            "- Require `risk_fields.upstream_anchor_refs` for non-legacy records so source traceability includes repo URL, commit, and path.",
            "- Use `canonical_task_id` for evaluations that should not rely on long semantic task names.",
            "- Do not sort canonical evaluation prompts by raw task name or manifest order; the canonical IDs are a stable hash permutation to avoid source-family runs.",
            "- Use `task_split=eval_cross_source` for OOD source-family evaluation.",
            "- Downweight materialized `golden.py` wrappers and upweight legacy local references.",
            "- Keep `reference_scope=local_legacy_golden` visible for legacy records; they are independent local references, not the same evidence type as materialized `cpu_reference` wrappers.",
        ]
    )
    Path(args.summary_out).write_text("\n".join(summary) + "\n", encoding="utf-8")

    print(
        json.dumps(
            {
                "records": len(records),
                "jsonl": str(jsonl_out),
                "summary": args.summary_out,
                "split_counts": dict(split_counts),
                "source_split_counts": {source: dict(counts) for source, counts in sorted(source_split_counts.items())},
                "weight_buckets": dict(weight_buckets),
                "max_effective_source_share": round(max((share for symbol, share in effective_source_shares.items() if symbol != "legacy"), default=0.0), 6),
                "max_effective_category_share": round(max(effective_category_shares.values(), default=0.0), 6),
                "effective_lora_serving_share": round(effective_category_shares.get("LoraServing", 0.0), 6),
            },
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
