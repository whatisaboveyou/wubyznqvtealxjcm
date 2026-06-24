#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Export Level0 task-review prompt records for downstream training.

The exported records are a training view, not a benchmark format.  They keep
the original CANN Bench five-file task content in the prompt while using
canonical task IDs by default to avoid raw directory-name leakage.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


SCHEMA_VERSION = "level0_review_prompt_v1"
REQUIRED_PROMPT_FILES = ("desc.md", "proto.yaml", "cases.yaml", "cases.csv", "golden.py")
RISK_FIELDS = ("reference_scope", "hardware_aligned", "semantic_risk", "upstream_anchors", "upstream_anchor_refs")
CAN_USE_FOR = (
    "Level0 task authoring SFT",
    "proto/cases/golden alignment training",
    "CPU reference reasoning",
    "test case generation",
    "dataset reviewer / risk classifier training",
    "CANN Bench spec understanding pretraining",
)
DO_NOT_USE_AS = (
    "standalone high-performance AscendC solution data",
    "hardware performance label data",
    "unweighted random SFT corpus",
)
REQUIRED_TRAINING_FILTERS = (
    "use manifest training_ready=true by default",
    "use task_split=train with default_training_filter.include_by_default=true for the default training mainset",
    "keep semantic_risk and hardware_aligned fields",
    "cap source_symbol share",
    "cap LoRA serving share",
    "upweight legacy local golden examples",
    "downweight materialized golden wrappers",
    "split by source family and shape signature",
    "exclude any task failing strict audit or full verifier",
)


SYSTEM_PROMPT = """You are a CANN Bench Level0 task reviewer.
Use only the provided task files and policy metadata.
Decide whether the task is suitable for CPU-reference task-authoring training.
Preserve risk boundaries; do not claim Ascend/NPU hardware equivalence unless hardware evidence is present."""


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def is_default_training_mainset(record: dict[str, Any]) -> bool:
    default_filter = record.get("default_training_filter") or {}
    return bool(default_filter.get("include_by_default")) and record.get("task_split") == "train"


def select_records(
    records: list[dict[str, Any]],
    *,
    include_splits: set[str],
    default_training_mainset: bool,
    sample_per_source: int,
    limit: int,
) -> list[dict[str, Any]]:
    filtered = [record for record in records if not include_splits or record.get("task_split") in include_splits]
    if default_training_mainset:
        filtered = [record for record in filtered if is_default_training_mainset(record)]
    filtered.sort(key=lambda record: record["canonical_task_id"])

    if sample_per_source > 0:
        by_source: defaultdict[str, list[dict[str, Any]]] = defaultdict(list)
        for record in filtered:
            bucket = by_source[str(record["source_symbol"])]
            if len(bucket) < sample_per_source:
                bucket.append(record)
        selected = [record for bucket in by_source.values() for record in bucket]
        selected.sort(key=lambda record: record["canonical_task_id"])
    else:
        selected = filtered

    if limit > 0:
        selected = selected[:limit]
    return selected


def file_payload(
    task_dir: Path,
    prompt_path_prefix: str,
    filename: str,
    file_weight: float,
    *,
    raw_task: str,
    canonical_task_id: str,
    name_view: str,
) -> dict[str, Any]:
    path = task_dir / filename
    original_text = path.read_text(encoding="utf-8")
    text = original_text
    transforms = []
    if name_view == "canonical" and raw_task in text:
        text = text.replace(raw_task, canonical_task_id)
        transforms.append("raw_task_name_replaced_with_canonical_task_id")
    return {
        "name": filename,
        "prompt_path": f"{prompt_path_prefix}/{filename}",
        "sha256": sha256_text(original_text),
        "prompt_content_sha256": sha256_text(text),
        "chars": len(text),
        "line_count": text.count("\n") + (1 if text and not text.endswith("\n") else 0),
        "file_weight": file_weight,
        "included_in_user_prompt": True,
        "content_transforms": transforms,
        "content": text,
    }


def render_user_prompt(record: dict[str, Any], files: list[dict[str, Any]], name_view: str) -> str:
    prompt_metadata = {
        "canonical_task_id": record["canonical_task_id"],
        "name_view": name_view,
        "tier": record["tier"],
        "training_ready": record["training_ready"],
        "source_symbol": record["source_symbol"],
        "reviewed_source_symbol": record["reviewed_source_symbol"],
        "source_family": record["source_family"],
        "category": record["category"],
        "default_training_filter": record["default_training_filter"],
        "task_split": record["task_split"],
        "case_count": record["case_count"],
        "sample_weight": record["sample_weight"],
        "file_weights": record["file_weights"],
        "risk_fields": record["risk_fields"],
        "training_notes": record.get("training_notes", []),
    }

    chunks = [
        "Review this CANN Bench Level0 task for training use.",
        "Return a compact JSON decision with verdict, risk_fields, weights, split hints, usage boundary, and next_review_notes.",
        "",
        "<prompt_metadata>",
        json.dumps(prompt_metadata, ensure_ascii=False, indent=2, sort_keys=True),
        "</prompt_metadata>",
    ]
    for file_info in files:
        chunks.extend(
            [
                "",
                f"<file path=\"{file_info['prompt_path']}\" weight=\"{file_info['file_weight']}\">",
                file_info["content"].rstrip("\n"),
                "</file>",
            ]
        )
    return "\n".join(chunks) + "\n"


def render_assistant_target(record: dict[str, Any]) -> str:
    target = {
        "verdict": "TRAINING_READY" if record.get("training_ready") else "REVIEW_ONLY",
        "training_usage_boundary": {
            "can_use_for": list(CAN_USE_FOR),
            "do_not_use_as": list(DO_NOT_USE_AS),
            "required_training_filters": list(REQUIRED_TRAINING_FILTERS),
        },
        "canonical_task_id": record["canonical_task_id"],
        "tier": record["tier"],
        "use_profile": record["use_profile"],
        "reviewed_source_symbol": record["reviewed_source_symbol"],
        "default_training_filter": record["default_training_filter"],
        "task_split": record["task_split"],
        "case_count": record["case_count"],
        "eval_case_ids": record["eval_case_ids"],
        "case_split_counts": record["case_split_counts"],
        "sample_weight": record["sample_weight"],
        "file_weights": record["file_weights"],
        "share_controls": record["share_controls"],
        "risk_fields": record["risk_fields"],
        "next_review_notes": record.get("training_notes", []),
    }
    return json.dumps(target, ensure_ascii=False, indent=2, sort_keys=True)


def prompt_path_prefix(record: dict[str, Any], name_view: str) -> str:
    if name_view == "raw":
        return f"tasks/level0/{record['task']}"
    return f"tasks/level0/{record['canonical_task_id']}"


def build_prompt_record(policy_record: dict[str, Any], root: Path, name_view: str) -> dict[str, Any]:
    task_dir = root / policy_record["task"]
    prefix = prompt_path_prefix(policy_record, name_view)
    file_weights = policy_record.get("file_weights") or {}
    files = [
        file_payload(
            task_dir,
            prefix,
            filename,
            float(file_weights.get(filename, 1.0)),
            raw_task=policy_record["task"],
            canonical_task_id=policy_record["canonical_task_id"],
            name_view=name_view,
        )
        for filename in REQUIRED_PROMPT_FILES
    ]
    user_prompt = render_user_prompt(policy_record, files, name_view)
    assistant_target = render_assistant_target(policy_record)
    prompt_file_manifest = [
        {
            key: file_info[key]
            for key in (
                "name",
                "prompt_path",
                "sha256",
                "prompt_content_sha256",
                "chars",
                "line_count",
                "file_weight",
                "included_in_user_prompt",
                "content_transforms",
            )
        }
        for file_info in files
    ]
    prompt_contains = {filename: True for filename in REQUIRED_PROMPT_FILES}

    return {
        "schema_version": SCHEMA_VERSION,
        "training_payload_fields": ["messages"],
        "provenance": {
            "raw_task": policy_record["task"],
            "raw_task_dir": f"tasks/level0/{policy_record['task']}",
        },
        "canonical_task_id": policy_record["canonical_task_id"],
        "prompt_name_view": name_view,
        "source_symbol": policy_record["source_symbol"],
        "reviewed_source_symbol": policy_record["reviewed_source_symbol"],
        "source_family": policy_record["source_family"],
        "category": policy_record["category"],
        "default_training_filter": policy_record["default_training_filter"],
        "task_split": policy_record["task_split"],
        "sample_weight": policy_record["sample_weight"],
        "risk_fields": policy_record["risk_fields"],
        "prompt_contains": prompt_contains,
        "prompt_file_manifest": prompt_file_manifest,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
            {"role": "assistant", "content": assistant_target},
        ],
        "prompt_sha256": sha256_text(SYSTEM_PROMPT + "\n" + user_prompt),
        "target_sha256": sha256_text(assistant_target),
    }


def write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "\n".join(json.dumps(record, ensure_ascii=False, sort_keys=True) for record in records) + "\n",
        encoding="utf-8",
    )


def write_summary(
    path: Path,
    *,
    output_path: Path,
    records: list[dict[str, Any]],
    selected_policy: list[dict[str, Any]],
    policy: list[dict[str, Any]],
    args: argparse.Namespace,
) -> None:
    source_counts = Counter(record["source_symbol"] for record in records)
    split_counts = Counter(record["task_split"] for record in records)
    default_include_records = [
        record
        for record in policy
        if bool((record.get("default_training_filter") or {}).get("include_by_default"))
    ]
    default_mainset_records = [record for record in policy if is_default_training_mainset(record)]
    selected_all_default_include = all(
        bool((record.get("default_training_filter") or {}).get("include_by_default"))
        for record in selected_policy
    )
    selected_all_train_split = all(record.get("task_split") == "train" for record in selected_policy)
    complete_default_training_mainset = (
        bool(args.default_training_mainset)
        and args.sample_per_source == 0
        and args.limit == 0
        and len(records) == len(default_mainset_records)
        and selected_all_default_include
        and selected_all_train_split
    )
    prompt_chars = [
        sum(len(message["content"]) for message in record["messages"] if message["role"] != "assistant")
        for record in records
    ]
    target_chars = [
        sum(len(message["content"]) for message in record["messages"] if message["role"] == "assistant")
        for record in records
    ]
    prompt_contains_all = all(
        all(record.get("prompt_contains", {}).get(filename) is True for filename in REQUIRED_PROMPT_FILES)
        for record in records
    )
    raw_task_absent_in_canonical_prompts = all(
        record.get("prompt_name_view") != "canonical"
        or str((record.get("provenance") or {}).get("raw_task", "")) not in "\n".join(
            message["content"] for message in record["messages"] if message["role"] == "user"
        )
        for record in records
    )
    risk_fields_all = all(
        all(field in (record.get("risk_fields") or {}) for field in RISK_FIELDS)
        for record in records
    )
    risk_fields_visible_in_user_prompts = all(
        all(
            field in "\n".join(message["content"] for message in record["messages"] if message["role"] == "user")
            for field in RISK_FIELDS
        )
        for record in records
    )
    prompt_file_weights_match_targets = True
    usage_boundary_targets_present = True
    for record in records:
        target_text = "\n".join(message["content"] for message in record["messages"] if message["role"] == "assistant")
        try:
            target = json.loads(target_text)
        except json.JSONDecodeError:
            prompt_file_weights_match_targets = False
            usage_boundary_targets_present = False
            break
        usage_boundary = target.get("training_usage_boundary") or {}
        if (
            usage_boundary.get("can_use_for") != list(CAN_USE_FOR)
            or usage_boundary.get("do_not_use_as") != list(DO_NOT_USE_AS)
            or usage_boundary.get("required_training_filters") != list(REQUIRED_TRAINING_FILTERS)
        ):
            usage_boundary_targets_present = False
        target_weights = target.get("file_weights") or {}
        for item in record.get("prompt_file_manifest") or []:
            name = item.get("name")
            expected = float(target_weights.get(name, 1.0))
            if abs(float(item.get("file_weight", -1.0)) - expected) > 1e-9:
                prompt_file_weights_match_targets = False
                break
        if not prompt_file_weights_match_targets:
            break

    lines = [
        "# Level0 Training Prompt Export Summary",
        "",
        "This prompt export is a training view over the benchmark task directories. It does not replace the original CANN Bench five-file layout.",
        "",
        "## Export Settings",
        "",
        f"- schema_version: `{SCHEMA_VERSION}`",
        f"- prompt_name_view: `{args.name_view}`",
        f"- jsonl: `{output_path}`",
        f"- selection_profile: `{'default_training_mainset' if args.default_training_mainset else 'review_or_custom_export'}`",
        f"- selected_records: {len(records)}",
        f"- policy_records: {len(policy)}",
        f"- include_by_default_policy_records: {len(default_include_records)}",
        f"- default_training_mainset_policy_records: {len(default_mainset_records)}",
        f"- selected_records_all_include_by_default: `{str(selected_all_default_include).lower()}`",
        f"- selected_records_all_task_split_train: `{str(selected_all_train_split).lower()}`",
        f"- default_training_mainset_only: `{str(args.default_training_mainset).lower()}`",
        f"- complete_default_training_mainset: `{str(complete_default_training_mainset).lower()}`",
        f"- sample_per_source: {args.sample_per_source}",
        f"- limit: {args.limit}",
        f"- include_splits: `{','.join(args.effective_include_splits) if args.effective_include_splits else 'all'}`",
        f"- prompt_contains_all_required_files: `{str(prompt_contains_all).lower()}`",
        f"- raw_task_absent_in_canonical_user_prompts: `{str(raw_task_absent_in_canonical_prompts).lower()}`",
        f"- risk_fields_present_in_all_records: `{str(risk_fields_all).lower()}`",
        f"- risk_fields_visible_in_user_prompts: `{str(risk_fields_visible_in_user_prompts).lower()}`",
        f"- prompt_file_weights_match_targets: `{str(prompt_file_weights_match_targets).lower()}`",
        f"- usage_boundary_targets_present: `{str(usage_boundary_targets_present).lower()}`",
        "",
        "## Prompt Contract",
        "",
        "- The user prompt contains `desc.md`, `proto.yaml`, `cases.yaml`, `cases.csv`, and `golden.py` as explicit file sections.",
        "- The default canonical view renders file paths under `tasks/level0/<canonical_task_id>/...` and replaces exact raw task-name mentions inside prompt file content.",
        "- The assistant target is compact JSON containing `verdict`, `training_usage_boundary`, `risk_fields`, `file_weights`, `share_controls`, `task_split`, and case-level holdout hints.",
        "- `risk_fields.upstream_anchor_refs` carries repo, URL, commit, and path for non-legacy upstream-derived records.",
        "- Review/custom exports may intentionally include eval holdouts; only the `default_training_mainset` profile is expected to have all selected records marked `include_by_default=true`.",
        "- For the default training mainset, export with `--default-training-mainset --sample-per-source 0`; the exporter rejects sampling or limiting in this mode so the mainset cannot be silently truncated.",
        "- Full export command:",
        "",
        "```bash",
        "PYTHONDONTWRITEBYTECODE=1 $LEVEL0_PYTHON scripts/export_level0_training_prompts.py \\",
        "  --jsonl-out /tmp/level0_training_prompts.review.jsonl \\",
        "  --summary-out /tmp/level0_training_prompt_summary.md",
        "```",
        "",
        "```bash",
        "PYTHONDONTWRITEBYTECODE=1 $LEVEL0_PYTHON scripts/export_level0_training_prompts.py \\",
        "  --default-training-mainset \\",
        "  --sample-per-source 0 \\",
        "  --jsonl-out /tmp/level0_training_prompts.train.jsonl \\",
        "  --summary-out /tmp/level0_training_prompt_train_summary.md",
        "```",
        "",
        "```bash",
        "PYTHONDONTWRITEBYTECODE=1 $LEVEL0_PYTHON scripts/audit_level0_training_artifacts.py --strict \\",
        "  --default-training-prompt-export /tmp/level0_training_prompts.train.jsonl",
        "```",
        "",
        "## Prompt Size",
        "",
        f"- min_prompt_chars: {min(prompt_chars, default=0)}",
        f"- max_prompt_chars: {max(prompt_chars, default=0)}",
        f"- avg_prompt_chars: {sum(prompt_chars) / max(1, len(prompt_chars)):.1f}",
        f"- min_target_chars: {min(target_chars, default=0)}",
        f"- max_target_chars: {max(target_chars, default=0)}",
        f"- avg_target_chars: {sum(target_chars) / max(1, len(target_chars)):.1f}",
        "",
        "## Source Coverage",
        "",
        "| source_symbol | records |",
        "|---|---:|",
    ]
    for source, count in source_counts.most_common():
        lines.append(f"| `{source}` | {count} |")
    lines.extend(["", "## Split Coverage", "", "| task_split | records |", "|---|---:|"])
    for split, count in split_counts.most_common():
        lines.append(f"| `{split}` | {count} |")
    lines.extend(["", "## Selected Canonical IDs", "", "| canonical_task_id | source_symbol | split |", "|---|---|---|"])
    for record in selected_policy[:40]:
        lines.append(f"| `{record['canonical_task_id']}` | `{record['source_symbol']}` | `{record['task_split']}` |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="tasks/level0")
    parser.add_argument("--policy", default="docs/level0_training_policy.jsonl")
    parser.add_argument("--jsonl-out", default="docs/level0_training_prompt_sample.jsonl")
    parser.add_argument("--summary-out", default="docs/level0_training_prompt_summary.md")
    parser.add_argument("--name-view", choices=("canonical", "raw"), default="canonical")
    parser.add_argument("--include-splits", default="", help="comma-separated task_split allowlist; default exports all splits")
    parser.add_argument(
        "--default-training-mainset",
        action="store_true",
        help="export only records with task_split=train and default_training_filter.include_by_default=true",
    )
    parser.add_argument("--sample-per-source", type=int, default=1, help="0 exports all matching records")
    parser.add_argument("--limit", type=int, default=0, help="0 means no global limit")
    args = parser.parse_args()

    include_splits = {item.strip() for item in args.include_splits.split(",") if item.strip()}
    if args.default_training_mainset:
        if include_splits and include_splits != {"train"}:
            raise SystemExit("--default-training-mainset can only be combined with --include-splits train")
        if args.sample_per_source != 0:
            raise SystemExit("--default-training-mainset requires --sample-per-source 0; use review/custom exports for sampled views")
        if args.limit != 0:
            raise SystemExit("--default-training-mainset requires --limit 0; use review/custom exports for limited views")
        include_splits = {"train"}
    args.effective_include_splits = sorted(include_splits)
    policy = load_jsonl(Path(args.policy))
    selected_policy = select_records(
        policy,
        include_splits=include_splits,
        default_training_mainset=args.default_training_mainset,
        sample_per_source=args.sample_per_source,
        limit=args.limit,
    )
    root = Path(args.root)
    prompt_records = [build_prompt_record(record, root, args.name_view) for record in selected_policy]
    default_mainset_records = [record for record in policy if is_default_training_mainset(record)]
    complete_default_training_mainset = (
        bool(args.default_training_mainset)
        and args.sample_per_source == 0
        and args.limit == 0
        and len(prompt_records) == len(default_mainset_records)
        and all(is_default_training_mainset(record) for record in selected_policy)
    )
    output_path = Path(args.jsonl_out)
    write_jsonl(output_path, prompt_records)
    if args.summary_out:
        write_summary(
            Path(args.summary_out),
            output_path=output_path,
            records=prompt_records,
            selected_policy=selected_policy,
            policy=policy,
            args=args,
        )
    print(
        json.dumps(
            {
                "schema_version": SCHEMA_VERSION,
                "jsonl": str(output_path),
                "summary": args.summary_out,
                "records": len(prompt_records),
                "prompt_name_view": args.name_view,
                "selection_profile": "default_training_mainset" if args.default_training_mainset else "review_or_custom_export",
                "complete_default_training_mainset": complete_default_training_mainset,
                "default_training_mainset_policy_records": len(default_mainset_records),
                "source_symbols": len({record["source_symbol"] for record in prompt_records}),
                "contains_required_files": all(
                    all(record.get("prompt_contains", {}).get(filename) is True for filename in REQUIRED_PROMPT_FILES)
                    for record in prompt_records
                ),
            },
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
