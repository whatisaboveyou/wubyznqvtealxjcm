#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Audit Level0 training manifest, policy, and verifier evidence.

This script checks the training-facing artifacts around the benchmark-style
`tasks/level0` tree. It intentionally complements `audit_level0_quality.py`,
which checks the task directories themselves.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


REQUIRED_TASK_FILES = {"cases.csv", "cases.yaml", "desc.md", "golden.py", "proto.yaml"}
REQUIRED_PROMPT_FILES = ("desc.md", "proto.yaml", "cases.yaml", "cases.csv", "golden.py")
VALID_TASK_SPLITS = {"train", "eval_intra_source", "eval_cross_source"}
SOURCE_SHARE_CAP = 0.10
CATEGORY_SHARE_CAP = 0.18
LORA_SERVING_SHARE_CAP = 0.18
EXPECTED_MATERIALIZED_GOLDEN_WEIGHT = 0.4
EXPECTED_LEGACY_GOLDEN_WEIGHT = 1.5
EXPECTED_CANONICAL_ID_STRATEGY = "stable_sha256_permutation_no_raw_shape_name"
EXPECTED_PROMPT_SCHEMA_VERSION = "level0_review_prompt_v1"
EXPECTED_CAN_USE_FOR = [
    "Level0 task authoring SFT",
    "proto/cases/golden alignment training",
    "CPU reference reasoning",
    "test case generation",
    "dataset reviewer / risk classifier training",
    "CANN Bench spec understanding pretraining",
]
EXPECTED_DO_NOT_USE_AS = [
    "standalone high-performance AscendC solution data",
    "hardware performance label data",
    "unweighted random SFT corpus",
]
EXPECTED_REQUIRED_TRAINING_FILTERS = [
    "use manifest training_ready=true by default",
    "use task_split=train with default_training_filter.include_by_default=true for the default training mainset",
    "keep semantic_risk and hardware_aligned fields",
    "cap source_symbol share",
    "cap LoRA serving share",
    "upweight legacy local golden examples",
    "downweight materialized golden wrappers",
    "split by source family and shape signature",
    "exclude any task failing strict audit or full verifier",
]
EXPECTED_REVIEWED_SOURCE_SYMBOLS = {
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
}
EXPECTED_UPSTREAM_SOURCE_REFS = {
    "vllm-ascend": {
        "url": "https://github.com/vllm-project/vllm-ascend.git",
        "commit": "a63d03fc42aa87f0466c74966e62726b2dd4d800",
    },
    "MindIE-SD": {
        "url": "https://github.com/Ascend/MindIE-SD.git",
        "commit": "3c29c510eeb406e4e66ec5a58e60d94a63d3ae42",
    },
}
CANONICAL_SOURCE_MAX_RUN = 25
CANONICAL_CATEGORY_MAX_RUN = 35
MIN_INTRA_SOURCE_HOLDOUT_SHARE = 0.05
MAX_INTRA_SOURCE_HOLDOUT_SHARE = 0.20
MIN_CASE_HOLDOUT_SHARE = 0.05
MAX_CASE_HOLDOUT_SHARE = 0.50
MIN_TASKS_FOR_INTRA_SOURCE_GATE = 10
CANONICAL_ID_RE = re.compile(r"^task_(?P<number>\d{6})$")
COMMIT_RE = re.compile(r"^[0-9a-f]{40}$")
VERIFIER_RE = re.compile(
    r"verified level0 cases: (?P<verified>\d+); "
    r"reference_checked=(?P<reference>\d+); "
    r"executable_checked=(?P<executable>\d+); "
    r"max_abs_diff=(?P<max_abs_diff>[0-9.eE+-]+); "
    r"task_dir_digest=(?P<task_dir_digest>[0-9a-f]{16})"
)


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def sha256_text(text: str) -> str:
    import hashlib

    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def weighted_shares(records: list[dict[str, Any]], key: str) -> dict[str, float]:
    totals: defaultdict[str, float] = defaultdict(float)
    total = max(1e-12, sum(float(record.get("sample_weight", 0.0)) for record in records))
    for record in records:
        totals[str(record.get(key, ""))] += float(record.get("sample_weight", 0.0))
    return {name: value / total for name, value in totals.items()}


def select_default_training_mainset_records(policy: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        record
        for record in policy
        if bool((record.get("default_training_filter") or {}).get("include_by_default"))
    ]


def parse_verifier_log(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    for line in reversed(path.read_text(encoding="utf-8", errors="replace").splitlines()):
        match = VERIFIER_RE.search(line)
        if match:
            return {
                "verified": int(match.group("verified")),
                "reference_checked": int(match.group("reference")),
                "executable_checked": int(match.group("executable")),
                "max_abs_diff": float(match.group("max_abs_diff")),
                "task_dir_digest": match.group("task_dir_digest"),
                "line": line,
            }
    return None


def add_example(bucket: list[Any], item: Any, limit: int = 20) -> None:
    if len(bucket) < limit:
        bucket.append(item)


def canonical_number(record: dict[str, Any]) -> int | None:
    match = CANONICAL_ID_RE.match(str(record.get("canonical_task_id", "")))
    if not match:
        return None
    return int(match.group("number"))


def max_canonical_run(records: list[dict[str, Any]], key: str) -> int:
    ordered = sorted(
        (record for record in records if canonical_number(record) is not None),
        key=lambda record: canonical_number(record) or 0,
    )
    current = object()
    current_run = 0
    max_run = 0
    for record in ordered:
        value = record.get(key)
        if value == current:
            current_run += 1
        else:
            current = value
            current_run = 1
        max_run = max(max_run, current_run)
    return max_run


def validate_upstream_anchor_refs(record: dict[str, Any]) -> list[str]:
    reasons = []
    anchors = record.get("upstream_anchors")
    refs = record.get("upstream_anchor_refs")
    if record.get("source_symbol") == "legacy":
        if refs not in ([], None):
            reasons.append("legacy record must not carry upstream_anchor_refs")
        return reasons

    if not isinstance(refs, list) or not refs:
        return ["missing upstream_anchor_refs"]
    if not isinstance(anchors, list) or not anchors:
        reasons.append("missing upstream_anchors")
        anchors = []
    if len(refs) != len(anchors):
        reasons.append("upstream_anchor_refs count does not match upstream_anchors")

    anchor_set = set(str(anchor) for anchor in anchors)
    for idx, ref in enumerate(refs):
        if not isinstance(ref, dict):
            reasons.append(f"upstream_anchor_refs[{idx}] is not an object")
            continue
        repo = str(ref.get("repo", ""))
        expected = EXPECTED_UPSTREAM_SOURCE_REFS.get(repo)
        if expected is None:
            reasons.append(f"upstream_anchor_refs[{idx}] has unknown repo")
            continue
        if ref.get("url") != expected["url"]:
            reasons.append(f"upstream_anchor_refs[{idx}] url mismatch")
        if ref.get("commit") != expected["commit"] or not COMMIT_RE.match(str(ref.get("commit", ""))):
            reasons.append(f"upstream_anchor_refs[{idx}] commit mismatch")
        path = str(ref.get("path", ""))
        if not path or path.startswith("/") or path.startswith("../") or "/../" in path:
            reasons.append(f"upstream_anchor_refs[{idx}] invalid path")
        anchor = str(ref.get("anchor", ""))
        if anchor not in anchor_set:
            reasons.append(f"upstream_anchor_refs[{idx}] anchor mismatch")
    return reasons


def audit_prompt_sample(path: Path, root: Path, policy_by_task: dict[str, dict[str, Any]], source_symbols: set[str]) -> dict[str, Any]:
    if not path.exists():
        return {
            "prompt_sample_records": 0,
            "prompt_sample_failures": ["missing prompt sample jsonl"],
            "prompt_sample_examples": [],
            "prompt_sample_source_symbols": [],
        }

    records = load_jsonl(path)
    failures = []
    examples = []
    seen_sources = {str(record.get("source_symbol")) for record in records}
    if source_symbols and seen_sources != source_symbols:
        failures.append("prompt sample does not cover every source_symbol")
        add_example(examples, {"seen_sources": sorted(seen_sources), "expected_sources": sorted(source_symbols)})

    for record in records:
        provenance = record.get("provenance") or {}
        task = str(provenance.get("raw_task") or record.get("task"))
        policy_record = policy_by_task.get(task)
        reasons = []
        if policy_record is None:
            reasons.append("task missing from policy")
        if record.get("training_payload_fields") != ["messages"]:
            reasons.append("training_payload_fields must be ['messages']")
        if record.get("schema_version") != EXPECTED_PROMPT_SCHEMA_VERSION:
            reasons.append("unexpected schema_version")
        if record.get("prompt_name_view") != "canonical":
            reasons.append("prompt sample must use canonical name view")
        if policy_record and record.get("canonical_task_id") != policy_record.get("canonical_task_id"):
            reasons.append("canonical_task_id does not match policy")
        if policy_record and record.get("risk_fields") != policy_record.get("risk_fields"):
            reasons.append("risk_fields do not match policy")
        if policy_record and record.get("reviewed_source_symbol") != policy_record.get("reviewed_source_symbol"):
            reasons.append("reviewed_source_symbol does not match policy")

        prompt_contains = record.get("prompt_contains") or {}
        manifest_by_name = {item.get("name"): item for item in (record.get("prompt_file_manifest") or [])}
        messages = record.get("messages") or []
        user_text = "\n".join(str(message.get("content", "")) for message in messages if message.get("role") == "user")
        assistant_text = "\n".join(str(message.get("content", "")) for message in messages if message.get("role") == "assistant")
        message_roles = [message.get("role") for message in messages]
        if message_roles != ["system", "user", "assistant"]:
            reasons.append(f"unexpected message roles: {message_roles}")
        if record.get("prompt_name_view") == "canonical" and task and task in user_text:
            reasons.append("raw task name leaks into canonical user prompt")
        for field in ("reference_scope", "hardware_aligned", "semantic_risk", "upstream_anchors", "upstream_anchor_refs"):
            if field not in user_text:
                reasons.append(f"{field} missing from user prompt risk metadata")
        try:
            target = json.loads(assistant_text)
        except json.JSONDecodeError:
            target = {}
            reasons.append("assistant target is not JSON")
        usage_boundary = target.get("training_usage_boundary") or {}
        if usage_boundary.get("can_use_for") != EXPECTED_CAN_USE_FOR:
            reasons.append("target can_use_for does not match expected training boundary")
        if usage_boundary.get("do_not_use_as") != EXPECTED_DO_NOT_USE_AS:
            reasons.append("target do_not_use_as does not match expected training boundary")
        if usage_boundary.get("required_training_filters") != EXPECTED_REQUIRED_TRAINING_FILTERS:
            reasons.append("target required_training_filters do not match expected training boundary")

        for filename in REQUIRED_PROMPT_FILES:
            item = manifest_by_name.get(filename)
            if prompt_contains.get(filename) is not True:
                reasons.append(f"{filename} missing from prompt_contains")
            if not item or item.get("included_in_user_prompt") is not True:
                reasons.append(f"{filename} missing from prompt_file_manifest")
                continue
            if item.get("prompt_path") not in user_text:
                reasons.append(f"{filename} prompt path missing from user prompt")
            if not item.get("prompt_content_sha256"):
                reasons.append(f"{filename} missing prompt_content_sha256")
            if policy_record:
                expected_weight = float((policy_record.get("file_weights") or {}).get(filename, 1.0))
                if abs(float(item.get("file_weight", -1.0)) - expected_weight) > 1e-9:
                    reasons.append(f"{filename} prompt file_weight does not match policy")
            task_file = root / task / filename
            if not task_file.exists():
                reasons.append(f"{filename} task file missing")
            else:
                actual_sha = sha256_text(task_file.read_text(encoding="utf-8"))
                if item.get("sha256") != actual_sha:
                    reasons.append(f"{filename} sha256 mismatch")

        if policy_record:
            for field in ("file_weights", "share_controls", "eval_case_ids", "case_split_counts", "task_split"):
                if target.get(field) != policy_record.get(field):
                    reasons.append(f"target {field} does not match policy")
            if target.get("risk_fields") != policy_record.get("risk_fields"):
                reasons.append("target risk_fields do not match policy")
            if target.get("reviewed_source_symbol") != policy_record.get("reviewed_source_symbol"):
                reasons.append("target reviewed_source_symbol does not match policy")
            if target.get("default_training_filter") != policy_record.get("default_training_filter"):
                reasons.append("target default_training_filter does not match policy")
            if target.get("verdict") != ("TRAINING_READY" if policy_record.get("training_ready") else "REVIEW_ONLY"):
                reasons.append("target verdict does not match policy")

        if reasons:
            add_example(examples, {"task": task, "reasons": reasons})

    if examples and "prompt sample record mismatch" not in failures:
        failures.append("prompt sample record mismatch")

    return {
        "prompt_sample_records": len(records),
        "prompt_sample_failures": failures,
        "prompt_sample_examples": examples,
        "prompt_sample_source_symbols": sorted(seen_sources),
    }


def audit_default_training_prompt_export(
    path: Path | None,
    root: Path,
    policy_by_task: dict[str, dict[str, Any]],
    default_mainset_records: list[dict[str, Any]],
) -> dict[str, Any]:
    if path is None:
        return {
            "default_prompt_export_checked": False,
            "default_prompt_export_records": 0,
            "default_prompt_export_expected_records": len(default_mainset_records),
            "default_prompt_export_failures": [],
            "default_prompt_export_examples": [],
            "default_prompt_export_source_symbols": [],
        }
    if not path.exists():
        return {
            "default_prompt_export_checked": True,
            "default_prompt_export_records": 0,
            "default_prompt_export_expected_records": len(default_mainset_records),
            "default_prompt_export_failures": ["missing default training prompt export"],
            "default_prompt_export_examples": [{"path": str(path)}],
            "default_prompt_export_source_symbols": [],
        }

    records = load_jsonl(path)
    expected_tasks = {str(record.get("task")) for record in default_mainset_records}
    actual_tasks = []
    failures = []
    examples = []
    seen_sources = {str(record.get("source_symbol")) for record in records}

    if len(records) != len(expected_tasks):
        failures.append("default prompt export record count mismatch")
        add_example(examples, {"records": len(records), "expected": len(expected_tasks)})

    for record in records:
        provenance = record.get("provenance") or {}
        task = str(provenance.get("raw_task") or record.get("task"))
        actual_tasks.append(task)
        policy_record = policy_by_task.get(task)
        reasons = []
        if policy_record is None:
            reasons.append("task missing from policy")
        elif task not in expected_tasks:
            reasons.append("task is not in default training mainset")
        if record.get("training_payload_fields") != ["messages"]:
            reasons.append("training_payload_fields must be ['messages']")
        if record.get("schema_version") != EXPECTED_PROMPT_SCHEMA_VERSION:
            reasons.append("unexpected schema_version")
        if record.get("prompt_name_view") != "canonical":
            reasons.append("default training export must use canonical name view")
        if record.get("task_split") != "train":
            reasons.append("default training export contains non-train split")
        if not bool((record.get("default_training_filter") or {}).get("include_by_default")):
            reasons.append("default training export contains include_by_default=false")
        if policy_record:
            if record.get("canonical_task_id") != policy_record.get("canonical_task_id"):
                reasons.append("canonical_task_id does not match policy")
            if record.get("risk_fields") != policy_record.get("risk_fields"):
                reasons.append("risk_fields do not match policy")
            if record.get("default_training_filter") != policy_record.get("default_training_filter"):
                reasons.append("default_training_filter does not match policy")
            if record.get("sample_weight") != policy_record.get("sample_weight"):
                reasons.append("sample_weight does not match policy")
            if not bool((policy_record.get("default_training_filter") or {}).get("include_by_default")):
                reasons.append("policy record is not include_by_default")
            if policy_record.get("task_split") != "train":
                reasons.append("policy record is not train split")

        prompt_contains = record.get("prompt_contains") or {}
        manifest_by_name = {item.get("name"): item for item in (record.get("prompt_file_manifest") or [])}
        messages = record.get("messages") or []
        message_roles = [message.get("role") for message in messages]
        user_text = "\n".join(str(message.get("content", "")) for message in messages if message.get("role") == "user")
        assistant_text = "\n".join(str(message.get("content", "")) for message in messages if message.get("role") == "assistant")
        if message_roles != ["system", "user", "assistant"]:
            reasons.append(f"unexpected message roles: {message_roles}")
        if task and task in user_text:
            reasons.append("raw task name leaks into canonical user prompt")

        try:
            target = json.loads(assistant_text)
        except json.JSONDecodeError:
            target = {}
            reasons.append("assistant target is not JSON")
        usage_boundary = target.get("training_usage_boundary") or {}
        if usage_boundary.get("required_training_filters") != EXPECTED_REQUIRED_TRAINING_FILTERS:
            reasons.append("target required_training_filters do not match expected training boundary")
        if usage_boundary.get("do_not_use_as") != EXPECTED_DO_NOT_USE_AS:
            reasons.append("target do_not_use_as does not match expected training boundary")

        for filename in REQUIRED_PROMPT_FILES:
            item = manifest_by_name.get(filename)
            if prompt_contains.get(filename) is not True:
                reasons.append(f"{filename} missing from prompt_contains")
            if not item or item.get("included_in_user_prompt") is not True:
                reasons.append(f"{filename} missing from prompt_file_manifest")
                continue
            if item.get("prompt_path") not in user_text:
                reasons.append(f"{filename} prompt path missing from user prompt")
            if policy_record:
                expected_weight = float((policy_record.get("file_weights") or {}).get(filename, 1.0))
                if abs(float(item.get("file_weight", -1.0)) - expected_weight) > 1e-9:
                    reasons.append(f"{filename} prompt file_weight does not match policy")
            task_file = root / task / filename
            if not task_file.exists():
                reasons.append(f"{filename} task file missing")
            else:
                actual_sha = sha256_text(task_file.read_text(encoding="utf-8"))
                if item.get("sha256") != actual_sha:
                    reasons.append(f"{filename} sha256 mismatch")

        if policy_record:
            for field in ("file_weights", "share_controls", "eval_case_ids", "case_split_counts", "task_split"):
                if target.get(field) != policy_record.get(field):
                    reasons.append(f"target {field} does not match policy")
            if target.get("default_training_filter") != policy_record.get("default_training_filter"):
                reasons.append("target default_training_filter does not match policy")
            if target.get("risk_fields") != policy_record.get("risk_fields"):
                reasons.append("target risk_fields do not match policy")

        if reasons:
            add_example(examples, {"task": task, "reasons": reasons})

    duplicate_tasks = sorted(task for task, count in Counter(actual_tasks).items() if count > 1)
    missing_tasks = sorted(expected_tasks - set(actual_tasks))
    extra_tasks = sorted(set(actual_tasks) - expected_tasks)
    if duplicate_tasks:
        failures.append("default prompt export duplicate tasks")
        add_example(examples, {"duplicate_tasks": duplicate_tasks[:20]})
    if missing_tasks:
        failures.append("default prompt export missing tasks")
        add_example(examples, {"missing_tasks": missing_tasks[:20], "missing_count": len(missing_tasks)})
    if extra_tasks:
        failures.append("default prompt export extra tasks")
        add_example(examples, {"extra_tasks": extra_tasks[:20], "extra_count": len(extra_tasks)})
    if examples and "default prompt export record mismatch" not in failures:
        failures.append("default prompt export record mismatch")

    return {
        "default_prompt_export_checked": True,
        "default_prompt_export_records": len(records),
        "default_prompt_export_expected_records": len(expected_tasks),
        "default_prompt_export_failures": failures,
        "default_prompt_export_examples": examples,
        "default_prompt_export_source_symbols": sorted(seen_sources),
    }


def audit_split_policy(policy: list[dict[str, Any]]) -> dict[str, Any]:
    failures = []
    examples = []
    by_source: defaultdict[str, Counter[str]] = defaultdict(Counter)
    case_holdout_counts = Counter()

    for record in policy:
        source = str(record.get("source_symbol"))
        split = str(record.get("task_split"))
        by_source[source][split] += 1

        task = record.get("task")
        case_count = int(record.get("case_count", 0))
        eval_ids = record.get("eval_case_ids") or []
        case_split_counts = record.get("case_split_counts") or {}
        eval_shape_count = int(case_split_counts.get("eval_shape_signature", 0))
        train_count = int(case_split_counts.get("train", 0))
        unexpected_case_splits = sorted(set(case_split_counts) - {"train", "eval_shape_signature"})
        reasons = []
        if len(eval_ids) != len(set(eval_ids)):
            reasons.append("duplicate eval_case_ids")
        if eval_shape_count != len(eval_ids):
            reasons.append("eval_shape_signature count does not match eval_case_ids")
        if train_count + eval_shape_count != case_count:
            reasons.append("train + eval_shape_signature does not equal case_count")
        if unexpected_case_splits:
            reasons.append(f"unexpected case split keys: {unexpected_case_splits}")
        eval_share = len(eval_ids) / max(1, case_count)
        if not (MIN_CASE_HOLDOUT_SHARE <= eval_share <= MAX_CASE_HOLDOUT_SHARE):
            reasons.append(f"case holdout share {eval_share:.3f} outside gate")
        case_holdout_counts[len(eval_ids)] += 1
        if reasons:
            add_example(examples, {"task": task, "reasons": reasons})

    source_split_counts = {
        source: {split: count for split, count in sorted(counts.items())}
        for source, counts in sorted(by_source.items())
    }
    cross_source_holdout_sources = []
    intra_source_holdout_shares = {}
    for source, counts in sorted(by_source.items()):
        total = sum(counts.values())
        cross = counts.get("eval_cross_source", 0)
        train = counts.get("train", 0)
        intra = counts.get("eval_intra_source", 0)
        if cross:
            cross_source_holdout_sources.append(source)
            if cross != total:
                add_example(
                    examples,
                    {
                        "source_symbol": source,
                        "reason": "eval_cross_source source is mixed with train or eval_intra_source",
                        "counts": dict(counts),
                    },
                )
        elif total >= MIN_TASKS_FOR_INTRA_SOURCE_GATE:
            share = intra / max(1, total)
            intra_source_holdout_shares[source] = round(share, 6)
            if train == 0:
                add_example(examples, {"source_symbol": source, "reason": "non-cross-source source has no train records"})
            if not (MIN_INTRA_SOURCE_HOLDOUT_SHARE <= share <= MAX_INTRA_SOURCE_HOLDOUT_SHARE):
                add_example(
                    examples,
                    {
                        "source_symbol": source,
                        "reason": "intra-source holdout share outside gate",
                        "share": round(share, 6),
                        "counts": dict(counts),
                    },
                )

    if not cross_source_holdout_sources:
        failures.append("missing cross-source holdout source")
    if examples:
        failures.append("split policy mismatch")

    return {
        "split_policy_failures": failures,
        "split_policy_examples": examples,
        "source_split_counts": source_split_counts,
        "cross_source_holdout_sources": cross_source_holdout_sources,
        "intra_source_holdout_shares": intra_source_holdout_shares,
        "case_holdout_count_distribution": sorted(case_holdout_counts.items()),
        "intra_source_holdout_share_gate": {
            "min": MIN_INTRA_SOURCE_HOLDOUT_SHARE,
            "max": MAX_INTRA_SOURCE_HOLDOUT_SHARE,
            "min_tasks": MIN_TASKS_FOR_INTRA_SOURCE_GATE,
        },
        "case_holdout_share_gate": {
            "min": MIN_CASE_HOLDOUT_SHARE,
            "max": MAX_CASE_HOLDOUT_SHARE,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="tasks/level0")
    parser.add_argument("--manifest", default="docs/level0_training_manifest.jsonl")
    parser.add_argument("--policy", default="docs/level0_training_policy.jsonl")
    parser.add_argument("--prompt-sample", default="docs/level0_training_prompt_sample.jsonl")
    parser.add_argument("--default-training-prompt-export", default="")
    parser.add_argument("--verifier-log", default="reports/level0_verifier/latest_verify_level0_cases.log")
    parser.add_argument("--json-out", default="")
    parser.add_argument("--strict", action="store_true")
    args = parser.parse_args()

    root = Path(args.root)
    manifest_path = Path(args.manifest)
    policy_path = Path(args.policy)
    prompt_sample_path = Path(args.prompt_sample)
    default_prompt_export_path = Path(args.default_training_prompt_export) if args.default_training_prompt_export else None
    verifier_path = Path(args.verifier_log)

    manifest = load_jsonl(manifest_path)
    policy = load_jsonl(policy_path)
    manifest_by_task = {record.get("task"): record for record in manifest}
    policy_by_task = {record.get("task"): record for record in policy}
    task_dirs = sorted(path for path in root.iterdir() if path.is_dir() and path.name != "__pycache__")
    valid_task_names = {
        path.name
        for path in task_dirs
        if REQUIRED_TASK_FILES <= {child.name for child in path.iterdir()}
    }
    invalid_task_names = sorted(path.name for path in task_dirs if path.name not in valid_task_names)
    task_dir_digest = sha256_text(json.dumps(sorted(valid_task_names), ensure_ascii=False))[:16]

    duplicate_manifest_tasks = [task for task, count in Counter(record.get("task") for record in manifest).items() if count > 1]
    duplicate_policy_tasks = [task for task, count in Counter(record.get("task") for record in policy).items() if count > 1]
    duplicate_canonical_ids = [
        task_id
        for task_id, count in Counter(record.get("canonical_task_id") for record in policy).items()
        if count > 1
    ]
    bad_canonical_id_records = []
    canonical_numbers = []
    for record in policy:
        number = canonical_number(record)
        if number is None:
            add_example(bad_canonical_id_records, {"task": record.get("task"), "canonical_task_id": record.get("canonical_task_id")})
        else:
            canonical_numbers.append(number)
        if record.get("canonical_id_strategy") != EXPECTED_CANONICAL_ID_STRATEGY:
            add_example(
                bad_canonical_id_records,
                {
                    "task": record.get("task"),
                    "canonical_id_strategy": record.get("canonical_id_strategy"),
                    "expected": EXPECTED_CANONICAL_ID_STRATEGY,
                },
            )
    expected_numbers = set(range(1, len(policy) + 1))
    canonical_number_set = set(canonical_numbers)
    missing_canonical_numbers = sorted(expected_numbers - canonical_number_set)
    extra_canonical_numbers = sorted(number for number in canonical_numbers if number < 1 or number > len(policy))
    canonical_source_max_run = max_canonical_run(policy, "source_symbol")
    canonical_category_max_run = max_canonical_run(policy, "category")

    missing_manifest_tasks = sorted(valid_task_names - set(manifest_by_task))
    extra_manifest_tasks = sorted(set(manifest_by_task) - valid_task_names)
    missing_policy_tasks = sorted(set(manifest_by_task) - set(policy_by_task))
    extra_policy_tasks = sorted(set(policy_by_task) - set(manifest_by_task))

    bad_manifest_records = []
    bad_policy_records = []
    risk_mismatch_records = []
    cap_mismatch_records = []
    case_split_mismatch_records = []
    file_weight_mismatch_records = []

    default_mainset = select_default_training_mainset_records(policy)
    source_shares = weighted_shares(default_mainset, "source_symbol")
    category_shares = weighted_shares(default_mainset, "category")

    for record in manifest:
        task = record.get("task")
        policy_record = policy_by_task.get(task)
        reasons = []
        if not CANONICAL_ID_RE.match(str(record.get("canonical_task_id", ""))):
            reasons.append("missing or invalid canonical_task_id")
        if record.get("canonical_id_strategy") != EXPECTED_CANONICAL_ID_STRATEGY:
            reasons.append("unexpected canonical_id_strategy")
        if policy_record:
            if record.get("canonical_task_id") != policy_record.get("canonical_task_id"):
                reasons.append("canonical_task_id does not match policy")
            if record.get("source_family") != policy_record.get("source_family"):
                reasons.append("source_family does not match policy")
        if record.get("case_count") != 20:
            reasons.append("case_count is not 20")
        if record.get("duplicate_signature"):
            reasons.append("duplicate_signature is true")
        if int(record.get("unique_case_signatures_ignore_first_dim", 0)) <= 3:
            reasons.append("weak unique_case_signatures_ignore_first_dim")
        if not record.get("training_ready"):
            reasons.append("training_ready is false")
        if not record.get("verifier_reference"):
            reasons.append("verifier_reference is false")
        if record.get("hardware_aligned") is not False:
            reasons.append("hardware_aligned must remain false without NPU evidence")
        if not record.get("reference_scope"):
            reasons.append("missing reference_scope")
        if not record.get("semantic_risk"):
            reasons.append("missing semantic_risk")
        if not isinstance(record.get("upstream_anchors"), list):
            reasons.append("upstream_anchors must be a list")
        reasons.extend(validate_upstream_anchor_refs(record))
        if record.get("source_symbol") != "legacy" and record.get("tier") != "training_ready":
            reasons.append("non-legacy task is not training_ready tier")
        if record.get("source_symbol") == "legacy" and record.get("tier") != "legacy_reference":
            reasons.append("legacy task is not legacy_reference tier")
        if record.get("source_symbol") not in EXPECTED_REVIEWED_SOURCE_SYMBOLS:
            reasons.append("source_symbol is not in reviewed allowlist")
        if reasons:
            add_example(bad_manifest_records, {"task": task, "reasons": reasons})

    for record in policy:
        task = record.get("task")
        manifest_record = manifest_by_task.get(task, {})
        reasons = []
        if record.get("task_split") not in VALID_TASK_SPLITS:
            reasons.append("invalid task_split")
        if record.get("canonical_id_strategy") != EXPECTED_CANONICAL_ID_STRATEGY:
            reasons.append("unexpected canonical_id_strategy")
        if record.get("training_ready") != manifest_record.get("training_ready"):
            reasons.append("training_ready does not match manifest")
        if record.get("tier") != manifest_record.get("tier"):
            reasons.append("tier does not match manifest")
        if record.get("source_symbol") != manifest_record.get("source_symbol"):
            reasons.append("source_symbol does not match manifest")
        if record.get("source_family") != manifest_record.get("source_family"):
            reasons.append("source_family does not match manifest")
        expected_reviewed = record.get("source_symbol") in EXPECTED_REVIEWED_SOURCE_SYMBOLS
        if record.get("reviewed_source_symbol") != expected_reviewed:
            reasons.append("reviewed_source_symbol does not match allowlist")
        if record.get("category") != manifest_record.get("category"):
            reasons.append("category does not match manifest")
        if float(record.get("sample_weight", 0.0)) <= 0:
            reasons.append("sample_weight is not positive")

        case_count = int(record.get("case_count", 0))
        manifest_case_count = int(manifest_record.get("case_count", -1))
        if case_count != manifest_case_count:
            reasons.append("case_count does not match manifest")
        split_total = sum(int(value) for value in (record.get("case_split_counts") or {}).values())
        if split_total != case_count:
            add_example(case_split_mismatch_records, {"task": task, "case_count": case_count, "split_total": split_total})
        eval_ids = record.get("eval_case_ids") or []
        if not eval_ids or any(not isinstance(case_id, int) or case_id < 1 or case_id > case_count for case_id in eval_ids):
            add_example(case_split_mismatch_records, {"task": task, "case_count": case_count, "eval_case_ids": eval_ids})

        risk_fields = record.get("risk_fields") or {}
        for field in ("reference_scope", "hardware_aligned", "semantic_risk", "upstream_anchors", "upstream_anchor_refs"):
            if risk_fields.get(field) != manifest_record.get(field):
                add_example(risk_mismatch_records, {"task": task, "field": field})

        share_controls = record.get("share_controls") or {}
        source = str(record.get("source_symbol"))
        category = str(record.get("category"))
        source_cap = float(share_controls.get("source_share_cap", SOURCE_SHARE_CAP))
        category_cap = float(share_controls.get("category_share_cap", LORA_SERVING_SHARE_CAP if category == "LoraServing" else CATEGORY_SHARE_CAP))
        effective_source = source_shares.get(source, 0.0)
        effective_category = category_shares.get(category, 0.0)
        if source != "legacy" and effective_source > source_cap + 1e-5:
            add_example(cap_mismatch_records, {"task": task, "source": source, "effective_source_share": effective_source, "cap": source_cap})
        if effective_category > category_cap + 1e-5:
            add_example(cap_mismatch_records, {"task": task, "category": category, "effective_category_share": effective_category, "cap": category_cap})
        if abs(float(share_controls.get("effective_source_share", -1.0)) - effective_source) > 1e-4:
            add_example(cap_mismatch_records, {"task": task, "reason": "effective_source_share field mismatch"})
        if abs(float(share_controls.get("effective_category_share", -1.0)) - effective_category) > 1e-4:
            add_example(cap_mismatch_records, {"task": task, "reason": "effective_category_share field mismatch"})
        if category == "LoraServing":
            effective_lora = category_shares.get("LoraServing", 0.0)
            if effective_lora > LORA_SERVING_SHARE_CAP + 1e-5:
                add_example(cap_mismatch_records, {"task": task, "effective_lora_serving_share": effective_lora})

        file_weights = record.get("file_weights") or {}
        expected_golden = EXPECTED_LEGACY_GOLDEN_WEIGHT if source == "legacy" else EXPECTED_MATERIALIZED_GOLDEN_WEIGHT
        if abs(float(file_weights.get("golden.py", -1.0)) - expected_golden) > 1e-9:
            add_example(file_weight_mismatch_records, {"task": task, "golden.py": file_weights.get("golden.py"), "expected": expected_golden})

        default_training_filter = record.get("default_training_filter") or {}
        expected_default_filter = {
            "include_by_default": bool(record.get("training_ready")) and expected_reviewed and record.get("task_split") == "train",
            "training_ready": bool(record.get("training_ready")),
            "reviewed_source_symbol": expected_reviewed,
            "task_split": record.get("task_split"),
            "default_train_split_required": "train",
            "strict_audit_required": True,
            "full_verifier_required": True,
            "hardware_aligned": manifest_record.get("hardware_aligned"),
        }
        if default_training_filter != expected_default_filter:
            reasons.append("default_training_filter does not match policy facts")

        if reasons:
            add_example(bad_policy_records, {"task": task, "reasons": reasons})

    verifier = parse_verifier_log(verifier_path)
    prompt_sample_report = audit_prompt_sample(
        prompt_sample_path,
        root,
        policy_by_task,
        {str(record.get("source_symbol")) for record in policy},
    )
    split_policy_report = audit_split_policy(policy)
    expected_cases = sum(int(record.get("case_count", 0)) for record in manifest)
    default_training_mainset_records = [
        record
        for record in policy
        if bool((record.get("default_training_filter") or {}).get("include_by_default"))
    ]
    default_prompt_export_report = audit_default_training_prompt_export(
        default_prompt_export_path,
        root,
        policy_by_task,
        default_training_mainset_records,
    )
    include_by_default_eval_holdouts = [
        record
        for record in default_training_mainset_records
        if record.get("task_split") != "train"
    ]
    verifier_failures = []
    if verifier is None:
        verifier_failures.append("missing or unparsable verifier log")
    else:
        if verifier["verified"] != expected_cases:
            verifier_failures.append("verified count does not match manifest case_count sum")
        if verifier["reference_checked"] != expected_cases:
            verifier_failures.append("reference_checked count does not match manifest case_count sum")
        if verifier["executable_checked"] != 0:
            verifier_failures.append("executable_checked is not zero")
        if verifier.get("task_dir_digest") != task_dir_digest:
            verifier_failures.append("task_dir_digest does not match current tasks/level0 tree")

    report = {
        "root": str(root),
        "task_dir_digest": task_dir_digest,
        "task_dirs": len(task_dirs),
        "valid_task_dirs": len(valid_task_names),
        "invalid_task_dirs": invalid_task_names[:20],
        "invalid_task_dirs_count": len(invalid_task_names),
        "manifest_records": len(manifest),
        "policy_records": len(policy),
        "duplicate_manifest_tasks": duplicate_manifest_tasks[:20],
        "duplicate_policy_tasks": duplicate_policy_tasks[:20],
        "duplicate_canonical_ids": duplicate_canonical_ids[:20],
        "bad_canonical_id_records": len(bad_canonical_id_records),
        "bad_canonical_id_examples": bad_canonical_id_records,
        "missing_canonical_numbers": missing_canonical_numbers[:20],
        "missing_canonical_numbers_count": len(missing_canonical_numbers),
        "extra_canonical_numbers": extra_canonical_numbers[:20],
        "extra_canonical_numbers_count": len(extra_canonical_numbers),
        "canonical_source_max_run": canonical_source_max_run,
        "canonical_source_max_run_cap": CANONICAL_SOURCE_MAX_RUN,
        "canonical_category_max_run": canonical_category_max_run,
        "canonical_category_max_run_cap": CANONICAL_CATEGORY_MAX_RUN,
        "reviewed_source_symbols": sorted(EXPECTED_REVIEWED_SOURCE_SYMBOLS),
        "missing_manifest_tasks": missing_manifest_tasks[:20],
        "missing_manifest_tasks_count": len(missing_manifest_tasks),
        "extra_manifest_tasks": extra_manifest_tasks[:20],
        "extra_manifest_tasks_count": len(extra_manifest_tasks),
        "missing_policy_tasks": missing_policy_tasks[:20],
        "missing_policy_tasks_count": len(missing_policy_tasks),
        "extra_policy_tasks": extra_policy_tasks[:20],
        "extra_policy_tasks_count": len(extra_policy_tasks),
        "bad_manifest_records": len(bad_manifest_records),
        "bad_manifest_examples": bad_manifest_records,
        "bad_policy_records": len(bad_policy_records),
        "bad_policy_examples": bad_policy_records,
        "risk_mismatch_records": len(risk_mismatch_records),
        "risk_mismatch_examples": risk_mismatch_records,
        "case_split_mismatch_records": len(case_split_mismatch_records),
        "case_split_mismatch_examples": case_split_mismatch_records,
        "cap_mismatch_records": len(cap_mismatch_records),
        "cap_mismatch_examples": cap_mismatch_records,
        "file_weight_mismatch_records": len(file_weight_mismatch_records),
        "file_weight_mismatch_examples": file_weight_mismatch_records,
        "default_training_mainset_records": len(default_training_mainset_records),
        "include_by_default_eval_holdout_records": len(include_by_default_eval_holdouts),
        "include_by_default_eval_holdout_examples": [
            {"task": record.get("task"), "task_split": record.get("task_split")}
            for record in include_by_default_eval_holdouts[:20]
        ],
        "max_effective_source_share": round(max((share for symbol, share in source_shares.items() if symbol != "legacy"), default=0.0), 6),
        "max_effective_category_share": round(max(category_shares.values(), default=0.0), 6),
        "effective_lora_serving_share": round(category_shares.get("LoraServing", 0.0), 6),
        "verifier": verifier,
        "expected_cases": expected_cases,
        "verifier_failures": verifier_failures,
        **split_policy_report,
        **prompt_sample_report,
        **default_prompt_export_report,
    }

    text = json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True)
    print(text)
    if args.json_out:
        Path(args.json_out).write_text(text + "\n", encoding="utf-8")

    if args.strict:
        failures = []
        for key in (
            "duplicate_manifest_tasks",
            "duplicate_policy_tasks",
            "duplicate_canonical_ids",
        ):
            if report[key]:
                failures.append(key)
        for key in (
            "bad_canonical_id_records",
            "missing_canonical_numbers_count",
            "extra_canonical_numbers_count",
            "invalid_task_dirs_count",
            "missing_manifest_tasks_count",
            "extra_manifest_tasks_count",
            "missing_policy_tasks_count",
            "extra_policy_tasks_count",
            "bad_manifest_records",
            "bad_policy_records",
            "risk_mismatch_records",
            "case_split_mismatch_records",
            "cap_mismatch_records",
            "file_weight_mismatch_records",
            "include_by_default_eval_holdout_records",
        ):
            if report[key]:
                failures.append(key)
        if verifier_failures:
            failures.append("verifier evidence mismatch")
        if prompt_sample_report["prompt_sample_failures"]:
            failures.append("prompt sample mismatch")
        if default_prompt_export_report["default_prompt_export_failures"]:
            failures.append("default training prompt export mismatch")
        if split_policy_report["split_policy_failures"]:
            failures.append("split policy mismatch")
        if canonical_source_max_run > CANONICAL_SOURCE_MAX_RUN:
            failures.append("canonical source run is too long")
        if canonical_category_max_run > CANONICAL_CATEGORY_MAX_RUN:
            failures.append("canonical category run is too long")
        if failures:
            raise SystemExit("training artifact audit failed: " + "; ".join(failures))


if __name__ == "__main__":
    main()
