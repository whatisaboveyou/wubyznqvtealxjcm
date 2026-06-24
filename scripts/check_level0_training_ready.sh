#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LEVEL0_PYTHON="${LEVEL0_PYTHON:-python3}"
REVIEW_DIR="$ROOT/reports/claude_level0_reviews"
REVIEW_MAX_AGE_MIN="${REVIEW_MAX_AGE_MIN:-60}"
CHECK_REVIEW_AGE=1
FULL_VERIFY=0

usage() {
  cat <<'USAGE'
Usage: scripts/check_level0_training_ready.sh [--full-verify] [--skip-review-age]

Runs the Level0 training-readiness gate:
- latest successful Claude review age is within REVIEW_MAX_AGE_MIN (default: 60)
- Python and shell syntax checks
- strict Level0 structure audit
- canonical review prompt sample export
- complete default training prompt export
- strict training artifact audit over the complete default prompt export
- git whitespace diff check

Use --full-verify to rerun tasks/level0/verify_level0_cases.py before the
artifact audit. Without it, the audit checks the committed verifier log digest
against the current tasks/level0 directory set.
USAGE
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --full-verify)
      FULL_VERIFY=1
      shift
      ;;
    --skip-review-age)
      CHECK_REVIEW_AGE=0
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "unknown argument: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

cd "$ROOT"

latest_successful_review() {
  find "$REVIEW_DIR" -maxdepth 1 -type f \
    -name 'claude_level0_review*.md' ! -name '*blocked*' \
    -printf '%T@ %p\n' 2>/dev/null | sort -nr | head -n 1 | cut -d' ' -f2-
}

review_epoch() {
  local path="$1"
  local base
  base="$(basename "$path")"
  if [[ "$base" =~ ^claude_level0_review_([0-9]{8})_([0-9]{6})\.md$ ]]; then
    local day="${BASH_REMATCH[1]}"
    local clock="${BASH_REMATCH[2]}"
    date -d "${day:0:4}-${day:4:2}-${day:6:2} ${clock:0:2}:${clock:2:2}:${clock:4:2}" +%s 2>/dev/null && return
  fi
  stat -c %Y "$path"
}

if [[ "$CHECK_REVIEW_AGE" -eq 1 ]]; then
  latest_review="$(latest_successful_review)"
  if [[ -z "$latest_review" || ! -f "$latest_review" ]]; then
    echo "missing successful Claude Level0 review in $REVIEW_DIR" >&2
    exit 1
  fi
  age_min="$(( ( "$(date +%s)" - "$(review_epoch "$latest_review")" ) / 60 ))"
  echo "latest_successful_claude_review=$latest_review"
  echo "latest_successful_claude_review_age_minutes=$age_min"
  if (( age_min > REVIEW_MAX_AGE_MIN )); then
    echo "latest Claude review is older than REVIEW_MAX_AGE_MIN=$REVIEW_MAX_AGE_MIN minutes" >&2
    exit 1
  fi
fi

PYTHONDONTWRITEBYTECODE=1 "$LEVEL0_PYTHON" -m py_compile \
  scripts/export_level0_training_prompts.py \
  scripts/audit_level0_training_artifacts.py \
  scripts/audit_level0_quality.py \
  scripts/build_level0_training_manifest.py \
  scripts/build_level0_training_policy.py \
  scripts/build_level0_training_distribution_report.py
bash -n scripts/run_claude_level0_review.sh

PYTHONDONTWRITEBYTECODE=1 "$LEVEL0_PYTHON" scripts/audit_level0_quality.py --strict
PYTHONDONTWRITEBYTECODE=1 "$LEVEL0_PYTHON" scripts/build_level0_training_distribution_report.py
PYTHONDONTWRITEBYTECODE=1 "$LEVEL0_PYTHON" scripts/export_level0_training_prompts.py \
  --jsonl-out docs/level0_training_prompt_sample.jsonl \
  --summary-out docs/level0_training_prompt_summary.md \
  --sample-per-source 1 \
  --name-view canonical
PYTHONDONTWRITEBYTECODE=1 "$LEVEL0_PYTHON" scripts/export_level0_training_prompts.py \
  --default-training-mainset \
  --sample-per-source 0 \
  --jsonl-out /tmp/level0_training_prompts.train.jsonl \
  --summary-out /tmp/level0_training_prompt_train_summary.md \
  --name-view canonical

if [[ "$FULL_VERIFY" -eq 1 ]]; then
  mkdir -p reports/level0_verifier
  PYTHONDONTWRITEBYTECODE=1 "$LEVEL0_PYTHON" tasks/level0/verify_level0_cases.py \
    | tee reports/level0_verifier/latest_verify_level0_cases.log
fi

PYTHONDONTWRITEBYTECODE=1 "$LEVEL0_PYTHON" scripts/audit_level0_training_artifacts.py --strict \
  --default-training-prompt-export /tmp/level0_training_prompts.train.jsonl
git diff --check

echo "level0_training_ready_gate=pass"
