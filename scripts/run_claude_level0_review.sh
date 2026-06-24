#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
REPORT_DIR="${1:-$ROOT/reports/claude_level0_reviews}"
STAMP="$(date +%Y%m%d_%H%M%S)"
REPORT="$REPORT_DIR/claude_level0_review_$STAMP.md"
BLOCKED_REPORT="$REPORT_DIR/claude_level0_review_blocked_$STAMP.md"
PROMPT_FILE="$(mktemp)"
OUTPUT_FILE="$(mktemp)"

cleanup() {
  rm -f "$PROMPT_FILE" "$OUTPUT_FILE"
}
trap cleanup EXIT

mkdir -p "$REPORT_DIR"
cd "$ROOT"

LEVEL0_PYTHON="${LEVEL0_PYTHON:-python3}"
CLAUDE_REVIEW_EFFORT="${CLAUDE_REVIEW_EFFORT:-high}"
CLAUDE_REVIEW_TIMEOUT_SECONDS="${CLAUDE_REVIEW_TIMEOUT_SECONDS:-1200}"
BRANCH="$(git branch --show-current)"
HEAD_SHA="$(git rev-parse HEAD)"
STATUS_SHORT="$(git status --short | sed -n '1,80p')"
TASK_DIRS="$(find tasks/level0 -mindepth 1 -maxdepth 1 -type d | wc -l | tr -d ' ')"
MANIFEST_LINES="$(wc -l < docs/level0_training_manifest.jsonl | tr -d ' ')"
POLICY_LINES="$(wc -l < docs/level0_training_policy.jsonl | tr -d ' ')"
VERIFIER_LOG="reports/level0_verifier/latest_verify_level0_cases.log"
VERIFIER_SUMMARY="missing verifier log"
if [[ -f "$VERIFIER_LOG" ]]; then
  VERIFIER_SUMMARY="$(tail -n 20 "$VERIFIER_LOG")"
fi

LATEST_SUCCESS=""
LATEST_SUCCESS_AGE_MIN="none"
if find "$REPORT_DIR" -maxdepth 1 -type f -name 'claude_level0_review*.md' ! -name '*blocked*' -print -quit >/dev/null 2>&1; then
  LATEST_SUCCESS="$(find "$REPORT_DIR" -maxdepth 1 -type f -name 'claude_level0_review*.md' ! -name '*blocked*' -printf '%T@ %p\n' 2>/dev/null | sort -nr | head -n 1 | cut -d' ' -f2-)"
fi
if [[ -n "$LATEST_SUCCESS" && -f "$LATEST_SUCCESS" ]]; then
  LATEST_SUCCESS_EPOCH="$(stat -c %Y "$LATEST_SUCCESS")"
  LATEST_SUCCESS_BASE="$(basename "$LATEST_SUCCESS")"
  if [[ "$LATEST_SUCCESS_BASE" =~ ^claude_level0_review_([0-9]{8})_([0-9]{6})\.md$ ]]; then
    LATEST_SUCCESS_DAY="${BASH_REMATCH[1]}"
    LATEST_SUCCESS_CLOCK="${BASH_REMATCH[2]}"
    LATEST_SUCCESS_EPOCH="$(date -d "${LATEST_SUCCESS_DAY:0:4}-${LATEST_SUCCESS_DAY:4:2}-${LATEST_SUCCESS_DAY:6:2} ${LATEST_SUCCESS_CLOCK:0:2}:${LATEST_SUCCESS_CLOCK:2:2}:${LATEST_SUCCESS_CLOCK:4:2}" +%s 2>/dev/null || stat -c %Y "$LATEST_SUCCESS")"
  fi
  LATEST_SUCCESS_AGE_MIN="$(( ( "$(date +%s)" - "$LATEST_SUCCESS_EPOCH" ) / 60 ))"
fi

if ! command -v claude >/dev/null 2>&1; then
  {
    echo "# Claude Level0 Review Blocked"
    echo
    echo "- timestamp: $STAMP"
    echo "- repo: $ROOT"
    echo "- branch: $BRANCH"
    echo "- head: $HEAD_SHA"
    echo
    echo "Claude Code CLI was not found in PATH."
  } > "$BLOCKED_REPORT"
  echo "Claude review blocked: CLI not found. Report: $BLOCKED_REPORT" >&2
  exit 127
fi

cat > "$PROMPT_FILE" <<PROMPT
你是 Claude Code，请作为独立专家评审当前仓库的全部 Level0 扩展题目、训练策略、质量文档和脚本。请只读评审，不要修改任何文件，不要提交，不要推送。

仓库路径：$ROOT
分支：$BRANCH
HEAD：$HEAD_SHA
当前工作区状态前 80 行：
\`\`\`
$STATUS_SHORT
\`\`\`

当前数据状态：
- tasks/level0 顶层题目目录数：$TASK_DIRS
- docs/level0_training_manifest.jsonl 行数：$MANIFEST_LINES
- docs/level0_training_policy.jsonl 行数：$POLICY_LINES
- 上一次成功 Claude review：${LATEST_SUCCESS:-none}
- 上一次成功 Claude review 距今分钟数：$LATEST_SUCCESS_AGE_MIN
- Claude review timeout seconds：$CLAUDE_REVIEW_TIMEOUT_SECONDS
- 最新 verifier 日志：
\`\`\`
$VERIFIER_SUMMARY
\`\`\`

请重点覆盖这些范围：
- tasks/level0/ 下所有独立题目目录的整体结构和分布
- docs/level0_training_manifest.jsonl
- docs/level0_training_manifest_summary.md
- docs/level0_training_policy.jsonl
- docs/level0_training_policy_summary.md
- docs/level0_training_prompt_sample.jsonl
- docs/level0_training_prompt_summary.md
- docs/level0_materialized_reference_semantics.md
- docs/level0_question_authoring_quality_workflow.md
- scripts/build_level0_training_manifest.py
- scripts/build_level0_training_policy.py
- scripts/export_level0_training_prompts.py
- scripts/audit_level0_quality.py
- scripts/audit_level0_training_artifacts.py
- scripts/check_level0_training_ready.sh
- scripts/promote_level0_training_ready_bank_records.py
- scripts/run_claude_level0_review.sh
- tasks/level0/verify_level0_cases.py
- reports/level0_verifier/latest_verify_level0_cases.log

当前专家要求和质量边界：
1. 这些题是 CPU-reference task-authoring training-ready candidate，不是 Ascend/NPU 实机真值。
2. 每题必须保持 CANN Bench 原始五件套结构：cases.csv、cases.yaml、desc.md、golden.py、proto.yaml。
3. 训练时要保留 semantic_risk、hardware_aligned、reference_scope、upstream_anchors。
4. 需要按 source family 和 shape signature 切分，不能随机切分泄漏。
5. materialized golden.py wrapper 要降权，legacy local golden 要上采样。
6. 失败 strict audit 或 full verifier 的题不能进入默认训练集。
7. canonical_task_id 必须使用稳定哈希打散排列，不能按 manifest/source 顺序连号泄漏。
8. 训练 prompt 的 user 消息必须显式包含 desc/proto/cases/golden 五件套，默认 canonical view 不能把 raw 目录名泄漏进模型输入。
9. prompt target 必须说明可用于题目/spec/reference/reviewer 训练，不能当 standalone 高性能 AscendC 解法数据、硬件性能标签或无权重随机 SFT 语料。
10. policy 和 prompt target 必须带 \`reviewed_source_symbol\` 与 \`default_training_filter\`，默认训练集只能使用 reviewed allowlist 内且 training_ready=true 的题。
11. 活跃工作期间至少每 1 小时需要 Claude Code 全量只读评审；如果你无法完成真正全量检查，必须明确说明实际检查范围和剩余风险。

请你自行用只读命令检查仓库。建议至少运行或检查：
\`\`\`bash
git status --short
find tasks/level0 -mindepth 1 -maxdepth 1 -type d | wc -l
$LEVEL0_PYTHON scripts/audit_level0_quality.py --strict
$LEVEL0_PYTHON scripts/export_level0_training_prompts.py --jsonl-out /tmp/level0_training_prompt_sample.review.jsonl --summary-out /tmp/level0_training_prompt_summary.review.md --sample-per-source 1 --name-view canonical
$LEVEL0_PYTHON scripts/export_level0_training_prompts.py --default-training-mainset --sample-per-source 0 --jsonl-out /tmp/level0_training_prompts.train.review.jsonl --summary-out /tmp/level0_training_prompt_train_summary.review.md --name-view canonical
$LEVEL0_PYTHON scripts/audit_level0_training_artifacts.py --strict --default-training-prompt-export /tmp/level0_training_prompts.train.review.jsonl
scripts/check_level0_training_ready.sh --skip-review-age
cat reports/level0_verifier/latest_verify_level0_cases.log
\`\`\`

请至少抽查这些 source family 的若干目录：LoRA serving、DiffusionSparseAttention、MoeScheduler、NormalizationFusion、RetrievalSampling、SamplerSpecDecode、DsaSparseIndex、StateSpaceGdn，以及 legacy local golden。

输出结构化中文评审报告，必须包含：
1. 总体结论：PASS / PASS_WITH_RISKS / NEEDS_FIX / FAIL。
2. 本轮是否满足“距离上次 Claude review 不超过 1 小时”的节奏要求。
3. 对当前未提交改动的风险评估。
4. level0 目录结构是否符合 CANN Bench 原始风格。
5. desc/proto/cases/golden 一致性抽查结论。
6. shape 多样性、重复风险、source/category 集中风险。
7. 训练策略文件是否正确落实专家反馈，特别是 canonical id 是否避免 raw task/source 顺序泄漏。
8. prompt sample 是否落实 golden.py/cases 进入 user prompt、risk_fields 进入 metadata/target、raw task name 不进入 canonical 模型输入、training_usage_boundary 明确禁止当作解法/硬件性能数据、reviewed_source_symbol/default_training_filter 阻止未评审 source 进入默认训练集。
9. 哪些内容可以入训练主集，哪些要降权或只作评审/风险分类数据。
10. 至少 10 条具体发现，尽量带文件路径或目录名。
11. 下一轮优先修复的 5 项。
12. 如果你没有完成真正“全部内容”检查，请明确说明实际检查范围和剩余风险。
PROMPT

set +e
timeout --kill-after=30s "$CLAUDE_REVIEW_TIMEOUT_SECONDS" \
  claude --print \
  --output-format text \
  --no-session-persistence \
  --effort "$CLAUDE_REVIEW_EFFORT" \
  --allowedTools Bash,Read,Glob,Grep,LS \
  --disallowedTools Edit,Write,NotebookEdit \
  < "$PROMPT_FILE" > "$OUTPUT_FILE" 2>&1
CLAUDE_STATUS=$?
set -e

if [[ "$CLAUDE_STATUS" -ne 0 ]] || grep -qiE 'not logged in|please run /login|authentication failed|auth(entication)? error|unauthorized|invalid api key|api key.*missing' "$OUTPUT_FILE"; then
  EXIT_STATUS="$CLAUDE_STATUS"
  if [[ "$EXIT_STATUS" -eq 0 ]]; then
    EXIT_STATUS=2
  fi
  BLOCK_REASON="claude exited with status $CLAUDE_STATUS"
  if [[ "$CLAUDE_STATUS" -eq 124 || "$CLAUDE_STATUS" -eq 137 ]]; then
    BLOCK_REASON="claude review timed out after ${CLAUDE_REVIEW_TIMEOUT_SECONDS}s"
  elif grep -qiE 'not logged in|please run /login|authentication failed|auth(entication)? error|unauthorized|invalid api key|api key.*missing' "$OUTPUT_FILE"; then
    BLOCK_REASON="claude authentication failed"
  fi
  {
    echo "# Claude Level0 Review Blocked"
    echo
    echo "- timestamp: $STAMP"
    echo "- repo: \`$ROOT\`"
    echo "- branch: \`$BRANCH\`"
    echo "- head: \`$HEAD_SHA\`"
    echo "- claude_exit_status: $CLAUDE_STATUS"
    echo "- block_reason: $BLOCK_REASON"
    echo "- claude_review_effort: $CLAUDE_REVIEW_EFFORT"
    echo "- claude_review_timeout_seconds: $CLAUDE_REVIEW_TIMEOUT_SECONDS"
    echo "- latest_successful_review: ${LATEST_SUCCESS:-none}"
    echo "- latest_successful_review_age_minutes: $LATEST_SUCCESS_AGE_MIN"
    echo
    echo "## Result"
    echo
    echo "Claude Code review did not complete and must not be counted as a successful review."
    echo
    echo "## Claude Output"
    echo
    echo '```text'
    cat "$OUTPUT_FILE"
    echo '```'
    echo
    echo "## Required Follow-Up"
    echo
    echo "Restore WSL Claude Code login or credentials, then rerun:"
    echo
    echo '```bash'
    echo "scripts/run_claude_level0_review.sh"
    echo '```'
  } > "$BLOCKED_REPORT"
  echo "Claude review blocked. Report: $BLOCKED_REPORT" >&2
  exit "$EXIT_STATUS"
fi

{
  echo "# Claude Level0 Full Review"
  echo
  echo "- timestamp: $STAMP"
  echo "- repo: \`$ROOT\`"
  echo "- branch: \`$BRANCH\`"
  echo "- head: \`$HEAD_SHA\`"
  echo "- latest_successful_review_before_this_run: ${LATEST_SUCCESS:-none}"
  echo "- latest_successful_review_age_minutes_before_this_run: $LATEST_SUCCESS_AGE_MIN"
  echo
  cat "$OUTPUT_FILE"
} > "$REPORT"

echo "Claude review saved to $REPORT"
