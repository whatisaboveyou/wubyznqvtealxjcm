# Level0 Question Authoring And Quality Workflow

本文档说明本仓库扩充 CANN Bench Level0 题库时的完整出题工作流，以及如何通过脚本门禁、独立 reference、manifest、Claude Code 复评和 Git 同步来保证题目质量。

Level0 的含义是不区分难度等级，但不是降低质量标准。每个题目都必须保持 CANN Bench 原始结构：一个算子或问题对应 `tasks/level0/<task_name>/` 下的一个独立目录，并包含 `cases.csv`、`cases.yaml`、`desc.md`、`golden.py`、`proto.yaml` 五件套。

## 质量目标

出题目标不是单纯堆数量，而是生成可训练、可审计、可复现的数据。一个题目进入默认 Level0 训练集之前，需要同时满足这些目标：

1. 结构正确：目录结构与原始 CANN Bench Level0 一致，没有候选 bank、临时 marker、缓存目录或额外文件混入题目目录。
2. 语义可追溯：题目的 `SOURCE_SYMBOL` 来自已审阅的上游算子或已接受的本地 legacy reference，并在 manifest 中记录 reference 范围、上游锚点和残余风险。
3. case 有多样性：每个题目的公开 case 不应只改变首维 batch/token；shape、dtype、attrs 需要覆盖真实算子的关键分支。
4. 不重复：目录内 case 不能重复，跨目录也不能出现忽略首维后完全相同的 case signature。
5. 有独立数值验证：`golden.py` 的输出需要和 `tasks/level0/verify_level0_cases.py` 中独立 CPU reference 对齐，而不是只验证函数能跑。
6. 风险边界诚实：如果没有真实 Ascend/NPU 环境验证，就必须保留 `hardware_aligned=false`，不能把 CPU reference 说成硬件真值。
7. 可被专家复查：每批新增题都要留下 manifest、审计结果、验证命令、Claude Code 评审报告和提交记录。

## 上游算子选择

出题前先从上游仓库或已有题库中定位真实算子，而不是随机组合 shape。当前训练就绪 allowlist 主要来自这些方向：

- LoRA serving：`bgmv_expand`、`sgmv_expand`、`sgmv_shrink`
- Normalization/quant：`npu_rms_norm_dynamic_quant`
- Retrieval/sparse indexing：`npu_hamming_dist_top_k`
- State space / sequence：`causal_conv1d_fn`
- KV/cache epilogue：`indexer_compress_epilog_v2`、`kv_compress_epilog`
- Speculative decoding：`npu_ngram_spec_decode`
- MoE scheduling：`eplb_greedy`
- Diffusion sparse attention：`bsa_sparse_attention_v3`

新增 source symbol 前必须先做三件事：

1. 找到上游锚点，例如 Python wrapper、C++ binding、meta shape 推导或官方示例。
2. 写清楚 CPU reference 的语义范围，至少包括输入含义、输出含义、关键 attrs 和不覆盖的硬件行为。
3. 把该 source symbol 加入 `scripts/build_level0_training_manifest.py`、`scripts/audit_level0_quality.py` 和 `tasks/level0/verify_level0_cases.py` 的对应 allowlist/reference 逻辑。

如果一个算子只有名字或 shape，没有可信 reference，就只能留在候选池，不能进入默认训练集。

## 题目物化流程

标准流程如下：

1. 从候选 bank 或新构造脚本中选择 source symbol 和生成计划。
2. 通过物化脚本生成 `tasks/level0/<task_name>/` 目录。
3. 对每个题目生成五件套：
   - `desc.md`：面向模型的任务说明。
   - `proto.yaml`：算子元信息、输入输出 schema、类别。
   - `cases.yaml`：结构化公开测试点，包含 shape、dtype、value_range、attrs。
   - `cases.csv`：同一批 case 的表格视图，便于快速审阅。
   - `golden.py`：题目入口函数，只保留薄 wrapper，调用共享 materialized runtime 或本地 reference。
4. 运行修复和多样化逻辑，确保 shape 合理、optional input 表达清楚、attrs 被实际消费。
5. 刷新训练 manifest。

常用命令形态如下：

```bash
PYTHONDONTWRITEBYTECODE=1 $LEVEL0_PYTHON scripts/promote_level0_training_ready_bank_records.py \
  --apply \
  --bank /path/to/cann_extreme_5000.jsonl \
  --plan npu_hamming_dist_top_k=40,npu_ngram_spec_decode=40,eplb_greedy=40

PYTHONDONTWRITEBYTECODE=1 $LEVEL0_PYTHON scripts/build_level0_training_manifest.py
```

实际计划要根据当前 manifest 分布、Claude 风险项和 cross-dir duplicate gate 的 dry-run 结果来定，不能为了数量强行绕过去重。

## Case 多样性策略

case 多样性必须围绕真实神经网络或推理服务场景，而不是随机 shape 拼接。构造时优先覆盖这些维度：

- RMSNorm/dynamic quant：hidden size、epsilon、smooth scale 是否存在、beta 是否存在、量化饱和边界。
- LoRA：rank、adapter id、slice offset、slice size、segment 边界、无效 adapter 跳过。`sgmv_expand` 和 `sgmv_shrink` 必须为 `lora_indices`、`seq_len` 这类小控制张量写入显式 `input_values`，并保证 `sum(seq_len) == x.shape[0]`；目录或 note 标记 `empty_segment` 时，公开 case 至少包含一个 0 长度 segment。
- Hamming top-k：packed words、block 数、topN、sink/recent、mask、block table、tie-breaking。
- KV/cache epilogue：slot 数、group 数、D 维、layout、quant mode、round scale flag、quant group size。
- Ngram spec decode：batch、context length、vocab size、min/max n、k、all rejected、discard mask。
- EPLB/MoE：device 数、expert 数、world size、max move、redundant、algorithm type、负载平局。
- BSA sparse attention：batch、heads、seq len、head dim、pool size、sparsity、scale、protect first frame、mask optionality。

脚本层面使用两类 signature：

- 完整 `case_key`：判断同一题目目录内 20 个 case 是否重复。
- 忽略首维的 `case_key(ignore_first_dim=True)`：判断 case 是否只是 batch/token 维不同，以及跨目录是否重复。

signature 必须包含 `input_values`。如果两个 case 的 shape 一样但分段控制值不同，它们对训练和验证语义并不等价；如果 signature 忽略这些小控制张量，训练切分和重复检测都会低估泄漏风险。

一个题目的 20 个公开 case 如果忽略首维后只有 3 个以内的唯一签名，会被视为 weak diversity。跨目录如果出现同一个忽略首维后的签名，也会被视为重复训练信号，需要跳过或重新生成。

## Manifest 分层

`docs/level0_training_manifest.jsonl` 是训练入口的保守清单，不替代 benchmark 原始目录结构。manifest 中每条记录至少要表达：

- `task`：对应 `tasks/level0/<task_name>`。
- `tier`：`training_ready`、`legacy_reference`、`semantic_review` 或其他审阅态。
- `source_symbol`：算子来源。
- `category`：题目类别，用于分布统计。
- `reference_scope`：当前是 CPU reference、legacy golden，还是未审阅。
- `hardware_aligned`：没有 Ascend/NPU 实机验证时必须是 `false`。
- `semantic_risk`：训练和评审时必须看到的残余风险。
- `upstream_anchors`：推导 reference 时检查过的上游文件。
- `upstream_anchor_refs`：每个非 legacy 上游锚点对应的 repo、URL、commit、path；只有裸路径不再满足训练数据追溯要求。

`docs/level0_training_manifest_summary.md` 负责给人快速看总量、tier 分布和 source symbol 分布。`docs/level0_materialized_reference_semantics.md` 负责说明每个 source symbol 的 reference 范围、硬件风险和当前分布状态。每次新增或删除题目后，这三个文件必须同步。

`docs/level0_training_distribution_report.md` 是单独的数据分布证据，覆盖 source/category/family、dtype、attrs、optional input、shape rank pattern 和忽略首维后的 shape signature 统计。训练数据评审时不要只看 manifest 总数；必须同时看这份分布报告，确认没有被少数 source family、少数 dtype 或重复 shape 模式支配。

manifest summary 必须同时列出 default training source allowlist 和 reserved semantic-review source symbols。reserved symbol 只是未来候选来源，不能因为脚本识别了 `SOURCE_SYMBOL` 就自动进入默认 `tasks/level0` 训练目录；必须先补齐 reference 语义审阅、风险标签和 verifier 证据，再晋级到 reviewed allowlist。

## 训练策略与切分

专家评审建议不要把 Level0 题目当作无权重随机语料使用。每次 manifest 刷新后，还要生成训练策略文件：

```bash
PYTHONDONTWRITEBYTECODE=1 $LEVEL0_PYTHON scripts/build_level0_training_policy.py
PYTHONDONTWRITEBYTECODE=1 $LEVEL0_PYTHON scripts/export_level0_training_prompts.py \
  --jsonl-out docs/level0_training_prompt_sample.jsonl \
  --summary-out docs/level0_training_prompt_summary.md \
  --sample-per-source 1 \
  --name-view canonical
PYTHONDONTWRITEBYTECODE=1 $LEVEL0_PYTHON scripts/export_level0_training_prompts.py \
  --default-training-mainset \
  --sample-per-source 0 \
  --jsonl-out /tmp/level0_training_prompts.train.jsonl \
  --summary-out /tmp/level0_training_prompt_train_summary.md \
  --name-view canonical
PYTHONDONTWRITEBYTECODE=1 $LEVEL0_PYTHON scripts/audit_level0_training_artifacts.py --strict \
  --default-training-prompt-export /tmp/level0_training_prompts.train.jsonl
```

该脚本会生成：

- `docs/level0_training_policy.jsonl`：逐题训练策略，包含 `canonical_task_id`、`task_split`、`sample_weight`、`file_weights`、case-level shape holdout、风险字段和训练备注。
- `docs/level0_training_policy_summary.md`：训练切分、权重分布和风险备注汇总。
- `docs/level0_training_prompt_sample.jsonl`：按 source 抽样的 canonical prompt 样本，user prompt 显式包含 `desc.md`、`proto.yaml`、`cases.yaml`、`cases.csv`、`golden.py` 五个文件段落。
- `docs/level0_training_prompt_summary.md`：prompt schema、抽样覆盖、prompt 尺寸和完整导出命令。
- `/tmp/level0_training_prompts.train.jsonl`：默认训练主集导出视图，只包含 `task_split=train` 且 `default_training_filter.include_by_default=true` 的记录；不要把评审样本或 eval split 直接当默认训练主集。

默认训练主集导出必须是完整主集，脚本会拒绝在 `--default-training-mainset` 模式下使用 `sample_per_source` 抽样或 `limit` 截断。需要抽样检查时，使用 review/custom export，不要把抽样文件命名或描述为默认训练主集。

训练策略和 prompt sample 生成后必须运行 `scripts/audit_level0_training_artifacts.py --strict --default-training-prompt-export /tmp/level0_training_prompts.train.jsonl`。它会核对 `tasks/level0`、manifest、policy、prompt sample、完整默认训练主集导出和最新 verifier 日志是否一致，并检查 `risk_fields`、case split、source/category cap、wrapper/legacy 权重、canonical id 防泄漏、prompt 五件套 hash 等训练入库条件。这个脚本通过前，不能把当前快照描述为训练候选集已准备好。

提交或推送前建议直接运行 `scripts/check_level0_training_ready.sh`。该脚本会检查最近成功 Claude 评审是否仍在 60 分钟窗口内，重新导出 review sample 和完整默认训练主集，并把结构审计、训练产物审计、脚本语法检查和 diff 空白检查串起来。涉及 `tasks/level0` 题目内容变更时使用 `scripts/check_level0_training_ready.sh --full-verify`，同步刷新并校验 full verifier 日志。

默认策略遵循这些原则：

- 默认训练主集只使用 `default_training_filter.include_by_default=true` 的记录；该字段同时要求 `training_ready=true`、source 在 reviewed allowlist 内，并且 `task_split=train`。
- 保留 `reference_scope`、`hardware_aligned`、`semantic_risk`、`upstream_anchors`，让模型学习风险边界。
- 保留 `upstream_anchor_refs`，让模型训练视图和离线审计都能看到上游 repo、URL、commit、path。
- 对默认训练主集内的高占比非 legacy `source_symbol` 做 share cap，防止模型把 Level0 等同于少数 source family。
- 对默认训练主集内的 `LoraServing` 做总占比 cap。
- 在每条 policy 记录中保留 `share_controls`，同时记录原始 source/category 占比和默认训练主集加权后的有效占比；训练端应以加权后的 `effective_source_share`、`effective_lora_serving_share` 验证 cap 是否真正生效。legacy local golden 是独立上采样样例，不按普通非 legacy source cap 处理。
- materialized `golden.py` wrapper 降权，legacy local `golden.py` 上采样。
- 生成 `canonical_task_id`，用于不希望模型依赖长目录名的评测版本；该 ID 必须来自稳定哈希打散排列，不能沿用 manifest/raw task name 顺序，否则同一 source family 会形成连续编号泄漏。
- 同时提供 `eval_intra_source`、`eval_cross_source` 和按忽略首维 signature 的 case-level holdout。

`scripts/audit_level0_training_artifacts.py --strict` 会检查 canonical id 是否连续、是否使用稳定哈希打散策略，以及按 canonical id 排序后 source/category 是否出现长段连号。当前门禁要求最长连续 source run 不超过 25、最长连续 category run 不超过 35；正常重建 policy 后实际 run 应远低于该上限。

同一个审计还会检查三层 split 语义：至少存在完整 source family 的 `eval_cross_source` holdout；非 cross-source 的 source family 如果题目数不少于 10，`eval_intra_source` 占比必须在 5% 到 20% 之间；每题 `eval_case_ids` 必须和 `case_split_counts.eval_shape_signature` 一致，并保持 5% 到 50% 的 case-level shape holdout。这样训练/验证不会退化成随机切分。

`scripts/export_level0_training_prompts.py` 生成的是训练视图，不替代 CANN Bench 原始目录。默认 `--name-view canonical` 会把 prompt 中的文件路径渲染成 `tasks/level0/<canonical_task_id>/...`，并把文件正文里精确出现的 raw task name 替换成 `canonical_task_id`，避免 raw 目录名里的 dtype/shape/source 信息泄漏；完整 raw task name 只作为 JSONL 顶层 `provenance` 供离线追踪，不应作为模型输入字段。训练端默认只消费 `messages` 字段。

prompt 的 assistant target 必须携带 `training_usage_boundary`：允许用途包括 Level0 题目生成、proto/cases/golden 对齐、CPU reference reasoning、case 生成和 reviewer/risk classifier 训练；禁止用途包括 standalone 高性能 AscendC 解法数据、硬件性能标签数据和无权重随机 SFT 语料。`scripts/audit_level0_training_artifacts.py --strict` 会检查这些边界字段是否进入每条 prompt target。

policy 和 prompt target 还必须携带 `reviewed_source_symbol` 与 `default_training_filter`。默认训练主集只应接收 `default_training_filter.include_by_default=true` 的题；eval holdout 即使 `training_ready=true` 也不能混入默认训练主集。任何不在 allowlist 的 source_symbol 必须先进入评审流程，不能直接混入默认训练集。

`scripts/audit_level0_quality.py --strict` 还会把 reserved semantic-review source symbol 视为默认目录污染并失败。这样未来扩题时，W8A8 quant、recurrent gated delta、KV sparse attention 等候选来源必须先单独评审，而不是被已有 wrapper 机制顺手 materialize 到训练主集。

legacy local golden 题可以作为 reviewed allowlist 内的训练样本，但训练端必须保留 `reference_scope=local_legacy_golden`。这类题用于补充独立本地参考实现，不应和 `reference_scope=cpu_reference` 的物化 wrapper 题混成同一类硬件或上游真值。

## 强制审计门禁

每批题目物化后，先跑严格结构审计：

```bash
$LEVEL0_PYTHON scripts/audit_level0_quality.py --strict --json-out /tmp/level0_quality.json
```

审计必须满足：

- `missing_required_dirs = 0`
- `bank_exists = false`
- `materialized_markers = 0`
- `duplicate_case_dirs = 0`
- `weak_case_dirs_ignore_first_dim_le_3 = 0`
- `duplicate_signature_groups = 0`
- `reference_unready_dirs = 0`
- `unhandled_attr_dirs = 0`
- `entrypoint_import_failures = 0`
- `entrypoint_name_mismatches = 0`
- `materialized_metadata_failures = 0`
- `proto_attr_type_mismatch_dirs = 0`
- `segment_value_mismatch_dirs = 0`

`proto.yaml` 中的 scalar attrs 类型必须和 `cases.yaml` 的实际语义一致。`*_present`、`*_flag` 这类开关字段应写成 `int` 并使用 0/1 风格值；真正的连续数值参数如 `epsilon`、`scale`、`sparsity` 才写成 `float`。这条检查可以防止模型从训练数据中学到错误 schema，例如把 `smooth_scale_present` 或 `round_scale_flag` 当作浮点参数。

同时要检查没有临时文件混入：

```bash
find tasks/level0 scripts -name __pycache__ -type d -print
find . -maxdepth 1 -name 'level0_training_manifest*' -print
find tasks/level0 -name .materialized_from_level0_bank -print
find tasks/level0 -maxdepth 1 -type d -name 'cann_extreme_training_bank*' -print
```

任意一项不为 0，都不能提交该批题目。

## 数值验证门禁

结构审计通过后，跑全量公开 case 数值验证：

```bash
PYTHONDONTWRITEBYTECODE=1 $LEVEL0_PYTHON tasks/level0/verify_level0_cases.py
PYTHONDONTWRITEBYTECODE=1 $LEVEL0_PYTHON scripts/audit_level0_training_artifacts.py --strict \
  --default-training-prompt-export /tmp/level0_training_prompts.train.jsonl
```

这个 verifier 做的事情是：

1. 从每个 `cases.yaml` 生成 deterministic CPU tensor。
2. 动态加载对应目录的 `golden.py`。
3. 根据 `SOURCE_SYMBOL` 找到独立 CPU reference。
4. 比较 output shape、dtype、有限性、确定性和数值误差。
5. 汇总 `verified level0 cases`、`reference_checked`、`executable_checked`、`max_abs_diff`。

合格标准是：

- 所有公开 case 都执行成功。
- `reference_checked` 覆盖全部训练就绪 case。
- `max_abs_diff` 在当前 source symbol 的容忍范围内。
- 没有只靠 smoke test 的新题混入 training-ready。

需要特别强调：该验证证明的是 CPU reference 一致性。没有 `torch_npu`、`npu-smi` 或真实 Ascend kernel 执行记录时，不能把结果升级成硬件等价。

## 硬件验证边界

如果本地或远端环境没有 Ascend/NPU 工具链，必须记录为未完成。例如：

```bash
command -v npu-smi || true
python3 -c 'import torch; print(torch.__version__)'
python3 -c 'import torch_npu; print("torch_npu ok")'
```

如果只能得到 CPU torch、CUDA torch，或没有 `torch_npu`，则：

- manifest 中继续保留 `hardware_aligned=false`。
- 语义文档中保留硬件探测日志。
- Claude review 和提交说明中明确“CPU reference 已验证，NPU bit-for-bit 未证明”。

只有在真实 Ascend/NPU 环境中运行代表性 case，并记录相同输入下硬件输出和 reference 的误差后，才能考虑把某些记录提升为 hardware-aligned。

## Claude Code 复评流程

Claude Code 复评是持续出题和修题过程中的独立审查环节。活跃工作期间必须至少每 1 小时触发一次全量只读评审；新增、删除或重写题目、修改 shared runtime/verifier/audit/manifest 逻辑、修复审计或数值验证失败后，也要立即补充一次复评。这个门禁不能只放在提交前执行。

评审范围默认覆盖当前仓库中所有与 Level0 数据相关的内容：

- `tasks/level0/` 下全部题目目录。
- `docs/level0_*` 训练 manifest、训练策略、reference semantics 和质量流程文档。
- `scripts/` 下生成、修复、审计、manifest 和训练策略脚本。
- `tasks/level0/verify_level0_cases.py` 和最新验证日志。
- 当前未提交 diff、source/category 分布和硬件探测结论。

评审方式：

优先使用统一脚本执行，避免不同 agent 手写 prompt 时漏掉范围或门禁：

```bash
LEVEL0_PYTHON=$LEVEL0_PYTHON scripts/run_claude_level0_review.sh
```

脚本会自动收集当前分支、HEAD、工作区状态、题目数量、manifest/policy 行数、最新 verifier 日志和上一次成功 Claude review 时间，并要求 Claude Code 只读检查，不修改文件。成功报告写入 `reports/claude_level0_reviews/claude_level0_review_<timestamp>.md`。

脚本内置的评审要求包括：

1. 覆盖 `tasks/level0/`、`docs/level0_*`、关键 `scripts/` 和 verifier 日志。
2. 要求 Claude Code 运行或检查 strict audit、verifier 日志和 source family 分布。
3. 要求 Claude Code 抽查 LoRA serving、DiffusionSparseAttention、MoeScheduler、NormalizationFusion、RetrievalSampling、SamplerSpecDecode、DsaSparseIndex、StateSpaceGdn 和 legacy local golden。
4. 要求输出 `PASS`、`PASS_WITH_RISKS`、`NEEDS_FIX` 或 `FAIL`。
5. 要求 Claude Code 明确说明是否满足“距离上次 Claude review 不超过 1 小时”的节奏要求，以及没有真正全量检查时的剩余风险。

如果 Claude Code CLI 未登录、超时或返回工具错误，该次尝试只算失败记录，不算完成复评。失败日志可以保存到 `reports/claude_level0_reviews/`，但提交说明中必须明确“Claude review blocked”，并尽快恢复登录后重新跑完整评审。不能把失败尝试描述为 Claude 已评审通过。

脚本失败时会写入 `reports/claude_level0_reviews/claude_level0_review_blocked_<timestamp>.md` 并非零退出。该 blocked 报告只证明尝试过复评，不证明复评通过。

脚本中的 prompt 要长期覆盖以下模板意图：

```text
You are reviewing the current Level0 CANN Bench materialized task snapshot.
Review only; do not modify files.

Context:
- Branch: codex/fix-level0-4000-materialized.
- This diff adds <N> task dirs across: <source symbol counts>.
- Manifest says <total> task dirs: <training_ready> training_ready and <legacy> legacy_reference.
- Strict audit passed with: duplicate_case_dirs=0, weak_case_dirs_ignore_first_dim_le_3=0,
  duplicate_signature_groups=0, reference_unready_dirs=0, unhandled_attr_dirs=0,
  entrypoint_import_failures=0, materialized_metadata_failures=0.
- Full verifier passed: verified level0 cases=<M>; reference_checked=<M>;
  executable_checked=0; max_abs_diff=<value>.
- Hardware probe has no Ascend/NPU path, so hardware_aligned remains false.

Checklist:
1. Confirm original CANN Bench Level0 directory style and five-file layout.
2. Check manifest summary and reference semantics consistency.
3. Sample new dirs across source symbols for golden/proto/cases wiring.
4. Confirm CPU-reference-only risk boundary is honest.
5. List blockers, risks, and next steps.

Return concise markdown with verdict PASS / PASS_WITH_RISKS / FAIL.
```

处理评审结论时按以下规则：

- `PASS`：可以提交，但仍需保留审计和验证证据。
- `PASS_WITH_RISKS`：可提交，但必须把风险写入文档或提交说明；如果风险可行动，下一轮优先修。
- `FAIL`：不能推送该批题目；先修 blocker，再重新跑审计、数值验证和 Claude 复评。

Claude Code 不是替代测试的工具。它负责从 reviewer 视角发现结构、文档、采样、风险表述和训练可用性问题；是否通过仍要以脚本门禁和数值验证为硬证据。

## Git 和多 Agent 协作

本项目默认使用 WSL 操作。多 agent 同时操作私有仓库时，必须遵守：

1. 开始前同步远端：

   ```bash
   git fetch origin codex/fix-level0-4000-materialized
   git rev-list --left-right --count HEAD...origin/codex/fix-level0-4000-materialized
   ```

2. 提交前再次确认远端没有被其他 agent 推进。
3. 尽量按文件级拆分工作。数据批次、文档批次、脚本修复批次不要混在一个提交里。
4. 不要提交未验证完成的数据目录。
5. 报告目录可能被 ignore，需要显式 `git add -f reports/claude_level0_reviews/<report>.md`。
6. 推送后确认本地和远端重新回到 `0 0`。

如果工作区里已有其他未完成改动，要只 stage 当前任务相关文件，避免把半验证数据混进文档或脚本提交。

## 批次完成定义

一个出题批次只有满足以下条件，才算可以进入私仓：

1. 题目已经按原始 Level0 结构物化到独立目录。
2. manifest 和 reference semantics 已刷新。
3. strict audit 全部通过。
4. 全量 verifier 全部通过。
5. 临时文件、缓存目录、bank 目录、marker 文件全部清理。
6. Claude Code 复评为 `PASS` 或 `PASS_WITH_RISKS`，且没有 blocker。
7. 提交前远端同步无偏离。
8. commit 只包含本批次相关文件。
9. push 成功后本地和远端同步。

如果缺少真实 Ascend/NPU 验证，该批次仍可作为 CPU-reference training-ready 候选进入私仓，但必须继续标记 `hardware_aligned=false`，并在专家评审中明确说明。

## 题目拒收标准

出现以下任一情况，题目不能进入默认训练集：

- 不是五件套目录，或混入额外执行文件/缓存文件。
- `SOURCE_SYMBOL` 不在已审阅 allowlist 中。
- `golden.py` 只是 generic fallback，没有独立 reference 对齐。
- `cases.yaml` 中 attrs 没有被 reference 消费。
- 20 个 case 只改变首维，忽略首维后唯一签名过少。
- 跨目录重复 signature。
- manifest 中 reference scope、hardware flag、semantic risk 不完整。
- Claude Code 评审给出 blocker。
- full verifier 失败或只做 smoke test。
- 没有记录硬件未验证风险，却声称硬件等价。

## 当前质量保证结论

这套流程能保证题目在结构、公开 case 多样性、CPU reference 一致性、manifest 可追溯性和 reviewer 可复查性上达到训练数据入库的最低标准。它不能替代真实 Ascend/NPU 硬件验证；硬件等价需要单独的 NPU smoke/full run 证据。

因此，当前质量承诺应表述为：

> 这些 Level0 题目经过结构审计、跨目录去重、公开 case 多样性检查、独立 CPU reference 数值验证和 Claude Code 复评；在没有 NPU 执行证据前，它们是 CPU-reference training-ready 数据，不是硬件等价 golden truth。
