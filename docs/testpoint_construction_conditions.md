# 测试点构造必要条件分析

本报告读取 `tasks/level1` 到 `tasks/level4` 的正式评测主集合，不包含 `bench_lab` 与 `examples/tasks`。每个测试点的显式构造参数来自对应算子目录的 `cases.yaml`，算子级约束来自 `proto.yaml`，精度语义来自 `golden.py`，性能锚点来自 `tasks/metadata/910b2.json`。

## 结论摘要

- 覆盖算子：53 个；覆盖测试点：1060 个。
- 每个算子固定 20 个测试点。
- 按层级统计：level1: 8 ops / 160 cases, level2: 16 ops / 320 cases, level3: 21 ops / 420 cases, level4: 8 ops / 160 cases
- 测试点的最小必要构造单元是：`operator + case_id + input_shape + dtype + attrs + value_range + note + metadata baseline/t_hw`。
- shape/dtype/attrs 必须同时满足 `cases.yaml` 的机器可读字段、`proto.yaml` 的 schema/shape_support、`golden.py` 的参考实现调用语义。
- 输入数据由评测器按 `case_id` 派生确定性种子生成；因此 `case_id` 是可复现性的必要条件，不只是展示编号。

## 全局必要条件

1. **目录与文件条件**：每个算子目录必须同时有 `proto.yaml`、`golden.py`、`desc.md`、`cases.yaml`、`cases.csv`；正式集合路径必须位于 `tasks/levelN/<op>/`。
2. **case 标识条件**：`case_id` 必须为整数并从 1 连续递增；评测内部会组合成 `<level>/<op>_<case_id>`，用于确定性随机种子、报告、profile 归档和 metadata 查找。
3. **输入结构条件**：`input_shape` 必须是顶层输入列表，顺序与 `proto.yaml.operator.inputs` 一致；可选输入用 `null` 占位，TensorList 用更深一层的 shape list 表达。
4. **dtype 条件**：`dtype` 必须能映射到评测器支持的 torch dtype；单值列表可广播到多个输入，嵌套 TensorList/RNN 权重可用嵌套 dtype；可选输入可用 `null`。
5. **取值条件**：`value_range` 必须能被输入生成器解析为 `[min,max]`、逐输入 range、特殊 `[nan,nan]`、`[-inf,inf]`、`[0,0]` 或可选输入占位；整型 range 需要是合法闭区间。
6. **属性条件**：`attrs` 的键必须与 `proto.yaml.operator.attrs`/schema 对齐；缺省属性只能依赖 golden/proto 中已有默认值。
7. **数学合法性条件**：索引、分类标签、卷积通道、归约维度、TopK 的 k、attention head/seq 布局等必须满足算子定义；这些条件通常写在 `proto.shape_support`、`desc.md` 或 `golden.py` 参数说明中。
8. **性能评分条件**：每个测试点需要能在 `tasks/metadata/910b2.json` 找到 `baseline_perf_us` 与 `t_hw_us`；若 baseline 缺失或小于等于 0，功能仍可测，但性能分会退化或不可靠。

## 性能锚点检查

- metadata 缺失测试点：0
- `t_hw_us <= 0` 测试点：0
- `baseline_perf_us <= 0` 测试点：138

| 算子 | baseline_perf_us<=0 的 case_id |
|---|---|
| `level3/dilation_2d` | 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20 |
| `level3/engram_gate_fusion` | 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20 |
| `level3/mhc_sinkhorn` | 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20 |
| `level3/nms` | 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20 |
| `level3/strided_slice` | 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20 |
| `level4/gru` | 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20 |
| `level4/mla` | 3, 6, 14 |
| `level4/mla_prolog` | 11, 12, 13, 19, 20 |
| `level4/sparse_flash_attention` | 1, 2, 3, 4, 5, 6, 7, 8, 19, 20 |

## 算子级构造必要条件索引

| Level/Op | proto name | category | shape 必要条件 | 输入 dtype 支持 | attrs 必要条件 | case 覆盖摘要 | 校验发现 |
|---|---|---|---|---|---|---|---|
| `level1/exp` | Exp | Elementwise | 输入任意维度，输出与输入相同shape | bfloat16, float16, float32 | base: float (default=-1.0; 指数底数，-1.0表示使用自然底数e，正值表示自定义底数)<br>scale: float (default=1.0; 输入缩放因子)<br>shift: float (default=0.0; 输入偏移量) | 规模: S×13, M×5, L×2<br>形态: 对齐×20, 非对齐×15, 质数×6<br>特殊: 边界×2, inf×1, nan×1, 零值×1 | OK |
| `level1/foreach_addcdiv_scalar` | ForeachAddcdivScalar | FusedComposite | 输入 shape 必须一致 | bfloat16, float16, float32 | scalar: float (required=True; 缩放因子) | 规模: M×14, L×4, S×2<br>形态: 对齐×20, 非对齐×15, 质数×6<br>特殊: 边界×2, inf×1, nan×1, 零值×1 | OK |
| `level1/foreach_norm` | ForeachNorm | Reduction | 输入 ND 格式 | bfloat16, float16, float32 | scalar: float (required=True; 范数阶数) | 规模: S×10, M×8, L×2<br>形态: 对齐×20, 非对齐×15, 质数×6<br>特殊: 边界×2, inf×1, 零值×1 | OK |
| `level1/gelu` | Gelu | Elementwise | 输入 0-8 维 | bfloat16, float16, float32 | approximate: str (default=none; GELU 近似计算算法，可选值：'none'(精确计算) 或 'tanh'(tanh 近似)) | 规模: S×13, M×5, L×2<br>形态: 对齐×20, 非对齐×15, 质数×6<br>特殊: 边界×2, inf×1, nan×1, 零值×1 | OK |
| `level1/masked_scale` | MaskedScale | MaskPredicate | 输入x、mask、输出y的shape需一致 | bfloat16, float16, float32, int8, uint8 | scale: float (required=False; default=1.0; 缩放因子) | 规模: S×11, M×6, L×3<br>形态: 对齐×20, 非对齐×15, 质数×6<br>特殊: 边界×2, inf×1, nan×1, 零值×1 | OK |
| `level1/mish` | Mish | Elementwise | 输入0-8维 | bfloat16, float16, float32 | - | 规模: S×13, M×5, L×2<br>形态: 对齐×20, 非对齐×15, 质数×6<br>特殊: 边界×2, inf×1, nan×1, 零值×1 | OK |
| `level1/sigmoid` | Sigmoid | Elementwise | 输入ND格式 | bfloat16, float16, float32 | - | 规模: S×13, M×5, L×2<br>形态: 对齐×20, 非对齐×15, 质数×6<br>特殊: 边界×2, inf×1, nan×1, 零值×1 | OK |
| `level1/swi_glu` | SwiGlu | Elementwise | 单输入,在指定 dim 上拆分成两等份;该 dim 的 size 必须是偶数 | bfloat16, float16, float32 | dim: int64 (required=False; default=-1; 拆分维度,默认为最后一维) | 规模: S×13, M×5, L×2<br>形态: 对齐×20, 非对齐×15, 质数×7<br>特殊: 边界×2, inf×1, nan×1, 零值×1 | OK |
| `level2/apply_adam_w` | ApplyAdamW | FusedComposite | var/m/v/grad: 1-8 维 | bfloat16, float16, float32 | lr: float (required=True; 学习率)<br>beta1: float (required=True; 一阶矩估计的指数衰减率 (默认 0.9))<br>beta2: float (required=True; 二阶矩估计的指数衰减率 (默认 0.999))<br>weight_decay: float (required=True; 权重衰减系数（解耦）)<br>epsilon: float (required=False; default=1e-8; 数值稳定常数)<br>step: int (required=False; default=1; 当前优化步数 t，用于偏置校正分母 (1 - beta^t)；下游可由此换算 beta_power)<br>maximize: bool (required=False; default=False; 是否最大化目标函数（默认最小化）) | 规模: M×10, L×6, S×4<br>形态: 对齐×20, 非对齐×15, 质数×6<br>特殊: 边界×1, inf×1, nan×1, 零值×1 | OK |
| `level2/apply_rotary_pos_emb` | ApplyRotaryPosEmb | FusedComposite | query: (batch_size, seq_len, num_heads, head_dim) 或 (batch_size, num_heads, seq_len, head_dim)<br>key: 同 query<br>cos: (seq_len, head_dim/2) 或 (batch_size, seq_len, head_dim/2)<br>sin: (seq_len, head_dim/2) 或 (batch_size, seq_len, head_dim/2)<br> | bfloat16, float16, float32 | layout: int (required=False; default=0; 输入布局 (0: [B,S,N,D], 1: [B,N,S,D]))<br>rotaryMode: string (required=False; default=half; 旋转模式 ("half": 连续半分式，"interleaved": 交错式)) | 规模: M×11, L×5, S×4<br>形态: 对齐×20, 非对齐×18, 质数×13<br>特殊: broadcast×19, 边界×2, inf×1, nan×1, 零值×1 | OK |
| `level2/arg_max` | ArgMax | SortSelect | 输入支持 0-8 维 | bfloat16, float16, float32, int32, int64 | dim: int64 (required=True; 计算 argmax 的维度)<br>keepdim: bool (required=False; default=False; 是否保留约简维度) | 规模: S×12, M×4, L×4<br>形态: 对齐×20, 非对齐×14, 质数×7<br>特殊: 边界×2, inf×1, nan×1, 零值×1 | OK |
| `level2/cross_entropy_loss` | CrossEntropyLoss | NumericalStable | input: (N, C) 或 (N, C, d1, d2, ...) - channel_first 约定，C 为类别维度<br>target: (N,) 或 (N, d1, d2, ...) 硬标签，或 (N, C) 软标签<br> | bfloat16, float16, float32, int64 | reduction: string (required=False; default=mean; 损失聚合方式 ('none' \| 'mean' \| 'sum'))<br>ignore_index: int (required=False; default=-100; 忽略的标签索引（不影响损失计算）) | 规模: S×11, M×7, L×2<br>形态: 对齐×20, 非对齐×15, 质数×6<br>特殊: 边界×2 | OK |
| `level2/cummin` | Cummin | Reduction | 输入输出shape相同 | bfloat16, float16, float32, int32 | dim: int64 (required=True; 计算累积最小值的轴) | 规模: S×12, M×5, L×3<br>形态: 对齐×20, 非对齐×14, 质数×6<br>特殊: 边界×2, inf×1, nan×1, 零值×1 | OK |
| `level2/dynamic_quant` | DynamicQuant | FusedComposite | 输入 x: 2-8 维（NPU API 硬性要求 ≥ 2 维）；输出 y: 同 x；输出 scale: x.shape[:-1] | bfloat16, float16 | - | 规模: S×13, M×4, L×3<br>形态: 对齐×20, 非对齐×14, 质数×7<br>特殊: 边界×2, inf×1, nan×1, 零值×1 | OK |
| `level2/gather` | Gather | IndexGather | x 与 index 维度数相同；index.shape 除 dim 维外其余维度 <= x 对应维度，<br>输出 shape 与 index.shape 完全一致<br> | bfloat16, float16, float32, int32, int64, int8 | dim: int64 (required=False; default=0; gather 操作的维度索引（torch.gather 的 dim 参数）) | 规模: S×8, M×8, L×4<br>形态: 对齐×20, 非对齐×14, 质数×6<br>特殊: 边界×2, inf×1, nan×1, 零值×1 | OK |
| `level2/gcd` | Gcd | Broadcast | 输入支持广播 | int16, int32, int64 | - | 规模: S×9, M×7, L×4<br>形态: 对齐×20, 非对齐×15, 质数×5<br>特殊: broadcast×7, 零值×1 | OK |
| `level2/grid_sampler_3d` | GridSampler3D | FusedComposite | 输入 5D (N, C, D, H, W) | float16, float32 | interpolation_mode: string (required=False; default=bilinear; 插值模式 ('bilinear': 三线性 (5D 输入下 PyTorch 的 'bilinear' 实际即 trilinear)，'nearest': 最近邻)。不支持 'bicubic'（PyTorch 5D grid_sample 限制）)<br>padding_mode: string (required=False; default=zeros; 填充模式 ('zeros': 零填充，'border': 边界填充，'reflection': 反射填充))<br>align_corners: BOOL (required=False; default=False; 是否对齐角点) | 规模: S×11, L×5, M×4<br>形态: 对齐×20, 非对齐×14, 质数×7<br>特殊: 边界×2, inf×1, nan×1, 零值×1 | OK |
| `level2/group_norm` | GroupNorm | Normalization | x (input): (N, C, ...) - N=batch size, C=通道数，后续为空间维度<br>gamma (weight): (C,) - 缩放参数<br>beta (bias): (C,) - 偏置参数<br> | bfloat16, float16, float32 | num_groups: int (required=True; 分组数)<br>epsilon: float (required=False; default=1e-5; 数值稳定性参数) | 规模: S×13, M×7<br>特殊: inf×1, nan×1 | OK |
| `level2/maximum` | Maximum | Broadcast | 输入支持广播 | bfloat16, float16, float32, int32, int64, int8 | - | 规模: S×9, M×7, L×4<br>形态: 对齐×20, 非对齐×14, 质数×5<br>特殊: broadcast×6, inf×1, nan×1, 零值×1, 边界×1 | OK |
| `level2/resize_bilinear` | ResizeBilinear | FusedComposite | x: [N, C, H, W]（仅 4D） | bfloat16, float16, float32 | output_size: ListInt (required=False; 输出尺寸 [output_height, output_width])<br>align_corners: bool (required=False; default=False; 是否对齐角点)<br>scale_factor: ListFloat (required=False; 缩放因子 [scale_height, scale_width]，与 output_size 互斥) | 规模: S×8, M×8, L×4<br>形态: 对齐×20, 非对齐×12, 质数×5<br>特殊: 边界×2, inf×1, nan×1, 零值×1 | OK |
| `level2/rms_norm` | RmsNorm | Normalization | x (input): (..., D) - 任意前导维度，最后一维为归一化维度 D<br>gamma (weight): (D,) - 缩放参数，shape 为输入最后一维大小<br> | bfloat16, float16, float32 | epsilon: float (required=False; default=1e-6; 数值稳定性参数) | 规模: M×11, S×8, L×1<br>形态: 对齐×1, 非对齐×1<br>特殊: inf×1, nan×1 | OK |
| `level2/scatter` | Scatter | ScatterUpdate | 输入 ND 格式 | bfloat16, float16, float32, int32, int64 | dim: Int (required=True; 沿哪个维度 scatter)<br>reduce: String (required=False; default=None; 聚合方式，可选值：null(update), 'add', 'multiply', 'amin', 'amax') | 规模: S×8, M×7, L×5<br>形态: 对齐×20, 非对齐×14, 质数×7<br>特殊: 边界×1, inf×1, nan×1, 零值×1 | OK |
| `level2/softmax` | Softmax | Normalization | x (input): 任意维度张量，沿 dim 指定的维度计算 Softmax<br> | bfloat16, float16, float32 | dim: Int (required=False; default=-1; 计算 Softmax 的维度) | 规模: S×9, M×7, L×4<br>形态: 对齐×20, 非对齐×15, 质数×7<br>特殊: inf×1, nan×1, 零值×1, 边界×1 | OK |
| `level2/unsorted_segment_sum` | UnsortedSegmentSum | ScatterUpdate | 输入ND格式 | bfloat16, float16, float32, int32, int64 | num_segments: INT (required=True; 段数量) | 规模: S×13, M×5, L×2<br>形态: 对齐×20, 非对齐×14, 质数×7<br>特殊: 边界×2, inf×1, nan×1, 零值×1 | OK |
| `level3/adaptive_avg_pool_3d` | AdaptiveAvgPool3D | Reduction | 输入[N, C, D, H, W] 5维张量 | bfloat16, float16, float32 | output_size: ListInt (required=True; 输出尺寸，格式为 [output_d, output_h, output_w]) | 规模: M×9, S×6, L×5<br>形态: 对齐×19, 非对齐×14, 质数×7<br>特殊: 边界×2, inf×1, nan×1, 零值×1 | OK |
| `level3/add_rms_norm_dynamic_quant` | AddRmsNormDynamicQuant | FusedComposite | x1: ND 格式 | bfloat16, float16 | epsilon: float (required=False; default=1e-6; epsilon 值) | 规模: M×9, L×6, S×5<br>特殊: 边界×1, inf×1, nan×1 | OK |
| `level3/conv_2d` | Conv2D | Contraction | x: [N, C_in, H, W], filter: [C_out, C_in, K_h, K_w] | bfloat16, float16, float32 | strides: ListInt (required=True; 步长)<br>pads: ListInt (required=True; 填充)<br>dilations: ListInt (required=False; default=[1, 1]; 膨胀率) | 规模: S×14, M×6<br>形态: 对齐×20, 非对齐×14, 质数×8<br>特殊: 边界×2, inf×1, nan×1, 零值×1 | OK |
| `level3/conv_3d_backprop_filter` | Conv3DBackpropFilter | Contraction | x: [N, C_in, D, H, W], grad: [N, C_out, D_out, H_out, W_out], filter_size: [C_out, C_in, K_d, K_h, K_w] | bfloat16, float16 | strides: ListInt (required=True; 步长)<br>pads: ListInt (required=True; 填充，6元素格式 [D_front, D_back, H_top, H_bottom, W_left, W_right])<br>dilations: ListInt (required=True; 膨胀率)<br>groups: Int (required=False; default=1; 分组数)<br>filter_size: ListInt (required=True; filter的shape [C_out, C_in/groups, K_d, K_h, K_w]) | 规模: S×11, M×8, L×1<br>形态: 对齐×20, 非对齐×17, 质数×10<br>特殊: 边界×2, inf×1, nan×1, 零值×1 | OK |
| `level3/depthwise_conv_2d` | DepthwiseConv2D | Contraction | x: [N, C, H, W], weight: [C, K_h, K_w], bias: [C]; 约束 groups == C | bfloat16, float16, float32 | kernelSize: ListInt (required=True; 卷积核大小)<br>stride: ListInt (required=True; 步长)<br>padding: ListInt (required=True; 填充)<br>dilation: ListInt (required=True; 膨胀率)<br>groups: Int (required=True; 分组数；depthwise 要求 groups == C（输入通道数）) | 规模: S×15, M×5<br>形态: 对齐×20, 非对齐×14, 质数×8<br>特殊: 边界×2, inf×1, nan×1, 零值×1 | OK |
| `level3/dequant_swiglu_quant` | DequantSwigluQuant | FusedComposite | x: [TokensNum, 2H]; 输出 y: [TokensNum, H], scale: [TokensNum] | bfloat16, float16, float32, int32 | activate_left: bool (required=False; default=False; False: SwiGLU = SiLU(B) * A，B 为 split 后的右半边<br>True : SwiGLU = SiLU(A) * B，A 为 split 后的左半边<br>) | 规模: M×8, L×8, S×4<br>形态: 对齐×20, 非对齐×8, 质数×4 | OK |
| `level3/dilation_2d` | Dilation2D | Contraction | 输入shape: [batch, height, width, depth]，输出shape根据padding和stride决定 | float16 | strides: listInt (required=True; 滑动窗口的步长 [1, stride_h, stride_w, 1]，首尾固定为1)<br>rates: listInt (required=True; 膨胀率 [1, rate_h, rate_w, 1]，首尾固定为1，用于空洞膨胀)<br>padding_mode: string (required=False; default=SAME; 填充模式：'SAME' 或 'VALID')<br>pads: listInt (required=False; default=[0, 0, 0, 0]; 填充值 [pad_top, pad_bottom, pad_left, pad_right])<br>ceil_mode: bool (required=False; default=False; 是否向上取整计算输出尺寸)<br>data_format: string (required=False; default=NHWC; 数据格式，如 'NHWC') | 规模: S×14, M×5, L×1<br>形态: 对齐×20, 非对齐×16, 质数×7<br>特殊: 边界×2, inf×1, nan×1, 零值×1 | case 1: baseline_perf_us<=0; case 2: baseline_perf_us<=0; case 3: baseline_perf_us<=0; case 4: baseline_perf_us<=0; case 5: baseline_perf_us<=0; case 6: baseline_perf_us<=0; ... 共 20 项 |
| `level3/engram_gate_fusion` | EngramGateFusion | VVFusion | keys/hidden_states: [B, L, HC, D]，value: [B, L, D]，norm*_weight: [HC, D]，conv_weight: [HC*D, 1, K]，conv_state (可选): [B, HC*D, (K-1)*dil] | bfloat16, float32 | hc_mult: int (required=False; default=4; hyper-connection 通道数 HC，须等于 keys.shape[2])<br>hidden_size: int (required=False; default=1024; 每通道隐层维度 D，须等于 keys.shape[3])<br>kernel_size: int (required=False; default=4; ShortConv 卷积核大小 K)<br>dilation: int (required=False; default=3; ShortConv 扩张率（max_ngram_size）)<br>norm_eps: float (required=False; default=1e-05; 所有 RMSNorm 的 epsilon) | 规模: demo_shape×1, single_token_decode×1, short_seq×1, medium_seq_single×1, medium_seq_batch×1, prefill_medium×1, long_ctx×1, large_batch×1, non_aligned_len×1, small_hidden×1, decode_state_prefill×1, alignment_aligned×1, prime_seq_prime_D×1, tiny_smoke×1, wide_HC×1, narrow_HC×1, large_kernel×1, small_dilation×1, boundary_bf16_values×1, tiny_values×1<br>形态: 对齐×2, 质数×2, 非对齐×1<br>特殊: 边界×1 | case 1: baseline_perf_us<=0; case 2: baseline_perf_us<=0; case 3: baseline_perf_us<=0; case 4: baseline_perf_us<=0; case 5: baseline_perf_us<=0; case 6: baseline_perf_us<=0; ... 共 20 项 |
| `level3/grouped_matmul` | GroupedMatmul | Contraction | x: [M, K], weight: [E, K, N] (transpose_weight=false) 或 [E, N, K] (transpose_weight=true), bias: [E, N]; 输出 y: [M, N] | bfloat16, float16, float32 | group_list: List[int] (required=True; 每组 token 的累计行数（cumsum 语义），长度为 E，最后一个值等于 M；允许相邻值相等表示空组)<br>split_item: int (required=False; default=0; 输出切分模式，0/1=输出 List[Tensor] 长度 E（按 group_list 切回每组），2/3=输出单 tensor [M, N])<br>transpose_weight: bool (required=False; default=False; 是否转置权重，false 时 weight 为 [E, K, N]（直接 matmul），true 时为 [E, N, K]（需在最后两维 transpose 后 matmul）) | 规模: fp16×11, bf16×7, fp32×2<br>形态: 质数×8, 对齐×2, 非对齐×2<br>特殊: 边界×1, inf×1, nan×1 | OK |
| `level3/mhc_sinkhorn` | MhcSinkhorn | VVFusion | comb: [B, hc_mult, hc_mult]，inner 两维必须相等 (方阵)；B ∈ [1, 16384]，hc_mult ∈ [2, 16]，DSv4 实际取 hc_mult=4；fp32 only | float32 | iter_step: int (required=False; default=20; Sinkhorn 总迭代轮数 (1 ~ 40)；第 1 轮含 softmax，其余轮次为纯 row/col normalize。DSv4 production 默认 20)<br>eps: float (required=False; default=1e-06; 数值稳定项，所有除法分母上加该常量；fp32 下典型 1e-6 ~ 1e-8) | 规模: S×20<br>形态: 对齐×1, 非对齐×1<br>特殊: inf×1, 边界×1, nan×1 | case 1: baseline_perf_us<=0; case 2: baseline_perf_us<=0; case 3: baseline_perf_us<=0; case 4: baseline_perf_us<=0; case 5: baseline_perf_us<=0; case 6: baseline_perf_us<=0; ... 共 20 项 |
| `level3/moe_finalize_routing` | MoeFinalizeRouting | FusedComposite | expanded_permuted_rows: (NUM_ROWS * K, H) 或 (E, C, H); skip1/skip2: (NUM_ROWS, H); bias: (E, H); scales: (NUM_ROWS, K) | bfloat16, float16, float32, int32 | drop_pad_mode: int (default=0; 模式选择，取值范围 [0, 3]。0: drop less 按列排列; 1: drop pad 按列排列; 2: drop less 按行排列; 3: drop pad 按行排列) | 规模: M×9, S×8, L×1, XS×1, XL×1<br>形态: 对齐×11, 非对齐×2, 质数×2<br>特殊: 边界×1, 零值×1 | OK |
| `level3/moe_gating_top_k_softmax` | MoeGatingTopKSoftmax | LayoutTransform | x: 2D或3D; finished: x_shape[:-1]; outputs: (..., k) | bfloat16, bool, float16, float32 | k: int (default=1; topK数量，要求0<k<=x最后一维大小，且k<=1024) | 规模: M×10, S×5, XS×3, L×2<br>形态: 质数×3, 对齐×1, 非对齐×1<br>特殊: 边界×2, 零值×1 | OK |
| `level3/moe_re_routing` | MoeReRouting | LayoutTransform | tokens: (A, H); expert_token_num_per_rank: (N, E); Sum(expert_token_num_per_rank)=A | bfloat16, float16, float32, int32, int64, int8 | expert_token_num_type: int (default=1; 输出 expert_token_num 的模式。0=cumsum 模式，1=count 模式。当前只支持为 1)<br>idx_type: int (default=0; 输出 permute_token_idx 的索引类型。0=gather 索引，1=scatter 索引。当前只支持为 0) | 规模: M×9, S×6, L×2, XL×2, XS×1<br>形态: 质数×4 | OK |
| `level3/nms` | NMS | SortSelect | boxes: [N,4], scores: [N], keep_indices: [M] | float32 | iou_threshold: float (required=True; IoU 阈值，用于过滤重叠框) | 规模: S×20<br>形态: 对齐×20, 非对齐×13, 质数×7<br>特殊: 边界×2, inf×1, nan×1, 零值×1 | case 1: baseline_perf_us<=0; case 2: baseline_perf_us<=0; case 3: baseline_perf_us<=0; case 4: baseline_perf_us<=0; case 5: baseline_perf_us<=0; case 6: baseline_perf_us<=0; ... 共 20 项 |
| `level3/quant_matmul` | QuantMatmul | Contraction | x1: [..., m, k]; x2: [..., k, n]; scale: [t]; 输出: [..., m, n] | bfloat16, float32, int32, int8 | output_dtype: string (required=False; default=None; 输出数据类型，取值 "float16"（默认）或 "bfloat16") | 规模: Qwen2×3, non×3, pertoken×2, bf16×2, small×2, decode×2, big×2, int32×1, pertoken+int32×1, fp32×1, 3D×1 | OK |
| `level3/roi_align` | ROIAlign | FusedComposite | x: [B, C, H, W], boxes: [numBoxes, 5] | float16, float32 | outputHeight: int (required=True; 输出高度)<br>outputWidth: int (required=True; 输出宽度)<br>spatial_scale: float (required=True; 空间缩放因子 (用于将 boxes 坐标映射到特征图尺度))<br>sampling_ratio: int (required=False; default=-1; 采样比率 (-1 或 0 表示自动计算))<br>aligned: bool (required=False; default=False; 是否对齐 (aligned=True 时 boxes 坐标偏移 -0.5 像素)) | 规模: S×14, M×5, L×1<br>形态: 对齐×20, 非对齐×15, 质数×4<br>特殊: 边界×2, inf×1, nan×1, 零值×1 | OK |
| `level3/strided_slice` | StridedSlice | LayoutTransform | 输入维度0-8维 | bfloat16, float16, float32, int32, int64 | begin: int[] (required=True; 切片起始位置数组，长度等于输入维度数)<br>end: int[] (required=True; 切片结束位置数组，长度等于输入维度数)<br>strides: int[] (required=True; 切片步长数组，长度等于输入维度数，支持负数步长)<br>begin_mask: int64_t (begin_mask为二进制掩码，位1表示该维度从0开始，位0使用begin值)<br>end_mask: int64_t (end_mask为二进制掩码，位1表示该维度切到末尾，位0使用end值)<br>ellipsis_mask: int64_t (ellipsis_mask为二进制掩码，位1表示该维度使用省略号标记)<br>shrink_axis_mask: int64_t (shrink_axis_mask为二进制掩码，位1表示该维度被收缩掉（维度大小为1）)<br>new_axis_mask: int64_t (new_axis_mask为二进制掩码，位1表示该位置插入大小为1的新维度) | 规模: S×11, L×5, M×4<br>形态: 对齐×10, 非对齐×4, 质数×2 | case 1: baseline_perf_us<=0; case 2: baseline_perf_us<=0; case 3: baseline_perf_us<=0; case 4: baseline_perf_us<=0; case 5: baseline_perf_us<=0; case 6: baseline_perf_us<=0; ... 共 20 项 |
| `level3/top_k` | TopK | SortSelect | 输入1-8维 | bfloat16, float16, float32, int32, int64, int8, uint8 | k: int64 (required=True; 返回的topk数量 (取值范围: 1 <= k <= dim_size))<br>dim: int64 (required=True; 排序维度 (取值范围: -ndim ~ ndim-1))<br>largest: bool (required=False; default=True; 是否返回最大值 (false时返回最小值)) | 规模: S×12, M×4, L×4<br>形态: 对齐×20, 非对齐×13, 质数×6<br>特殊: 边界×2, inf×1, nan×1, 零值×1 | OK |
| `level3/transpose` | Transpose | LayoutTransform | 输入维度<=8维 | bfloat16, float16, float32, int16, int32, int64, int8 | perm: int[] (维度置换顺序) | 规模: S×12, M×5, L×3<br>形态: 对齐×20, 非对齐×13, 质数×6<br>特殊: 边界×2, inf×1, nan×1, 零值×1 | OK |
| `level3/unique` | Unique | SortSelect | 输入 ND 格式 | bfloat16, float16, float32, int32, int64, int8, uint8 | return_inverse: bool (required=False; default=False; 是否返回逆索引，用于重建原始张量) | 规模: S×11, M×6, L×3<br>形态: 对齐×20, 非对齐×13, 质数×6<br>特殊: 边界×2, inf×2, 零值×1 | OK |
| `level3/weight_quant_batch_matmul` | WeightQuantBatchMatmul | Contraction | x: [M, K], weight: [K, N], antiquantScale: [N], y: [M, N] | bfloat16, float16, float32, int8 | - | 规模: M=1×4, M=8×4, M=4×3, M=2×2, M=32×2, M=64×2, M=16×1, M=96×1, M=128×1<br>特殊: 边界×1 | OK |
| `level4/gqa` | GQA | FusedComposite | query [B, S, N_q, D]，key/value [B, S_kv, N_kv, D]，N_q 整除 N_kv | bfloat16, float16 | scaleValue: float (required=False; default=-1.0; 缩放因子，<=0 时自动使用 1/sqrt(D))<br>is_causal: bool (required=False; default=False; 是否启用因果掩码（右下角对齐），True 时仅计算 attention 矩阵中 j <= i + (S_kv - S) 的位置) | 规模: L×10, S×8, M×2<br>特殊: inf×20, causal×10 | OK |
| `level4/grouped_matmul_swiglu_quant` | GroupedMatmulSwigluQuant | FusedComposite | x: [M, K], weight: [E, K, N], weight_scale: [E, N], x_scale: [M]; 输出 y: [M, N/2], y_scale: [M] | float32, int8 | group_list: Tensor (required=True; 每个专家的 token 累计和（cumsum），shape [E]，int32/int64) | 规模: L×11, S×6, M×3<br>形态: 对齐×3, 非对齐×1, 质数×1 | OK |
| `level4/gru` | GRU | FusedComposite | x: (S, B, input_size), h0: (num_layers * num_directions, B, hidden_size) | bfloat16, float16, float32 | inputSize: int (required=True; 输入特征维度)<br>hiddenSize: int (required=True; 隐藏状态特征维度)<br>numLayers: int (required=False; default=1; 循环层数)<br>bias: bool (required=False; default=True; 是否使用偏置)<br>batchFirst: bool (required=False; default=False; 输入是否为 (batch, seq, feature) 格式)<br>dropout: float (required=False; default=0.0; Dropout 概率)<br>bidirectional: bool (required=False; default=False; 是否双向 GRU) | 规模: S×20 | case 1: baseline_perf_us<=0; case 2: baseline_perf_us<=0; case 3: baseline_perf_us<=0; case 4: baseline_perf_us<=0; case 5: baseline_perf_us<=0; case 6: baseline_perf_us<=0; ... 共 20 项 |
| `level4/lstm` | LSTM | FusedComposite | x: (S, B, input_size), (h0, c0): (num_layers * num_directions, B, hidden_size) | bfloat16, float16, float32 | inputSize: int (required=True; 输入特征维度)<br>hiddenSize: int (required=True; 隐藏状态特征维度)<br>numLayers: int (required=False; default=1; 循环层数)<br>bias: bool (required=False; default=True; 是否使用偏置)<br>batchFirst: bool (required=False; default=False; 输入是否为 (batch, seq, feature) 格式)<br>dropout: float (required=False; default=0.0; Dropout 概率（层间）)<br>bidirectional: bool (required=False; default=False; 是否双向 LSTM)<br>projSize: int (required=False; default=0; 投影维度（>0 时启用 LSTM with Projection）) | 规模: S×20 | OK |
| `level4/mha` | MHA | FusedComposite | query [B, S, N, D]，key/value [B, S_kv, N, D] | bfloat16, float16 | scaleValue: float (required=False; default=-1.0; 缩放因子，<=0 时自动使用 1/sqrt(D))<br>is_causal: bool (required=False; default=False; 是否启用因果掩码（右下角对齐），True 时仅计算 attention 矩阵中 j <= i + (S_kv - S) 的位置) | 规模: L×11, S×6, M×3<br>特殊: inf×20, causal×10 | OK |
| `level4/mla` | MLA | FusedComposite | BSND: q_nope/v [B, S, N, d_nope]，q_rope [B, S, N, d_rope]，k_nope [B, S_kv, N_kv, d_nope]，k_rope [B, S_kv, N_kv, d_rope]；BNSD 对应交换 S 和 N 维度 | bfloat16, float16 | numKVHeads: int (required=True; default=1; KV 头数)<br>scaleValue: float (required=False; default=-1.0; 缩放因子，<=0 时自动使用 1/sqrt(d_nope + d_rope))<br>inputLayout: str (required=False; default=BSND; 输入输出 layout，"BSND" 或 "BNSD")<br>is_causal: bool (required=False; default=False; 是否启用因果掩码（右下角对齐），True 时仅计算 attention 矩阵中 j <= i + (S_kv - S) 的位置) | 规模: L×12, M×7, S×1<br>特殊: inf×17, causal×10 | case 3: baseline_perf_us<=0; case 6: baseline_perf_us<=0; case 14: baseline_perf_us<=0 |
| `level4/mla_prolog` | MlaProlog | FusedComposite | token_x [B, S, He]，输出 4 个张量 | bfloat16 | n_heads: int (required=True; 注意力头数 N)<br>rmsnorm_epsilon_cq: float (required=False; default=1e-5; Query 路径 RMSNorm 的 epsilon)<br>rmsnorm_epsilon_ckv: float (required=False; default=1e-5; Key 路径 RMSNorm 的 epsilon) | 规模: bfloat16×20 | case 11: baseline_perf_us<=0; case 12: baseline_perf_us<=0; case 13: baseline_perf_us<=0; case 19: baseline_perf_us<=0; case 20: baseline_perf_us<=0 |
| `level4/sparse_flash_attention` | SparseFlashAttention | FusedComposite | BSND: query [B,S1,N1,Dk], key [B,S2,N2,Dk], value [B,S2,N2,Dv], sparseIndices [B,S1,N2,topK]; BNSD: 对应 permute | bfloat16, float16, int32 | scaleValue: float (required=True; 缩放因子，通常为 1/sqrt(Dk))<br>inputLayout: str (required=False; default=BSND; 张量布局格式，"BSND" 或 "BNSD"，所有张量（含 sparseIndices 和输出）的布局保持一致)<br>is_causal: bool (required=False; default=False; 是否启用因果掩码（右下角对齐），True 时在稀疏 gather 之上额外屏蔽 sparseIndices[..., s1, i] > s1 + (S2 - S1) 的位置) | 规模: float16×16, bfloat16×4<br>特殊: causal×10 | case 1: baseline_perf_us<=0; case 2: baseline_perf_us<=0; case 3: baseline_perf_us<=0; case 4: baseline_perf_us<=0; case 5: baseline_perf_us<=0; case 6: baseline_perf_us<=0; ... 共 10 项 |

## 每个算子的测试点明细

下面的每一行就是一个测试点的构造必要参数。若要复现某个 case，需要使用该行的 shape/dtype/attrs/value_range，并满足上方该算子的 `shape_support` 与 schema。

### `level1/exp` - Exp

| 项 | 内容 |
|---|---|
| difficulty/category | L1 / Elementwise |
| schema | `exp(Tensor x, float base=-1.0, float scale=1.0, float shift=0.0) -> Tensor y` |
| shape_support | 输入任意维度，输出与输入相同shape |
| inputs | x: float16/float32/bfloat16 (输入张量) |
| attrs | base: float (default=-1.0; 指数底数，-1.0表示使用自然底数e，正值表示自定义底数)<br>scale: float (default=1.0; 输入缩放因子)<br>shift: float (default=0.0; 输入偏移量) |
| outputs | y: float16/float32/bfloat16 (指数计算结果，输出数据类型与输入一致) |
| golden functions | exp(x, base, scale, shift) |
| attr value coverage | base: -1.0×11, 2.0×4, 1.0×3, 10.0×2<br>scale: 1.0×7, 0.5×5, 2.0×4, 1.5×3, 1.2×1<br>shift: 0.0×11, 1.0×4, 0.5×4, 2.0×1 |

| case_id | input_shape | dtype | attrs | value_range | note | baseline_us / t_hw_us |
|---:|---|---|---|---|---|---|
| 1 | [[1024, 1024]] | ["float16"] | {"base": -1.0, "scale": 1.0, "shift": 0.0} | [-1, 1] | S-float16-1M-对齐-对称小值域-base=-1 \| baseline_kernels: AutomaticBufferFusionOp×1 | 13.78 / 1.09 |
| 2 | [[2048, 2048]] | ["float32"] | {"base": -1.0, "scale": 1.5, "shift": 0.0} | [-2, 2] | M-float32-4M-对齐-对称小值域-scale=1.5 \| baseline_kernels: AutomaticBufferFusionOp×1 | 29.06 / 8.74 |
| 3 | [[4096, 4096]] | ["bfloat16"] | {"base": -1.0, "scale": 2.0, "shift": 0.0} | [-3, 3] | M-bfloat16-16M-对齐-对称小值域-scale=2 \| baseline_kernels: AutomaticBufferFusionOp×1 | 58.922 / 17.48 |
| 4 | [[8192, 8192]] | ["float16"] | {"base": -1.0, "scale": 0.5, "shift": 0.0} | [-10, 10] | L-float16-67M-对齐-对称中值域-scale=0.5 \| baseline_kernels: AutomaticBufferFusionOp×1 | 143.202 / 69.91 |
| 5 | [[8192, 8192]] | ["float32"] | {"base": -1.0, "scale": 1.0, "shift": 1.0} | [-100, 100] | L-float32-268M-对齐-对称大值域-shift=1 \| baseline_kernels: AutomaticBufferFusionOp×1 | 354.187 / 139.81 |
| 6 | [[1023, 1023]] | ["bfloat16"] | {"base": 2.0, "scale": 1.0, "shift": 0.0} | [-0.1, 0.1] | S-bfloat16-1M-非对齐-对称微小值域-base=2 \| baseline_kernels: AutomaticBufferFusionOp×1 | 15.9 / 1.09 |
| 7 | [[1009, 1021]] | ["float16"] | {"base": 2.0, "scale": 1.5, "shift": 0.0} | [-1, 2] | S-float16-1M-质数非对齐-非对称小值域-base=2-scale=1.5 \| baseline_kernels: AutomaticBufferFusionOp×1 | 13.98 / 1.07 |
| 8 | [[1537, 769]] | ["float32"] | {"base": 10.0, "scale": 1.0, "shift": 0.0} | [-5, 10] | S-float32-1M-非对齐-非对称中值域-base=10 \| baseline_kernels: AutomaticBufferFusionOp×1 | 16.5 / 2.46 |
| 9 | [[363, 367, 373]] | ["bfloat16"] | {"base": -1.0, "scale": 2.0, "shift": 0.5} | [-50, 100] | M-bfloat16-50M-质数非对齐-非对称大值域-scale=2-shift=0.5 \| baseline_kernels: Muls×1 + Add×1 + Exp×1 | 228.864 / 51.76 |
| 10 | [[2049, 513]] | ["float16"] | {"base": -1.0, "scale": 1.0, "shift": 2.0} | [-65504, 65504] | S-float16-1M-非对齐-float16边界值-shift=2 \| baseline_kernels: Mul×1 + Add×1 + Exp×1 | 18.54 / 1.09 |
| 11 | [[3, 7, 13, 4003]] | ["float32"] | {"base": 1.0, "scale": 2.0, "shift": 0.0} | [-88, 88] | S-float32-1M-质数非对齐-float32边界值-base=1 \| baseline_kernels: Mul×1 + Add×1 + Exp×1 | 22.46 / 2.28 |
| 12 | [[1000007]] | ["bfloat16"] | {"base": -1.0, "scale": 0.5, "shift": 0.5} | [-Infinity, Infinity] | S-bfloat16-1M-质数非对齐-inf特殊值-scale=0.5-shift=0.5 \| baseline_kernels: Muls×1 + Add×1 + Exp×1 | 15.8 / 1.04 |
| 13 | [[11, 13, 17, 67, 67]] | ["float32"] | {"base": 2.0, "scale": 1.0, "shift": 1.0} | [NaN, NaN] | M-float32-10M-质数非对齐-nan特殊值-base=2-shift=1 \| baseline_kernels: Mul×2 + Add×1 + Exp×1 | 92.263 / 22.73 |
| 14 | [[3, 7, 11, 13, 1013]] | ["float16"] | {"base": -1.0, "scale": 2.0, "shift": 1.0} | [0, 0] | S-float16-3M-质数非对齐-零值-scale=2-shift=1 \| baseline_kernels: Mul×1 + Add×1 + Exp×1 | 26.34 / 3.17 |
| 15 | [[512, 2049]] | ["float32"] | {"base": -1.0, "scale": 1.0, "shift": 0.5} | [-0.5, 0.5] | S-float32-1M-非对齐-对称微小值域-shift=0.5 \| baseline_kernels: Mul×1 + Add×1 + Exp×1 | 21.361 / 2.19 |
| 16 | [[255, 8193]] | ["bfloat16"] | {"base": -1.0, "scale": 1.2, "shift": 0.0} | [-1, 3] | S-bfloat16-2M-非对齐-非对称小值域-scale=1.2 \| baseline_kernels: Muls×1 + Add×1 + Exp×1 | 20.12 / 2.18 |
| 17 | [[4097, 511]] | ["float16"] | {"base": 1.0, "scale": 0.5, "shift": 0.0} | [-1000, 1000] | S-float16-2M-非对齐-对称大值域-base=1-scale=0.5 \| baseline_kernels: Mul×1 + Add×1 + Exp×1 | 22.8 / 2.18 |
| 18 | [[2, 511, 2049]] | ["float32"] | {"base": 2.0, "scale": 0.5, "shift": 0.0} | [-0.2, 0.2] | S-float32-2M-非对齐-对称微小值域-base=2-scale=0.5 \| baseline_kernels: Mul×2 + Add×1 + Exp×1 | 37.121 / 4.36 |
| 19 | [[4, 255, 2049]] | ["bfloat16"] | {"base": 10.0, "scale": 0.5, "shift": 0.5} | [-3, 6] | S-bfloat16-2M-非对齐-非对称中值域-base=10-scale=0.5-shift=0.5 \| baseline_kernels: Muls×2 + Add×1 + Exp×1 | 24.52 / 2.44 |
| 20 | [[2, 3, 17, 1024, 101]] | ["float16"] | {"base": 1.0, "scale": 1.5, "shift": 1.0} | [-20, 40] | M-float16-10M-非对齐-非对称大值域-base=1-scale=1.5-shift=1 \| baseline_kernels: Mul×1 + Add×1 + Exp×1 | 51.582 / 12.31 |

### `level1/foreach_addcdiv_scalar` - ForeachAddcdivScalar

| 项 | 内容 |
|---|---|
| difficulty/category | L1 / FusedComposite |
| schema | `foreach_addcdiv_scalar(Tensor[] x1, Tensor[] x2, Tensor[] x3, float scalar) -> Tensor[] y` |
| shape_support | 输入 shape 必须一致 |
| inputs | x1: float32/float16/bfloat16 (第 1 个输入张量列表 (TensorList))<br>x2: float32/float16/bfloat16 (第 2 个输入张量列表 (TensorList))<br>x3: float32/float16/bfloat16 (第 3 个输入张量列表 (TensorList)) |
| attrs | scalar: float (required=True; 缩放因子) |
| outputs | y: float32/float16/bfloat16 (输出张量列表) |
| golden functions | foreach_addcdiv_scalar(x1, x2, x3, scalar) |
| attr value coverage | scalar: 1.0×10, 2.0×2, 1.5×2, 0.5×1, -1.0×1, Infinity×1, NaN×1, 0.0×1, ... (+1) |

| case_id | input_shape | dtype | attrs | value_range | note | baseline_us / t_hw_us |
|---:|---|---|---|---|---|---|
| 1 | [[[1024, 1024], [1024, 1024]], [[1024, 1024], [1024, 1024]], [[1024, 1024], [1024, 1024]]] | ["float32"] | {"scalar": 1.0} | [[-1.0, 1.0], [-1.0, 1.0], [0.5, 1.0]] | M-float32-y=x1+x2/x3*scalar-TensorList_len=2-对齐-小比值范围 \| baseline_kernels: ForeachAddcdivScalar×1 | 36.86 / 13.11 |
| 2 | [[[2048, 2048], [2048, 2048], [2048, 2048]], [[2048, 2048], [2048, 2048], [2048, 2048]], [[2048, 2048], [2048, 2048], [2048, 2048]]] | ["float16"] | {"scalar": 1.0} | [[-2.0, 2.0], [-2.0, 2.0], [1.0, 2.0]] | M-float16-y=x1+x2/x3*scalar-TensorList_len=3-对齐-小比值范围 \| baseline_kernels: ForeachAddcdivScalar×1 | 89.62 / 39.32 |
| 3 | [[[4096, 4096]], [[4096, 4096]], [[4096, 4096]]] | ["bfloat16"] | {"scalar": 1.0} | [[-3.0, 3.0], [-3.0, 3.0], [0.3, 3.0]] | M-bfloat16-y=x1+x2/x3*scalar-16M-对齐-对称小值域 \| baseline_kernels: ForeachAddcdivScalar×1 | 115.76 / 52.43 |
| 4 | [[[8192, 8192]], [[8192, 8192]], [[8192, 8192]]] | ["float32"] | {"scalar": 0.5} | [[1.0, 10.0], [-10.0, 10.0], [5.0, 10.0]] | L-float32-scalar=0.5-67M-对齐-结果远离0 \| baseline_kernels: ForeachAddcdivScalar×1 | 892.0 / 419.43 |
| 5 | [[[8192, 4096], [8192, 4096]], [[8192, 4096], [8192, 4096]], [[8192, 4096], [8192, 4096]]] | ["float16"] | {"scalar": 2.0} | [[-100.0, 100.0], [-100.0, 100.0], [50.0, 100.0]] | L-float16-scalar=2.0-TensorList_len=2-对齐-小比值范围 \| baseline_kernels: ForeachAddcdivScalar×1 | 481.27 / 209.72 |
| 6 | [[[1023, 1023]], [[1023, 1023]], [[1023, 1023]]] | ["bfloat16"] | {"scalar": -1.0} | [[-0.1, 0.1], [-0.1, 0.1], [0.1, 0.1]] | S-bfloat16-scalar=-1.0-1M-非对齐-对称微小值域 \| baseline_kernels: ForeachAddcdivScalar×1 | 18.7 / 3.27 |
| 7 | [[[1009, 1021]], [[1009, 1021]], [[1009, 1021]]] | ["float32"] | {"scalar": 1.5} | [[-1.0, 2.0], [-1.0, 2.0], [1.0, 2.0]] | M-float32-scalar=1.5-1M-质数非对齐-小比值范围 \| baseline_kernels: ForeachAddcdivScalar×1 | 25.32 / 6.44 |
| 8 | [[[1537, 769]], [[1537, 769]], [[1537, 769]]] | ["float16"] | {"scalar": 1.0} | [[-5.0, 10.0], [-5.0, 10.0], [0.1, 10.0]] | S-float16-1M-非对齐-非对称中值域 \| baseline_kernels: ForeachAddcdivScalar×1 | 21.44 / 3.69 |
| 9 | [[[363, 367, 373], [363, 367, 373]], [[363, 367, 373], [363, 367, 373]], [[363, 367, 373], [363, 367, 373]]] | ["bfloat16"] | {"scalar": 1.0} | [[-50.0, 100.0], [-50.0, 100.0], [0.1, 100.0]] | L-bfloat16-TensorList_len=2-质数非对齐-非对称大值域-3D \| baseline_kernels: ForeachAddcdivScalar×1 | 767.63 / 310.57 |
| 10 | [[[2049, 513]], [[2049, 513]], [[2049, 513]]] | ["float32"] | {"scalar": 1.0} | [[-65504.0, 65504.0], [-65504.0, 65504.0], [1.0, 65504.0]] | M-float32-1M-非对齐-类型边界值 \| baseline_kernels: ForeachAddcdivScalar×1 | 24.28 / 6.57 |
| 11 | [[[3, 7, 13, 4001], [3, 7, 13, 4001]], [[3, 7, 13, 4001], [3, 7, 13, 4001]], [[3, 7, 13, 4001], [3, 7, 13, 4001]]] | ["float16"] | {"scalar": 1.0} | [[-88.0, 88.0], [-88.0, 88.0], [0.1, 88.0]] | M-float16-TensorList_len=2-质数非对齐-float32边界值-4D \| baseline_kernels: ForeachAddcdivScalar×1 | 31.92 / 6.83 |
| 12 | [[[1000003]], [[1000003]], [[1000003]]] | ["float32"] | {"scalar": Infinity} | [[-Infinity, Infinity], [-Infinity, Infinity], [0.1, Infinity]] | M-float32-scalar=inf-inf特殊值-1D-质数非对齐 \| baseline_kernels: ForeachAddcdivScalar×1 | 22.98 / 6.25 |
| 13 | [[[11, 13, 17, 67, 67]], [[11, 13, 17, 67, 67]], [[11, 13, 17, 67, 67]]] | ["bfloat16"] | {"scalar": NaN} | [[NaN, NaN], [NaN, NaN], [NaN, NaN]] | M-bfloat16-scalar=nan-nan特殊值-10M-质数非对齐-5D \| baseline_kernels: ForeachAddcdivScalar×1 | 80.82 / 34.1 |
| 14 | [[[3, 7, 11, 13, 1013]], [[3, 7, 11, 13, 1013]], [[3, 7, 11, 13, 1013]]] | ["float32"] | {"scalar": 1.0} | [[0, 0], [0, 0], [0.001, 0.001]] | M-float32-零值-3M-质数非对齐-5D \| baseline_kernels: ForeachAddcdivScalar×1 | 43.22 / 19.01 |
| 15 | [[[512, 2049], [512, 2049]], [[512, 2049], [512, 2049]], [[512, 2049], [512, 2049]]] | ["float32"] | {"scalar": 1.0} | [[-0.5, 0.5], [-0.5, 0.5], [0.25, 0.5]] | M-float32-TensorList_len=2-2M-非对齐-小比值范围 \| baseline_kernels: ForeachAddcdivScalar×1 | 35.96 / 13.11 |
| 16 | [[[255, 8193], [255, 8193], [255, 8193], [255, 8193]], [[255, 8193], [255, 8193], [255, 8193], [255, 8193]], [[255, 8193], [255, 8193], [255, 8193], [255, 8193]]] | ["bfloat16"] | {"scalar": 1.0} | [[-1.0, 3.0], [-1.0, 3.0], [0.1, 3.0]] | M-bfloat16-TensorList_len=4-8M-非对齐-非对称小值域 \| baseline_kernels: ForeachAddcdivScalar×1 | 71.44 / 26.12 |
| 17 | [[[4097, 511]], [[4097, 511]], [[4097, 511]]] | ["float16"] | {"scalar": 0.0} | [[-1000.0, 1000.0], [-1000.0, 1000.0], [0.1, 1000.0]] | M-float16-scalar=0.0-2M-非对齐-对称大值域 \| baseline_kernels: ForeachAddcdivScalar×1 | 28.2 / 6.54 |
| 18 | [[[2, 511, 2049], [2, 511, 2049]], [[2, 511, 2049], [2, 511, 2049]], [[2, 511, 2049], [2, 511, 2049]]] | ["float32"] | {"scalar": 2.0} | [[-0.2, 0.2], [-0.2, 0.2], [0.1, 0.2]] | M-float32-TensorList_len=2-scalar=2.0-8M-非对齐-对称微小值域-3D \| baseline_kernels: ForeachAddcdivScalar×1 | 59.94 / 26.18 |
| 19 | [[[4, 255, 2049]], [[4, 255, 2049]], [[4, 255, 2049]]] | ["bfloat16"] | {"scalar": -0.5} | [[-3.0, 6.0], [-3.0, 6.0], [0.1, 6.0]] | M-bfloat16-scalar=-0.5-2M-非对齐-非对称中值域-3D \| baseline_kernels: ForeachAddcdivScalar×1 | 27.96 / 6.53 |
| 20 | [[[2, 3, 17, 1024, 101]], [[2, 3, 17, 1024, 101]], [[2, 3, 17, 1024, 101]]] | ["float32"] | {"scalar": 1.5} | [[-20.0, 40.0], [-20.0, 40.0], [20.0, 40.0]] | L-float32-scalar=1.5-10M-非对齐-小比值范围-5D \| baseline_kernels: ForeachAddcdivScalar×1 | 105.68 / 65.93 |

### `level1/foreach_norm` - ForeachNorm

| 项 | 内容 |
|---|---|
| difficulty/category | L1 / Reduction |
| schema | `foreach_norm(Tensor[] x, float scalar) -> Tensor[] y` |
| shape_support | 输入 ND 格式 |
| inputs | x: float32/float16/bfloat16 (输入张量列表 (TensorList)) |
| attrs | scalar: float (required=True; 范数阶数) |
| outputs | y: float32/float16/bfloat16 (输出张量，范数结果) |
| golden functions | foreach_norm(x, scalar) |
| attr value coverage | scalar: 2.0×6, 1.0×5, 3.0×2, 1.5×2, 4.0×1, Infinity×1, 5.0×1, -1.0×1, ... (+1) |

| case_id | input_shape | dtype | attrs | value_range | note | baseline_us / t_hw_us |
|---:|---|---|---|---|---|---|
| 1 | [[[1024, 1024], [1024, 1024]]] | ["float16"] | {"scalar": 1.0} | [-1.0, 1.0] | S-float16-L1范数-TensorList_len=2-对齐-对称小值域 \| baseline_kernels: ForeachNorm×1 | 26.06 / 2.18 |
| 2 | [[[2048, 2048], [2048, 2048], [2048, 2048]]] | ["float32"] | {"scalar": 1.0} | [-2.0, 2.0] | M-float32-L1范数-TensorList_len=3-对齐-对称小值域 \| baseline_kernels: ForeachNorm×1 | 53.24 / 26.21 |
| 3 | [[[4096, 4096]]] | ["bfloat16"] | {"scalar": 1.0} | [-3.0, 3.0] | M-bfloat16-L1范数-16M-对齐-对称小值域 \| baseline_kernels: ForeachNorm×1 | 57.28 / 17.48 |
| 4 | [[[2048, 2048]]] | ["float16"] | {"scalar": 2.0} | [-0.1, 0.1] | M-float16-L2范数-4M-对齐-对称微小值域 \| baseline_kernels: ForeachNorm×1 | 195.38 / 4.37 |
| 5 | [[[2048, 4096], [2048, 4096], [2048, 4096]]] | ["float32"] | {"scalar": 3.0} | [-0.1, 0.1] | M-float32-L3范数-TensorList_len=3-对齐-对称微小值域 \| baseline_kernels: LpNormV2×3 | 319.69 / 52.43 |
| 6 | [[[1023, 1023]]] | ["bfloat16"] | {"scalar": 1.5} | [-0.1, 0.1] | S-bfloat16-L1.5范数-1M-非对齐-对称微小值域 \| baseline_kernels: Cast×2 + LpNormReduceV2×1 + LpNormUpdateV2×1 | 18.2 / 1.4 |
| 7 | [[[1009, 1021]]] | ["float16"] | {"scalar": 1.5} | [-1.0, 2.0] | S-float16-L1.5范数-1M-质数非对齐-非对称小值域 \| baseline_kernels: Cast×2 + LpNormReduceV2×1 + LpNormUpdateV2×1 | 18.32 / 1.37 |
| 8 | [[[1537, 769]]] | ["float32"] | {"scalar": 4.0} | [-5.0, 10.0] | S-float32-L4范数-1M-非对齐-非对称中值域 \| baseline_kernels: LpNormReduceV2×1 + LpNormUpdateV2×1 | 11.46 / 2.46 |
| 9 | [[[363, 367, 373], [363, 367, 373]]] | ["bfloat16"] | {"scalar": 2.0} | [-50.0, 100.0] | L-bfloat16-L2范数-TensorList_len=2-质数非对齐-非对称大值域-3D \| baseline_kernels: ForeachNorm×1 | 267.52 / 103.52 |
| 10 | [[[2049, 513]]] | ["float16"] | {"scalar": 1.0} | [-65504.0, 65504.0] | S-float16-L1范数-1M-非对齐-float16边界值 \| baseline_kernels: ForeachNorm×1 | 17.34 / 1.09 |
| 11 | [[[3, 7, 13, 4001], [3, 7, 13, 4001], [3, 7, 13, 4001]]] | ["float32"] | {"scalar": 2.0} | [-88.0, 88.0] | M-float32-L2范数-TensorList_len=3-质数非对齐-float32边界值-4D \| baseline_kernels: ForeachNorm×1 | 27.7 / 6.83 |
| 12 | [[[1000003]]] | ["bfloat16"] | {"scalar": Infinity} | [-Infinity, Infinity] | S-bfloat16-Linf范数-1M-质数非对齐-inf特殊值-1D \| baseline_kernels: LpNormV2×1 | 7.8 / 1.04 |
| 13 | [[[11, 13, 17, 67, 67]]] | ["float32"] | {"scalar": 5.0} | [-10.0, 10.0] | M-float32-L5范数-10M-质数非对齐-对称中值域-5D \| baseline_kernels: LpNormReduceV2×1 + LpNormUpdateV2×1 | 49.14 / 22.73 |
| 14 | [[[3, 7, 11, 13, 1009]]] | ["float16"] | {"scalar": 2.0} | [0, 0] | S-float16-L2范数-3M-质数非对齐-零值-5D \| baseline_kernels: ForeachNorm×1 | 30.92 / 3.16 |
| 15 | [[[512, 2049], [512, 2049]]] | ["float32"] | {"scalar": 2.0} | [-0.5, 0.5] | S-float32-TensorList_len=2-L2范数-非对齐-对称微小值域 \| baseline_kernels: ForeachNorm×1 | 23.76 / 4.37 |
| 16 | [[[255, 8193], [255, 8193], [255, 8193], [255, 8193]]] | ["bfloat16"] | {"scalar": 1.0} | [-1.0, 3.0] | M-bfloat16-TensorList_len=4-L1范数-非对齐-非对称小值域 \| baseline_kernels: ForeachNorm×1 | 35.36 / 8.71 |
| 17 | [[[4097, 511]]] | ["float16"] | {"scalar": -1.0} | [-1000.0, 1000.0] | S-float16-L-1范数-2M-非对齐-对称大值域 \| baseline_kernels: Cast×2 + LpNormReduceV2×1 + LpNormUpdateV2×1 | 20.38 / 2.18 |
| 18 | [[[2, 511, 2049], [2, 511, 2049]]] | ["float32"] | {"scalar": 2.0} | [-0.2, 0.2] | M-float32-TensorList_len=2-L2范数-2M-非对齐-对称微小值域-3D \| baseline_kernels: ForeachNorm×1 | 32.66 / 8.73 |
| 19 | [[[4, 255, 2049], [4, 255, 2049]]] | ["bfloat16"] | {"scalar": 3.0} | [-3.0, 6.0] | S-bfloat16-L3范数-2M-非对齐-非对称中值域-3D \| baseline_kernels: LpNormV2×2 | 20.92 / 5.57 |
| 20 | [[[2, 3, 17, 1024, 101], [2, 3, 17, 1024, 101], [2, 3, 17, 1024, 101], [2, 3, 17, 1024, 101]]] | ["float32"] | {"scalar": 2.5} | [-20.0, 40.0] | L-float32-TensorList_len=4-L2.5范数-10M-非对齐-非对称大值域-5D \| baseline_kernels: LpNormReduceV2×4 + LpNormUpdateV2×4 | 147.84 / 87.91 |

### `level1/gelu` - Gelu

| 项 | 内容 |
|---|---|
| difficulty/category | L1 / Elementwise |
| schema | `gelu(Tensor x, str approximate="none") -> Tensor y` |
| shape_support | 输入 0-8 维 |
| inputs | x: float32/float16/bfloat16 (输入张量) |
| attrs | approximate: str (default=none; GELU 近似计算算法，可选值：'none'(精确计算) 或 'tanh'(tanh 近似)) |
| outputs | y: float32/float16/bfloat16 (输出张量，GELU 激活结果) |
| golden functions | gelu(x, approximate) |
| attr value coverage | approximate: "none"×11, "tanh"×9 |

| case_id | input_shape | dtype | attrs | value_range | note | baseline_us / t_hw_us |
|---:|---|---|---|---|---|---|
| 1 | [[1024, 1024]] | ["float16"] | {"approximate": "none"} | [-1, 1] | S-float16-1M-对齐-对称小值域-精确模式 \| baseline_kernels: Gelu×1 | 6.78 / 1.09 |
| 2 | [[2048, 2048]] | ["float32"] | {"approximate": "none"} | [-2, 2] | M-float32-4M-对齐-对称小值域-精确模式 \| baseline_kernels: Gelu×1 | 17.3 / 8.74 |
| 3 | [[4096, 4096]] | ["bfloat16"] | {"approximate": "none"} | [-3, 3] | M-bfloat16-16M-对齐-对称小值域-精确模式 \| baseline_kernels: Gelu×1 | 62.32 / 22.37 |
| 4 | [[8192, 8192]] | ["float16"] | {"approximate": "tanh"} | [-10, 10] | L-float16-67M-对齐-对称中值域-tanh近似 \| baseline_kernels: Gelu×1 | 232.59 / 69.91 |
| 5 | [[8192, 8192]] | ["float32"] | {"approximate": "tanh"} | [-100, 100] | L-float32-268M-对齐-对称大值域-tanh近似 \| baseline_kernels: Gelu×1 | 354.19 / 139.81 |
| 6 | [[1023, 1023]] | ["bfloat16"] | {"approximate": "tanh"} | [-0.1, 0.1] | S-bfloat16-1M-非对齐-对称微小值域-tanh近似 \| baseline_kernels: Gelu×1 | 7.18 / 2.09 |
| 7 | [[1009, 1021]] | ["float16"] | {"approximate": "none"} | [-1, 2] | S-float16-1M-质数非对齐-非对称小值域-5D-精确模式 \| baseline_kernels: Gelu×1 | 6.72 / 1.07 |
| 8 | [[1537, 769]] | ["float32"] | {"approximate": "tanh"} | [-5, 10] | S-float32-1M-非对齐-非对称中值域-tanh近似 \| baseline_kernels: Gelu×1 | 6.98 / 2.46 |
| 9 | [[363, 367, 373]] | ["bfloat16"] | {"approximate": "none"} | [-50, 100] | M-bfloat16-50M-质数非对齐-非对称大值域-3D-精确模式 \| baseline_kernels: Gelu×1 | 177.48 / 66.26 |
| 10 | [[2049, 513]] | ["float16"] | {"approximate": "tanh"} | [-65504, 65504] | S-float16-1M-非对齐-float16边界值-tanh近似 \| baseline_kernels: Gelu×1 | 6.94 / 1.09 |
| 11 | [[3, 7, 13, 4001]] | ["float32"] | {"approximate": "none"} | [-88, 88] | S-float32-1M-质数非对齐-float32边界值-4D-精确模式 \| baseline_kernels: Gelu×1 | 7.22 / 2.28 |
| 12 | [[1000003]] | ["bfloat16"] | {"approximate": "tanh"} | [-Infinity, Infinity] | S-bfloat16-1M-质数非对齐-inf特殊值-1D-tanh近似 \| baseline_kernels: Gelu×1 | 6.78 / 2.0 |
| 13 | [[11, 13, 17, 67, 67]] | ["float32"] | {"approximate": "none"} | [NaN, NaN] | M-float32-10M-质数非对齐-nan特殊值-5D-精确模式 \| baseline_kernels: Gelu×1 | 39.22 / 22.73 |
| 14 | [[3, 7, 11, 13, 1009]] | ["float16"] | {"approximate": "tanh"} | [0, 0] | S-float16-3M-质数非对齐-零值-5D-tanh近似 \| baseline_kernels: Gelu×1 | 13.66 / 3.16 |
| 15 | [[512, 2049]] | ["float32"] | {"approximate": "none"} | [-0.5, 0.5] | S-float32-1M-非对齐-对称微小值域-精确模式 \| baseline_kernels: Gelu×1 | 6.46 / 2.19 |
| 16 | [[255, 8193]] | ["bfloat16"] | {"approximate": "none"} | [-1, 3] | S-bfloat16-2M-非对齐-非对称小值域-精确模式 \| baseline_kernels: Gelu×1 | 10.66 / 2.79 |
| 17 | [[4097, 511]] | ["float16"] | {"approximate": "tanh"} | [-1000, 1000] | S-float16-2M-非对齐-对称大值域-tanh近似 \| baseline_kernels: Gelu×1 | 10.62 / 2.18 |
| 18 | [[2, 511, 2049]] | ["float32"] | {"approximate": "none"} | [-0.2, 0.2] | S-float32-2M-非对齐-对称微小值域-3D-精确模式 \| baseline_kernels: Gelu×1 | 10.12 / 4.36 |
| 19 | [[4, 255, 2049]] | ["bfloat16"] | {"approximate": "tanh"} | [-3, 6] | S-bfloat16-2M-非对齐-非对称中值域-3D-tanh近似 \| baseline_kernels: Gelu×1 | 10.78 / 4.18 |
| 20 | [[2, 3, 17, 1024, 101]] | ["float32"] | {"approximate": "none"} | [-20, 40] | M-float32-10M-非对齐-非对称大值域-5D-精确模式 \| baseline_kernels: Gelu×1 | 37.98 / 21.98 |

### `level1/masked_scale` - MaskedScale

| 项 | 内容 |
|---|---|
| difficulty/category | L1 / MaskPredicate |
| schema | `masked_scale(Tensor x, Tensor mask, float scale=1.0) -> Tensor y` |
| shape_support | 输入x、mask、输出y的shape需一致 |
| inputs | x: float16/bfloat16/float32 (输入张量)<br>mask: int8/uint8/float16/bfloat16/float32 (掩码张量) |
| attrs | scale: float (required=False; default=1.0; 缩放因子) |
| outputs | y: float16/bfloat16/float32 (掩码缩放结果) |
| golden functions | masked_scale(x, mask, scale) |
| attr value coverage | scale: 1.0×8, 0.5×1, 2.0×1, -1.0×1, 0.0×1, 10.0×1, 1.5×1, Infinity×1, ... (+5) |

| case_id | input_shape | dtype | attrs | value_range | note | baseline_us / t_hw_us |
|---:|---|---|---|---|---|---|
| 1 | [[1024, 1024], [1024, 1024]] | ["float16", "int8"] | {"scale": 1.0} | [[-1, 1], [0, 1]] | S-float16-int8_mask-1M-对齐-对称小值域 \| baseline_kernels: Cast×1 + Mul×2 | 15.54 / 1.64 |
| 2 | [[2048, 2048], [2048, 2048]] | ["float32", "uint8"] | {"scale": 1.0} | [[-2, 2], [0, 1]] | M-float32-uint8_mask-4M-对齐-对称小值域 \| baseline_kernels: Cast×1 + Mul×2 | 37.7 / 10.92 |
| 3 | [[4096, 4096], [4096, 4096]] | ["bfloat16", "float16"] | {"scale": 1.0} | [[-3, 3], [0, 1]] | M-bfloat16-float16_mask-16M-对齐-对称小值域 \| baseline_kernels: Cast×1 + Mul×1 + Muls×1 | 87.98 / 34.95 |
| 4 | [[8192, 8192], [8192, 8192]] | ["float16", "float32"] | {"scale": 0.5} | [[-10, 10], [0, 1]] | L-float16-float32_mask-67M-对齐-scale=0.5-对称中值域 \| baseline_kernels: Cast×1 + Mul×2 | 835.4 / 209.71 |
| 5 | [[8192, 8192], [8192, 8192]] | ["float32", "int8"] | {"scale": 2.0} | [[-100, 100], [0, 1]] | L-float32-int8_mask-268M-对齐-scale=2.0-对称大值域 \| baseline_kernels: Cast×1 + Mul×2 | 1333.75 / 174.76 |
| 6 | [[1023, 1023], [1023, 1023]] | ["bfloat16", "uint8"] | {"scale": -1.0} | [[-0.1, 0.1], [0, 1]] | S-bfloat16-uint8_mask-1M-非对齐-scale=-1.0-对称微小值域 \| baseline_kernels: Cast×1 + Mul×1 + Muls×1 | 14.66 / 1.64 |
| 7 | [[1009, 1021], [1009, 1021]] | ["float16", "int8"] | {"scale": 0.0} | [[-1, 2], [0, 127]] | S-float16-int8_mask-1M-质数非对齐-scale=0.0-非对称小值域 \| baseline_kernels: Cast×1 + Mul×2 | 16.16 / 1.61 |
| 8 | [[1537, 769], [1537, 769]] | ["float32", "float16"] | {"scale": 10.0} | [[-5, 10], [0, 1]] | S-float32-float16_mask-1M-非对齐-scale=10.0-非对称中值域 \| baseline_kernels: Cast×1 + Mul×2 | 21.84 / 3.69 |
| 9 | [[363, 367, 373], [363, 367, 373]] | ["bfloat16", "float32"] | {"scale": 1.5} | [[-50, 100], [0, 1]] | L-bfloat16-float32_mask-50M-质数非对齐-scale=1.5-非对称大值域 \| baseline_kernels: Cast×1 + Mul×1 + Muls×1 | 573.17 / 155.29 |
| 10 | [[2049, 513], [2049, 513]] | ["float16", "uint8"] | {"scale": 1.0} | [[-65504, 65504], [0, 255]] | S-float16-uint8_mask-1M-非对齐-float16边界值-uint8全范围 \| baseline_kernels: Cast×1 + Mul×2 | 15.04 / 1.64 |
| 11 | [[3, 7, 13, 4003], [3, 7, 13, 4003]] | ["float32", "int8"] | {"scale": 1.0} | [[-88, 88], [0, 1]] | S-float32-int8_mask-1M-质数非对齐-float32边界值 \| baseline_kernels: Cast×1 + Mul×2 | 19.28 / 2.85 |
| 12 | [[1000007], [1000007]] | ["bfloat16", "bfloat16"] | {"scale": Infinity} | [[-Infinity, Infinity], [0, 1]] | S-bfloat16-bfloat16_mask-1M-质数非对齐-scale=inf-inf特殊值 \| baseline_kernels: Mul×1 + Muls×1 | 11.18 / 2.08 |
| 13 | [[11, 13, 17, 67, 67], [11, 13, 17, 67, 67]] | ["float32", "float32"] | {"scale": NaN} | [[NaN, NaN], [0, 1]] | M-float32-float32_mask-10M-质数非对齐-scale=nan-nan特殊值 \| baseline_kernels: Mul×2 | 87.7 / 45.47 |
| 14 | [[3, 7, 11, 13, 1013], [3, 7, 11, 13, 1013]] | ["float16", "int8"] | {"scale": 1.0} | [[0, 0], [0, 1]] | S-float16-int8_mask-3M-质数非对齐-零值 \| baseline_kernels: Cast×1 + Mul×2 | 24.22 / 4.75 |
| 15 | [[512, 2049], [512, 2049]] | ["float32", "uint8"] | {"scale": 1.0} | [[-0.5, 0.5], [0, 1]] | S-float32-uint8_mask-1M-非对齐-对称微小值域 \| baseline_kernels: Cast×1 + Mul×2 | 18.22 / 2.73 |
| 16 | [[255, 8193], [255, 8193]] | ["bfloat16", "int8"] | {"scale": 1.2} | [[-1, 3], [0, 1]] | S-bfloat16-int8_mask-2M-非对齐-非对称小值域-scale=1.2 \| baseline_kernels: Cast×1 + Mul×1 + Muls×1 | 17.9 / 3.26 |
| 17 | [[4097, 511], [4097, 511]] | ["float16", "uint8"] | {"scale": -0.5} | [[-1000, 1000], [0, 1]] | S-float16-uint8_mask-2M-非对齐-对称大值域-scale=-0.5 \| baseline_kernels: Cast×1 + Mul×2 | 18.68 / 3.27 |
| 18 | [[2, 511, 2049], [2, 511, 2049]] | ["float32", "float16"] | {"scale": 0.75} | [[-0.2, 0.2], [0, 1]] | M-float32-float16_mask-2M-非对齐-对称微小值域-scale=0.75 \| baseline_kernels: Cast×1 + Mul×2 | 26.56 / 6.54 |
| 19 | [[4, 255, 2049], [4, 255, 2049]] | ["bfloat16", "float32"] | {"scale": 3.0} | [[-3, 6], [0, 1]] | M-bfloat16-float32_mask-2M-非对齐-非对称中值域-scale=3.0 \| baseline_kernels: Cast×1 + Mul×1 + Muls×1 | 24.96 / 6.53 |
| 20 | [[2, 3, 17, 1024, 101], [2, 3, 17, 1024, 101]] | ["float32", "int8"] | {"scale": 1.0} | [[-20, 40], [0, 1]] | M-float32-int8_mask-10M-非对齐-非对称大值域 \| baseline_kernels: Cast×1 + Mul×2 | 69.12 / 27.47 |

### `level1/mish` - Mish

| 项 | 内容 |
|---|---|
| difficulty/category | L1 / Elementwise |
| schema | `mish(Tensor x) -> Tensor y` |
| shape_support | 输入0-8维 |
| inputs | x: float16/float32/bfloat16 (输入张量) |
| attrs | - |
| outputs | y: float16/float32/bfloat16 (输出张量，Mish激活结果) |
| golden functions | mish(x) |
| attr value coverage | - |

| case_id | input_shape | dtype | attrs | value_range | note | baseline_us / t_hw_us |
|---:|---|---|---|---|---|---|
| 1 | [[1024, 1024]] | ["float16"] | {} | [-1, 1] | S-float16-1M-对齐-对称小值域 \| baseline_kernels: Mish×1 | 13.8 / 1.09 |
| 2 | [[2048, 2048]] | ["float32"] | {} | [-2, 2] | M-float32-4M-对齐-对称小值域 \| baseline_kernels: Mish×1 | 42.74 / 8.74 |
| 3 | [[4096, 4096]] | ["bfloat16"] | {} | [-3, 3] | M-bfloat16-16M-对齐-对称小值域 \| baseline_kernels: Mish×1 | 171.8 / 25.17 |
| 4 | [[8192, 8192]] | ["float16"] | {} | [-10, 10] | L-float16-67M-对齐-对称中值域-2D扁平 \| baseline_kernels: Mish×1 | 673.35 / 69.91 |
| 5 | [[8192, 8192]] | ["float32"] | {} | [-100, 100] | L-float32-268M-对齐-对称大值域-2D \| baseline_kernels: Mish×1 | 640.37 / 139.81 |
| 6 | [[1023, 1023]] | ["bfloat16"] | {} | [-0.1, 0.1] | S-bfloat16-1M-非对齐-对称微小值域 \| baseline_kernels: Mish×1 | 13.94 / 1.57 |
| 7 | [[1009, 1021]] | ["float16"] | {} | [-1, 2] | S-float16-1M-质数非对齐-非对称小值域-5D \| baseline_kernels: Mish×1 | 13.66 / 1.07 |
| 8 | [[1537, 769]] | ["float32"] | {} | [-5, 10] | S-float32-1M-非对齐-非对称中值域 \| baseline_kernels: Mish×1 | 14.5 / 2.46 |
| 9 | [[363, 367, 373]] | ["bfloat16"] | {} | [-50, 100] | M-bfloat16-50M-质数非对齐-非对称大值域-3D \| baseline_kernels: Mish×1 | 500.75 / 74.54 |
| 10 | [[2049, 513]] | ["float16"] | {} | [-65504, 65504] | S-float16-1M-非对齐-float16边界值 \| baseline_kernels: Mish×1 | 13.88 / 1.09 |
| 11 | [[3, 7, 13, 4001]] | ["float32"] | {} | [-88, 88] | S-float32-1M-质数非对齐-float32边界值-4D \| baseline_kernels: Mish×1 | 13.5 / 2.28 |
| 12 | [[1000003]] | ["bfloat16"] | {} | [-Infinity, Infinity] | S-bfloat16-1M-质数非对齐-inf特殊值-1D \| baseline_kernels: Mish×1 | 13.48 / 1.5 |
| 13 | [[11, 13, 17, 67, 67]] | ["float32"] | {} | [NaN, NaN] | M-float32-10M-质数非对齐-nan特殊值-5D \| baseline_kernels: Mish×1 | 105.76 / 22.73 |
| 14 | [[3, 7, 11, 13, 1009]] | ["float16"] | {} | [0, 0] | S-float16-3M-质数非对齐-零值-5D \| baseline_kernels: Mish×1 | 33.52 / 3.16 |
| 15 | [[512, 2049]] | ["float32"] | {} | [-0.5, 0.5] | S-float32-1M-非对齐-对称微小值域 \| baseline_kernels: Mish×1 | 13.32 / 2.19 |
| 16 | [[255, 8193]] | ["bfloat16"] | {} | [-1, 3] | S-bfloat16-2M-非对齐-非对称小值域 \| baseline_kernels: Mish×1 | 24.16 / 3.13 |
| 17 | [[4097, 511]] | ["float16"] | {} | [-1000, 1000] | S-float16-2M-非对齐-对称大值域 \| baseline_kernels: Mish×1 | 23.9 / 2.18 |
| 18 | [[2, 511, 2049]] | ["float32"] | {} | [-0.2, 0.2] | S-float32-2M-非对齐-对称微小值域-3D \| baseline_kernels: Mish×1 | 22.7 / 4.36 |
| 19 | [[4, 255, 2049]] | ["bfloat16"] | {} | [-3, 6] | S-bfloat16-2M-非对齐-非对称中值域-3D \| baseline_kernels: Mish×1 | 24.1 / 3.13 |
| 20 | [[2, 3, 17, 1024, 101]] | ["float32"] | {} | [-20, 40] | M-float32-10M-非对齐-非对称大值域-5D \| baseline_kernels: Mish×1 | 102.1 / 21.98 |

### `level1/sigmoid` - Sigmoid

| 项 | 内容 |
|---|---|
| difficulty/category | L1 / Elementwise |
| schema | `sigmoid(Tensor x) -> Tensor y` |
| shape_support | 输入ND格式 |
| inputs | x: float32/float16/bfloat16 (输入张量) |
| attrs | - |
| outputs | y: float32/float16/bfloat16 (输出张量，Sigmoid激活结果) |
| golden functions | sigmoid(x) |
| attr value coverage | - |

| case_id | input_shape | dtype | attrs | value_range | note | baseline_us / t_hw_us |
|---:|---|---|---|---|---|---|
| 1 | [[1024, 1024]] | ["float16"] | {} | [-1, 1] | S-float16-1M-对齐-对称小值域 \| baseline_kernels: Sigmoid×1 | 5.3 / 1.09 |
| 2 | [[2048, 2048]] | ["float32"] | {} | [-2, 2] | M-float32-4M-对齐-对称小值域 \| baseline_kernels: Sigmoid×1 | 18.14 / 8.74 |
| 3 | [[4096, 4096]] | ["bfloat16"] | {} | [-3, 3] | M-bfloat16-16M-对齐-对称小值域 \| baseline_kernels: Sigmoid×1 | 35.86 / 27.96 |
| 4 | [[8192, 8192]] | ["float16"] | {} | [-10, 10] | L-float16-67M-对齐-对称中值域-2D扁平 \| baseline_kernels: Sigmoid×1 | 142.2 / 69.91 |
| 5 | [[8192, 8192]] | ["float32"] | {} | [-100, 100] | L-float32-268M-对齐-对称大值域-2D \| baseline_kernels: Sigmoid×1 | 360.23 / 139.81 |
| 6 | [[1023, 1023]] | ["bfloat16"] | {} | [-0.1, 0.1] | S-bfloat16-1M-非对齐-对称微小值域 \| baseline_kernels: Sigmoid×1 | 5.38 / 1.74 |
| 7 | [[1009, 1021]] | ["float16"] | {} | [-1, 2] | S-float16-1M-质数非对齐-非对称小值域-5D \| baseline_kernels: Sigmoid×1 | 5.02 / 1.07 |
| 8 | [[1537, 769]] | ["float32"] | {} | [-5, 10] | S-float32-1M-非对齐-非对称中值域 \| baseline_kernels: Sigmoid×1 | 6.6 / 2.46 |
| 9 | [[363, 367, 373]] | ["bfloat16"] | {} | [-50, 100] | M-bfloat16-50M-质数非对齐-非对称大值域-3D \| baseline_kernels: Sigmoid×1 | 100.08 / 82.82 |
| 10 | [[2049, 513]] | ["float16"] | {} | [-65504, 65504] | S-float16-1M-非对齐-float16边界值 \| baseline_kernels: Sigmoid×1 | 5.16 / 1.09 |
| 11 | [[3, 7, 13, 4001]] | ["float32"] | {} | [-88, 88] | S-float32-1M-质数非对齐-float32边界值-4D \| baseline_kernels: Sigmoid×1 | 6.32 / 2.28 |
| 12 | [[1000003]] | ["bfloat16"] | {} | [-Infinity, Infinity] | S-bfloat16-1M-质数非对齐-inf特殊值-1D \| baseline_kernels: Sigmoid×1 | 5.12 / 1.67 |
| 13 | [[11, 13, 17, 67, 67]] | ["float32"] | {} | [NaN, NaN] | M-float32-10M-质数非对齐-nan特殊值-5D \| baseline_kernels: Sigmoid×1 | 37.14 / 22.73 |
| 14 | [[3, 7, 11, 13, 1009]] | ["float16"] | {} | [0, 0] | S-float16-3M-质数非对齐-零值-5D \| baseline_kernels: Sigmoid×1 | 9.18 / 3.16 |
| 15 | [[512, 2049]] | ["float32"] | {} | [-0.5, 0.5] | S-float32-1M-非对齐-对称微小值域 \| baseline_kernels: Sigmoid×1 | 5.92 / 2.19 |
| 16 | [[255, 8193]] | ["bfloat16"] | {} | [-1, 3] | S-bfloat16-2M-非对齐-非对称小值域 \| baseline_kernels: Sigmoid×1 | 7.4 / 3.48 |
| 17 | [[4097, 511]] | ["float16"] | {} | [-1000, 1000] | S-float16-2M-非对齐-对称大值域 \| baseline_kernels: Sigmoid×1 | 6.8 / 2.18 |
| 18 | [[2, 511, 2049]] | ["float32"] | {} | [-0.2, 0.2] | S-float32-2M-非对齐-对称微小值域-3D \| baseline_kernels: Sigmoid×1 | 9.78 / 4.36 |
| 19 | [[4, 255, 2049]] | ["bfloat16"] | {} | [-3, 6] | S-bfloat16-2M-非对齐-非对称中值域-3D \| baseline_kernels: Sigmoid×1 | 7.56 / 3.48 |
| 20 | [[2, 3, 17, 1024, 101]] | ["float32"] | {} | [-20, 40] | M-float32-10M-非对齐-非对称大值域-5D \| baseline_kernels: Sigmoid×1 | 36.14 / 21.98 |

### `level1/swi_glu` - SwiGlu

| 项 | 内容 |
|---|---|
| difficulty/category | L1 / Elementwise |
| schema | `swi_glu(Tensor input, int dim=-1) -> Tensor output` |
| shape_support | 单输入,在指定 dim 上拆分成两等份;该 dim 的 size 必须是偶数 |
| inputs | input: float16/float32/bfloat16 (输入张量,会在 dim 上拆分成 x0 / x1 两等份) |
| attrs | dim: int64 (required=False; default=-1; 拆分维度,默认为最后一维) |
| outputs | output: float16/float32/bfloat16 (输出张量,shape 同 input 但 dim 维大小折半) |
| golden functions | swi_glu(input, dim) |
| attr value coverage | dim: -1×11, 0×5, 1×3, 2×1 |

| case_id | input_shape | dtype | attrs | value_range | note | baseline_us / t_hw_us |
|---:|---|---|---|---|---|---|
| 1 | [[1024, 2048]] | ["float16"] | {"dim": -1} | [-1, 1] | S-float16-2M-对齐-对称小值域-dim=-1 \| baseline_kernels: SwiGlu×1 | 15.44 / 2.1845 |
| 2 | [[2048, 4096]] | ["float32"] | {"dim": -1} | [-2, 2] | M-float32-8M-对齐-对称小值域-dim=-1 \| baseline_kernels: SwiGlu×1 | 35.86 / 17.4763 |
| 3 | [[4096, 8192]] | ["bfloat16"] | {"dim": -1} | [-3, 3] | M-bfloat16-33M-对齐-对称小值域-dim=-1 \| baseline_kernels: SwiGlu×1 | 58.84 / 34.9525 |
| 4 | [[8192, 16384]] | ["float16"] | {"dim": 0} | [-10, 10] | L-float16-134M-对齐-中值域-dim=0 (split 行轴) \| baseline_kernels: SwiGlu×1 | 288.77 / 139.8101 |
| 5 | [[2039, 65520]] | ["float32"] | {"dim": -1} | [-100, 100] | L-float32-132M-质数非对齐-对称大值域-dim=-1 (last dim 偶) \| baseline_kernels: SwiGlu×1 | 748.86 / 278.3235 |
| 6 | [[1022, 2047]] | ["bfloat16"] | {"dim": 0} | [-0.1, 0.1] | S-bfloat16-2M-非对齐-对称微小值域-dim=0 (split 行轴 1022) \| baseline_kernels: Slice×1 + SwiGlu×1 | 24.14 / 2.1792 |
| 7 | [[1009, 2016]] | ["float16"] | {"dim": -1} | [-1, 2] | S-float16-2M-质数非对齐-非对称小值域-dim=-1 \| baseline_kernels: SwiGlu×1 | 16.1 / 2.1189 |
| 8 | [[1538, 1537]] | ["float32"] | {"dim": 0} | [-5, 10] | S-float32-2M-非对齐-非对称中值域-dim=0 (split 行轴 1538) \| baseline_kernels: Slice×1 + SwiGlu×1 | 31.04 / 4.9248 |
| 9 | [[363, 367, 14]] | ["bfloat16"] | {"dim": -1} | [-50, 100] | S-bfloat16-2M-质数非对齐-非对称大值域-3D-dim=-1 \| baseline_kernels: SwiGlu×1 | 228.19 / 1.9428 |
| 10 | [[2049, 1024]] | ["float16"] | {"dim": 1} | [-65504, 65504] | S-float16-2M-非对齐-float16 边界值-dim=1 (split 列轴 1024) \| baseline_kernels: SwiGlu×1 | 15.46 / 2.1856 |
| 11 | [[3, 7, 13, 1018]] | ["float32"] | {"dim": -1} | [-88, 88] | S-float32-2M-质数非对齐-float32 边界值-4D-dim=-1 \| baseline_kernels: SwiGlu×1 | 9.62 / 1.0 |
| 12 | [[1000003, 2]] | ["bfloat16"] | {"dim": 1} | [-Infinity, Infinity] | S-bfloat16-2M-质数非对齐-inf 特殊值-dim=1 (split 列轴 2) \| baseline_kernels: SwiGlu×1 | 1655.61 / 2.0833 |
| 13 | [[11, 13, 16, 67]] | ["float32"] | {"dim": 2} | [NaN, NaN] | S-float32-150K-质数非对齐-nan 特殊值-4D-dim=2 (split 第三维 16) \| baseline_kernels: Slice×1 + SwiGlu×1 | 14.72 / 1.0 |
| 14 | [[3, 7, 11, 13, 1012]] | ["float16"] | {"dim": -1} | [0, 0] | S-float16-3M-质数非对齐-零值-5D-dim=-1 \| baseline_kernels: SwiGlu×1 | 21.04 / 3.1657 |
| 15 | [[512, 4096]] | ["float32"] | {"dim": -1} | [-0.5, 0.5] | S-float32-2M-对齐-对称微小值域-dim=-1 \| baseline_kernels: SwiGlu×1 | 18.28 / 4.3691 |
| 16 | [[254, 16383]] | ["bfloat16"] | {"dim": 0} | [-1, 3] | S-bfloat16-4M-非对齐-非对称小值域-dim=0 (split 行轴 254) \| baseline_kernels: Slice×1 + SwiGlu×1 | 31.28 / 4.3347 |
| 17 | [[4096, 1023]] | ["float16"] | {"dim": 0} | [-1000, 1000] | S-float16-4M-非对齐-对称大值域-dim=0 (split 行轴 4096) \| baseline_kernels: Slice×1 + SwiGlu×1 | 36.56 / 4.3648 |
| 18 | [[2, 1023, 4096]] | ["float32"] | {"dim": -1} | [-0.2, 0.2] | M-float32-8M-非对齐-对称微小值域-3D-dim=-1 \| baseline_kernels: SwiGlu×1 | 36.44 / 17.4592 |
| 19 | [[4, 510, 4097]] | ["bfloat16"] | {"dim": 1} | [-3, 6] | M-bfloat16-8M-非对齐-非对称中值域-3D-dim=1 (split 第二维 510) \| baseline_kernels: Slice×1 + SwiGlu×1 | 46.8 / 8.7061 |
| 20 | [[2, 3, 17, 512, 100]] | ["float32"] | {"dim": -1} | [-20, 40] | M-float32-10M-非对齐-非对称大值域-5D-dim=-1 \| baseline_kernels: SwiGlu×1 | 78.12 / 10.88 |

### `level2/apply_adam_w` - ApplyAdamW

| 项 | 内容 |
|---|---|
| difficulty/category | L2 / FusedComposite |
| schema | `apply_adam_w(Tensor var, Tensor grad, Tensor m, Tensor v, float lr, float beta1, float beta2, float weight_decay, float epsilon=1e-8, int step=1, bool maximize=false) -> Tensor y` |
| shape_support | var/m/v/grad: 1-8 维 |
| inputs | var: float32/float16/bfloat16 (变量张量（需要优化的参数）)<br>grad: float32/float16/bfloat16 (梯度张量)<br>m: float32/float16/bfloat16 (一阶矩张量（动量）)<br>v: float32/float16/bfloat16 (二阶矩张量) |
| attrs | lr: float (required=True; 学习率)<br>beta1: float (required=True; 一阶矩估计的指数衰减率 (默认 0.9))<br>beta2: float (required=True; 二阶矩估计的指数衰减率 (默认 0.999))<br>weight_decay: float (required=True; 权重衰减系数（解耦）)<br>epsilon: float (required=False; default=1e-8; 数值稳定常数)<br>step: int (required=False; default=1; 当前优化步数 t，用于偏置校正分母 (1 - beta^t)；下游可由此换算 beta_power)<br>maximize: bool (required=False; default=False; 是否最大化目标函数（默认最小化）) |
| outputs | y: float32/float16/bfloat16 (更新后的变量) |
| golden functions | apply_adam_w(var, grad, m, v, lr, beta1, beta2, weight_decay, epsilon, step, maximize) |
| attr value coverage | beta1: 0.9×16, 0.99×2, 0.5×1, 0.0×1<br>beta2: 0.999×16, 0.99×2, 0.9×1, 0.5×1<br>epsilon: 1e-08×16, 1e-06×2, 0.0×1, 0.0001×1<br>lr: 0.001×10, 0.1×4, 0.01×3, 0.0001×3<br>maximize: false×18, true×2<br>weight_decay: 0.0×9, 0.01×5, 0.1×3, 0.5×3 |

| case_id | input_shape | dtype | attrs | value_range | note | baseline_us / t_hw_us |
|---:|---|---|---|---|---|---|
| 1 | [[1024, 1024], [1024, 1024], [1024, 1024], [1024, 1024]] | ["float32", "float32", "float32", "float32"] | {"beta1": 0.9, "beta2": 0.999, "epsilon": 1e-08, "lr": 0.001, "maximize": false, "weight_decay": 0.0} | [[-1, 1], [-1, 1], [-0.1, 0.1], [0, 0.1]] | M-float32-1M-对齐-对称小值域-lr=0.001 \| baseline_kernels: ApplyAdamW×1 | 38.14 / 8.74 |
| 2 | [[2048, 2048], [2048, 2048], [2048, 2048], [2048, 2048]] | ["float16", "float16", "float16", "float16"] | {"beta1": 0.9, "beta2": 0.999, "epsilon": 1e-08, "lr": 0.01, "maximize": false, "weight_decay": 0.01} | [[-2, 2], [-2, 2], [-0.2, 0.2], [0, 0.2]] | M-float16-4M-对齐-对称小值域-lr=0.01 \| baseline_kernels: ApplyAdamW×1 | 51.5 / 17.48 |
| 3 | [[4096, 4096], [4096, 4096], [4096, 4096], [4096, 4096]] | ["bfloat16", "bfloat16", "bfloat16", "bfloat16"] | {"beta1": 0.9, "beta2": 0.999, "epsilon": 1e-08, "lr": 0.0001, "maximize": false, "weight_decay": 0.1} | [[-3, 3], [-3, 3], [-0.3, 0.3], [0, 0.3]] | L-bfloat16-16M-对齐-对称小值域-lr=0.0001 \| baseline_kernels: ApplyAdamW×1 | 244.74 / 69.91 |
| 4 | [[4096, 4096], [4096, 4096], [4096, 4096], [4096, 4096]] | ["float32", "float32", "float32", "float32"] | {"beta1": 0.9, "beta2": 0.999, "epsilon": 1e-08, "lr": 0.1, "maximize": false, "weight_decay": 0.0} | [[-5, 5], [-5, 5], [-0.5, 0.5], [0, 0.5]] | L-float32-67M-对齐-对称中值域-lr=0.1 \| baseline_kernels: ApplyAdamW×1 | 320.99 / 139.81 |
| 5 | [[4096, 8192], [4096, 8192], [4096, 8192], [4096, 8192]] | ["float16", "float16", "float16", "float16"] | {"beta1": 0.9, "beta2": 0.999, "epsilon": 1e-08, "lr": 0.1, "maximize": false, "weight_decay": 0.1} | [[-5, 5], [-5, 5], [-0.5, 0.5], [0, 0.5]] | L-float16-268M-对齐-对称大值域-lr=1.0-wd=1.0 \| baseline_kernels: ApplyAdamW×1 | 306.85 / 139.81 |
| 6 | [[1023, 1023], [1023, 1023], [1023, 1023], [1023, 1023]] | ["bfloat16", "bfloat16", "bfloat16", "bfloat16"] | {"beta1": 0.9, "beta2": 0.999, "epsilon": 1e-08, "lr": 0.001, "maximize": false, "weight_decay": 0.01} | [[-0.1, 0.1], [-0.1, 0.1], [-0.01, 0.01], [0, 0.01]] | S-bfloat16-1M-非对齐-对称微小值域 \| baseline_kernels: ApplyAdamW×1 | 34.42 / 4.36 |
| 7 | [[1009, 1021], [1009, 1021], [1009, 1021], [1009, 1021]] | ["float32", "float32", "float32", "float32"] | {"beta1": 0.5, "beta2": 0.9, "epsilon": 1e-08, "lr": 0.1, "maximize": false, "weight_decay": 0.5} | [[-1, 2], [-1, 2], [-0.1, 0.1], [0, 0.1]] | M-float32-1M-质数非对齐-低动量-beta1=0.5 \| baseline_kernels: ApplyAdamW×1 | 38.56 / 8.58 |
| 8 | [[1537, 769], [1537, 769], [1537, 769], [1537, 769]] | ["float16", "float16", "float16", "float16"] | {"beta1": 0.99, "beta2": 0.99, "epsilon": 1e-06, "lr": 0.0001, "maximize": false, "weight_decay": 0.0} | [[-5, 10], [-5, 10], [-0.5, 0.5], [0, 0.5]] | S-float16-1M-非对齐-高动量-beta1=0.99 \| baseline_kernels: ApplyAdamW×1 | 29.74 / 4.92 |
| 9 | [[363, 367, 373], [363, 367, 373], [363, 367, 373], [363, 367, 373]] | ["bfloat16", "bfloat16", "bfloat16", "bfloat16"] | {"beta1": 0.0, "beta2": 0.5, "epsilon": 1e-08, "lr": 0.01, "maximize": false, "weight_decay": 0.5} | [[-50, 100], [-50, 100], [-5, 5], [0, 5]] | L-bfloat16-50M-质数非对齐-无动量-beta1=0.0-3D \| baseline_kernels: ApplyAdamW×1 | 764.32 / 207.05 |
| 10 | [[2049, 513], [2049, 513], [2049, 513], [2049, 513]] | ["float32", "float32", "float32", "float32"] | {"beta1": 0.9, "beta2": 0.999, "epsilon": 1e-08, "lr": 0.001, "maximize": true, "weight_decay": 0.01} | [[-65504, 65504], [-65504, 65504], [-6550, 6550], [0, 6550]] | M-float32-1M-非对齐-maximize=true \| baseline_kernels: ApplyAdamW×1 | 36.38 / 8.76 |
| 11 | [[3, 7, 13, 4001], [3, 7, 13, 4001], [3, 7, 13, 4001], [3, 7, 13, 4001]] | ["float16", "float16", "float16", "float16"] | {"beta1": 0.9, "beta2": 0.999, "epsilon": 1e-08, "lr": 0.001, "maximize": false, "weight_decay": 0.0} | [[-88, 88], [-88, 88], [-8.8, 8.8], [0, 8.8]] | S-float16-1M-质数非对齐-float32边界值-4D \| baseline_kernels: ApplyAdamW×1 | 28.7 / 4.55 |
| 12 | [[1000003], [1000003], [1000003], [1000003]] | ["bfloat16", "bfloat16", "bfloat16", "bfloat16"] | {"beta1": 0.9, "beta2": 0.999, "epsilon": 1e-08, "lr": 0.001, "maximize": false, "weight_decay": 0.0} | [[-Infinity, Infinity], [-Infinity, Infinity], [-1, 1], [0, 1]] | S-bfloat16-1M-质数非对齐-inf特殊值-1D \| baseline_kernels: ApplyAdamW×1 | 34.1 / 4.17 |
| 13 | [[11, 13, 17, 67, 67], [11, 13, 17, 67, 67], [11, 13, 17, 67, 67], [11, 13, 17, 67, 67]] | ["float32", "float32", "float32", "float32"] | {"beta1": 0.9, "beta2": 0.999, "epsilon": 0.0, "lr": 0.001, "maximize": false, "weight_decay": 0.0} | [[NaN, NaN], [NaN, NaN], [NaN, NaN], [NaN, NaN]] | L-float32-10M-质数非对齐-epsilon=0.0-nan特殊值-5D \| baseline_kernels: ApplyAdamW×1 | 167.04 / 90.94 |
| 14 | [[3, 7, 11, 13, 1013], [3, 7, 11, 13, 1013], [3, 7, 11, 13, 1013], [3, 7, 11, 13, 1013]] | ["float16", "float16", "float16", "float16"] | {"beta1": 0.9, "beta2": 0.999, "epsilon": 1e-08, "lr": 0.001, "maximize": false, "weight_decay": 0.0} | [[0, 0], [0, 0], [0, 0], [0, 0]] | M-float16-3M-质数非对齐-零值-5D \| baseline_kernels: ApplyAdamW×1 | 45.12 / 12.68 |
| 15 | [[512, 2049], [512, 2049], [512, 2049], [512, 2049]] | ["float32", "float32", "float32", "float32"] | {"beta1": 0.9, "beta2": 0.999, "epsilon": 0.0001, "lr": 0.001, "maximize": false, "weight_decay": 0.0} | [[-0.5, 0.5], [-0.5, 0.5], [-0.05, 0.05], [0, 0.05]] | M-float32-1M-非对齐-大epsilon=1e-04 \| baseline_kernels: ApplyAdamW×1 | 38.54 / 8.74 |
| 16 | [[255, 8193], [255, 8193], [255, 8193], [255, 8193]] | ["bfloat16", "bfloat16", "bfloat16", "bfloat16"] | {"beta1": 0.9, "beta2": 0.999, "epsilon": 1e-08, "lr": 0.01, "maximize": false, "weight_decay": 0.01} | [[-1, 3], [-1, 3], [-0.1, 0.1], [0, 0.1]] | M-bfloat16-2M-非对齐-非对称小值域 \| baseline_kernels: ApplyAdamW×1 | 48.32 / 8.71 |
| 17 | [[4097, 511], [4097, 511], [4097, 511], [4097, 511]] | ["float16", "float16", "float16", "float16"] | {"beta1": 0.9, "beta2": 0.999, "epsilon": 1e-08, "lr": 0.1, "maximize": false, "weight_decay": 0.1} | [[-1000, 1000], [-1000, 1000], [-100, 100], [0, 100]] | M-float16-2M-非对齐-对称大值域 \| baseline_kernels: ApplyAdamW×1 | 38.88 / 8.72 |
| 18 | [[2, 511, 2049], [2, 511, 2049], [2, 511, 2049], [2, 511, 2049]] | ["float32", "float32", "float32", "float32"] | {"beta1": 0.9, "beta2": 0.999, "epsilon": 1e-08, "lr": 0.001, "maximize": false, "weight_decay": 0.0} | [[-0.2, 0.2], [-0.2, 0.2], [-0.02, 0.02], [0, 0.02]] | M-float32-2M-非对齐-对称微小值域-3D \| baseline_kernels: ApplyAdamW×1 | 51.46 / 17.45 |
| 19 | [[4, 255, 2049], [4, 255, 2049], [4, 255, 2049], [4, 255, 2049]] | ["bfloat16", "bfloat16", "bfloat16", "bfloat16"] | {"beta1": 0.99, "beta2": 0.99, "epsilon": 1e-06, "lr": 0.0001, "maximize": false, "weight_decay": 0.5} | [[-3, 6], [-3, 6], [-0.3, 0.3], [0, 0.3]] | M-bfloat16-2M-非对齐-非对称中值域-3D \| baseline_kernels: ApplyAdamW×1 | 48.3 / 8.71 |
| 20 | [[2, 3, 17, 1024, 101], [2, 3, 17, 1024, 101], [2, 3, 17, 1024, 101], [2, 3, 17, 1024, 101]] | ["float32", "float32", "float32", "float32"] | {"beta1": 0.9, "beta2": 0.999, "epsilon": 1e-08, "lr": 0.001, "maximize": true, "weight_decay": 0.01} | [[-20, 40], [-20, 40], [-2, 2], [0, 2]] | L-float32-10M-非对齐-非对称大值域-5D-maximize=true \| baseline_kernels: ApplyAdamW×1 | 158.1 / 87.91 |

### `level2/apply_rotary_pos_emb` - ApplyRotaryPosEmb

| 项 | 内容 |
|---|---|
| difficulty/category | L2 / FusedComposite |
| schema | `apply_rotary_pos_emb(Tensor query, Tensor key, Tensor cos, Tensor sin, int layout=0, str rotaryMode="half") -> (Tensor query_out, Tensor key_out)` |
| shape_support | query: (batch_size, seq_len, num_heads, head_dim) 或 (batch_size, num_heads, seq_len, head_dim)<br>key: 同 query<br>cos: (seq_len, head_dim/2) 或 (batch_size, seq_len, head_dim/2)<br>sin: (seq_len, head_dim/2) 或 (batch_size, seq_len, head_dim/2)<br> |
| inputs | query: float32/float16/bfloat16 (查询张量)<br>key: float32/float16/bfloat16 (键张量)<br>cos: float32/float16/bfloat16 (余弦位置编码)<br>sin: float32/float16/bfloat16 (正弦位置编码) |
| attrs | layout: int (required=False; default=0; 输入布局 (0: [B,S,N,D], 1: [B,N,S,D]))<br>rotaryMode: string (required=False; default=half; 旋转模式 ("half": 连续半分式，"interleaved": 交错式)) |
| outputs | query_out: float32/float16/bfloat16 (旋转后的查询张量)<br>key_out: float32/float16/bfloat16 (旋转后的键张量) |
| golden functions | apply_rotary_pos_emb(query, key, cos, sin, layout, rotaryMode) |
| attr value coverage | layout: 0×13, 1×7<br>rotaryMode: "half"×14, "interleaved"×6 |

| case_id | input_shape | dtype | attrs | value_range | note | baseline_us / t_hw_us |
|---:|---|---|---|---|---|---|
| 1 | [[16, 512, 16, 128], [16, 512, 16, 128], [512, 64], [512, 64]] | ["float16", "float16", "float16", "float16"] | {"layout": 0, "rotaryMode": "half"} | [[-1, 1], [-1, 1], [-1, 1], [-1, 1]] | M-float16-16M-对齐-layout=0-half-B,S,N,D \| baseline_kernels: ConcatD×2 + BroadcastTo×2 + ApplyRotaryPosEmb×1 | 89.56 / 35.02 |
| 2 | [[7, 1021, 31, 64], [7, 1021, 31, 64], [1021, 32], [1021, 32]] | ["float32", "float32", "float32", "float32"] | {"layout": 0, "rotaryMode": "half"} | [[-2, 2], [-2, 2], [-1, 1], [-1, 1]] | L-float32-14M-质数非对齐-layout=0-half-B,S,N,D \| baseline_kernels: ConcatD×2 + BroadcastTo×2 + ApplyRotaryPosEmb×1 | 113.24 / 59.22 |
| 3 | [[31, 251, 7, 128], [31, 251, 7, 128], [251, 64], [251, 64]] | ["bfloat16", "bfloat16", "bfloat16", "bfloat16"] | {"layout": 0, "rotaryMode": "half"} | [[-3, 3], [-3, 3], [-1, 1], [-1, 1]] | M-bfloat16-7M-质数非对齐-layout=0-half-B,S,N,D \| baseline_kernels: ConcatD×2 + BroadcastTo×2 + ApplyRotaryPosEmb×1 | 78.24 / 14.56 |
| 4 | [[15, 16, 511, 128], [15, 16, 511, 128], [511, 64], [511, 64]] | ["float16", "float16", "float16", "float16"] | {"layout": 1, "rotaryMode": "half"} | [[-10, 10], [-10, 10], [-1, 1], [-1, 1]] | M-float16-15M-质数非对齐-layout=1-half-B,N,S,D \| baseline_kernels: ConcatD×2 + BroadcastTo×2 + Transpose×4 + ApplyRotaryPosEmb×1 | 246.2 / 32.77 |
| 5 | [[8, 2048, 16, 128], [8, 2048, 16, 128], [2048, 64], [2048, 64]] | ["float32", "float32", "float32", "float32"] | {"layout": 0, "rotaryMode": "interleaved"} | [[-100, 100], [-100, 100], [-1, 1], [-1, 1]] | L-float32-33M-对齐-layout=0-interleaved-B,S,N,D \| baseline_kernels: BroadcastTo×4 + RepeatInterleaveV2×2 + ApplyRotaryPosEmb×1 | 391.07 / 140.36 |
| 6 | [[17, 15, 1021, 64], [17, 15, 1021, 64], [1021, 32], [1021, 32]] | ["bfloat16", "bfloat16", "bfloat16", "bfloat16"] | {"layout": 1, "rotaryMode": "interleaved"} | [[-1000, 1000], [-1000, 1000], [-1, 1], [-1, 1]] | M-bfloat16-16M-质数非对齐-layout=1-interleaved-B,N,S,D \| baseline_kernels: BroadcastTo×4 + RepeatInterleaveV2×2 + Transpose×4 + ApplyRotaryPosEmb×1 | 639.61 / 34.78 |
| 7 | [[13, 511, 13, 128], [13, 511, 13, 128], [511, 64], [511, 64]] | ["float16", "float16", "float16", "float16"] | {"layout": 0, "rotaryMode": "half"} | [[-0.1, 0.1], [-0.1, 0.1], [-1, 1], [-1, 1]] | M-float16-10M-非对齐-layout=0-half-微小值域 \| baseline_kernels: ConcatD×2 + BroadcastTo×2 + ApplyRotaryPosEmb×1 | 73.08 / 23.1 |
| 8 | [[7, 1009, 7, 128], [7, 1009, 7, 128], [1009, 64], [1009, 64]] | ["float32", "float32", "float32", "float32"] | {"layout": 0, "rotaryMode": "half"} | [[-1, 2], [-1, 2], [-1, 1], [-1, 1]] | M-float32-7M-质数非对齐-layout=0-half-非对称 \| baseline_kernels: ConcatD×2 + BroadcastTo×2 + ApplyRotaryPosEmb×1 | 74.4 / 26.64 |
| 9 | [[257, 17, 17, 128], [257, 17, 17, 128], [17, 64], [17, 64]] | ["bfloat16", "bfloat16", "bfloat16", "bfloat16"] | {"layout": 1, "rotaryMode": "half"} | [[-5, 10], [-5, 10], [-1, 1], [-1, 1]] | M-bfloat16-9M-非对齐-layout=1-half-非对称 \| baseline_kernels: ConcatD×2 + BroadcastTo×2 + Transpose×4 + ApplyRotaryPosEmb×1 | 275.47 / 19.81 |
| 10 | [[11, 503, 11, 128], [11, 503, 11, 128], [503, 64], [503, 64]] | ["float16", "float16", "float16", "float16"] | {"layout": 0, "rotaryMode": "interleaved"} | [[-50, 100], [-50, 100], [-1, 1], [-1, 1]] | M-float16-8M-质数非对齐-layout=0-interleaved \| baseline_kernels: BroadcastTo×4 + RepeatInterleaveV2×2 + ApplyRotaryPosEmb×1 | 343.57 / 16.3 |
| 11 | [[19, 1023, 19, 64], [19, 1023, 19, 64], [1023, 32], [1023, 32]] | ["float32", "float32", "float32", "float32"] | {"layout": 0, "rotaryMode": "half"} | [[-65504, 65504], [-65504, 65504], [-1, 1], [-1, 1]] | L-float32-24M-非对齐-float16边界值 \| baseline_kernels: ConcatD×2 + BroadcastTo×2 + ApplyRotaryPosEmb×1 | 186.7 / 98.62 |
| 12 | [[4001, 3, 3, 64], [4001, 3, 3, 64], [3, 32], [3, 32]] | ["bfloat16", "bfloat16", "bfloat16", "bfloat16"] | {"layout": 1, "rotaryMode": "interleaved"} | [[-88, 88], [-88, 88], [-1, 1], [-1, 1]] | S-bfloat16-2M-质数非对齐-float32边界值 \| baseline_kernels: BroadcastTo×4 + RepeatInterleave×2 + Transpose×4 + ApplyRotaryPosEmb×1 | 219.96 / 4.8 |
| 13 | [[1, 500001, 1, 64], [1, 500001, 1, 64], [500001, 32], [500001, 32]] | ["float16", "float16", "float16", "float16"] | {"layout": 0, "rotaryMode": "half"} | [[-Infinity, Infinity], [-Infinity, Infinity], [-1, 1], [-1, 1]] | M-float16-32M-质数非对齐-inf特殊值 \| baseline_kernels: ConcatD×2 + ApplyRotaryPosEmb×1 | 425.07 / 100.0 |
| 14 | [[3, 13, 17, 128], [3, 13, 17, 128], [13, 64], [13, 64]] | ["float32", "float32", "float32", "float32"] | {"layout": 0, "rotaryMode": "half"} | [[NaN, NaN], [NaN, NaN], [NaN, NaN], [NaN, NaN]] | S-float32-85K-质数非对齐-nan特殊值 \| baseline_kernels: ConcatD×2 + BroadcastTo×2 + ApplyRotaryPosEmb×1 | 27.66 / 1.0 |
| 15 | [[509, 4, 4, 128], [509, 4, 4, 128], [4, 64], [4, 64]] | ["bfloat16", "bfloat16", "bfloat16", "bfloat16"] | {"layout": 1, "rotaryMode": "half"} | [[0, 0], [0, 0], [0, 0], [0, 0]] | S-bfloat16-360K-质数非对齐-零值测试 \| baseline_kernels: ConcatD×2 + BroadcastTo×2 + Transpose×4 + ApplyRotaryPosEmb×1 | 147.0 / 2.17 |
| 16 | [[16, 61, 16, 128], [16, 61, 16, 128], [61, 64], [61, 64]] | ["float16", "float16", "float16", "float16"] | {"layout": 0, "rotaryMode": "half"} | [[-0.5, 0.5], [-0.5, 0.5], [-1, 1], [-1, 1]] | M-float16-2M-混合质数非对齐-layout=0-half-微小值域 \| baseline_kernels: ConcatD×2 + BroadcastTo×2 + ApplyRotaryPosEmb×1 | 41.34 / 4.17 |
| 17 | [[1023, 31, 31, 64], [1023, 31, 31, 64], [31, 32], [31, 32]] | ["float32", "float32", "float32", "float32"] | {"layout": 1, "rotaryMode": "interleaved"} | [[-1, 3], [-1, 3], [-1, 1], [-1, 1]] | L-float32-60M-非对齐-layout=1-interleaved-非对称 \| baseline_kernels: BroadcastTo×4 + RepeatInterleaveV2×2 + Transpose×4 + ApplyRotaryPosEmb×1 | 3891.72 / 262.16 |
| 18 | [[8, 255, 8, 128], [8, 255, 8, 128], [255, 64], [255, 64]] | ["bfloat16", "bfloat16", "bfloat16", "bfloat16"] | {"layout": 0, "rotaryMode": "half"} | [[-1000, 1000], [-1000, 1000], [-1, 1], [-1, 1]] | L-bfloat16-2M-非对齐-layout=0-half-大值域 \| baseline_kernels: ConcatD×2 + BroadcastTo×2 + ApplyRotaryPosEmb×1 | 48.88 / 4.39 |
| 19 | [[127, 4, 4, 128], [127, 4, 4, 128], [4, 64], [4, 64]] | ["float16", "float16", "float16", "float16"] | {"layout": 1, "rotaryMode": "half"} | [[-0.2, 0.2], [-0.2, 0.2], [-1, 1], [-1, 1]] | S-float16-260K-质数非对齐-layout=1-half-微小值域 \| baseline_kernels: ConcatD×2 + BroadcastTo×2 + Transpose×4 + ApplyRotaryPosEmb×1 | 88.08 / 1.0 |
| 20 | [[7, 2047, 7, 128], [7, 2047, 7, 128], [2047, 64], [2047, 64]] | ["float32", "float32", "float32", "float32"] | {"layout": 0, "rotaryMode": "interleaved"} | [[-3, 6], [-3, 6], [-1, 1], [-1, 1]] | M-float32-12M-质数非对齐-layout=0-interleaved-非对称中值域 \| baseline_kernels: BroadcastTo×4 + RepeatInterleaveV2×2 + ApplyRotaryPosEmb×1 | 183.04 / 54.04 |

### `level2/arg_max` - ArgMax

| 项 | 内容 |
|---|---|
| difficulty/category | L2 / SortSelect |
| schema | `arg_max(Tensor input, int dim, bool keepdim=false) -> Tensor indices` |
| shape_support | 输入支持 0-8 维 |
| inputs | input: float16/float32/bfloat16/int32/int64 (输入张量) |
| attrs | dim: int64 (required=True; 计算 argmax 的维度)<br>keepdim: bool (required=False; default=False; 是否保留约简维度) |
| outputs | indices: int64 (最大值的索引张量，dtype 固定 int64) |
| golden functions | arg_max(input, dim, keepdim) |
| attr value coverage | dim: -1×12, 0×4, 1×3, 2×1 |

| case_id | input_shape | dtype | attrs | value_range | note | baseline_us / t_hw_us |
|---:|---|---|---|---|---|---|
| 1 | [[1048576]] | ["float16"] | {"dim": -1} | [-1, 1] | S-float16-1M-对齐-1D-dim=-1 \| baseline_kernels: ArgMaxV2×1 + Cast×1 | 68.78 / 1.09 |
| 2 | [[2048, 2048]] | ["float32"] | {"dim": -1} | [-2, 2] | M-float32-4M-对齐-2D-dim=-1 \| baseline_kernels: ArgMaxV2×1 + Cast×1 | 38.06 / 8.74 |
| 3 | [[4096, 4096]] | ["bfloat16"] | {"dim": -1} | [-3, 3] | M-bfloat16-16M-对齐-2D-dim=-1 \| baseline_kernels: ArgMaxV2×1 + Cast×1 | 81.68 / 17.48 |
| 4 | [[8192, 8192]] | ["int32"] | {"dim": 0} | [-10000, 10000] | L-int32-67M-对齐-2D-dim=0-中值域 \| baseline_kernels: ArgMaxV2×1 + Cast×1 | 3120.52 / 139.81 |
| 5 | [[4096, 8192]] | ["int64"] | {"dim": -1} | [-100000, 100000] | L-int64-268M-对齐-2D-dim=-1-大值域 \| baseline_kernels: ArgMaxV2×1 + Cast×1 | 11959.64 / 139.81 |
| 6 | [[8192, 8192]] | ["float32"] | {"dim": 0} | [-1000, 1000] | L-float32-1G-对齐-2D-dim=0-大值域 \| baseline_kernels: ArgMaxV2×1 + Cast×1 | 3273.99 / 139.81 |
| 7 | [[1023, 1023]] | ["float16"] | {"dim": -1} | [-0.1, 0.1] | S-float16-1M-非对齐-2D-dim=-1-微小值域 \| baseline_kernels: ArgMaxV2×1 + Cast×1 | 17.92 / 1.09 |
| 8 | [[1009, 1021]] | ["float32"] | {"dim": 0} | [-1, 2] | S-float32-1M-质数非对齐-2D-dim=0-非对称 \| baseline_kernels: ArgMaxV2×1 + Cast×1 | 390.65 / 2.15 |
| 9 | [[1537, 769]] | ["bfloat16"] | {"dim": -1} | [-5, 10] | S-bfloat16-1M-非对齐-2D-dim=-1-非对称 \| baseline_kernels: ArgMaxV2×1 + Cast×1 | 24.36 / 1.23 |
| 10 | [[363, 367, 373]] | ["int32"] | {"dim": 1} | [-50, 100] | L-int32-50M-质数非对齐-3D-dim=1 \| baseline_kernels: ArgMaxV2×1 + Cast×1 | 1380.93 / 103.53 |
| 11 | [[2049, 513]] | ["float16"] | {"dim": -1} | [-65504, 65504] | S-float16-1M-非对齐-2D-dim=-1-float16边界值 \| baseline_kernels: ArgMaxV2×1 + Cast×1 | 26.26 / 1.1 |
| 12 | [[3, 7, 13, 4001]] | ["float32"] | {"dim": -1} | [-88, 88] | S-float32-1M-质数非对齐-4D-dim=-1-float32边界值 \| baseline_kernels: ArgMaxV2×1 + Cast×1 | 13.92 / 2.28 |
| 13 | [[2, 7, 256, 251]] | ["bfloat16"] | {"dim": 1} | [-0.01, 0.01] | S-bfloat16-900K-质数非对齐-4D-dim=1-微小值域 \| baseline_kernels: ArgMaxV2×1 + Cast×1 | 19.82 / 1.0 |
| 14 | [[1048583]] | ["float32"] | {"dim": -1} | [-Infinity, Infinity] | S-float32-1M-质数非对齐-1D-dim=-1-inf特殊值 \| baseline_kernels: ArgMaxV2×1 + Cast×1 | 141.52 / 2.18 |
| 15 | [[11, 13, 17, 67, 67]] | ["float16"] | {"dim": 2} | [NaN, NaN] | M-float16-10M-质数非对齐-5D-dim=2-nan特殊值 \| baseline_kernels: ArgMaxV2×1 + Cast×1 | 81.56 / 11.36 |
| 16 | [[3, 7, 11, 13, 1013]] | ["int64"] | {"dim": -1} | [0, 0] | M-int64-3M-质数非对齐-5D-dim=-1-零值 \| baseline_kernels: ArgMaxV2×1 + Cast×1 | 1333.97 / 12.68 |
| 17 | [[512, 2049]] | ["float32"] | {"dim": -1} | [-0.5, 0.5] | S-float32-1M-非对齐-2D-dim=-1-微小值域 \| baseline_kernels: ArgMaxV2×1 + Cast×1 | 16.38 / 2.19 |
| 18 | [[255, 8193]] | ["bfloat16"] | {"dim": 0} | [-1, 3] | S-bfloat16-2M-非对齐-2D-dim=0-非对称 \| baseline_kernels: ArgMaxV2×1 + Cast×1 | 116.88 / 2.18 |
| 19 | [[4097, 511]] | ["int32"] | {"dim": -1} | [-1000, 1000] | S-int32-2M-非对齐-2D-dim=-1-大值域 \| baseline_kernels: ArgMaxV2×1 + Cast×1 | 133.6 / 4.36 |
| 20 | [[2, 511, 2049]] | ["float16"] | {"dim": 1} | [-3, 6] | S-float16-2M-非对齐-3D-dim=1-非对称中值域 \| baseline_kernels: ArgMaxV2×1 + Cast×1 | 408.77 / 2.18 |

### `level2/cross_entropy_loss` - CrossEntropyLoss

| 项 | 内容 |
|---|---|
| difficulty/category | L2 / NumericalStable |
| schema | `cross_entropy_loss(Tensor input, Tensor target, str reduction="mean", int ignore_index=-100) -> Tensor loss` |
| shape_support | input: (N, C) 或 (N, C, d1, d2, ...) - channel_first 约定，C 为类别维度<br>target: (N,) 或 (N, d1, d2, ...) 硬标签，或 (N, C) 软标签<br> |
| inputs | input: float32/float16/bfloat16 (输入 logits 张量（未经 softmax）)<br>target: int32/int64/float32/float16/bfloat16 (目标标签索引（hard labels）或概率分布（soft labels）) |
| attrs | reduction: string (required=False; default=mean; 损失聚合方式 ('none' \| 'mean' \| 'sum'))<br>ignore_index: int (required=False; default=-100; 忽略的标签索引（不影响损失计算）) |
| outputs | loss: float32/float16/bfloat16 (损失值（reduction='none' 时 shape 为 (N,)，否则为标量）) |
| golden functions | cross_entropy_loss(input, target, reduction, ignore_index) |
| attr value coverage | ignore_index: -100×14, -1×2, 0×1, 100×1, 50×1, 10×1<br>reduction: "mean"×16, "sum"×2, "none"×2 |

| case_id | input_shape | dtype | attrs | value_range | note | baseline_us / t_hw_us |
|---:|---|---|---|---|---|---|
| 1 | [[1024, 2048], [1024]] | ["float16", "int64"] | {"ignore_index": -100, "reduction": "mean"} | [[-1, 1], [0, 2047]] | S-float16-int64_target-2M-对齐-对称小值域-mean \| baseline_kernels: LogSoftmaxV2×1 + OnesLike×1 + Cast×4 + MemSet×1 + NLLLoss×1 | 76.38 / 2.19 |
| 2 | [[2048, 4096], [2048]] | ["float32", "int64"] | {"ignore_index": -100, "reduction": "mean"} | [[-2, 2], [0, 4095]] | M-float32-int64_target-8M-对齐-对称小值域-mean \| baseline_kernels: LogSoftmaxV2×1 + OnesLike×1 + MemSet×1 + NLLLoss×1 | 103.16 / 17.48 |
| 3 | [[4096, 8192], [4096]] | ["bfloat16", "int64"] | {"ignore_index": -100, "reduction": "mean"} | [[-3, 3], [0, 8191]] | M-bfloat16-int64_target-33M-对齐-对称小值域-mean \| baseline_kernels: LogSoftmaxV2×1 + OnesLike×1 + MemSet×1 + NLLLoss×1 | 254.69 / 34.97 |
| 4 | [[8192, 16384], [8192]] | ["float16", "int64"] | {"ignore_index": -100, "reduction": "sum"} | [[-10, 10], [0, 16383]] | L-float16-134M-对齐-对称中值域-sum \| baseline_kernels: LogSoftmaxV2×1 + OnesLike×1 + Cast×4 + MemSet×1 + NLLLoss×1 | 1672.27 / 139.84 |
| 5 | [[4096, 16384], [4096]] | ["float32", "int64"] | {"ignore_index": -100, "reduction": "none"} | [[-100, 100], [0, 16383]] | L-float32-536M-对齐-对称大值域-none \| baseline_kernels: LogSoftmaxV2×1 + OnesLike×1 + NLLLoss×1 | 599.63 / 139.83 |
| 6 | [[1023, 2047], [1023]] | ["bfloat16", "int64"] | {"ignore_index": -1, "reduction": "mean"} | [[-0.1, 0.1], [0, 2046]] | S-bfloat16-2M-非对齐-对称微小值域-ignore_index=-1 \| baseline_kernels: LogSoftmaxV2×1 + OnesLike×1 + MemSet×1 + NLLLoss×1 | 78.86 / 2.19 |
| 7 | [[1009, 1021], [1009]] | ["float16", "int64"] | {"ignore_index": 0, "reduction": "mean"} | [[-1, 2], [0, 1020]] | S-float16-1M-质数非对齐-ignore_index=0 \| baseline_kernels: LogSoftmaxV2×1 + OnesLike×1 + Cast×4 + MemSet×1 + NLLLoss×1 | 69.76 / 1.08 |
| 8 | [[1537, 769], [1537]] | ["float32", "int64"] | {"ignore_index": 100, "reduction": "mean"} | [[-5, 10], [0, 768]] | S-float32-1M-非对齐-ignore_index=100 \| baseline_kernels: LogSoftmaxV2×1 + OnesLike×1 + MemSet×1 + NLLLoss×1 | 63.18 / 2.47 |
| 9 | [[363, 373, 367], [363, 367]] | ["bfloat16", "int64"] | {"ignore_index": -100, "reduction": "mean"} | [[-50, 100], [0, 372]] | M-bfloat16-50M-质数非对齐-3D \| baseline_kernels: LogSoftmaxV2×1 + OnesLike×1 + Transpose×1 + MemSet×1 + NLLLoss×1 | 1393.19 / 58.11 |
| 10 | [[2049, 513], [2049]] | ["float16", "int64"] | {"ignore_index": -100, "reduction": "mean"} | [[-400, 400], [0, 512]] | S-float16-1M-非对齐-float16边界值 \| baseline_kernels: LogSoftmaxV2×1 + OnesLike×1 + Cast×4 + MemSet×1 + NLLLoss×1 | 73.36 / 1.1 |
| 11 | [[3, 4001, 7, 13], [3, 7, 13]] | ["float32", "int64"] | {"ignore_index": -100, "reduction": "mean"} | [[-88, 88], [0, 4000]] | S-float32-1M-质数非对齐-float32边界值-4D \| baseline_kernels: LogSoftmaxV2×1 + OnesLike×1 + Transpose×1 + MemSet×1 + NLLLoss×1 | 239.28 / 2.28 |
| 12 | [[1000003, 2], [1000003]] | ["bfloat16", "int64"] | {"ignore_index": -100, "reduction": "mean"} | [[-1000, 1000], [0, 1]] | M-bfloat16-2M-质数非对齐-大值域-二分类 \| baseline_kernels: LogSoftmaxV2×1 + OnesLike×1 + MemSet×1 + NLLLoss×1 | 786.86 / 6.25 |
| 13 | [[11, 67, 13, 17, 67], [11, 13, 17, 67]] | ["float16", "int64"] | {"ignore_index": -100, "reduction": "mean"} | [[-10, 10], [0, 66]] | M-float16-10M-质数非对齐-常规值域-5D \| baseline_kernels: LogSoftmaxV2×1 + OnesLike×1 + Cast×4 + Transpose×1 + MemSet×1 + NLLLoss×1 | 429.05 / 12.89 |
| 14 | [[3, 1013, 7, 11, 13], [3, 7, 11, 13]] | ["float32", "int64"] | {"ignore_index": -100, "reduction": "mean"} | [[0, 0], [0, 1012]] | M-float32-3M-质数非对齐-logits=0特殊值-5D \| baseline_kernels: LogSoftmaxV2×1 + OnesLike×1 + Transpose×1 + MemSet×1 + NLLLoss×1 | 195.5 / 6.35 |
| 15 | [[512, 2049], [512]] | ["bfloat16", "int64"] | {"ignore_index": -100, "reduction": "mean"} | [[-0.5, 0.5], [0, 2048]] | S-bfloat16-1M-非对齐-对称微小值域 \| baseline_kernels: LogSoftmaxV2×1 + OnesLike×1 + MemSet×1 + NLLLoss×1 | 63.04 / 1.09 |
| 16 | [[255, 8193], [255]] | ["float16", "int64"] | {"ignore_index": 50, "reduction": "sum"} | [[-1, 3], [0, 8192]] | S-float16-2M-非对齐-ignore_index=50-sum \| baseline_kernels: LogSoftmaxV2×1 + OnesLike×1 + Cast×4 + MemSet×1 + NLLLoss×1 | 69.54 / 2.18 |
| 17 | [[4097, 511], [4097]] | ["float32", "int64"] | {"ignore_index": -1, "reduction": "none"} | [[-1000, 1000], [0, 510]] | S-float32-2M-非对齐-对称大值域-none \| baseline_kernels: LogSoftmaxV2×1 + OnesLike×1 + NLLLoss×1 | 41.12 / 4.38 |
| 18 | [[2, 2049, 511], [2, 511]] | ["bfloat16", "int64"] | {"ignore_index": -100, "reduction": "mean"} | [[-0.2, 0.2], [0, 2048]] | S-bfloat16-2M-非对齐-对称微小值域-3D \| baseline_kernels: LogSoftmaxV2×1 + OnesLike×1 + Transpose×1 + MemSet×1 + NLLLoss×1 | 186.6 / 2.44 |
| 19 | [[4, 2049, 255], [4, 255]] | ["float16", "int64"] | {"ignore_index": 10, "reduction": "mean"} | [[-3, 6], [0, 2048]] | S-float16-2M-非对齐-ignore_index=10 \| baseline_kernels: LogSoftmaxV2×1 + OnesLike×1 + Cast×4 + Transpose×1 + MemSet×1 + NLLLoss×1 | 200.46 / 2.44 |
| 20 | [[2, 101, 3, 17, 1024], [2, 3, 17, 1024]] | ["float32", "int64"] | {"ignore_index": -100, "reduction": "mean"} | [[-20, 40], [0, 100]] | M-float32-10M-非对齐-非对称大值域-5D \| baseline_kernels: LogSoftmaxV2×1 + OnesLike×1 + Transpose×1 + MemSet×1 + NLLLoss×1 | 300.11 / 22.41 |

### `level2/cummin` - Cummin

| 项 | 内容 |
|---|---|
| difficulty/category | L2 / Reduction |
| schema | `cummin(Tensor input, int dim) -> (Tensor values, Tensor indices)` |
| shape_support | 输入输出shape相同 |
| inputs | input: float16/float32/int32/bfloat16 (输入张量) |
| attrs | dim: int64 (required=True; 计算累积最小值的轴) |
| outputs | values: float16/float32/int32/bfloat16 (累积最小值张量，shape 与 input 相同，dtype 与 input 相同)<br>indices: int64 (累积最小值对应的索引张量，shape 与 input 相同，dtype 为 int64) |
| golden functions | cummin(input, dim) |
| attr value coverage | dim: -1×13, 0×3, 1×3, 2×1 |

| case_id | input_shape | dtype | attrs | value_range | note | baseline_us / t_hw_us |
|---:|---|---|---|---|---|---|
| 1 | [[1024, 1024]] | ["float16"] | {"dim": -1} | [-1, 1] | S-float16-1M-对齐-对称小值域-dim=-1 \| baseline_kernels: Transpose×3 + Cummin×1 + Cast×1 | 2629.31 / 1.092 |
| 2 | [[2048, 2048]] | ["float32"] | {"dim": -1} | [-2, 2] | M-float32-4M-对齐-对称小值域-dim=-1 \| baseline_kernels: Transpose×3 + Cummin×1 + Cast×1 | 3710.91 / 8.738 |
| 3 | [[4096, 4096]] | ["bfloat16"] | {"dim": -1} | [-3, 3] | M-bfloat16-16M-对齐-对称小值域-dim=-1 \| baseline_kernels: Transpose×3 + Cummin×1 + Cast×1 | 11432.97 / 33.554 |
| 4 | [[8192, 8192]] | ["int32"] | {"dim": -1} | [-10000, 10000] | L-int32-67M-对齐-对称中值域-dim=-1 \| baseline_kernels: Transpose×3 + Cummin×1 + Cast×1 | 13891.7 / 145.403 |
| 5 | [[16384, 16384]] | ["float16"] | {"dim": 0} | [-100, 100] | L-float16-268M-对齐-对称大值域-dim=0 \| baseline_kernels: Cummin×1 + Cast×1 | 56047.64 / 313.175 |
| 6 | [[8192, 8192]] | ["float32"] | {"dim": 1} | [-1000, 1000] | L-float32-1G-对齐-对称大值域-dim=1 \| baseline_kernels: Transpose×3 + Cummin×1 + Cast×1 | 20135.28 / 145.403 |
| 7 | [[1023, 1023]] | ["bfloat16"] | {"dim": -1} | [-0.1, 0.1] | S-bfloat16-1M-非对齐-对称微小值域-dim=-1 \| baseline_kernels: Transpose×3 + Cummin×1 + Cast×1 | 3204.76 / 1.744 |
| 8 | [[1009, 1021]] | ["float16"] | {"dim": 0} | [-1, 2] | S-float16-1M-质数非对齐-非对称小值域-dim=0 \| baseline_kernels: Cummin×1 + Cast×1 | 3055.64 / 1.073 |
| 9 | [[1537, 769]] | ["float32"] | {"dim": -1} | [-5, 10] | S-float32-1M-非对齐-非对称中值域-dim=-1 \| baseline_kernels: Transpose×3 + Cummin×1 + Cast×1 | 824.36 / 2.462 |
| 10 | [[363, 367, 373]] | ["bfloat16"] | {"dim": 1} | [-50, 100] | M-bfloat16-50M-质数非对齐-非对称大值域-3D-dim=1 \| baseline_kernels: Transpose×3 + Cummin×1 + Cast×1 | 4373.59 / 74.537 |
| 11 | [[2049, 513]] | ["float16"] | {"dim": -1} | [-65504, 65504] | S-float16-1M-非对齐-float16边界值-dim=-1 \| baseline_kernels: Transpose×3 + Cummin×1 + Cast×1 | 1058.7 / 1.095 |
| 12 | [[3, 7, 13, 4001]] | ["float32"] | {"dim": -1} | [-88, 88] | S-float32-1M-质数非对齐-float32边界值-4D-dim=-1 \| baseline_kernels: Transpose×3 + Cummin×1 + Cast×1 | 6412.19 / 2.276 |
| 13 | [[1000003]] | ["bfloat16"] | {"dim": -1} | [-Infinity, Infinity] | S-bfloat16-1M-质数非对齐-inf特殊值-1D-dim=-1 \| baseline_kernels: Cummin×1 + Cast×1 | 749479.33 / 3.333 |
| 14 | [[11, 13, 17, 67, 67]] | ["float16"] | {"dim": 2} | [NaN, NaN] | M-float16-10M-质数非对齐-nan特殊值-5D-dim=2 \| baseline_kernels: Transpose×3 + Cummin×1 + Cast×1 | 626.09 / 11.367 |
| 15 | [[3, 7, 11, 13, 1013]] | ["int32"] | {"dim": -1} | [0, 0] | M-int32-3M-质数非对齐-零值-5D-dim=-1 \| baseline_kernels: Transpose×3 + Cummin×1 + Cast×1 | 2246.61 / 6.338 |
| 16 | [[512, 2049]] | ["float32"] | {"dim": -1} | [-0.5, 0.5] | S-float32-1M-非对齐-对称微小值域-dim=-1 \| baseline_kernels: Transpose×3 + Cummin×1 + Cast×1 | 3270.78 / 2.186 |
| 17 | [[255, 8193]] | ["bfloat16"] | {"dim": 0} | [-1, 3] | S-bfloat16-2M-非对齐-非对称小值域-dim=0 \| baseline_kernels: Cummin×1 + Cast×1 | 592.35 / 2.786 |
| 18 | [[4097, 511]] | ["float16"] | {"dim": -1} | [-1000, 1000] | S-float16-2M-非对齐-对称大值域-dim=-1 \| baseline_kernels: Transpose×3 + Cummin×1 + Cast×1 | 1659.83 / 2.181 |
| 19 | [[2, 511, 2049]] | ["float32"] | {"dim": 1} | [-0.2, 0.2] | S-float32-2M-非对齐-对称微小值域-3D-dim=1 \| baseline_kernels: Transpose×3 + Cummin×1 + Cast×1 | 1618.59 / 4.363 |
| 20 | [[4, 255, 2049]] | ["bfloat16"] | {"dim": -1} | [-3, 6] | S-bfloat16-2M-非对齐-非对称中值域-3D-dim=-1 \| baseline_kernels: Transpose×3 + Cummin×1 + Cast×1 | 6353.19 / 4.18 |

### `level2/dynamic_quant` - DynamicQuant

| 项 | 内容 |
|---|---|
| difficulty/category | L2 / FusedComposite |
| schema | `dynamic_quant(Tensor x) -> (Tensor y, Tensor scale)` |
| shape_support | 输入 x: 2-8 维（NPU API 硬性要求 ≥ 2 维）；输出 y: 同 x；输出 scale: x.shape[:-1] |
| inputs | x: float16/bfloat16 (输入张量（沿 last-dim 量化；NPU API 不支持 float32 输入）) |
| attrs | - |
| outputs | y: int8 (量化后的张量（int8，shape 与 x 一致）)<br>scale: float32 (每 token 反量化系数 = row_max(abs(x)) / 127；下游 W8A8 / KV cache 反量化必需) |
| golden functions | dynamic_quant(x) |
| attr value coverage | - |

| case_id | input_shape | dtype | attrs | value_range | note | baseline_us / t_hw_us |
|---:|---|---|---|---|---|---|
| 1 | [[1024, 1024]] | ["float16"] | {} | [-1, 1] | S-float16-1M-对齐-对称小值域 \| baseline_kernels: DynamicQuant×1 | 11.64 / 1.57 |
| 2 | [[2048, 2048]] | ["bfloat16"] | {} | [-2, 2] | M-bfloat16-4M-对齐-对称小值域 \| baseline_kernels: DynamicQuant×1 | 18.9 / 8.74 |
| 3 | [[4096, 4096]] | ["bfloat16"] | {} | [-3, 3] | M-bfloat16-16M-对齐-对称小值域 \| baseline_kernels: DynamicQuant×1 | 48.72 / 25.17 |
| 4 | [[8192, 8192]] | ["float16"] | {} | [-10, 10] | L-float16-67M-对齐-对称中值域 \| baseline_kernels: DynamicQuant×1 | 175.04 / 100.67 |
| 5 | [[8192, 8192]] | ["bfloat16"] | {} | [-100, 100] | L-bfloat16-268M-对齐-对称大值域 \| baseline_kernels: DynamicQuant×1 | 176.18 / 139.81 |
| 6 | [[8192, 16384]] | ["bfloat16"] | {} | [-1000, 1000] | L-bfloat16-1G-对齐-对称大值域 \| baseline_kernels: DynamicQuant×1 | 360.59 / 201.33 |
| 7 | [[1023, 1023]] | ["float16"] | {} | [-0.1, 0.1] | S-float16-1M-非对齐-对称微小值域 \| baseline_kernels: DynamicQuant×1 | 15.6 / 1.57 |
| 8 | [[1009, 1021]] | ["bfloat16"] | {} | [-1, 2] | S-bfloat16-1M-质数非对齐-非对称小值域 \| baseline_kernels: DynamicQuant×1 | 15.3 / 2.15 |
| 9 | [[1537, 769]] | ["bfloat16"] | {} | [-5, 10] | S-bfloat16-1M-非对齐-非对称中值域 \| baseline_kernels: DynamicQuant×1 | 18.08 / 1.77 |
| 10 | [[363, 367, 373]] | ["float16"] | {} | [-50, 100] | M-float16-50M-质数非对齐-非对称大值域-3D \| baseline_kernels: DynamicQuant×1 | 603.99 / 74.63 |
| 11 | [[2049, 513]] | ["bfloat16"] | {} | [-65504, 65504] | S-bfloat16-1M-非对齐-float16边界值 \| baseline_kernels: DynamicQuant×1 | 20.16 / 2.19 |
| 12 | [[3, 7, 13, 4001]] | ["bfloat16"] | {} | [-88, 88] | S-bfloat16-1M-质数非对齐-bfloat16边界值-4D \| baseline_kernels: DynamicQuant×1 | 12.56 / 1.64 |
| 13 | [[2, 7, 256, 251]] | ["float16"] | {} | [-0.01, 0.01] | S-float16-900K-质数非对齐-对称微小值域-4D \| baseline_kernels: DynamicQuant×1 | 26.66 / 1.35 |
| 14 | [[11, 13, 17, 67, 67]] | ["bfloat16"] | {} | [-1000, 1000] | M-bfloat16-10M-质数非对齐-5D \| baseline_kernels: DynamicQuant×1 | 608.15 / 22.73 |
| 15 | [[256, 4099]] | ["bfloat16"] | {} | ["-inf", "inf"] | S-bfloat16-1M-质数非对齐-inf特殊值-2D \| baseline_kernels: DynamicQuant×1 | 12.7 / 1.57 |
| 16 | [[3, 7, 11, 13, 1013]] | ["float16"] | {} | ["nan", "nan"] | S-float16-3M-质数非对齐-nan特殊值-5D \| baseline_kernels: DynamicQuant×1 | 26.6 / 4.57 |
| 17 | [[512, 2049]] | ["bfloat16"] | {} | [0, 0] | S-bfloat16-1M-非对齐-零值 \| baseline_kernels: DynamicQuant×1 | 13.42 / 2.19 |
| 18 | [[255, 8193]] | ["bfloat16"] | {} | [-0.5, 0.5] | S-bfloat16-2M-非对齐-对称微小值域 \| baseline_kernels: DynamicQuant×1 | 14.88 / 3.13 |
| 19 | [[4097, 511]] | ["float16"] | {} | [-1, 3] | S-float16-2M-非对齐-非对称小值域 \| baseline_kernels: DynamicQuant×1 | 29.8 / 3.14 |
| 20 | [[2, 511, 2049]] | ["bfloat16"] | {} | [-3, 6] | S-bfloat16-2M-非对齐-非对称中值域-3D \| baseline_kernels: DynamicQuant×1 | 17.64 / 4.36 |

### `level2/gather` - Gather

| 项 | 内容 |
|---|---|
| difficulty/category | L2 / IndexGather |
| schema | `gather(Tensor x, Tensor index, int dim=0) -> Tensor y` |
| shape_support | x 与 index 维度数相同；index.shape 除 dim 维外其余维度 <= x 对应维度，<br>输出 shape 与 index.shape 完全一致<br> |
| inputs | x: float16/float32/bfloat16/int8/int32/int64 (输入张量（数据源）)<br>index: int8/int32/int64 (索引张量；元素值需在 [0, x.shape[dim]) 范围内) |
| attrs | dim: int64 (required=False; default=0; gather 操作的维度索引（torch.gather 的 dim 参数）) |
| outputs | y: float16/float32/bfloat16/int8/int32/int64 (输出张量，gather 结果（shape == index.shape，dtype 与 x 一致）) |
| golden functions | gather(x, index, dim) |
| attr value coverage | dim: 0×13, 1×6, 2×1 |

| case_id | input_shape | dtype | attrs | value_range | note | baseline_us / t_hw_us |
|---:|---|---|---|---|---|---|
| 1 | [[1024, 1024], [512, 1024]] | ["float16", "int32"] | {"dim": 0} | [[-1, 1], [0, 1023]] | S-float16-int32_idx-1M-对齐-对称小值域-dim=0 \| baseline_kernels: Transpose×3 + GatherElementsV2×1 | 65.74 / 2.18 |
| 2 | [[2048, 2048], [1024, 2048]] | ["float32", "int64"] | {"dim": 0} | [[-2, 2], [0, 2047]] | M-float32-int64_idx-4M-对齐-对称小值域-dim=0 \| baseline_kernels: Transpose×3 + Cast×1 + GatherElementsV2×1 | 224.12 / 17.48 |
| 3 | [[4096, 4096], [2048, 4096]] | ["bfloat16", "int32"] | {"dim": 0} | [[-3, 3], [0, 4095]] | M-bfloat16-int32_idx-16M-对齐-对称小值域-dim=0 \| baseline_kernels: Transpose×3 + GatherElementsV2×1 | 235.2 / 34.95 |
| 4 | [[8192, 8192], [4096, 8192]] | ["int32", "int32"] | {"dim": 0} | [[-1000, 1000], [0, 8191]] | L-int32-int32_idx-67M-对齐-对称中值域-dim=0 \| baseline_kernels: Transpose×3 + GatherElementsV2×1 | 1658.23 / 209.72 |
| 5 | [[4096, 4096], [4096, 4096]] | ["int64", "int64"] | {"dim": 0} | [[-100000, 100000], [0, 4095]] | L-int64-int64_idx-268M-对齐-对称大值域-dim=0 \| baseline_kernels: Transpose×3 + GatherElements×1 | 11139.44 / 139.81 |
| 6 | [[16384, 8192], [8192, 8192]] | ["int8", "int32"] | {"dim": 0} | [[-128, 127], [0, 16383]] | L-int8-int32_idx-1G-对齐-int8全范围-dim=0 \| baseline_kernels: Transpose×3 + GatherElements×1 | 41695.15 / 209.72 |
| 7 | [[1023, 1023], [511, 1023]] | ["float16", "int64"] | {"dim": 1} | [[-0.1, 0.1], [0, 1022]] | S-float16-int64_idx-1M-非对齐-对称微小值域-dim=1 \| baseline_kernels: GatherElements×1 | 343.11 / 3.27 |
| 8 | [[1009, 1021], [505, 1021]] | ["float32", "int32"] | {"dim": 0} | [[-1, 2], [0, 1008]] | S-float32-int32_idx-1M-质数非对齐-非对称小值域 \| baseline_kernels: Transpose×3 + GatherElementsV2×1 | 104.84 / 3.22 |
| 9 | [[1537, 769], [769, 769]] | ["bfloat16", "int64"] | {"dim": 0} | [[-5, 10], [0, 1536]] | S-bfloat16-int64_idx-1M-非对齐-非对称中值域 \| baseline_kernels: Transpose×3 + Cast×1 + GatherElementsV2×1 | 160.04 / 3.7 |
| 10 | [[363, 367, 373], [181, 367, 373]] | ["float16", "int32"] | {"dim": 1} | [[-50, 100], [0, 362]] | L-float16-int32_idx-50M-质数非对齐-非对称大值域-3D-dim=1 \| baseline_kernels: GatherElementsV2×1 | 1259.55 / 103.38 |
| 11 | [[2049, 513], [1024, 513]] | ["float32", "int64"] | {"dim": 0} | [[-65504, 65504], [0, 2048]] | S-float32-int64_idx-1M-非对齐-float16边界值 \| baseline_kernels: Transpose×3 + Cast×1 + GatherElementsV2×1 | 121.44 / 4.38 |
| 12 | [[3, 7, 13, 4001], [2, 7, 13, 4001]] | ["bfloat16", "int32"] | {"dim": 1} | [[-88, 88], [0, 2]] | S-bfloat16-int32_idx-1M-质数非对齐-float32边界值-4D-dim=1 \| baseline_kernels: Transpose×3 + GatherElements×1 | 5410.53 / 2.65 |
| 13 | [[1000003], [1000]] | ["float32", "int64"] | {"dim": 0} | [[-Infinity, Infinity], [0, 1000002]] | S-float32-int64_idx-1M-质数非对齐-inf特殊值-1D \| baseline_kernels: Cast×1 + GatherElementsV2×1 | 213.4 / 2.09 |
| 14 | [[11, 13, 17, 67, 67], [7, 13, 17, 67, 67]] | ["float16", "int32"] | {"dim": 1} | [[NaN, NaN], [0, 10]] | M-float16-int32_idx-10M-质数非对齐-nan特殊值-5D-dim=1 \| baseline_kernels: Transpose×3 + GatherElements×1 | 50565.47 / 25.84 |
| 15 | [[3, 7, 11, 13, 1013], [2, 7, 11, 13, 1013]] | ["float32", "int64"] | {"dim": 1} | [[0, 0], [0, 2]] | M-float32-int64_idx-3M-质数非对齐-零值-5D-dim=1 \| baseline_kernels: Transpose×3 + GatherElements×1 | 25416.45 / 14.79 |
| 16 | [[512, 2049], [256, 2049]] | ["bfloat16", "int32"] | {"dim": 0} | [[-0.5, 0.5], [0, 511]] | S-bfloat16-int32_idx-1M-非对齐-对称微小值域 \| baseline_kernels: Transpose×3 + GatherElementsV2×1 | 86.78 / 2.19 |
| 17 | [[255, 8193], [127, 8193]] | ["float16", "int64"] | {"dim": 0} | [[-1, 3], [0, 254]] | M-float16-int64_idx-2M-非对齐-非对称小值域 \| baseline_kernels: Transpose×3 + Cast×1 + GatherElementsV2×1 | 291.11 / 6.51 |
| 18 | [[4097, 511], [2048, 511]] | ["float32", "int32"] | {"dim": 0} | [[-1000, 1000], [0, 4096]] | M-float32-int32_idx-2M-非对齐-对称大值域 \| baseline_kernels: Transpose×3 + GatherElementsV2×1 | 111.9 / 6.54 |
| 19 | [[2, 511, 2049], [2, 255, 2049]] | ["bfloat16", "int64"] | {"dim": 1} | [[-0.2, 0.2], [0, 510]] | M-bfloat16-int64_idx-2M-非对齐-对称微小值域-3D-dim=1 \| baseline_kernels: Transpose×3 + Cast×1 + GatherElementsV2×1 | 286.22 / 6.54 |
| 20 | [[4, 255, 2049], [4, 127, 2049]] | ["float32", "int32"] | {"dim": 2} | [[-3, 6], [0, 254]] | M-float32-int32_idx-2M-非对齐-非对称中值域-3D-dim=2 \| baseline_kernels: GatherElements×1 | 666.39 / 6.52 |

### `level2/gcd` - Gcd

| 项 | 内容 |
|---|---|
| difficulty/category | L2 / Broadcast |
| schema | `gcd(Tensor x1, Tensor x2) -> Tensor y` |
| shape_support | 输入支持广播 |
| inputs | x1: int16/int32/int64 (第1个输入张量)<br>x2: int16/int32/int64 (第2个输入张量) |
| attrs | - |
| outputs | y: int16/int32/int64 (输出张量，最大公约数) |
| golden functions | gcd(x1, x2) |
| attr value coverage | - |

| case_id | input_shape | dtype | attrs | value_range | note | baseline_us / t_hw_us |
|---:|---|---|---|---|---|---|
| 1 | [[1024, 1024], [1024, 1024]] | ["int16", "int16"] | {} | [[-1000, 1000], [-1000, 1000]] | S-int16-1M-对齐-对称小值域 \| baseline_kernels: Gcd×1 | 2178.63 / 6.55 |
| 2 | [[2048, 2048], [2048, 2048]] | ["int32", "int32"] | {} | [[-10000, 10000], [-10000, 10000]] | M-int32-4M-对齐-对称小值域 \| baseline_kernels: Gcd×1 | 99341.86 / 69.91 |
| 3 | [[4096, 4096], [4096, 4096]] | ["int64", "int64"] | {} | [[-100000, 100000], [-100000, 100000]] | L-int64-16M-对齐-对称小值域 \| baseline_kernels: Gcd×1 | 22806245.86 / 671.09 |
| 4 | [[8192, 8192], [8192, 8192]] | ["int16", "int16"] | {} | [[-32768, 32767], [-32768, 32767]] | L-int16-67M-对齐-int16全范围 \| baseline_kernels: Gcd×1 | 703652.2 / 615.16 |
| 5 | [[4096, 8192], [4096, 8192]] | ["int32", "int32"] | {} | [[-2147483648, 2147483647], [-2147483648, 2147483647]] | L-int32-268M-对齐-int32全范围 \| baseline_kernels: Gcd×1 | 107384.94 / 1258.29 |
| 6 | [[1023, 1023], [1023, 1023]] | ["int64", "int64"] | {} | [[-100, 100], [-100, 100]] | M-int64-1M-非对齐-对称小值域 \| baseline_kernels: Gcd×1 | 4062.8 / 17.44 |
| 7 | [[1009, 1021], [1009, 1021]] | ["int32", "int32"] | {} | [[-1, 1], [-1, 1]] | S-int32-1M-质数非对齐-单位值gcd=1 \| baseline_kernels: Gcd×1 | 23.7 / 4.29 |
| 8 | [[1537, 769], [1537, 769]] | ["int16", "int16"] | {} | [[-50, 50], [-10, 10]] | S-int16-1M-非对齐-非对称小值域 \| baseline_kernels: Gcd×1 | 129.09 / 4.43 |
| 9 | [[363, 367, 186], [363, 367, 186]] | ["int64", "int64"] | {} | [[-10000, 10000], [-1000, 1000]] | L-int64-50M-质数非对齐-非对称大值域-3D \| baseline_kernels: Gcd×1 | 23486173.11 / 825.97 |
| 10 | [[2049, 513], [2049, 513]] | ["int32", "int32"] | {} | [[100, 100], [100, 100]] | S-int32-1M-非对齐-相同值gcd=n \| baseline_kernels: Gcd×1 | 23.66 / 8.76 |
| 11 | [[1023, 1024], [1, 1024]] | ["int32", "int32"] | {} | [[-10000, 10000], [-100, 100]] | S-int32-1M-非对齐-尾轴Broadcast \| baseline_kernels: Gcd×1 | 9794.48 / 17.46 |
| 12 | [[3, 127, 687, 37], [1, 1, 687, 1]] | ["int16", "int16"] | {} | [[-100, 100], [-10, 10]] | M-int16-31M-非对齐-多轴Broadcast-4D \| baseline_kernels: Gcd×1 | 1920.3 / 40.35 |
| 13 | [[2, 3, 5, 1024, 256], [1, 1, 1, 1024, 1]] | ["int64", "int64"] | {} | [[-10000, 10000], [-1000, 1000]] | M-int64-7M-非对齐-5D-多轴Broadcast \| baseline_kernels: Gcd×1 | 1637378.15 / 262.14 |
| 14 | [[1048583], [1048583]] | ["int32", "int32"] | {} | [[0, 0], [0, 0]] | S-int32-1M-质数非对齐-零值gcd=0-1D \| baseline_kernels: Gcd×1 | 23.51 / 4.37 |
| 15 | [[11, 13, 17, 67, 67], [11, 13, 17, 67, 67]] | ["int32", "int32"] | {} | [[1, 1], [1, 1]] | M-int32-10M-质数非对齐-单位值gcd=1-5D \| baseline_kernels: Gcd×1 | 207.52 / 45.47 |
| 16 | [[3, 7, 11, 13, 1013], [1]] | ["int16", "int16"] | {} | [[-100, 100], [1, 100]] | S-int16-3M-质数非对齐-标量Broadcast-5D \| baseline_kernels: Gcd×1 | 401.39 / 12.68 |
| 17 | [[512, 2049], [512, 2049]] | ["int64", "int64"] | {} | [[-10000, 10000], [-1000, 1000]] | M-int64-1M-非对齐-对称中值域 \| baseline_kernels: Gcd×1 | 1089534.28 / 34.97 |
| 18 | [[255, 8193], [1, 8193]] | ["int32", "int32"] | {} | [[-1000, 1000], [-100, 100]] | S-int32-2M-非对齐-Broadcast \| baseline_kernels: Gcd×1 | 7671.11 / 26.12 |
| 19 | [[4097, 511], [4097, 1]] | ["int16", "int16"] | {} | [[2, 10000], [2, 10000]] | S-int16-2M-非对齐-正数范围-Broadcast \| baseline_kernels: Gcd×1 | 33340.33 / 17.45 |
| 20 | [[2, 3, 17, 1024, 101], [1, 1, 1, 1, 101]] | ["int64", "int64"] | {} | [[-100000, 100000], [-10000, 10000]] | M-int64-10M-非对齐-非对称大值域-5D-Broadcast \| baseline_kernels: Gcd×1 | 146807.37 / 421.97 |

### `level2/grid_sampler_3d` - GridSampler3D

| 项 | 内容 |
|---|---|
| difficulty/category | L2 / FusedComposite |
| schema | `grid_sampler_3d(Tensor x, Tensor grid, str interpolation_mode="bilinear", str padding_mode="zeros", bool align_corners=false) -> Tensor y` |
| shape_support | 输入 5D (N, C, D, H, W) |
| inputs | x: float16/float32 (输入张量)<br>grid: float16/float32 (采样网格，形状为 (N, D, H, W, 3)) |
| attrs | interpolation_mode: string (required=False; default=bilinear; 插值模式 ('bilinear': 三线性 (5D 输入下 PyTorch 的 'bilinear' 实际即 trilinear)，'nearest': 最近邻)。不支持 'bicubic'（PyTorch 5D grid_sample 限制）)<br>padding_mode: string (required=False; default=zeros; 填充模式 ('zeros': 零填充，'border': 边界填充，'reflection': 反射填充))<br>align_corners: BOOL (required=False; default=False; 是否对齐角点) |
| outputs | y: float16/float32 (输出张量，采样结果) |
| golden functions | grid_sampler_3d(x, grid, interpolation_mode, padding_mode, align_corners) |
| attr value coverage | align_corners: false×11, true×9<br>interpolation_mode: "bilinear"×14, "nearest"×6<br>padding_mode: "zeros"×12, "border"×5, "reflection"×3 |

| case_id | input_shape | dtype | attrs | value_range | note | baseline_us / t_hw_us |
|---:|---|---|---|---|---|---|
| 1 | [[2, 32, 32, 32, 32], [2, 32, 32, 32, 3]] | ["float16", "float16"] | {"align_corners": false, "interpolation_mode": "bilinear", "padding_mode": "zeros"} | [[-1, 1], [-1, 1]] | S-float16-2M-对齐-bilinear-zeros-align=false \| baseline_kernels: Transpose×1 + GridSample×1 | 348.83 / 4.22 |
| 2 | [[4, 64, 16, 16, 16], [4, 16, 16, 16, 3]] | ["float32", "float32"] | {"align_corners": false, "interpolation_mode": "bilinear", "padding_mode": "zeros"} | [[-2, 2], [-1, 1]] | S-float32-4M-对齐-bilinear-zeros-align=false \| baseline_kernels: Transpose×1 + GridSample×1 | 186.26 / 4.12 |
| 3 | [[2, 128, 8, 8, 8], [2, 8, 8, 8, 3]] | ["float16", "float16"] | {"align_corners": true, "interpolation_mode": "nearest", "padding_mode": "zeros"} | [[-3, 3], [-1, 1]] | S-float16-1M-对齐-nearest-zeros-align=true \| baseline_kernels: Transpose×1 + GridSample×1 | 56.34 / 1.0 |
| 4 | [[4, 64, 32, 32, 32], [4, 32, 32, 32, 3]] | ["float32", "float32"] | {"align_corners": true, "interpolation_mode": "bilinear", "padding_mode": "border"} | [[-10, 10], [-1, 1]] | M-float32-16M-对齐-bilinear-border-align=true \| baseline_kernels: Transpose×1 + GridSample×1 | 941.94 / 32.96 |
| 5 | [[2, 128, 64, 64, 64], [2, 64, 64, 64, 3]] | ["float16", "float16"] | {"align_corners": false, "interpolation_mode": "nearest", "padding_mode": "reflection"} | [[-100, 100], [-1, 1]] | L-float16-67M-对齐-nearest-reflection-align=false \| baseline_kernels: Transpose×1 + GridSample×1 | 1152.44 / 71.54 |
| 6 | [[4, 256, 32, 32, 32], [4, 32, 32, 32, 3]] | ["float32", "float32"] | {"align_corners": false, "interpolation_mode": "bilinear", "padding_mode": "border"} | [[-1000, 1000], [-1, 1]] | L-float32-134M-对齐-bilinear-border-align=false \| baseline_kernels: Transpose×1 + GridSample×1 | 3420.13 / 129.43 |
| 7 | [[3, 31, 31, 31, 31], [3, 31, 31, 31, 3]] | ["float16", "float16"] | {"align_corners": false, "interpolation_mode": "bilinear", "padding_mode": "zeros"} | [[-0.1, 0.1], [-1, 1]] | S-float16-3M-质数非对齐-bilinear-zeros-align=false \| baseline_kernels: Transpose×1 + GridSample×1 | 449.99 / 5.59 |
| 8 | [[2, 63, 15, 15, 15], [2, 15, 15, 15, 3]] | ["float32", "float32"] | {"align_corners": true, "interpolation_mode": "nearest", "padding_mode": "zeros"} | [[-1, 2], [-1, 1]] | S-float32-1M-非对齐-nearest-zeros-align=true \| baseline_kernels: Transpose×1 + GridSample×1 | 63.42 / 1.0 |
| 9 | [[3, 47, 23, 23, 23], [3, 23, 23, 23, 3]] | ["float16", "float16"] | {"align_corners": false, "interpolation_mode": "bilinear", "padding_mode": "reflection"} | [[-5, 10], [-1, 1]] | S-float16-2M-质数非对齐-bilinear-reflection-align=false \| baseline_kernels: Transpose×1 + GridSample×1 | 311.21 / 3.42 |
| 10 | [[5, 97, 43, 43, 43], [5, 43, 43, 43, 3]] | ["float32", "float32"] | {"align_corners": true, "interpolation_mode": "bilinear", "padding_mode": "zeros"} | [[-50, 100], [-1, 1]] | L-float32-50M-质数非对齐-bilinear-zeros-align=true \| baseline_kernels: Transpose×1 + GridSample×1 | 4893.64 / 150.27 |
| 11 | [[2, 33, 33, 33, 33], [2, 33, 33, 33, 3]] | ["float16", "float16"] | {"align_corners": true, "interpolation_mode": "bilinear", "padding_mode": "border"} | [[-65504, 65504], [-1, 1]] | S-float16-2M-非对齐-float16边界值-bilinear-border \| baseline_kernels: Transpose×1 + GridSample×1 | 402.99 / 4.77 |
| 12 | [[3, 7, 13, 17, 4001], [3, 7, 13, 17, 3]] | ["float32", "float32"] | {"align_corners": false, "interpolation_mode": "nearest", "padding_mode": "zeros"} | [[-88, 88], [-1, 1]] | M-float32-1M-质数非对齐-float32边界值-nearest \| baseline_kernels: Transpose×1 + GridSample×1 | 153.94 / 38.71 |
| 13 | [[2, 31, 31, 31, 31], [2, 31, 31, 31, 3]] | ["float16", "float16"] | {"align_corners": false, "interpolation_mode": "bilinear", "padding_mode": "zeros"} | [[-Infinity, Infinity], [-1, 1]] | S-float16-2M-非对齐-inf特殊值-bilinear-zeros \| baseline_kernels: Transpose×1 + GridSample×1 | 354.23 / 3.72 |
| 14 | [[2, 11, 13, 17, 19], [2, 11, 13, 17, 3]] | ["float32", "float32"] | {"align_corners": false, "interpolation_mode": "bilinear", "padding_mode": "zeros"} | [[NaN, NaN], [-1, 1]] | S-float32-100K-质数非对齐-nan特殊值-bilinear \| baseline_kernels: Transpose×1 + GridSample×1 | 115.46 / 1.0 |
| 15 | [[4, 63, 31, 31, 31], [4, 31, 31, 31, 3]] | ["float16", "float16"] | {"align_corners": false, "interpolation_mode": "nearest", "padding_mode": "zeros"} | [[0, 0], [0, 0]] | M-float16-12M-非对齐-零值测试-nearest \| baseline_kernels: Transpose×1 + GridSample×1 | 2438.96 / 8.19 |
| 16 | [[2, 16, 63, 63, 63], [2, 16, 63, 63, 3]] | ["float32", "float32"] | {"align_corners": false, "interpolation_mode": "bilinear", "padding_mode": "zeros"} | [[-0.5, 0.5], [-1, 1]] | M-float32-2M-混合非对齐-bilinear-zeros-align=false \| baseline_kernels: Transpose×1 + GridSample×1 | 572.73 / 17.46 |
| 17 | [[3, 63, 63, 127, 127], [3, 127, 63, 127, 3]] | ["float16", "float16"] | {"align_corners": true, "interpolation_mode": "bilinear", "padding_mode": "reflection"} | [[-1, 3], [-1, 1]] | L-float16-200M-非对齐-bilinear-reflection-align=true \| baseline_kernels: Transpose×1 + GridSample×1 | 21427.99 / 379.02 |
| 18 | [[2, 32, 15, 15, 15], [2, 15, 15, 15, 3]] | ["float32", "float32"] | {"align_corners": true, "interpolation_mode": "nearest", "padding_mode": "border"} | [[-1000, 1000], [-1, 1]] | S-float32-1M-混合非对齐-nearest-border-align=true \| baseline_kernels: Transpose×1 + GridSample×1 | 47.94 / 1.0 |
| 19 | [[4, 31, 31, 31, 31], [4, 31, 31, 31, 3]] | ["float16", "float16"] | {"align_corners": true, "interpolation_mode": "bilinear", "padding_mode": "zeros"} | [[-0.2, 0.2], [-1, 1]] | S-float16-4M-质数非对齐-bilinear-zeros-align=true \| baseline_kernels: Transpose×1 + GridSample×1 | 556.45 / 7.45 |
| 20 | [[2, 63, 63, 127, 127], [2, 63, 63, 127, 3]] | ["float32", "float32"] | {"align_corners": true, "interpolation_mode": "bilinear", "padding_mode": "border"} | [[-3, 6], [-1, 1]] | L-float32-268M-质数非对齐-bilinear-border-align=true \| baseline_kernels: Transpose×1 + GridSample×1 | 9337.41 / 273.03 |

### `level2/group_norm` - GroupNorm

| 项 | 内容 |
|---|---|
| difficulty/category | L2 / Normalization |
| schema | `group_norm(Tensor x, Tensor gamma, Tensor beta, int num_groups, float epsilon) -> Tensor y` |
| shape_support | x (input): (N, C, ...) - N=batch size, C=通道数，后续为空间维度<br>gamma (weight): (C,) - 缩放参数<br>beta (bias): (C,) - 偏置参数<br> |
| inputs | x: float16/float32/bfloat16 (输入张量，shape 为 (N, C, ...))<br>gamma: float16/float32/bfloat16 (缩放参数，shape 为 (C,))<br>beta: float16/float32/bfloat16 (偏置参数，shape 为 (C,)) |
| attrs | num_groups: int (required=True; 分组数)<br>epsilon: float (required=False; default=1e-5; 数值稳定性参数) |
| outputs | y: float16/float32/bfloat16 (分组归一化后的张量，与输入 shape 和 dtype 相同) |
| golden functions | group_norm(x, gamma, beta, num_groups, epsilon) |
| attr value coverage | epsilon: 1e-05×9, 0.0001×4, 1e-06×3, 0.001×2, 1e-08×1, 1e-07×1<br>num_groups: 1×5, 8×4, 16×3, 4×3, 32×2, 2×1, 6×1, 3×1 |

| case_id | input_shape | dtype | attrs | value_range | note | baseline_us / t_hw_us |
|---:|---|---|---|---|---|---|
| 1 | [[8, 32, 64, 64], [32], [32]] | ["float16", "float16", "float16"] | {"epsilon": 1e-05, "num_groups": 8} | [-1, 1] | S-float16-1M-aligned-groups8-C32-symmetric-small \| baseline_kernels: GroupNormSilu×1 | 11.02 / 1.57 |
| 2 | [[4, 64, 128, 128], [64], [64]] | ["float32", "float32", "float32"] | {"epsilon": 1e-05, "num_groups": 16} | [-2, 2] | M-float32-4M-aligned-groups16-C64-symmetric-small \| baseline_kernels: GroupNormSilu×1 | 27.3 / 8.74 |
| 3 | [[2, 128, 256, 256], [128], [128]] | ["bfloat16", "bfloat16", "bfloat16"] | {"epsilon": 1e-05, "num_groups": 32} | [-3, 3] | M-bfloat16-16M-aligned-groups32-C128-symmetric-small \| baseline_kernels: GroupNormSilu×1 | 62.51 / 25.17 |
| 4 | [[16, 257, 32, 31], [257], [257]] | ["float16", "float16", "float16"] | {"epsilon": 1e-05, "num_groups": 1} | [-10, 10] | S-float16-4M-nonaligned-groups1-InstanceNorm-equiv-symmetric-mid \| baseline_kernels: GroupNormSilu×1 | 37.38 / 6.12 |
| 5 | [[8, 512, 17, 15], [512], [512]] | ["float32", "float32", "float32"] | {"epsilon": 1e-05, "num_groups": 2} | [-100, 100] | S-float32-1M-nonaligned-groups2-symmetric-large \| baseline_kernels: GroupNormSilu×1 | 61.47 / 2.18 |
| 6 | [[64, 64, 128], [64], [64]] | ["bfloat16", "bfloat16", "bfloat16"] | {"epsilon": 1e-05, "num_groups": 4} | [-5, 5] | S-bfloat16-524K-aligned-3D-input-groups4 \| baseline_kernels: GroupNormSilu×1 | 13.64 / 1.0 |
| 7 | [[2, 256, 128, 128], [256], [256]] | ["float16", "float16", "float16"] | {"epsilon": 1e-05, "num_groups": 16} | [-0.1, 0.1] | M-float16-8M-aligned-groups16-C256-symmetric-tiny \| baseline_kernels: GroupNormSilu×1 | 33.05 / 12.58 |
| 8 | [[16, 127, 31, 33], [127], [127]] | ["float32", "float32", "float32"] | {"epsilon": 1e-06, "num_groups": 1} | [-1, 1] | S-float32-2M-nonaligned-epsilon1e6-groups1 \| baseline_kernels: GroupNormSilu×1 | 43.3 / 4.33 |
| 9 | [[3, 64, 64, 64], [64], [64]] | ["bfloat16", "bfloat16", "bfloat16"] | {"epsilon": 0.001, "num_groups": 8} | [-0.5, 0.5] | S-bfloat16-786K-aligned-3D-input-epsilon1e3-groups8 \| baseline_kernels: GroupNormSilu×1 | 10.44 / 1.18 |
| 10 | [[7, 32, 63, 65], [32], [32]] | ["float16", "float16", "float16"] | {"epsilon": 0.0001, "num_groups": 4} | [-1, 2] | S-float16-917K-nonaligned-spatial-prime-groups4 \| baseline_kernels: GroupNormSilu×1 | 10.42 / 1.38 |
| 11 | [[3, 64, 127, 129], [64], [64]] | ["float32", "float32", "float32"] | {"epsilon": 0.0001, "num_groups": 8} | [-50, 100] | M-float32-3M-nonaligned-spatial-prime-groups8 \| baseline_kernels: GroupNormSilu×1 | 23.39 / 6.55 |
| 12 | [[5, 48, 33, 65], [48], [48]] | ["bfloat16", "bfloat16", "bfloat16"] | {"epsilon": 0.0001, "num_groups": 6} | [-3, 6] | S-bfloat16-514K-nonaligned-C48-groups6 \| baseline_kernels: GroupNormSilu×1 | 9.68 / 1.0 |
| 13 | [[1023, 257], [257], [257]] | ["float16", "float16", "float16"] | {"epsilon": 1e-06, "num_groups": 1} | [-1, 1] | S-float16-263K-nonaligned-2D-input-groups1 \| baseline_kernels: GroupNormSilu×1 | 45.88 / 1.0 |
| 14 | [[2, 60, 5, 7, 480], [60], [60]] | ["float32", "float32", "float32"] | {"epsilon": 1e-05, "num_groups": 4} | [-10, 10] | S-float32-2M-nonaligned-5D-input-groups4 \| baseline_kernels: GroupNormSilu×1 | 34.42 / 4.2 |
| 15 | [[4, 31, 251, 251], [31], [31]] | ["bfloat16", "bfloat16", "bfloat16"] | {"epsilon": 1e-08, "num_groups": 1} | [-Infinity, Infinity] | M-bfloat16-7M-nonaligned-prime-spatial-inf-special \| baseline_kernels: GroupNormSilu×1 | 212.42 / 11.72 |
| 16 | [[2, 64, 67, 71], [64], [64]] | ["float16", "float16", "float16"] | {"epsilon": 1e-07, "num_groups": 8} | [NaN, NaN] | S-float16-608K-nonaligned-prime-spatial-nan-special \| baseline_kernels: GroupNormSilu×1 | 9.47 / 1.0 |
| 17 | [[8, 127, 33, 31], [127], [127]] | ["float32", "float32", "float32"] | {"epsilon": 0.0001, "num_groups": 1} | [0, 0] | S-float32-1M-nonaligned-groups1-zero-special-value \| baseline_kernels: GroupNormSilu×1 | 42.2 / 2.17 |
| 18 | [[2, 256, 127, 129], [256], [256]] | ["bfloat16", "bfloat16", "bfloat16"] | {"epsilon": 1e-05, "num_groups": 16} | [-0.2, 0.2] | M-bfloat16-8M-nonaligned-C256-groups16-symmetric-tiny \| baseline_kernels: GroupNormSilu×1 | 34.9 / 12.58 |
| 19 | [[4, 128, 255, 257], [128], [128]] | ["float16", "float16", "float16"] | {"epsilon": 0.001, "num_groups": 32} | [-65504, 65504] | M-float16-33M-nonaligned-float16-boundary-groups32 \| baseline_kernels: GroupNormSilu×1 | 95.67 / 50.33 |
| 20 | [[1, 513, 63, 63], [513], [513]] | ["float32", "float32", "float32"] | {"epsilon": 1e-06, "num_groups": 3} | [-20, 40] | S-float32-2M-nonaligned-large-channel-groups3-asymmetric-range \| baseline_kernels: GroupNormSilu×1 | 103.65 / 4.24 |

### `level2/maximum` - Maximum

| 项 | 内容 |
|---|---|
| difficulty/category | L2 / Broadcast |
| schema | `maximum(Tensor x1, Tensor x2) -> Tensor y` |
| shape_support | 输入支持广播 |
| inputs | x1: bfloat16/float16/float32/int8/int32/int64 (第1个输入张量)<br>x2: bfloat16/float16/float32/int8/int32/int64 (第2个输入张量) |
| attrs | - |
| outputs | y: bfloat16/float16/float32/int8/int32/int64 (输出张量，两个输入中的最大值) |
| golden functions | maximum(x1, x2) |
| attr value coverage | - |

| case_id | input_shape | dtype | attrs | value_range | note | baseline_us / t_hw_us |
|---:|---|---|---|---|---|---|
| 1 | [[1024, 1024], [1024, 1024]] | ["float16", "float16"] | {} | [[-1, 1], [-1, 1]] | S-float16-1M-对齐-对称小值域 \| baseline_kernels: Maximum×1 | 5.76 / 2.18 |
| 2 | [[2048, 2048], [2048, 2048]] | ["float32", "float32"] | {} | [[-2, 2], [-2, 2]] | M-float32-4M-对齐-对称小值域 \| baseline_kernels: Maximum×1 | 30.22 / 17.48 |
| 3 | [[4096, 4096], [4096, 4096]] | ["bfloat16", "bfloat16"] | {} | [[-3, 3], [-3, 3]] | M-bfloat16-16M-对齐-对称小值域 \| baseline_kernels: Maximum×1 | 66.02 / 34.95 |
| 4 | [[8192, 8192], [8192, 8192]] | ["int32", "int32"] | {} | [[-1000, 1000], [-1000, 1000]] | L-int32-67M-对齐-对称中值域 \| baseline_kernels: Maximum×1 | 641.75 / 279.62 |
| 5 | [[4096, 4096], [4096, 4096]] | ["int64", "int64"] | {} | [[-100000, 100000], [-100000, 100000]] | L-int64-268M-对齐-对称大值域 \| baseline_kernels: Maximum×1 | 736.19 / 139.81 |
| 6 | [[8192, 16384], [8192, 16384]] | ["int8", "int8"] | {} | [[-128, 127], [-128, 127]] | L-int8-536M-对齐-int8全范围 \| baseline_kernels: Maximum×1 | 316.83 / 139.81 |
| 7 | [[1023, 1023], [1023, 1023]] | ["float16", "float16"] | {} | [[-0.1, 0.1], [-0.1, 0.1]] | S-float16-1M-非对齐-对称微小值域 \| baseline_kernels: Maximum×1 | 5.7 / 2.18 |
| 8 | [[1009, 1021], [1009, 1021]] | ["float32", "float32"] | {} | [[-1, 2], [-1, 2]] | S-float32-1M-质数非对齐-非对称小值域 \| baseline_kernels: Maximum×1 | 9.16 / 4.29 |
| 9 | [[1537, 769], [1537, 769]] | ["bfloat16", "bfloat16"] | {} | [[-5, 10], [-5, 10]] | S-bfloat16-1M-非对齐-非对称中值域 \| baseline_kernels: Maximum×1 | 7.44 / 2.46 |
| 10 | [[363, 367, 373], [363, 367, 373]] | ["float16", "float16"] | {} | [[-50, 100], [-50, 100]] | L-float16-50M-质数非对齐-非对称大值域-3D \| baseline_kernels: Maximum×1 | 188.04 / 103.51 |
| 11 | [[2049, 513], [1, 513]] | ["float32", "float32"] | {} | [[-10, 10], [-0.1, 0.1]] | S-float32-1M-非对齐-尾轴Broadcast \| baseline_kernels: Maximum×1 | 10.78 / 2.19 |
| 12 | [[3, 127, 687, 37], [1, 1, 687, 1]] | ["float32", "float32"] | {} | [[-100, 100], [-10, 10]] | M-float32-31M-非对齐-多轴Broadcast-4D \| baseline_kernels: Maximum×1 | 216.14 / 20.18 |
| 13 | [[2, 3, 5, 1024, 256], [1, 1, 1, 1024, 1]] | ["int32", "int32"] | {} | [[-10000, 10000], [-1000, 1000]] | M-int32-7M-非对齐-5D-多轴Broadcast \| baseline_kernels: Maximum×1 | 39.06 / 16.39 |
| 14 | [[1000007], [1000007]] | ["float32", "float32"] | {} | [["-inf", "inf"], ["-inf", "inf"]] | S-float32-1M-质数非对齐-inf特殊值-1D \| baseline_kernels: Maximum×1 | 8.82 / 4.17 |
| 15 | [[11, 13, 17, 67, 67], [11, 13, 17, 67, 67]] | ["float16", "float16"] | {} | [["nan", "nan"], [-1, 1]] | M-float16-10M-质数非对齐-nan特殊值-5D \| baseline_kernels: Maximum×1 | 37.98 / 22.74 |
| 16 | [[3, 7, 11, 13, 1013], [3, 7, 11, 13, 1013]] | ["float32", "float32"] | {} | [[0, 0], [0, 0]] | M-float32-3M-质数非对齐-零值-5D \| baseline_kernels: Maximum×1 | 20.62 / 12.68 |
| 17 | [[512, 2049], [512, 2049]] | ["bfloat16", "bfloat16"] | {} | [[-0.5, 0.5], [-0.5, 0.5]] | S-bfloat16-1M-非对齐-对称微小值域 \| baseline_kernels: Maximum×1 | 6.48 / 2.19 |
| 18 | [[255, 8193], [8193]] | ["float16", "float16"] | {} | [[-65504, 65504], [-1, 1]] | S-float16-2M-非对齐-float16边界值-跨rank-Broadcast-2D×1D \| baseline_kernels: Maximum×1 | 9.74 / 2.18 |
| 19 | [[4097, 511], [1, 511]] | ["int64", "int64"] | {} | [[-32768, 32767], [-100, 100]] | S-int64-2M-非对齐-小整数范围-Broadcast \| baseline_kernels: Maximum×1 | 101.92 / 2.18 |
| 20 | [[2, 3, 17, 1024, 101], [1, 1, 1, 1024, 1]] | ["float32", "float32"] | {} | [[-20, 40], [-10, 10]] | M-float32-10M-非对齐-非对称大值域-5D-Broadcast \| baseline_kernels: Maximum×1 | 133.06 / 21.98 |

### `level2/resize_bilinear` - ResizeBilinear

| 项 | 内容 |
|---|---|
| difficulty/category | L2 / FusedComposite |
| schema | `resize_bilinear(Tensor x, int[]? output_size=None, bool align_corners=False, float[]? scale_factor=None) -> Tensor y` |
| shape_support | x: [N, C, H, W]（仅 4D） |
| inputs | x: float16/float32/bfloat16 (输入张量) |
| attrs | output_size: ListInt (required=False; 输出尺寸 [output_height, output_width])<br>align_corners: bool (required=False; default=False; 是否对齐角点)<br>scale_factor: ListFloat (required=False; 缩放因子 [scale_height, scale_width]，与 output_size 互斥) |
| outputs | y: float16/float32/bfloat16 (输出张量，调整大小后的结果) |
| golden functions | resize_bilinear(x, output_size, align_corners, scale_factor) |
| attr value coverage | align_corners: false×15, true×5<br>output_size: [512, 512]×6, [256, 256]×2, [1024, 1024]×2, [128, 128]×2, null×2, [511, 511]×1, [64, 64]×1, [1024, 256]×1, ... (+3)<br>scale_factor: [2.0, 2.0]×1, [0.5, 2.0]×1 |

| case_id | input_shape | dtype | attrs | value_range | note | baseline_us / t_hw_us |
|---:|---|---|---|---|---|---|
| 1 | [[2, 8, 512, 512]] | ["float16"] | {"align_corners": false, "output_size": [256, 256]} | [-1, 1] | S-float16-8M-对齐-下采样2x-对称小值域 \| baseline_kernels: Cast×1 + TransData×3 + ResizeBilinearV2×1 | 78.6 / 4.37 |
| 2 | [[1, 16, 1024, 1024]] | ["float32"] | {"align_corners": false, "output_size": [512, 512]} | [-2, 2] | M-float32-16M-对齐-下采样2x-对称小值域 \| baseline_kernels: Cast×1 + TransData×3 + ResizeBilinearV2×1 | 155.2 / 34.95 |
| 3 | [[4, 4, 2048, 2048]] | ["bfloat16"] | {"align_corners": false, "output_size": [1024, 1024]} | [-3, 3] | L-bfloat16-32M-对齐-下采样2x-对称小值域 \| baseline_kernels: Cast×4 + TransData×3 + ResizeBilinearV2×1 | 3294.47 / 69.91 |
| 4 | [[1, 32, 256, 256]] | ["float16"] | {"align_corners": true, "output_size": [512, 512]} | [-10, 10] | S-float16-2M-对齐-上采样2x-对齐角点-对称中值域 \| baseline_kernels: Cast×1 + TransData×3 + ResizeBilinearV2×1 | 171.28 / 17.13 |
| 5 | [[8, 8, 128, 128]] | ["float32"] | {"align_corners": true, "output_size": [1024, 1024]} | [-100, 100] | S-float32-8M-对齐-上采样8x-对齐角点-对称大值域 \| baseline_kernels: Cast×1 + TransData×3 + ResizeBilinearV2×1 | 2959.02 / 123.03 |
| 6 | [[1, 23, 1023, 1023]] | ["bfloat16"] | {"align_corners": false, "output_size": [511, 511]} | [-0.1, 0.1] | M-bfloat16-23M-非对齐-下采样-对称微小值域 \| baseline_kernels: Cast×4 + TransData×3 + ResizeBilinearV2×1 | 516.17 / 25.07 |
| 7 | [[2, 16, 256, 256]] | ["float16"] | {"align_corners": false, "output_size": [512, 512]} | [-1, 2] | S-float16-2M-对齐-上采样2x-align_corners=false（FPN 典型） \| baseline_kernels: Cast×1 + TransData×3 + ResizeBilinearV2×1 | 175.16 / 16.78 |
| 8 | [[3, 7, 1537, 769]] | ["float32"] | {"align_corners": true, "output_size": [128, 128]} | [-5, 10] | M-float32-24M-非对齐-下采样-对齐角点-非对称中值域 \| baseline_kernels: Cast×1 + TransData×3 + ResizeBilinearV2×1 | 245.74 / 51.71 |
| 9 | [[1, 363, 367, 373]] | ["bfloat16"] | {"align_corners": false, "output_size": [64, 64]} | [-50, 100] | M-bfloat16-49M-质数非对齐-上采样-非对称大值域 \| baseline_kernels: Cast×4 + TransData×3 + ResizeBilinearV2×1 | 617.33 / 51.76 |
| 10 | [[2, 16, 2049, 513]] | ["float16"] | {"align_corners": false, "output_size": [1024, 256]} | [-65504, 65504] | M-float16-33M-非对齐-float16边界值 \| baseline_kernels: Cast×1 + TransData×3 + ResizeBilinearV2×1 | 345.87 / 35.04 |
| 11 | [[1, 3, 1025, 1025]] | ["float32"] | {"align_corners": false, "output_size": [512, 512]} | [-88, 88] | M-float32-3M-质数非对齐-float32边界值 \| baseline_kernels: Cast×1 + TransData×3 + ResizeBilinearV2×1 | 172.76 / 6.57 |
| 12 | [[4, 4, 2003, 2003]] | ["bfloat16"] | {"align_corners": false, "output_size": [1001, 1001]} | [-Infinity, Infinity] | L-bfloat16-32M-质数非对齐-inf特殊值 \| baseline_kernels: Cast×4 + TransData×3 + ResizeBilinearV2×1 | 3343.79 / 66.87 |
| 13 | [[11, 13, 17, 67]] | ["float32"] | {"align_corners": false, "output_size": [256, 256]} | [NaN, NaN] | S-float32-163K-质数非对齐-nan特殊值-4D \| baseline_kernels: Cast×1 + TransData×3 + ResizeBilinearV2×1 | 243.91 / 17.18 |
| 14 | [[3, 7, 13, 4001]] | ["float16"] | {"align_corners": false, "output_size": [128, 128]} | [0, 0] | S-float16-1M-质数非对齐-零值-4D \| baseline_kernels: Cast×1 + TransData×3 + ResizeBilinearV2×1 | 246.32 / 1.14 |
| 15 | [[1, 64, 512, 2049]] | ["float32"] | {"align_corners": false, "output_size": [256, 1024]} | [-0.5, 0.5] | L-float32-65M-非对齐-对称微小值域-扁平C \| baseline_kernels: Cast×1 + TransData×3 + ResizeBilinearV2×1 | 1049.56 / 139.88 |
| 16 | [[127, 1, 1024, 1024]] | ["bfloat16"] | {"align_corners": true, "output_size": [512, 512]} | [-1, 3] | L-bfloat16-130M-非对齐-非对称小值域-对齐角点 \| baseline_kernels: Cast×4 + TransData×3 + ResizeBilinearV2×1 | 21680.91 / 138.72 |
| 17 | [[1, 8, 4097, 511]] | ["float16"] | {"align_corners": false, "output_size": [2048, 256]} | [-1000, 1000] | M-float16-16M-非对齐-对称大值域 \| baseline_kernels: Cast×1 + TransData×3 + ResizeBilinearV2×1 | 195.2 / 17.45 |
| 18 | [[2, 8, 256, 256]] | ["float16"] | {"align_corners": false, "output_size": null, "scale_factor": [2.0, 2.0]} | [-0.2, 0.2] | S-float16-1M-对齐-scale_factor=[2.0/2.0]-上采样路径覆盖 \| baseline_kernels: Cast×1 + TransData×3 + ResizeBilinearV2×1 | 166.0 / 8.39 |
| 19 | [[1, 16, 256, 256]] | ["bfloat16"] | {"align_corners": true, "output_size": [512, 512]} | [-3, 6] | S-bfloat16-1M-对齐-上采样2x-align_corners=true（LLaMA decoder 典型） \| baseline_kernels: Cast×4 + TransData×3 + ResizeBilinearV2×1 | 127.44 / 8.39 |
| 20 | [[2, 8, 384, 384]] | ["float32"] | {"align_corners": false, "output_size": null, "scale_factor": [0.5, 2.0]} | [-20, 40] | M-float32-2M-非对齐-scale_factor非对称（0.5x高 / 2x宽）—— scale_factor 路径覆盖 \| baseline_kernels: Cast×1 + UpsampleBilinear2d×1 | 84.76 / 4.92 |

### `level2/rms_norm` - RmsNorm

| 项 | 内容 |
|---|---|
| difficulty/category | L2 / Normalization |
| schema | `rms_norm(Tensor x, Tensor gamma, float epsilon=1e-6) -> Tensor y` |
| shape_support | x (input): (..., D) - 任意前导维度，最后一维为归一化维度 D<br>gamma (weight): (D,) - 缩放参数，shape 为输入最后一维大小<br> |
| inputs | x: float16/float32/bfloat16 (输入张量)<br>gamma: float16/float32/bfloat16 (缩放参数，shape 为输入最后一维大小) |
| attrs | epsilon: float (required=False; default=1e-6; 数值稳定性参数) |
| outputs | y: float16/float32/bfloat16 (RMS 归一化后的张量，与输入 shape 和 dtype 相同) |
| golden functions | rms_norm(x, gamma, epsilon) |
| attr value coverage | epsilon: 1e-06×11, 1e-05×2, 1e-08×2, 0.0001×2, 1e-12×1, 1e-07×1, 0.001×1 |

| case_id | input_shape | dtype | attrs | value_range | note | baseline_us / t_hw_us |
|---:|---|---|---|---|---|---|
| 1 | [[32, 128, 768], [768]] | ["float16", "float16"] | {"epsilon": 1e-06} | [-1, 1] | S-float16-3M-aligned-hidden768-symmetric-small \| baseline_kernels: RmsNorm×1 | 21.16 / 3.28 |
| 2 | [[32, 128, 1024], [1024]] | ["float32", "float32"] | {"epsilon": 1e-06} | [-2, 2] | M-float32-4M-aligned-hidden1024-symmetric-small \| baseline_kernels: RmsNorm×1 | 31.9 / 8.74 |
| 3 | [[32, 128, 2048], [2048]] | ["bfloat16", "bfloat16"] | {"epsilon": 1e-06} | [-3, 3] | M-bfloat16-8M-aligned-hidden2048-symmetric-small \| baseline_kernels: RmsNorm×1 | 64.6 / 8.74 |
| 4 | [[16, 256, 4096], [4096]] | ["float16", "float16"] | {"epsilon": 1e-06} | [-10, 10] | M-float16-16M-aligned-hidden4096-symmetric-mid \| baseline_kernels: RmsNorm×1 | 75.66 / 17.48 |
| 5 | [[8, 512, 8192], [8192]] | ["float32", "float32"] | {"epsilon": 1e-06} | [-100, 100] | L-float32-33M-aligned-hidden8192-symmetric-large \| baseline_kernels: RmsNorm×1 | 145.76 / 69.92 |
| 6 | [[4, 1023, 4097], [4097]] | ["bfloat16", "bfloat16"] | {"epsilon": 1e-05} | [-5, 5] | M-bfloat16-16M-nonaligned-hidden4097-epsilon1e5 \| baseline_kernels: RmsNorm×1 | 81.26 / 17.47 |
| 7 | [[63, 67, 1023], [1023]] | ["float16", "float16"] | {"epsilon": 1e-08} | [-0.1, 0.1] | S-float16-4M-非对齐-epsilon1e8-symmetric-tiny \| baseline_kernels: RmsNorm×1 | 26.58 / 4.5 |
| 8 | [[16, 511, 2049], [2049]] | ["float32", "float32"] | {"epsilon": 0.0001} | [-1, 1] | M-float32-16M-nonaligned-hidden2049-epsilon1e4 \| baseline_kernels: RmsNorm×1 | 132.02 / 34.91 |
| 9 | [[8, 1021, 4099], [4099]] | ["bfloat16", "bfloat16"] | {"epsilon": 1e-12} | [-0.5, 0.5] | M-bfloat16-33M-nonaligned-hidden4099-epsilon1e12 \| baseline_kernels: RmsNorm×1 | 154.34 / 34.88 |
| 10 | [[33, 127, 769], [769]] | ["float16", "float16"] | {"epsilon": 1e-06} | [-1, 2] | S-float16-3M-nonaligned-hidden769 \| baseline_kernels: RmsNorm×1 | 24.56 / 3.36 |
| 11 | [[31, 129, 2049], [2049]] | ["float32", "float32"] | {"epsilon": 1e-06} | [-50, 100] | M-float32-8M-nonaligned-hidden2049 \| baseline_kernels: RmsNorm×1 | 69.0 / 17.08 |
| 12 | [[17, 255, 4097], [4097]] | ["bfloat16", "bfloat16"] | {"epsilon": 1e-06} | [-3, 6] | M-bfloat16-17M-nonaligned-hidden4097 \| baseline_kernels: RmsNorm×1 | 85.42 / 18.5 |
| 13 | [[7, 1009, 1021], [1021]] | ["float16", "float16"] | {"epsilon": 1e-07} | [-1, 1] | M-float16-7M-nonaligned-prime-hidden1021-epsilon1e7 \| baseline_kernels: RmsNorm×1 | 35.02 / 7.51 |
| 14 | [[11, 367, 373], [373]] | ["float32", "float32"] | {"epsilon": 1e-05} | [-10, 10] | S-float32-1M-nonaligned-prime-hidden373-epsilon1e5 \| baseline_kernels: RmsNorm×1 | 24.82 / 3.14 |
| 15 | [[1000003, 2], [2]] | ["bfloat16", "bfloat16"] | {"epsilon": 1e-06} | [-Infinity, Infinity] | S-bfloat16-2M-nonaligned-prime-inf-special \| baseline_kernels: RmsNorm×1 | 1146.06 / 2.33 |
| 16 | [[11, 13, 17, 67], [67]] | ["float16", "float16"] | {"epsilon": 1e-08} | [NaN, NaN] | S-float16-163K-nonaligned-prime-4D-nan-special \| baseline_kernels: RmsNorm×1 | 10.88 / 1.0 |
| 17 | [[3, 7, 11, 4096], [4096]] | ["float32", "float32"] | {"epsilon": 0.0001} | [0, 0] | S-float32-1M-nonaligned-prime-4D-zero-special-value \| baseline_kernels: RmsNorm×1 | 11.1 / 1.98 |
| 18 | [[2, 511, 8192], [8192]] | ["bfloat16", "bfloat16"] | {"epsilon": 1e-06} | [-0.2, 0.2] | M-bfloat16-8M-nonaligned-hidden8192-symmetric-tiny \| baseline_kernels: RmsNorm×1 | 30.4 / 8.73 |
| 19 | [[4, 255, 4096], [4096]] | ["float16", "float16"] | {"epsilon": 0.001} | [-65504, 65504] | S-float16-4M-nonaligned-float16-boundary-epsilon1e3 \| baseline_kernels: RmsNorm×1 | 24.34 / 4.36 |
| 20 | [[2, 3, 17, 1024, 128], [128]] | ["float32", "float32"] | {"epsilon": 1e-06} | [-20, 40] | M-float32-12M-nonaligned-5D-asymmetric-range \| baseline_kernels: RmsNorm×1 | 67.78 / 27.85 |

### `level2/scatter` - Scatter

| 项 | 内容 |
|---|---|
| difficulty/category | L2 / ScatterUpdate |
| schema | `scatter(Tensor data, int dim, Tensor indices, Tensor updates, str? reduce=None) -> Tensor y` |
| shape_support | 输入 ND 格式 |
| inputs | data: float16/float32/bfloat16/int32/int64 (输入数据张量)<br>indices: int32/int64 (索引张量，值必须在 [0, data.size(dim)) 范围内)<br>updates: float16/float32/bfloat16/int32/int64 (更新值张量，与 data 维度数相同) |
| attrs | dim: Int (required=True; 沿哪个维度 scatter)<br>reduce: String (required=False; default=None; 聚合方式，可选值：null(update), 'add', 'multiply', 'amin', 'amax') |
| outputs | y: float16/float32/bfloat16/int32/int64 (输出张量，scatter 结果，与 data 形状相同) |
| golden functions | scatter(data, dim, indices, updates, reduce) |
| attr value coverage | dim: 0×15, 1×3, -1×1, 2×1<br>reduce: null×14, "add"×3, "multiply"×1, "amax"×1, "amin"×1 |

| case_id | input_shape | dtype | attrs | value_range | note | baseline_us / t_hw_us |
|---:|---|---|---|---|---|---|
| 1 | [[1024, 1024], [512, 1024], [512, 1024]] | ["float16", "int32", "float16"] | {"dim": 0, "reduce": null} | [[-1, 1], [0, 1023], [-1, 1]] | S-float16-int32-float16-1M-对齐-dim=0-update \| baseline_kernels: TensorMove×1 + Cast×1 + LinearIndex×1 + ScatterElementsV2×1 | 233.34 / 2.73 |
| 2 | [[2048, 2048], [1024, 2048], [1024, 2048]] | ["float32", "int32", "float32"] | {"dim": 0, "reduce": null} | [[-2, 2], [0, 2047], [-2, 2]] | M-float32-int32-float32-4M-对齐-dim=0-update \| baseline_kernels: TensorMove×1 + Cast×1 + LinearIndex×1 + ScatterElementsV2×1 | 633.95 / 17.48 |
| 3 | [[4096, 4096], [2048, 4096], [2048, 4096]] | ["bfloat16", "int64", "bfloat16"] | {"dim": 0, "reduce": null} | [[-3, 3], [0, 4095], [-3, 3]] | L-bfloat16-int64-bfloat16-16M-对齐-dim=0-update \| baseline_kernels: TensorMove×1 + LinearIndex×1 + ScatterElementsV2×1 | 1503.63 / 61.17 |
| 4 | [[8192, 8192], [8192, 4096], [8192, 4096]] | ["float16", "int32", "float16"] | {"dim": 1, "reduce": "add"} | [[-10, 10], [0, 8191], [-5, 5]] | L-float16-67M-对齐-dim=1-add \| baseline_kernels: TensorMove×1 + Cast×1 + LinearIndex×1 + ScatterElementsV2×1 | 20879.9 / 174.76 |
| 5 | [[4096, 4096], [4096, 4096], [4096, 4096]] | ["float32", "int64", "float32"] | {"dim": 0, "reduce": "multiply"} | [[-100, 100], [0, 4095], [-50, 50]] | L-float32-268M-对齐-dim=0-multiply \| NO_NPU_IMPL: torch fallback to CPU (kernels: TensorMove×1) | 66.05 / 139.81 |
| 6 | [[8192, 4096], [8192, 4096], [8192, 4096]] | ["int32", "int32", "int32"] | {"dim": 0, "reduce": "amax"} | [[-2147483648, 2147483647], [0, 8191], [-10000, 10000]] | L-int32-1G-对齐-dim=0-amax-int32全范围 \| NO_NPU_IMPL: torch fallback to CPU (kernels: TensorMove×1 + Cast×1) | 488.41 / 209.72 |
| 7 | [[1023, 1023], [511, 1023], [511, 1023]] | ["bfloat16", "int32", "bfloat16"] | {"dim": 0, "reduce": null} | [[-0.1, 0.1], [0, 1022], [-0.1, 0.1]] | S-bfloat16-1M-非对齐-dim=0-对称微小值域-2D \| baseline_kernels: TensorMove×1 + Cast×1 + LinearIndex×1 + ScatterElementsV2×1 | 266.5 / 2.72 |
| 8 | [[1009, 1021], [1009, 511], [1009, 511]] | ["float16", "int32", "float16"] | {"dim": -1, "reduce": null} | [[-1, 2], [0, 1020], [-1, 2]] | S-float16-1M-质数非对齐-dim=-1（负向索引）-update \| baseline_kernels: TensorMove×1 + Cast×1 + LinearIndex×1 + ScatterElementsV2×1 | 189.38 / 2.68 |
| 9 | [[1537, 769], [769, 769], [769, 769]] | ["float32", "int32", "float32"] | {"dim": 0, "reduce": "add"} | [[-5, 10], [0, 1536], [-5, 10]] | S-float32-1M-非对齐-dim=0-add \| baseline_kernels: TensorMove×1 + Cast×1 + LinearIndex×1 + ScatterElementsV2×1 | 808.96 / 4.93 |
| 10 | [[363, 367, 373], [181, 367, 373], [181, 367, 373]] | ["bfloat16", "int32", "bfloat16"] | {"dim": 0, "reduce": null} | [[-50, 100], [0, 362], [-50, 100]] | L-bfloat16-50M-质数非对齐-dim=0-3D \| baseline_kernels: TensorMove×1 + Cast×1 + LinearIndex×1 + ScatterElementsV2×1 | 4438.59 / 129.19 |
| 11 | [[2049, 513], [1024, 513], [1024, 513]] | ["float16", "int32", "float16"] | {"dim": 0, "reduce": null} | [[-65504, 65504], [0, 2048], [-100, 100]] | S-float16-1M-非对齐-dim=0-float16边界值 \| baseline_kernels: TensorMove×1 + Cast×1 + LinearIndex×1 + ScatterElementsV2×1 | 284.45 / 2.74 |
| 12 | [[3, 7, 13, 4001], [2, 7, 13, 4001], [2, 7, 13, 4001]] | ["float32", "int64", "float32"] | {"dim": 0, "reduce": "amin"} | [[-88, 88], [0, 2], [-88, 88]] | M-float32-1M-质数非对齐-dim=0-amin-4D \| NO_NPU_IMPL: torch fallback to CPU (kernels: TensorMove×1) | 6.83 / 6.83 |
| 13 | [[2, 7, 256, 251], [2, 4, 256, 251], [2, 4, 256, 251]] | ["bfloat16", "int32", "bfloat16"] | {"dim": 1, "reduce": null} | [[-0.01, 0.01], [0, 6], [-0.01, 0.01]] | S-bfloat16-900K-质数非对齐-dim=1-对称微小值域-4D \| baseline_kernels: TensorMove×1 + Cast×1 + LinearIndex×1 + ScatterElementsV2×1 | 816.16 / 2.54 |
| 14 | [[1048583], [1048], [1048]] | ["float32", "int32", "float32"] | {"dim": 0, "reduce": null} | [[-Infinity, Infinity], [0, 1048582], [-Infinity, Infinity]] | S-float32-1M-质数非对齐-dim=0-inf特殊值-1D \| baseline_kernels: TensorMove×1 + Cast×1 + LinearIndex×1 + ScatterElementsV2×1 | 39.3 / 2.19 |
| 15 | [[11, 13, 17, 67, 67], [7, 13, 17, 67, 67], [7, 13, 17, 67, 67]] | ["float16", "int64", "float16"] | {"dim": 0, "reduce": null} | [[NaN, NaN], [0, 10], [NaN, NaN]] | M-float16-10M-质数非对齐-dim=0-nan特殊值-5D \| baseline_kernels: TensorMove×1 + LinearIndex×1 + ScatterElementsV2×1 | 5897.22 / 47.54 |
| 16 | [[3, 7, 11, 13, 1013], [2, 7, 11, 13, 1013], [2, 7, 11, 13, 1013]] | ["float32", "int32", "float32"] | {"dim": 0, "reduce": null} | [[0, 0], [0, 2], [0, 0]] | M-float32-3M-质数非对齐-dim=0-零值-5D \| baseline_kernels: TensorMove×1 + Cast×1 + LinearIndex×1 + ScatterElementsV2×1 | 6487.71 / 14.79 |
| 17 | [[16, 64, 1024], [16, 64, 512], [16, 64, 512]] | ["bfloat16", "int32", "bfloat16"] | {"dim": 2, "reduce": null} | [[-0.5, 0.5], [0, 1023], [-0.5, 0.5]] | M-bfloat16-1M-非对齐-dim=2（最内轴 on 3D）-微小值域 \| baseline_kernels: TensorMove×1 + Cast×1 + LinearIndex×1 + ScatterElementsV2×1 | 189.2 / 2.73 |
| 18 | [[255, 8193], [127, 8193], [127, 8193]] | ["float16", "int64", "float16"] | {"dim": 0, "reduce": "add"} | [[-1, 3], [0, 254], [-1, 3]] | M-float16-2M-非对齐-dim=0-add \| baseline_kernels: TensorMove×1 + LinearIndex×1 + ScatterElementsV2×1 | 820.1 / 7.6 |
| 19 | [[4097, 511], [2048, 511], [2048, 511]] | ["int64", "int64", "int64"] | {"dim": 0, "reduce": null} | [[-1000000000, 1000000000], [0, 4096], [-1000000000, 1000000000]] | M-int64-2M-非对齐-dim=0-int64数据/索引-update \| baseline_kernels: TensorMove×1 + ScatterElements×1 | 13075.88 / 17.44 |
| 20 | [[2, 511, 2049], [2, 255, 2049], [2, 255, 2049]] | ["bfloat16", "int32", "bfloat16"] | {"dim": 1, "reduce": null} | [[-3, 6], [0, 510], [-3, 6]] | S-bfloat16-2M-非对齐-dim=1-非对称中值域-3D \| baseline_kernels: TensorMove×1 + Cast×1 + LinearIndex×1 + ScatterElementsV2×1 | 283.89 / 5.45 |

### `level2/softmax` - Softmax

| 项 | 内容 |
|---|---|
| difficulty/category | L2 / Normalization |
| schema | `softmax(Tensor x, int dim=-1) -> Tensor y` |
| shape_support | x (input): 任意维度张量，沿 dim 指定的维度计算 Softmax<br> |
| inputs | x: float16/float32/bfloat16 (输入张量) |
| attrs | dim: Int (required=False; default=-1; 计算 Softmax 的维度) |
| outputs | y: float16/float32/bfloat16 (Softmax 归一化后的张量，与输入 shape 和 dtype 相同) |
| golden functions | softmax(x, dim) |
| attr value coverage | dim: -1×11, 1×4, 0×2, 2×1, -2×1, 3×1 |

| case_id | input_shape | dtype | attrs | value_range | note | baseline_us / t_hw_us |
|---:|---|---|---|---|---|---|
| 1 | [[1024, 1024]] | ["float16"] | {"dim": -1} | [-1, 1] | S-float16-1M-对齐-对称小值域-dim=-1 \| baseline_kernels: SoftmaxV2×1 | 20.64 / 1.57 |
| 2 | [[2048, 2048]] | ["float32"] | {"dim": -1} | [-2, 2] | M-float32-4M-对齐-对称小值域-dim=-1 \| baseline_kernels: SoftmaxV2×1 | 37.98 / 8.74 |
| 3 | [[4096, 4096]] | ["bfloat16"] | {"dim": -1} | [-3, 3] | M-bfloat16-16M-对齐-对称小值域-dim=-1 \| baseline_kernels: SoftmaxV2×1 | 91.76 / 25.17 |
| 4 | [[8192, 8192]] | ["float16"] | {"dim": 0} | [-10, 10] | L-float16-67M-对齐-对称中值域-dim=0 \| baseline_kernels: SoftmaxV2×1 | 1307.31 / 100.66 |
| 5 | [[8192, 8192]] | ["float32"] | {"dim": 1} | [-100, 100] | L-float32-268M-对齐-对称大值域-dim=1 \| baseline_kernels: SoftmaxV2×1 | 422.73 / 139.81 |
| 6 | [[31, 67, 127, 257]] | ["bfloat16"] | {"dim": 2} | [-5, 5] | L-bfloat16-67M-非对齐-4D-dim=2 \| baseline_kernels: SoftmaxV2×1 | 786.04 / 101.69 |
| 7 | [[1023, 2047]] | ["float16"] | {"dim": -1} | [-0.1, 0.1] | S-float16-2M-非对齐-对称微小值域-dim=-1 \| baseline_kernels: SoftmaxV2×1 | 20.04 / 3.14 |
| 8 | [[2049, 4097]] | ["float32"] | {"dim": -1} | [-1, 1] | M-float32-8M-非对齐-dim=-1 \| baseline_kernels: SoftmaxV2×1 | 58.12 / 17.49 |
| 9 | [[127, 257, 1023]] | ["bfloat16"] | {"dim": -2} | [-0.5, 0.5] | M-bfloat16-33M-质数非对齐-3D-dim=-2（负向非-1） \| baseline_kernels: SoftmaxV2×1 | 412.79 / 50.08 |
| 10 | [[1009, 1021]] | ["float16"] | {"dim": -1} | [-1, 2] | S-float16-1M-质数非对齐-dim=-1 \| baseline_kernels: SoftmaxV2×1 | 14.2 / 1.55 |
| 11 | [[367, 373, 379]] | ["float32"] | {"dim": 1} | [-50, 100] | L-float32-51M-质数非对齐-3D-dim=1 \| baseline_kernels: SoftmaxV2×1 | 1063.1 / 108.09 |
| 12 | [[11, 13, 17, 4001]] | ["bfloat16"] | {"dim": -1} | [-3, 6] | M-bfloat16-9M-质数非对齐-4D-dim=-1 \| baseline_kernels: SoftmaxV2×1 | 62.58 / 14.59 |
| 13 | [[1000003, 2]] | ["float16"] | {"dim": -1} | [-Infinity, Infinity] | S-float16-2M-质数非对齐-inf特殊值 \| baseline_kernels: SoftmaxV2×1 | 187.26 / 3.0 |
| 14 | [[11, 13, 17, 67, 67]] | ["float32"] | {"dim": -1} | [NaN, NaN] | M-float32-10M-质数非对齐-nan特殊值-5D \| baseline_kernels: SoftmaxV2×1 | 294.31 / 22.73 |
| 15 | [[3, 7, 11, 13, 1013]] | ["bfloat16"] | {"dim": -1} | [0, 0] | S-bfloat16-3M-质数非对齐-零值特殊值-5D \| baseline_kernels: SoftmaxV2×1 | 30.46 / 4.56 |
| 16 | [[512, 2049]] | ["float16"] | {"dim": 0} | [-0.5, 0.5] | S-float16-1M-非对齐-dim=0 \| baseline_kernels: SoftmaxV2×1 | 40.06 / 1.57 |
| 17 | [[255, 8193]] | ["float32"] | {"dim": 1} | [-1000, 1000] | S-float32-2M-非对齐-对称大值域-dim=1 \| baseline_kernels: SoftmaxV2×1 | 18.64 / 4.35 |
| 18 | [[2, 511, 2049]] | ["bfloat16"] | {"dim": -1} | [-0.2, 0.2] | S-bfloat16-2M-非对齐-对称微小值域-3D \| baseline_kernels: SoftmaxV2×1 | 20.12 / 3.14 |
| 19 | [[4, 255, 2049]] | ["float16"] | {"dim": 1} | [-65504, 65504] | S-float16-2M-非对齐-float16边界值-dim=1 \| baseline_kernels: SoftmaxV2×1 | 53.56 / 3.13 |
| 20 | [[2, 3, 17, 1024, 101]] | ["float32"] | {"dim": 3} | [-20, 40] | M-float32-10M-非对齐-非对称大值域-5D-dim=3（内部非末轴） \| baseline_kernels: SoftmaxV2×1 | 818.16 / 21.98 |

### `level2/unsorted_segment_sum` - UnsortedSegmentSum

| 项 | 内容 |
|---|---|
| difficulty/category | L2 / ScatterUpdate |
| schema | `unsorted_segment_sum(Tensor data, Tensor segment_ids, int num_segments) -> Tensor y` |
| shape_support | 输入ND格式 |
| inputs | data: float16/bfloat16/float32/int32/int64 (输入数据张量)<br>segment_ids: int32/int64 (段ID张量) |
| attrs | num_segments: INT (required=True; 段数量) |
| outputs | y: float16/bfloat16/float32/int32/int64 (输出张量，段求和结果) |
| golden functions | unsorted_segment_sum(data, segment_ids, num_segments) |
| attr value coverage | num_segments: 1024×2, 4096×2, 3×2, 2048×1, 8192×1, 16384×1, 1023×1, 1009×1, ... (+9) |

| case_id | input_shape | dtype | attrs | value_range | note | baseline_us / t_hw_us |
|---:|---|---|---|---|---|---|
| 1 | [[1024, 1024], [1024]] | ["float16", "int32"] | {"num_segments": 1024} | [[-1, 1], [0, 1023]] | S-float16-int32_ids-1M-对齐-对称小值域 \| baseline_kernels: ZerosLike×1 + Cast×1 + InplaceIndexAdd×1 | 26.46 / 1.09 |
| 2 | [[2048, 2048], [2048]] | ["float32", "int32"] | {"num_segments": 2048} | [[-2, 2], [0, 2047]] | M-float32-int32_ids-4M-对齐-对称小值域 \| baseline_kernels: ZerosLike×1 + Cast×1 + InplaceScatterAdd×1 | 27.08 / 8.74 |
| 3 | [[4096, 4096], [4096]] | ["bfloat16", "int64"] | {"num_segments": 4096} | [[-3, 3], [0, 4095]] | M-bfloat16-int64_ids-16M-对齐-对称小值域 \| baseline_kernels: ZerosLike×1 + Cast×1 + Sort×1 + InplaceIndexAddWithSorted×1 | 76.64 / 17.49 |
| 4 | [[8192, 8192], [8192]] | ["int32", "int32"] | {"num_segments": 8192} | [[-1000, 1000], [0, 8191]] | L-int32-int32_ids-67M-对齐-对称中值域 \| baseline_kernels: ZerosLike×1 + Cast×1 + InplaceScatterAdd×1 | 652.17 / 139.83 |
| 5 | [[4096, 8192], [4096]] | ["int64", "int64"] | {"num_segments": 16384} | [[-100000, 100000], [0, 16383]] | L-int64-int64_ids-268M-对齐-对称大值域 \| baseline_kernels: ZerosLike×1 + InplaceIndexAdd×1 | 139915.76 / 489.24 |
| 6 | [[1023, 1023], [1023]] | ["float16", "int32"] | {"num_segments": 1023} | [[-0.1, 0.1], [0, 1022]] | S-float16-int32_ids-1M-非对齐-对称微小值域 \| baseline_kernels: ZerosLike×1 + Cast×1 + InplaceIndexAdd×1 | 28.54 / 1.09 |
| 7 | [[1009, 1021], [1009]] | ["float32", "int32"] | {"num_segments": 1009} | [[-1, 2], [0, 1008]] | S-float32-int32_ids-1M-质数非对齐-非对称小值域 \| baseline_kernels: ZerosLike×1 + Cast×1 + InplaceScatterAdd×1 | 14.96 / 2.15 |
| 8 | [[1537, 769], [1537]] | ["bfloat16", "int32"] | {"num_segments": 1537} | [[-5, 10], [0, 1536]] | S-bfloat16-int32_ids-1M-非对齐-非对称中值域 \| baseline_kernels: ZerosLike×1 + Cast×2 + Sort×1 + InplaceIndexAddWithSorted×1 | 32.58 / 1.23 |
| 9 | [[363, 367, 373], [363]] | ["float16", "int32"] | {"num_segments": 363} | [[-50, 100], [0, 362]] | M-float16-int32_ids-50M-质数非对齐-非对称大值域-3D \| baseline_kernels: ZerosLike×1 + Cast×1 + InplaceIndexAdd×1 | 137.86 / 51.76 |
| 10 | [[2049, 513], [2049]] | ["float32", "int64"] | {"num_segments": 2049} | [[-65504, 65504], [0, 2048]] | S-float32-int64_ids-1M-非对齐-float16边界值 \| baseline_kernels: ZerosLike×1 + InplaceScatterAdd×1 | 14.58 / 2.2 |
| 11 | [[3, 7, 13, 4001], [3]] | ["bfloat16", "int32"] | {"num_segments": 3} | [[-88, 88], [0, 2]] | S-bfloat16-int32_ids-1M-质数非对齐-float32边界值-4D \| baseline_kernels: ZerosLike×1 + Cast×2 + Sort×1 + InplaceIndexAddWithSorted×1 | 81.02 / 1.14 |
| 12 | [[1048589], [1048589]] | ["float16", "int32"] | {"num_segments": 1024} | [[-Infinity, Infinity], [0, 1023]] | S-float16-int32_ids-1M-质数非对齐-inf特殊值-1D-v2 \| baseline_kernels: ZerosLike×1 + Cast×1 + InplaceIndexAdd×1 | 13468.27 / 3.28 |
| 13 | [[11, 13, 17, 67, 67], [11]] | ["float32", "int32"] | {"num_segments": 11} | [[NaN, NaN], [0, 10]] | M-float32-int32_ids-10M-质数非对齐-nan特殊值-5D \| baseline_kernels: ZerosLike×1 + Cast×1 + InplaceScatterAdd×1 | 123.84 / 22.73 |
| 14 | [[3, 7, 11, 13, 1013], [3]] | ["bfloat16", "int32"] | {"num_segments": 3} | [[0, 0], [0, 2]] | S-bfloat16-int32_ids-3M-质数非对齐-零值-5D \| baseline_kernels: ZerosLike×1 + Cast×2 + Sort×1 + InplaceIndexAddWithSorted×1 | 154.22 / 3.17 |
| 15 | [[1048583], [1048583]] | ["float32", "int32"] | {"num_segments": 1} | [[-10, 10], [0, 0]] | S-float32-num_segments=1-1M-质数非对齐-全归约 \| baseline_kernels: ZerosLike×1 + Cast×1 + InplaceScatterAdd×1 | 930.84 / 4.37 |
| 16 | [[2097152], [2097152]] | ["float16", "int32"] | {"num_segments": 4096} | [[-100, 100], [0, 4095]] | M-float16-num_segments=4096-2M-对齐-多段 \| baseline_kernels: ZerosLike×1 + Cast×1 + InplaceIndexAdd×1 | 21193.14 / 6.55 |
| 17 | [[512, 2049], [512]] | ["bfloat16", "int32"] | {"num_segments": 512} | [[-0.5, 0.5], [0, 511]] | S-bfloat16-int32_ids-1M-非对齐-对称微小值域 \| baseline_kernels: ZerosLike×1 + Cast×2 + Sort×1 + InplaceIndexAddWithSorted×1 | 26.04 / 1.09 |
| 18 | [[255, 8193], [255]] | ["float16", "int64"] | {"num_segments": 255} | [[-1, 3], [0, 254]] | S-float16-int64_ids-2M-非对齐-非对称小值域 \| baseline_kernels: ZerosLike×1 + InplaceIndexAdd×1 | 16.22 / 2.18 |
| 19 | [[4097, 511], [4097]] | ["float32", "int32"] | {"num_segments": 4097} | [[-1000, 1000], [0, 4096]] | S-float32-int32_ids-2M-非对齐-对称大值域 \| baseline_kernels: ZerosLike×1 + Cast×1 + InplaceScatterAdd×1 | 23.8 / 4.37 |
| 20 | [[2, 511, 2049], [2]] | ["bfloat16", "int32"] | {"num_segments": 2} | [[-3, 6], [0, 1]] | S-bfloat16-int32_ids-2M-非对齐-非对称中值域-3D \| baseline_kernels: ZerosLike×1 + Cast×2 + Sort×1 + InplaceIndexAddWithSorted×1 | 161.52 / 2.18 |

### `level3/adaptive_avg_pool_3d` - AdaptiveAvgPool3D

| 项 | 内容 |
|---|---|
| difficulty/category | L3 / Reduction |
| schema | `adaptive_avg_pool_3d(Tensor x, int[] output_size) -> Tensor y` |
| shape_support | 输入[N, C, D, H, W] 5维张量 |
| inputs | x: float32/float16/bfloat16 (输入张量) |
| attrs | output_size: ListInt (required=True; 输出尺寸，格式为 [output_d, output_h, output_w]) |
| outputs | y: float32/float16/bfloat16 (输出张量，池化结果) |
| golden functions | adaptive_avg_pool_3d(x, output_size) |
| attr value coverage | output_size: [32, 32, 32]×3, [7, 7, 7]×3, [8, 8, 8]×2, [1, 1, 1]×2, [4, 4, 4]×2, [3, 3, 3]×2, [64, 64, 64]×1, [5, 5, 5]×1, ... (+4) |

| case_id | input_shape | dtype | attrs | value_range | note | baseline_us / t_hw_us |
|---:|---|---|---|---|---|---|
| 1 | [[2, 32, 64, 64, 64]] | ["float16"] | {"output_size": [8, 8, 8]} | [-1, 1] | M-float16-16M-对齐-output=8x8x8 \| baseline_kernels: Transpose×2 + AdaptiveAvgPool3d×1 | 501.69 / 17.48 |
| 2 | [[4, 64, 32, 32, 32]] | ["float32"] | {"output_size": [1, 1, 1]} | [-2, 2] | M-float32-8M-对齐-全局池化-1x1x1 \| baseline_kernels: ReduceMean×1 | 32.62 / 17.48 |
| 3 | [[2, 128, 16, 16, 16]] | ["bfloat16"] | {"output_size": [4, 4, 4]} | [-3, 3] | S-bfloat16-1M-对齐-output=4x4x4 \| baseline_kernels: Transpose×2 + AdaptiveAvgPool3d×1 | 46.9 / 1.09 |
| 4 | [[4, 64, 16, 16, 16]] | ["float16"] | {"output_size": [32, 32, 32]} | [-10, 10] | M-float16-1M-aligned-upsample-2x-真正上采样（输入<输出） \| baseline_kernels: Transpose×2 + AdaptiveAvgPool3d×1 | 468.79 / 2.8 |
| 5 | [[8, 32, 64, 64, 64]] | ["float32"] | {"output_size": [32, 32, 32]} | [-100, 100] | L-float32-268M-对齐-downsample-2x-32x32x32 \| baseline_kernels: Transpose×2 + AdaptiveAvgPool3d×1 | 2604.01 / 139.81 |
| 6 | [[1, 64, 128, 128, 128]] | ["bfloat16"] | {"output_size": [64, 64, 64]} | [-1000, 1000] | L-bfloat16-1G-对齐-downsample-2x-64x64x64 \| baseline_kernels: Transpose×2 + AdaptiveAvgPool3d×1 | 3055.66 / 139.81 |
| 7 | [[3, 31, 63, 63, 63]] | ["float16"] | {"output_size": [7, 7, 7]} | [-0.1, 0.1] | M-float16-2M-质数非对齐-output=7x7x7-微小值域 \| baseline_kernels: Transpose×2 + AdaptiveAvgPool3d×1 | 936.74 / 24.22 |
| 8 | [[2, 63, 31, 31, 31]] | ["float32"] | {"output_size": [5, 5, 5]} | [-1, 2] | M-float32-300K-非对齐-output=5x5x5-非对称 \| baseline_kernels: Transpose×2 + AdaptiveAvgPool3d×1 | 187.92 / 7.82 |
| 9 | [[3, 47, 23, 23, 23]] | ["bfloat16"] | {"output_size": [11, 11, 11]} | [-5, 10] | S-bfloat16-100K-质数非对齐-output=11x11x11-非对称 \| baseline_kernels: Transpose×2 + AdaptiveAvgPool3d×1 | 185.38 / 1.79 |
| 10 | [[5, 97, 43, 43, 43]] | ["float16"] | {"output_size": [13, 13, 13]} | [-50, 100] | M-float16-4M-质数非对齐-output=13x13x13 \| baseline_kernels: Transpose×2 + AdaptiveAvgPool3d×1 | 1269.14 / 40.17 |
| 11 | [[2, 257, 65, 65, 65]] | ["float16"] | {"output_size": [7, 7, 7]} | [-65504, 65504] | L-float16-2M-非对齐-float16边界值 \| baseline_kernels: Transpose×2 + AdaptiveAvgPool3d×1 | 2033.14 / 147.04 |
| 12 | [[3, 7, 13, 97, 103]] | ["float32"] | {"output_size": [5, 11, 13]} | [-88, 88] | M-float32-300K-质数非对齐-float32边界值 \| baseline_kernels: Transpose×2 + AdaptiveAvgPool3d×1 | 681.15 / 5.68 |
| 13 | [[2, 31, 31, 31, 31]] | ["float32"] | {"output_size": [8, 8, 8]} | [-Infinity, Infinity] | S-float32-2M-非对齐-inf特殊值 \| baseline_kernels: Transpose×2 + AdaptiveAvgPool3d×1 | 171.16 / 3.85 |
| 14 | [[2, 11, 13, 17, 19]] | ["float16"] | {"output_size": [3, 3, 3]} | [NaN, NaN] | S-float16-100K-质数非对齐-nan特殊值 \| baseline_kernels: Transpose×2 + AdaptiveAvgPool3d×1 | 92.54 / 1.0 |
| 15 | [[4, 63, 31, 31, 31]] | ["bfloat16"] | {"output_size": [4, 4, 4]} | [0, 0] | M-bfloat16-2M-非对齐-零值 \| baseline_kernels: Transpose×2 + AdaptiveAvgPool3d×1 | 317.45 / 7.82 |
| 16 | [[2, 32, 63, 63, 63]] | ["float16"] | {"output_size": [16, 16, 16]} | [-0.5, 0.5] | M-float16-1M-混合非对齐-downsample-微小值域 \| baseline_kernels: Transpose×2 + AdaptiveAvgPool3d×1 | 815.9 / 16.67 |
| 17 | [[3, 63, 63, 63, 127]] | ["float32"] | {"output_size": [7, 7, 7]} | [-1, 3] | L-float32-200M-非对齐-downsample-非对称 \| baseline_kernels: Transpose×2 + AdaptiveAvgPool3d×1 | 2997.66 / 198.47 |
| 18 | [[2, 128, 15, 15, 15]] | ["bfloat16"] | {"output_size": [3, 3, 3]} | [-1000, 1000] | S-bfloat16-100K-混合非对齐-downsample-大值域 \| baseline_kernels: Transpose×2 + AdaptiveAvgPool3d×1 | 56.14 / 1.0 |
| 19 | [[4, 31, 31, 31, 31]] | ["float16"] | {"output_size": [1, 1, 1]} | [-0.2, 0.2] | S-float16-400K-质数非对齐-全局池化-微小值域 \| baseline_kernels: ReduceMean×1 | 13.4 / 3.85 |
| 20 | [[2, 63, 63, 127, 127]] | ["float32"] | {"output_size": [32, 32, 32]} | [-3, 6] | L-float32-268M-质数非对齐-downsample-非对称中值域 \| baseline_kernels: Transpose×2 + AdaptiveAvgPool3d×1 | 6004.96 / 266.73 |

### `level3/add_rms_norm_dynamic_quant` - AddRmsNormDynamicQuant

| 项 | 内容 |
|---|---|
| difficulty/category | L3 / FusedComposite |
| schema | `add_rms_norm_dynamic_quant(Tensor x1, Tensor x2, Tensor gamma, float epsilon) -> (Tensor y, Tensor xOut, Tensor scaleOut)` |
| shape_support | x1: ND 格式 |
| inputs | x1: float16/bfloat16 (第 1 个输入张量)<br>x2: float16/bfloat16 (第 2 个输入张量)<br>gamma: float16/bfloat16 (缩放参数) |
| attrs | epsilon: float (required=False; default=1e-6; epsilon 值) |
| outputs | y: int8 (量化后的输出张量)<br>xOut: float16/bfloat16 (Add 结果，x1 + x2)<br>scaleOut: float32 (每 token 反量化系数 (row_max(abs)/127)，shape = x1.shape[:-1]；下游 W8A8 / KV cache 反量化算子必需；与 level2/dynamic_quant 语义一致) |
| golden functions | add_rms_norm_dynamic_quant(x1, x2, gamma, epsilon) |
| attr value coverage | epsilon: 1e-06×17, 1e-05×2, 0.001×1 |

| case_id | input_shape | dtype | attrs | value_range | note | baseline_us / t_hw_us |
|---:|---|---|---|---|---|---|
| 1 | [[8192, 8192], [8192, 8192], [8192]] | ["float16", "float16", "float16"] | {"epsilon": 1e-06} | [[-1, 1], [-1, 1], [-1, 1]] | L-large-prefill-fp16-int8-hidden=8192 \| baseline_kernels: AddRmsNormDynamicQuant×1 | 577.292 / 156.6 |
| 2 | [[32768, 2048], [32768, 2048], [2048]] | ["bfloat16", "bfloat16", "bfloat16"] | {"epsilon": 1e-06} | [[-2, 2], [-2, 2], [-1, 1]] | L-mega-batch-bf16-int8-M=32768-N=2048 \| baseline_kernels: AddRmsNormDynamicQuant×1 | 699.114 / 156.63 |
| 3 | [[8192, 8192], [8192, 8192], [8192]] | ["float16", "float16", "float16"] | {"epsilon": 1e-06} | [[-3, 3], [-3, 3], [-1, 1]] | L-square-large-fp16-int8 \| baseline_kernels: AddRmsNormDynamicQuant×1 | 576.932 / 156.6 |
| 4 | [[4096, 14336], [4096, 14336], [14336]] | ["bfloat16", "bfloat16", "bfloat16"] | {"epsilon": 1e-05} | [[-10, 10], [-10, 10], [-1, 1]] | L-wide-FFN-bf16-int8-Llama3-intermediate=14336 \| baseline_kernels: AddRmsNormDynamicQuant×1 | 761.555 / 137.02 |
| 5 | [[16384, 4096], [16384, 4096], [4096]] | ["bfloat16", "bfloat16", "bfloat16"] | {"epsilon": 1e-06} | [[-1000, 1000], [-1000, 1000], [-1, 1]] | L-large-int8-bf16-大值域 \| baseline_kernels: AddRmsNormDynamicQuant×1 | 621.492 / 139.81 |
| 6 | [[524288, 128], [524288, 128], [128]] | ["float16", "float16", "float16"] | {"epsilon": 0.001} | [[-0.5, 0.5], [-0.5, 0.5], [-0.5, 0.5]] | L-flat-extreme-fp16-M=524288-N=128-eps=1e-3 \| baseline_kernels: AddRmsNormDynamicQuant×1 | 3535.031 / 157.29 |
| 7 | [[4096, 4096], [4096, 4096], [4096]] | ["float16", "float16", "float16"] | {"epsilon": 1e-06} | [[-2, 2], [-2, 2], [-1, 1]] | M-medium-square-fp16-int8 \| baseline_kernels: AddRmsNormDynamicQuant×1 | 160.503 / 39.15 |
| 8 | [[2048, 8192], [2048, 8192], [8192]] | ["bfloat16", "bfloat16", "bfloat16"] | {"epsilon": 1e-06} | [[-5, 10], [-5, 10], [-1, 1]] | M-medium-tall-hidden-bf16-int8 \| baseline_kernels: AddRmsNormDynamicQuant×1 | 150.323 / 39.15 |
| 9 | [[8192, 2048], [8192, 2048], [2048]] | ["float16", "float16", "float16"] | {"epsilon": 1e-06} | [[-0.5, 0.5], [-0.5, 0.5], [-0.5, 0.5]] | M-medium-tall-M-fp16-int8 \| baseline_kernels: AddRmsNormDynamicQuant×1 | 179.843 / 39.16 |
| 10 | [[32768, 512], [32768, 512], [512]] | ["bfloat16", "bfloat16", "bfloat16"] | {"epsilon": 1e-06} | [[-1, 3], [-1, 3], [-1, 1]] | M-medium-small-hidden-bf16-int8 \| baseline_kernels: AddRmsNormDynamicQuant×1 | 321.046 / 39.19 |
| 11 | [[1024, 16384], [1024, 16384], [16384]] | ["float16", "float16", "float16"] | {"epsilon": 1e-06} | [[-65504, 65504], [-65504, 65504], [-65504, 65504]] | M-medium-wide-hidden-fp16-int8-float16边界值 \| baseline_kernels: AddRmsNormDynamicQuant×1 | 223.744 / 39.15 |
| 12 | [[4093, 4093], [4093, 4093], [4093]] | ["bfloat16", "bfloat16", "bfloat16"] | {"epsilon": 1e-06} | [[-1, 2], [-1, 2], [-1, 2]] | M-medium-prime-square-bf16-int8 \| baseline_kernels: AddRmsNormDynamicQuant×1 | 174.023 / 39.1 |
| 13 | [[4093, 2053], [4093, 2053], [2053]] | ["float16", "float16", "float16"] | {"epsilon": 1e-05} | [[-3, 6], [-3, 6], [-3, 6]] | M-medium-prime-rect-fp16-int8 \| baseline_kernels: AddRmsNormDynamicQuant×1 | 108.282 / 19.61 |
| 14 | [[8192, 2048], [8192, 2048], [2048]] | ["bfloat16", "bfloat16", "bfloat16"] | {"epsilon": 1e-06} | [[-88, 88], [-88, 88], [-1, 1]] | M-medium-int8-bf16 \| baseline_kernels: AddRmsNormDynamicQuant×1 | 180.944 / 34.95 |
| 15 | [[512, 512], [512, 512], [512]] | ["float16", "float16", "float16"] | {"epsilon": 1e-06} | [[-1, 1], [-1, 1], [-1, 1]] | S-small-smoke-fp16-int8 \| baseline_kernels: AddRmsNormDynamicQuant×1 | 13.58 / 1.0 |
| 16 | [[1021, 1023], [1021, 1023], [1023]] | ["bfloat16", "bfloat16", "bfloat16"] | {"epsilon": 1e-06} | [[-0.1, 0.1], [-0.1, 0.1], [-0.1, 0.1]] | S-small-prime-bf16-微小值域 \| baseline_kernels: AddRmsNormDynamicQuant×1 | 27.48 / 2.44 |
| 17 | [[256, 256], [256, 256], [256]] | ["float16", "float16", "float16"] | {"epsilon": 1e-06} | [["-inf", "inf"], ["-inf", "inf"], ["-inf", "inf"]] | S-inf-special-fp16 \| baseline_kernels: AddRmsNormDynamicQuant×1 | 10.18 / 1.0 |
| 18 | [[512, 256], [512, 256], [256]] | ["bfloat16", "bfloat16", "bfloat16"] | {"epsilon": 1e-06} | [["nan", "nan"], ["nan", "nan"], ["nan", "nan"]] | S-nan-special-bf16 \| baseline_kernels: AddRmsNormDynamicQuant×1 | 12.4 / 1.0 |
| 19 | [[1024, 128], [1024, 128], [128]] | ["float16", "float16", "float16"] | {"epsilon": 1e-06} | [[0, 0], [0, 0], [0, 0]] | S-zero-special-fp16 \| baseline_kernels: AddRmsNormDynamicQuant×1 | 15.72 / 1.0 |
| 20 | [[2048, 4096], [2048, 4096], [4096]] | ["float16", "float16", "float16"] | {"epsilon": 1e-06} | [[-500, 500], [-500, 500], [-1, 1]] | M-medium-large-range-fp16-int8-2048x4096 \| baseline_kernels: AddRmsNormDynamicQuant×1 | 84.842 / 17.48 |

### `level3/conv_2d` - Conv2D

| 项 | 内容 |
|---|---|
| difficulty/category | L3 / Contraction |
| schema | `conv_2d(Tensor x, Tensor filter, Tensor bias, int[] strides, int[] pads, int[] dilations) -> Tensor y` |
| shape_support | x: [N, C_in, H, W], filter: [C_out, C_in, K_h, K_w] |
| inputs | x: float16/float32/bfloat16 (输入特征图)<br>filter: float16/float32/bfloat16 (卷积核)<br>bias: float16/float32/bfloat16 (偏置) |
| attrs | strides: ListInt (required=True; 步长)<br>pads: ListInt (required=True; 填充)<br>dilations: ListInt (required=False; default=[1, 1]; 膨胀率) |
| outputs | y: float16/float32/bfloat16 (输出特征图) |
| golden functions | conv_2d(x, filter, bias, strides, pads, dilations) |
| attr value coverage | dilations: [1, 1]×16, [2, 2]×3, [3, 3]×1<br>pads: [1, 1, 1, 1]×15, [2, 2, 2, 2]×4, [0, 0, 0, 0]×1<br>strides: [1, 1]×17, [2, 2]×3 |

| case_id | input_shape | dtype | attrs | value_range | note | baseline_us / t_hw_us |
|---:|---|---|---|---|---|---|
| 1 | [[2, 64, 32, 32], [64, 64, 3, 3], [64]] | ["float16", "float16", "float16"] | {"dilations": [1, 1], "pads": [1, 1, 1, 1], "strides": [1, 1]} | [[-1, 1], [-1, 1], [-0.1, 0.1]] | S-float16-256K-对齐-3x3k-same_pad \| baseline_kernels: TransData×2 + MemSet×1 + Conv2D×1 | 26.24 / 1.0 |
| 2 | [[4, 128, 64, 64], [128, 128, 3, 3], [128]] | ["float32", "float32", "float32"] | {"dilations": [1, 1], "pads": [1, 1, 1, 1], "strides": [1, 1]} | [[-0.1, 0.1], [-0.1, 0.1], [-0.01, 0.01]] | S-float32-8M-对齐-3x3k \| baseline_kernels: TransData×3 + Conv2D×1 | 83.7 / 56.184 |
| 3 | [[2, 256, 128, 128], [256, 256, 5, 5], [256]] | ["bfloat16", "bfloat16", "bfloat16"] | {"dilations": [1, 1], "pads": [2, 2, 2, 2], "strides": [1, 1]} | [[-3, 3], [-3, 3], [-0.3, 0.3]] | M-bfloat16-33M-对齐-5x5k \| baseline_kernels: TransData×3 + MemSet×1 + Cast×1 + Conv2D×1 | 426.35 / 303.317 |
| 4 | [[8, 512, 64, 64], [512, 512, 3, 3], [512]] | ["float16", "float16", "float16"] | {"dilations": [1, 1], "pads": [1, 1, 1, 1], "strides": [2, 2]} | [[-1, 1], [-1, 1], [-0.1, 0.1]] | M-float16-67M-对齐-stride=2-downsample \| baseline_kernels: TransData×2 + MemSet×1 + Conv2D×1 | 275.45 / 109.194 |
| 5 | [[4, 1024, 32, 32], [1024, 1024, 3, 3], [1024]] | ["float32", "float32", "float32"] | {"dilations": [2, 2], "pads": [2, 2, 2, 2], "strides": [1, 1]} | [[-0.5, 0.5], [-0.5, 0.5], [-0.05, 0.05]] | M-float32-134M-对齐-dilation=2 \| baseline_kernels: TransData×3 + Conv2D×1 | 1081.96 / 898.947 |
| 6 | [[2, 2048, 16, 16], [2048, 2048, 1, 1], [2048]] | ["bfloat16", "bfloat16", "bfloat16"] | {"dilations": [1, 1], "pads": [0, 0, 0, 0], "strides": [1, 1]} | [[-10, 10], [-10, 10], [-1, 1]] | M-bfloat16-1G-对齐-1x1k-valid \| baseline_kernels: TransData×3 + MemSet×1 + Cast×1 + Conv2D×1 | 92.8 / 12.133 |
| 7 | [[3, 63, 31, 31], [63, 63, 3, 3], [63]] | ["float16", "float16", "float16"] | {"dilations": [1, 1], "pads": [1, 1, 1, 1], "strides": [1, 1]} | [[-0.1, 0.1], [-0.1, 0.1], [-0.01, 0.01]] | S-float16-200K-质数非对齐-微小值域 \| baseline_kernels: TransData×2 + MemSet×1 + Conv2D×1 | 26.1 / 1.0 |
| 8 | [[2, 127, 61, 61], [127, 127, 3, 3], [127]] | ["float32", "float32", "float32"] | {"dilations": [1, 1], "pads": [1, 1, 1, 1], "strides": [1, 1]} | [[-1, 2], [-1, 2], [-0.1, 0.2]] | S-float32-2M-质数非对齐-非对称 \| baseline_kernels: TransData×3 + Conv2D×1 | 63.48 / 25.123 |
| 9 | [[3, 47, 23, 23], [47, 47, 5, 5], [47]] | ["bfloat16", "bfloat16", "bfloat16"] | {"dilations": [1, 1], "pads": [2, 2, 2, 2], "strides": [2, 2]} | [[-5, 10], [-5, 10], [-0.5, 0.5]] | S-bfloat16-50K-质数非对齐-stride=2 \| baseline_kernels: TransData×3 + MemSet×1 + Cast×1 + Conv2D×1 | 32.06 / 1.0 |
| 10 | [[5, 97, 43, 43], [97, 97, 3, 3], [97]] | ["float16", "float16", "float16"] | {"dilations": [2, 2], "pads": [1, 1, 1, 1], "strides": [1, 1]} | [[-50, 100], [-50, 100], [-5, 5]] | S-float16-2M-质数非对齐-dilation=2 \| baseline_kernels: TransData×2 + MemSet×1 + Conv2D×1 | 39.6 / 4.021 |
| 11 | [[2, 65, 33, 33], [65, 65, 3, 3], [65]] | ["float16", "float16", "float16"] | {"dilations": [1, 1], "pads": [1, 1, 1, 1], "strides": [1, 1]} | [[-10, 10], [-10, 10], [-1, 1]] | S-float16-500K-非对齐-float16边界值 \| baseline_kernels: TransData×2 + MemSet×1 + Conv2D×1 | 27.12 / 1.0 |
| 12 | [[3, 7, 13, 13], [7, 7, 3, 3], [7]] | ["float32", "float32", "float32"] | {"dilations": [1, 1], "pads": [1, 1, 1, 1], "strides": [1, 1]} | [[-0.5, 0.5], [-0.5, 0.5], [-0.05, 0.05]] | S-float32-10K-质数非对齐-float32边界值 \| baseline_kernels: TransData×3 + Conv2D×1 | 13.9 / 1.0 |
| 13 | [[2, 63, 31, 31], [63, 63, 3, 3], [63]] | ["float32", "float32", "float32"] | {"dilations": [1, 1], "pads": [1, 1, 1, 1], "strides": [1, 1]} | [[-Infinity, Infinity], [-Infinity, Infinity], [-Infinity, Infinity]] | S-float32-200K-非对齐-inf特殊值 \| baseline_kernels: TransData×3 + Conv2D×1 | 29.32 / 1.597 |
| 14 | [[2, 11, 13, 17], [11, 11, 3, 3], [11]] | ["float16", "float16", "float16"] | {"dilations": [1, 1], "pads": [1, 1, 1, 1], "strides": [1, 1]} | [[NaN, NaN], [NaN, NaN], [NaN, NaN]] | S-float16-5K-质数非对齐-nan特殊值 \| baseline_kernels: TransData×2 + MemSet×1 + Conv2D×1 | 24.48 / 1.0 |
| 15 | [[4, 63, 31, 31], [63, 63, 3, 3], [63]] | ["bfloat16", "bfloat16", "bfloat16"] | {"dilations": [1, 1], "pads": [1, 1, 1, 1], "strides": [1, 1]} | [[0, 0], [0, 0], [0, 0]] | S-bfloat16-400K-非对齐-零值 \| baseline_kernels: TransData×3 + MemSet×1 + Cast×1 + Conv2D×1 | 32.16 / 1.0 |
| 16 | [[2, 64, 31, 31], [64, 64, 3, 3], [64]] | ["float16", "float16", "float16"] | {"dilations": [1, 1], "pads": [1, 1, 1, 1], "strides": [1, 1]} | [[-0.5, 0.5], [-0.5, 0.5], [-0.05, 0.05]] | S-float16-200K-混合非对齐-微小值域 \| baseline_kernels: TransData×2 + MemSet×1 + Conv2D×1 | 25.16 / 1.0 |
| 17 | [[3, 127, 63, 63], [127, 127, 5, 5], [127]] | ["float32", "float32", "float32"] | {"dilations": [1, 1], "pads": [2, 2, 2, 2], "strides": [2, 2]} | [[-1, 3], [-1, 3], [-0.1, 0.3]] | S-float32-2M-非对齐-stride=2-5x5k \| baseline_kernels: TransData×3 + Conv2D×1 | 73.16 / 28.807 |
| 18 | [[2, 255, 127, 127], [255, 255, 3, 3], [255]] | ["bfloat16", "bfloat16", "bfloat16"] | {"dilations": [3, 3], "pads": [1, 1, 1, 1], "strides": [1, 1]} | [[-10, 10], [-10, 10], [-1, 1]] | M-bfloat16-16M-非对齐-dilation=3 \| baseline_kernels: TransData×3 + MemSet×1 + Cast×1 + Conv2D×1 | 277.57 / 100.044 |
| 19 | [[4, 31, 31, 31], [31, 31, 3, 3], [31]] | ["float16", "float16", "float16"] | {"dilations": [1, 1], "pads": [1, 1, 1, 1], "strides": [1, 1]} | [[-0.2, 0.2], [-0.2, 0.2], [-0.02, 0.02]] | S-float16-100K-质数非对齐-微小值域 \| baseline_kernels: TransData×2 + MemSet×1 + Conv2D×1 | 26.7 / 1.0 |
| 20 | [[2, 127, 127, 127], [127, 127, 3, 3], [127]] | ["float32", "float32", "float32"] | {"dilations": [2, 2], "pads": [1, 1, 1, 1], "strides": [1, 1]} | [[-3, 6], [-3, 6], [-0.3, 0.6]] | M-float32-4M-质数非对齐-dilation=2-非对称中值域 \| baseline_kernels: TransData×3 + Conv2D×1 | 129.28 / 105.495 |

### `level3/conv_3d_backprop_filter` - Conv3DBackpropFilter

| 项 | 内容 |
|---|---|
| difficulty/category | L3 / Contraction |
| schema | `conv_3d_backprop_filter(Tensor x, Tensor grad, int[] strides, int[] pads, int[] dilations, int groups, int[] filter_size) -> Tensor y` |
| shape_support | x: [N, C_in, D, H, W], grad: [N, C_out, D_out, H_out, W_out], filter_size: [C_out, C_in, K_d, K_h, K_w] |
| inputs | x: float16/bfloat16 (输入特征图，shape为[N, C_in, D, H, W])<br>grad: float16/bfloat16 (输出梯度，shape为[N, C_out, D_out, H_out, W_out]) |
| attrs | strides: ListInt (required=True; 步长)<br>pads: ListInt (required=True; 填充，6元素格式 [D_front, D_back, H_top, H_bottom, W_left, W_right])<br>dilations: ListInt (required=True; 膨胀率)<br>groups: Int (required=False; default=1; 分组数)<br>filter_size: ListInt (required=True; filter的shape [C_out, C_in/groups, K_d, K_h, K_w]) |
| outputs | y: float16/bfloat16 (filter梯度) |
| golden functions | conv_3d_backprop_filter(x, grad, strides, pads, dilations, groups, filter_size) |
| attr value coverage | dilations: [1, 1, 1]×17, [2, 2, 2]×3<br>filter_size: [128, 64, 3, 3, 3]×3, [64, 32, 3, 3, 3]×2, [63, 31, 3, 3, 3]×2, [127, 63, 3, 3, 3]×2, [128, 64, 5, 5, 5]×1, [256, 128, 1, 1, 1]×1, [95, 47, 3, 3, 3]×1, [195, 97, 3, 3, 3]×1, ... (+7)<br>groups: 1×18, 2×1, 64×1<br>pads: [1, 1, 1, 1, 1, 1]×15, [0, 0, 0, 0, 0, 0]×3, [2, 2, 2, 2, 2, 2]×2<br>strides: [1, 1, 1]×18, [2, 2, 2]×2 |

| case_id | input_shape | dtype | attrs | value_range | note | baseline_us / t_hw_us |
|---:|---|---|---|---|---|---|
| 1 | [[2, 32, 16, 32, 32], [2, 64, 14, 30, 30]] | ["float16", "float16"] | {"dilations": [1, 1, 1], "filter_size": [64, 32, 3, 3, 3], "groups": 1, "pads": [0, 0, 0, 0, 0, 0], "strides": [1, 1, 1]} | [[-1, 1], [-1, 1]] | S-float16-1M-对齐-3x3x3k-valid \| baseline_kernels: TransData×3 + MemSet×1 + Conv3DBackpropFilter×1 | 82.52 / 7.8727 |
| 2 | [[3, 32, 16, 32, 32], [3, 64, 16, 32, 32]] | ["float16", "float16"] | {"dilations": [1, 1, 1], "filter_size": [64, 32, 3, 3, 3], "groups": 1, "pads": [1, 1, 1, 1, 1, 1], "strides": [1, 1, 1]} | [[-2, 2], [-2, 2]] | M-float16-3M-质数非对齐-3x3x3k-same \| baseline_kernels: TransData×3 + MemSet×1 + Conv3DBackpropFilter×1 | 106.24 / 15.3554 |
| 3 | [[2, 64, 8, 64, 64], [2, 128, 8, 64, 64]] | ["bfloat16", "bfloat16"] | {"dilations": [1, 1, 1], "filter_size": [128, 64, 5, 5, 5], "groups": 1, "pads": [2, 2, 2, 2, 2, 2], "strides": [1, 1, 1]} | [[-3, 3], [-3, 3]] | M-bfloat16-33M-对齐-5x5x5k \| baseline_kernels: TransData×3 + MemSet×1 + Conv3DBackpropFilter×1 | 798.02 / 379.1461 |
| 4 | [[4, 64, 16, 32, 32], [4, 128, 8, 16, 16]] | ["float16", "float16"] | {"dilations": [1, 1, 1], "filter_size": [128, 64, 3, 3, 3], "groups": 1, "pads": [1, 1, 1, 1, 1, 1], "strides": [2, 2, 2]} | [[-10, 10], [-10, 10]] | L-float16-134M-对齐-stride=1,2,2 \| baseline_kernels: TransData×3 + MemSet×1 + Conv3DBackpropFilter×1 | 96.62 / 10.2369 |
| 5 | [[2, 64, 8, 32, 32], [2, 128, 6, 30, 30]] | ["bfloat16", "bfloat16"] | {"dilations": [2, 2, 2], "filter_size": [128, 64, 3, 3, 3], "groups": 1, "pads": [1, 1, 1, 1, 1, 1], "strides": [1, 1, 1]} | [[-100, 100], [-100, 100]] | M-bfloat16-84M-质数非对齐-dilation=2 \| baseline_kernels: TransData×3 + MemSet×1 + Conv3DBackpropFilter×1 | 82.0 / 13.496 |
| 6 | [[2, 128, 4, 16, 16], [2, 256, 4, 16, 16]] | ["bfloat16", "bfloat16"] | {"dilations": [1, 1, 1], "filter_size": [256, 128, 1, 1, 1], "groups": 1, "pads": [0, 0, 0, 0, 0, 0], "strides": [1, 1, 1]} | [[-1000, 1000], [-1000, 1000]] | S-bfloat16-900K-质数非对齐-1x1x1k-valid \| baseline_kernels: TransData×3 + MemSet×1 + Conv3DBackpropFilter×1 | 46.76 / 1.0 |
| 7 | [[3, 31, 15, 31, 31], [3, 63, 15, 31, 31]] | ["float16", "float16"] | {"dilations": [1, 1, 1], "filter_size": [63, 31, 3, 3, 3], "groups": 1, "pads": [1, 1, 1, 1, 1, 1], "strides": [1, 1, 1]} | [[-0.1, 0.1], [-0.1, 0.1]] | S-float16-3M-质数非对齐-微小值域 \| baseline_kernels: TransData×3 + MemSet×1 + Conv3DBackpropFilter×1 | 115.08 / 12.8833 |
| 8 | [[2, 63, 7, 61, 61], [2, 127, 7, 61, 61]] | ["float16", "float16"] | {"dilations": [1, 1, 1], "filter_size": [127, 63, 3, 3, 3], "groups": 1, "pads": [1, 1, 1, 1, 1, 1], "strides": [1, 1, 1]} | [[-1, 2], [-1, 2]] | M-float16-6M-非对齐-非对称 \| baseline_kernels: TransData×3 + MemSet×1 + Conv3DBackpropFilter×1 | 186.12 / 63.5803 |
| 9 | [[3, 47, 5, 23, 23], [3, 95, 3, 12, 12]] | ["bfloat16", "bfloat16"] | {"dilations": [1, 1, 1], "filter_size": [95, 47, 3, 3, 3], "groups": 1, "pads": [1, 1, 1, 1, 1, 1], "strides": [2, 2, 2]} | [[-5, 10], [-5, 10]] | S-bfloat16-100K-质数非对齐-stride非对称 \| baseline_kernels: TransData×3 + MemSet×1 + Conv3DBackpropFilter×1 | 52.16 / 1.0 |
| 10 | [[5, 97, 7, 43, 43], [5, 195, 5, 41, 41]] | ["float16", "float16"] | {"dilations": [2, 2, 2], "filter_size": [195, 97, 3, 3, 3], "groups": 1, "pads": [1, 1, 1, 1, 1, 1], "strides": [1, 1, 1]} | [[-50, 100], [-50, 100]] | M-float16-4M-质数非对齐-dilation=2 \| baseline_kernels: TransData×3 + MemSet×1 + Conv3DBackpropFilter×1 | 451.61 / 121.2564 |
| 11 | [[2, 33, 17, 33, 33], [2, 65, 17, 33, 33]] | ["float16", "float16"] | {"dilations": [1, 1, 1], "filter_size": [65, 33, 3, 3, 3], "groups": 1, "pads": [1, 1, 1, 1, 1, 1], "strides": [1, 1, 1]} | [[-65504, 65504], [-65504, 65504]] | S-float16-1M-非对齐-float16边界值 \| baseline_kernels: TransData×3 + MemSet×1 + Conv3DBackpropFilter×1 | 122.5 / 12.115 |
| 12 | [[3, 7, 13, 13, 13], [3, 14, 13, 13, 13]] | ["bfloat16", "bfloat16"] | {"dilations": [1, 1, 1], "filter_size": [14, 7, 3, 3, 3], "groups": 1, "pads": [1, 1, 1, 1, 1, 1], "strides": [1, 1, 1]} | [[-88, 88], [-88, 88]] | S-bfloat16-100K-质数非对齐-bfloat16边界值 \| baseline_kernels: TransData×3 + MemSet×1 + Conv3DBackpropFilter×1 | 45.12 / 1.0 |
| 13 | [[2, 31, 15, 31, 31], [2, 63, 15, 31, 31]] | ["bfloat16", "bfloat16"] | {"dilations": [1, 1, 1], "filter_size": [63, 31, 3, 3, 3], "groups": 1, "pads": [1, 1, 1, 1, 1, 1], "strides": [1, 1, 1]} | [[-Infinity, Infinity], [-Infinity, Infinity]] | S-bfloat16-3M-非对齐-inf特殊值 \| baseline_kernels: TransData×3 + MemSet×1 + Conv3DBackpropFilter×1 | 87.16 / 8.5889 |
| 14 | [[2, 11, 5, 13, 17], [2, 22, 5, 13, 17]] | ["float16", "float16"] | {"dilations": [1, 1, 1], "filter_size": [22, 11, 3, 3, 3], "groups": 1, "pads": [1, 1, 1, 1, 1, 1], "strides": [1, 1, 1]} | [[NaN, NaN], [NaN, NaN]] | S-float16-20K-质数非对齐-nan特殊值 \| baseline_kernels: TransData×3 + MemSet×1 + Conv3DBackpropFilter×1 | 38.18 / 1.0 |
| 15 | [[4, 63, 7, 31, 31], [4, 127, 7, 31, 31]] | ["bfloat16", "bfloat16"] | {"dilations": [1, 1, 1], "filter_size": [127, 63, 3, 3, 3], "groups": 1, "pads": [1, 1, 1, 1, 1, 1], "strides": [1, 1, 1]} | [[0, 0], [0, 0]] | S-bfloat16-2M-非对齐-零值 \| baseline_kernels: TransData×3 + MemSet×1 + Conv3DBackpropFilter×1 | 141.42 / 32.841 |
| 16 | [[2, 32, 8, 16, 16], [2, 32, 8, 16, 16]] | ["float16", "float16"] | {"dilations": [1, 1, 1], "filter_size": [32, 16, 3, 3, 3], "groups": 2, "pads": [1, 1, 1, 1, 1, 1], "strides": [1, 1, 1]} | [[-1, 1], [-1, 1]] | S-float16-1M-混合非对齐-微小值域 \| baseline_kernels: TransData×4 + MemSet×2 + Conv3DBackpropFilter×1 | 60.28 / 1.0 |
| 17 | [[2, 64, 8, 32, 32], [2, 64, 8, 32, 32]] | ["float16", "float16"] | {"dilations": [1, 1, 1], "filter_size": [64, 1, 1, 1, 1], "groups": 64, "pads": [0, 0, 0, 0, 0, 0], "strides": [1, 1, 1]} | [[-2, 2], [-2, 2]] | M-float16-20M-非对齐-stride=1,2,2 \| baseline_kernels: TransData×4 + MemSet×2 + Conv3DBackpropFilter×1 | 87.26 / 2.1845 |
| 18 | [[2, 128, 8, 64, 64], [2, 256, 8, 64, 64]] | ["bfloat16", "bfloat16"] | {"dilations": [1, 1, 1], "filter_size": [256, 128, 5, 5, 5], "groups": 1, "pads": [2, 2, 2, 2, 2, 2], "strides": [1, 1, 1]} | [[-1000, 1000], [-1000, 1000]] | M-bfloat16-120M-非对齐-dilation=3-大值域 \| baseline_kernels: TransData×3 + MemSet×1 + Conv3DBackpropFilter×1 | 2769.22 / 1516.5845 |
| 19 | [[2, 64, 16, 128, 128], [2, 128, 16, 128, 128]] | ["float16", "float16"] | {"dilations": [1, 1, 1], "filter_size": [128, 64, 3, 3, 3], "groups": 1, "pads": [1, 1, 1, 1, 1, 1], "strides": [1, 1, 1]} | [[-0.5, 0.5], [-0.5, 0.5]] | S-float16-400K-质数非对齐-微小值域 \| baseline_kernels: TransData×3 + MemSet×1 + Conv3DBackpropFilter×1 | 1389.03 / 655.1645 |
| 20 | [[2, 128, 16, 64, 64], [2, 256, 14, 62, 62]] | ["float16", "float16"] | {"dilations": [2, 2, 2], "filter_size": [256, 128, 3, 3, 3], "groups": 1, "pads": [1, 1, 1, 1, 1, 1], "strides": [1, 1, 1]} | [[-3, 6], [-3, 6]] | M-float16-4M-质数非对齐-dilation=2-非对称中值域 \| baseline_kernels: TransData×3 + MemSet×1 + Conv3DBackpropFilter×1 | 966.06 / 537.9995 |

### `level3/depthwise_conv_2d` - DepthwiseConv2D

| 项 | 内容 |
|---|---|
| difficulty/category | L3 / Contraction |
| schema | `depthwise_conv_2d(Tensor x, Tensor weight, Tensor bias, int[] kernelSize, int[] stride, int[] padding, int[] dilation, int groups) -> Tensor y` |
| shape_support | x: [N, C, H, W], weight: [C, K_h, K_w], bias: [C]; 约束 groups == C |
| inputs | x: float16/float32/bfloat16 (输入特征图)<br>weight: float16/float32/bfloat16 (卷积核)<br>bias: float16/float32/bfloat16 (偏置) |
| attrs | kernelSize: ListInt (required=True; 卷积核大小)<br>stride: ListInt (required=True; 步长)<br>padding: ListInt (required=True; 填充)<br>dilation: ListInt (required=True; 膨胀率)<br>groups: Int (required=True; 分组数；depthwise 要求 groups == C（输入通道数）) |
| outputs | y: float16/float32/bfloat16 (输出特征图) |
| golden functions | depthwise_conv_2d(x, weight, bias, kernelSize, stride, padding, dilation, groups) |
| attr value coverage | dilation: [1, 1]×16, [2, 2]×3, [3, 3]×1<br>groups: 63×3, 127×3, 64×2, 128×1, 256×1, 512×1, 1024×1, 2048×1, ... (+7)<br>kernelSize: [3, 3]×16, [5, 5]×3, [1, 1]×1<br>padding: [1, 1]×15, [2, 2]×4, [0, 0]×1<br>stride: [1, 1]×17, [2, 2]×3 |

| case_id | input_shape | dtype | attrs | value_range | note | baseline_us / t_hw_us |
|---:|---|---|---|---|---|---|
| 1 | [[2, 64, 32, 32], [64, 3, 3], [64]] | ["float16", "float16", "float16"] | {"dilation": [1, 1], "groups": 64, "kernelSize": [3, 3], "padding": [1, 1], "stride": [1, 1]} | [[-1, 1], [-1, 1], [-0.1, 0.1]] | S-float16-256K-对齐-3x3k-groups=64 | 49.17 / 1.0 |
| 2 | [[4, 128, 64, 64], [128, 3, 3], [128]] | ["float32", "float32", "float32"] | {"dilation": [1, 1], "groups": 128, "kernelSize": [3, 3], "padding": [1, 1], "stride": [1, 1]} | [[-2, 2], [-2, 2], [-0.2, 0.2]] | S-float32-8M-对齐-3x3k-groups=128 | 97.45 / 6.64 |
| 3 | [[2, 256, 128, 128], [256, 5, 5], [256]] | ["bfloat16", "bfloat16", "bfloat16"] | {"dilation": [1, 1], "groups": 256, "kernelSize": [5, 5], "padding": [2, 2], "stride": [1, 1]} | [[-3, 3], [-3, 3], [-0.3, 0.3]] | M-bfloat16-33M-对齐-5x5k-groups=256 \| baseline_kernels: TransData×4 + MemSet×2 + Cast×1 + Conv2D×1 | 195.68 / 71.3 |
| 4 | [[8, 512, 64, 64], [512, 3, 3], [512]] | ["float16", "float16", "float16"] | {"dilation": [1, 1], "groups": 512, "kernelSize": [3, 3], "padding": [1, 1], "stride": [2, 2]} | [[-10, 10], [-10, 10], [-1, 1]] | M-float16-67M-对齐-stride=2-downsample | 158.85 / 17.48 |
| 5 | [[4, 1024, 32, 32], [1024, 3, 3], [1024]] | ["float32", "float32", "float32"] | {"dilation": [2, 2], "groups": 1024, "kernelSize": [3, 3], "padding": [2, 2], "stride": [1, 1]} | [[-100, 100], [-100, 100], [-10, 10]] | M-float32-134M-对齐-dilation=2 | 208.54 / 13.28 |
| 6 | [[2, 2048, 16, 16], [2048, 1, 1], [2048]] | ["bfloat16", "bfloat16", "bfloat16"] | {"dilation": [1, 1], "groups": 2048, "kernelSize": [1, 1], "padding": [0, 0], "stride": [1, 1]} | [[-1000, 1000], [-1000, 1000], [-100, 100]] | S-bfloat16-1G-对齐-1x1k-valid | 120.66 / 1.1 |
| 7 | [[3, 63, 31, 31], [63, 3, 3], [63]] | ["float16", "float16", "float16"] | {"dilation": [1, 1], "groups": 63, "kernelSize": [3, 3], "padding": [1, 1], "stride": [1, 1]} | [[-0.1, 0.1], [-0.1, 0.1], [-0.01, 0.01]] | S-float16-200K-质数非对齐-微小值域 | 48.57 / 1.0 |
| 8 | [[2, 127, 61, 61], [127, 3, 3], [127]] | ["float32", "float32", "float32"] | {"dilation": [1, 1], "groups": 127, "kernelSize": [3, 3], "padding": [1, 1], "stride": [1, 1]} | [[-1, 2], [-1, 2], [-0.1, 0.2]] | S-float32-2M-质数非对齐-非对称 | 80.11 / 2.99 |
| 9 | [[3, 47, 23, 23], [47, 5, 5], [47]] | ["bfloat16", "bfloat16", "bfloat16"] | {"dilation": [1, 1], "groups": 47, "kernelSize": [5, 5], "padding": [2, 2], "stride": [2, 2]} | [[-5, 10], [-5, 10], [-0.5, 0.5]] | S-bfloat16-50K-质数非对齐-stride=2 | 51.08 / 1.0 |
| 10 | [[5, 97, 43, 43], [97, 3, 3], [97]] | ["float16", "float16", "float16"] | {"dilation": [2, 2], "groups": 97, "kernelSize": [3, 3], "padding": [1, 1], "stride": [1, 1]} | [[-50, 100], [-50, 100], [-5, 5]] | S-float16-2M-质数非对齐-dilation=2 | 83.64 / 1.29 |
| 11 | [[2, 65, 33, 33], [65, 3, 3], [65]] | ["float16", "float16", "float16"] | {"dilation": [1, 1], "groups": 65, "kernelSize": [3, 3], "padding": [1, 1], "stride": [1, 1]} | [[-65504, 65504], [-65504, 65504], [-100, 100]] | S-float16-500K-非对齐-float16边界值 | 51.05 / 1.0 |
| 12 | [[3, 7, 13, 13], [7, 3, 3], [7]] | ["float32", "float32", "float32"] | {"dilation": [1, 1], "groups": 7, "kernelSize": [3, 3], "padding": [1, 1], "stride": [1, 1]} | [[-88, 88], [-88, 88], [-10, 10]] | S-float32-10K-质数非对齐-float32边界值 | 32.64 / 1.0 |
| 13 | [[2, 63, 31, 31], [63, 3, 3], [63]] | ["float32", "float32", "float32"] | {"dilation": [1, 1], "groups": 63, "kernelSize": [3, 3], "padding": [1, 1], "stride": [1, 1]} | [[-Infinity, Infinity], [-Infinity, Infinity], [-Infinity, Infinity]] | S-float32-200K-非对齐-inf特殊值 | 51.76 / 1.0 |
| 14 | [[2, 11, 13, 17], [11, 3, 3], [11]] | ["float16", "float16", "float16"] | {"dilation": [1, 1], "groups": 11, "kernelSize": [3, 3], "padding": [1, 1], "stride": [1, 1]} | [[NaN, NaN], [NaN, NaN], [NaN, NaN]] | S-float16-5K-质数非对齐-nan特殊值 | 37.71 / 1.0 |
| 15 | [[4, 63, 31, 31], [63, 3, 3], [63]] | ["bfloat16", "bfloat16", "bfloat16"] | {"dilation": [1, 1], "groups": 63, "kernelSize": [3, 3], "padding": [1, 1], "stride": [1, 1]} | [[0, 0], [0, 0], [0, 0]] | S-bfloat16-400K-非对齐-零值 | 54.0 / 1.0 |
| 16 | [[2, 64, 31, 31], [64, 3, 3], [64]] | ["float16", "float16", "float16"] | {"dilation": [1, 1], "groups": 64, "kernelSize": [3, 3], "padding": [1, 1], "stride": [1, 1]} | [[-0.5, 0.5], [-0.5, 0.5], [-0.05, 0.05]] | S-float16-200K-混合非对齐-微小值域 | 48.56 / 1.0 |
| 17 | [[3, 127, 63, 63], [127, 5, 5], [127]] | ["float32", "float32", "float32"] | {"dilation": [1, 1], "groups": 127, "kernelSize": [5, 5], "padding": [2, 2], "stride": [2, 2]} | [[-1, 3], [-1, 3], [-0.1, 0.3]] | S-float32-2M-非对齐-stride=2-5x5k | 113.61 / 3.32 |
| 18 | [[2, 255, 127, 127], [255, 3, 3], [255]] | ["bfloat16", "bfloat16", "bfloat16"] | {"dilation": [3, 3], "groups": 255, "kernelSize": [3, 3], "padding": [1, 1], "stride": [1, 1]} | [[-1000, 1000], [-1000, 1000], [-100, 100]] | M-bfloat16-16M-非对齐-dilation=3-大值域 | 138.15 / 24.43 |
| 19 | [[4, 31, 31, 31], [31, 3, 3], [31]] | ["float16", "float16", "float16"] | {"dilation": [1, 1], "groups": 31, "kernelSize": [3, 3], "padding": [1, 1], "stride": [1, 1]} | [[-0.2, 0.2], [-0.2, 0.2], [-0.02, 0.02]] | S-float16-100K-质数非对齐-微小值域 | 40.81 / 1.0 |
| 20 | [[2, 127, 127, 127], [127, 3, 3], [127]] | ["float32", "float32", "float32"] | {"dilation": [2, 2], "groups": 127, "kernelSize": [3, 3], "padding": [1, 1], "stride": [1, 1]} | [[-3, 6], [-3, 6], [-0.3, 0.6]] | M-float32-4M-质数非对齐-dilation=2-非对称中值域 | 131.75 / 12.57 |

### `level3/dequant_swiglu_quant` - DequantSwigluQuant

| 项 | 内容 |
|---|---|
| difficulty/category | L3 / FusedComposite |
| schema | `dequant_swiglu_quant(Tensor x, Tensor? weight_scale=None, Tensor? activation_scale=None, Tensor? quant_scale=None, bool activate_left=False) -> (Tensor y, Tensor scale)` |
| shape_support | x: [TokensNum, 2H]; 输出 y: [TokensNum, H], scale: [TokensNum] |
| inputs | x: int32/bfloat16/float16 (主输入张量；尾轴必须为偶数)<br>weight_scale: float32 (权重量化的反量化系数；当 x=int32 时必须非 None，当 x=bfloat16/float16 时必须 None)<br>activation_scale: float32 (per-token 激活量化的反量化系数；当 x=int32 时必须非 None，当 x=bfloat16/float16 时必须 None)<br>quant_scale: float32 (smooth quant 系数，量化前对 swiglu_out 逐元素乘) |
| attrs | activate_left: bool (required=False; default=False; False: SwiGLU = SiLU(B) * A，B 为 split 后的右半边<br>True : SwiGLU = SiLU(A) * B，A 为 split 后的左半边<br>) |
| outputs | y: int8 (量化后的输出张量)<br>scale: float32 (per-token 量化 scale；动态量化模式下为实测值) |
| golden functions | dequant_swiglu_quant(x, weight_scale, activation_scale, quant_scale, activate_left) |
| attr value coverage | activate_left: false×13, true×7 |

| case_id | input_shape | dtype | attrs | value_range | note | baseline_us / t_hw_us |
|---:|---|---|---|---|---|---|
| 1 | [[512, 2048]] | ["float16"] | {"activate_left": true} | [[-1.0, 1.0]] | S-float16-256K-对齐-dynamic-activate_left-小M \| baseline_kernels: DequantSwigluQuant×1 | 13.5 / 1.4 |
| 2 | [[1024, 4096]] | ["float16"] | {"activate_left": false} | [[-1.0, 1.0]] | M-float16-2M-对齐-dynamic-FFN-base \| baseline_kernels: DequantSwigluQuant×1 | 25.32 / 5.59 |
| 3 | [[2048, 8192], null, null, [1, 4096]] | ["float16", null, null, "float32"] | {"activate_left": true} | [[-1.0, 1.0], [-1.0, 1.0]] | L-float16-16M-对齐-dynamic-activate_left-quant_scale \| baseline_kernels: DequantSwigluQuant×1 | 73.04 / 23.77 |
| 4 | [[4096, 4096], null, null, [1, 2048]] | ["bfloat16", null, null, "float32"] | {"activate_left": false} | [[-1.0, 1.0], [-1.0, 1.0]] | L-bfloat16-16M-对齐-dynamic-quant_scale \| baseline_kernels: DequantSwigluQuant×1 | 76.94 / 23.77 |
| 5 | [[127, 1024]] | ["bfloat16"] | {"activate_left": false} | [[-1.0, 1.0]] | S-bfloat16-128K-质数非对齐-dynamic-小M \| baseline_kernels: DequantSwigluQuant×1 | 7.82 / 1.0 |
| 6 | [[8192, 1024], null, null, [1, 512]] | ["float16", null, null, "float32"] | {"activate_left": false} | [[-1.0, 1.0], [-1.0, 1.0]] | L-float16-8M-对齐-dynamic-quant_scale-大M-小H \| baseline_kernels: DequantSwigluQuant×1 | 57.96 / 11.89 |
| 7 | [[1023, 4098]] | ["bfloat16"] | {"activate_left": true} | [[-1.0, 1.0]] | M-bfloat16-4M-非对齐-dynamic-activate_left \| baseline_kernels: DequantSwigluQuant×1 | 27.9 / 5.59 |
| 8 | [[255, 8194]] | ["bfloat16"] | {"activate_left": false} | [[-1.0, 1.0]] | M-bfloat16-2M-非对齐-大H \| baseline_kernels: DequantSwigluQuant×1 | 19.02 / 2.79 |
| 9 | [[512, 2048], [1, 2048], [512]] | ["int32", "float32", "float32"] | {"activate_left": true} | [[-128, 127], [-0.1, 0.1], [-0.5, 0.5]] | S-int32-256K-对齐-dynamic-activate_left-小M-W8A8 \| baseline_kernels: DequantSwigluQuant×1 | 15.68 / 2.19 |
| 10 | [[1024, 4096], [1, 4096], [1024]] | ["int32", "float32", "float32"] | {"activate_left": false} | [[-128, 127], [-0.1, 0.1], [-0.5, 0.5]] | M-int32-2M-对齐-dynamic-W8A8-base \| baseline_kernels: DequantSwigluQuant×1 | 45.44 / 8.75 |
| 11 | [[2048, 8192], [1, 8192], [2048], [1, 4096]] | ["int32", "float32", "float32", "float32"] | {"activate_left": true} | [[-128, 127], [-0.1, 0.1], [-0.5, 0.5], [-1.0, 1.0]] | L-int32-16M-对齐-dynamic-activate_left-quant_scale-W8A8 \| baseline_kernels: DequantSwigluQuant×1 | 102.18 / 34.98 |
| 12 | [[4096, 4096], [1, 4096], [4096], [1, 2048]] | ["int32", "float32", "float32", "float32"] | {"activate_left": false} | [[-128, 127], [-0.1, 0.1], [-0.5, 0.5], [-1.0, 1.0]] | L-int32-16M-对齐-dynamic-quant_scale-W8A8 \| baseline_kernels: DequantSwigluQuant×1 | 135.48 / 34.97 |
| 13 | [[127, 1024], [1, 1024], [127]] | ["int32", "float32", "float32"] | {"activate_left": false} | [[-128, 127], [-0.1, 0.1], [-0.5, 0.5]] | S-int32-128K-质数非对齐-dynamic-小M-W8A8 \| baseline_kernels: DequantSwigluQuant×1 | 8.92 / 1.0 |
| 14 | [[8192, 1024], [1, 1024], [8192], [1, 512]] | ["int32", "float32", "float32", "float32"] | {"activate_left": false} | [[-128, 127], [-0.1, 0.1], [-0.5, 0.5], [-1.0, 1.0]] | L-int32-8M-对齐-dynamic-quant_scale-大M-小H-W8A8 \| baseline_kernels: DequantSwigluQuant×1 | 95.9 / 17.5 |
| 15 | [[1023, 4098], [1, 4098], [1023]] | ["int32", "float32", "float32"] | {"activate_left": true} | [[-128, 127], [-0.1, 0.1], [-0.5, 0.5]] | M-int32-4M-非对齐-dynamic-activate_left-W8A8 \| baseline_kernels: DequantSwigluQuant×1 | 48.18 / 8.74 |
| 16 | [[255, 8194], [1, 8194], [255], [1, 4097]] | ["int32", "float32", "float32", "float32"] | {"activate_left": false} | [[-128, 127], [-0.1, 0.1], [-0.5, 0.5], [-1.0, 1.0]] | M-int32-2M-非对齐-大H-quant_scale-W8A8 \| baseline_kernels: DequantSwigluQuant×1 | 31.16 / 4.38 |
| 17 | [[10007, 64], [1, 64], [10007]] | ["int32", "float32", "float32"] | {"activate_left": false} | [[-128, 127], [-0.1, 0.1], [-0.5, 0.5]] | M-int32-640K-质数非对齐-dynamic-小H-W8A8 \| baseline_kernels: DequantSwigluQuant×1 | 81.82 / 1.36 |
| 18 | [[32768, 256], [1, 256], [32768]] | ["int32", "float32", "float32"] | {"activate_left": false} | [[-128, 127], [-0.1, 0.1], [-0.5, 0.5]] | L-int32-8M-对齐-dynamic-大M-小H-W8A8 \| baseline_kernels: DequantSwigluQuant×1 | 278.85 / 17.55 |
| 19 | [[4001, 2048], [1, 2048], [4001], [1, 1024]] | ["int32", "float32", "float32", "float32"] | {"activate_left": true} | [[-128, 127], [-0.1, 0.1], [-0.5, 0.5], [-1.0, 1.0]] | M-int32-8M-质数非对齐-dynamic-activate_left-quant_scale-W8A8 \| baseline_kernels: DequantSwigluQuant×1 | 63.3 / 17.09 |
| 20 | [[16384, 512], [1, 512], [16384]] | ["int32", "float32", "float32"] | {"activate_left": false} | [[-128, 127], [-0.1, 0.1], [-0.5, 0.5]] | L-int32-8M-对齐-dynamic-大M-W8A8 \| baseline_kernels: DequantSwigluQuant×1 | 155.16 / 17.51 |

### `level3/dilation_2d` - Dilation2D

| 项 | 内容 |
|---|---|
| difficulty/category | L3 / Contraction |
| schema | `dilation_2d(Tensor x, Tensor filter, int[] strides, int[] rates, str padding_mode, int[] pads, bool ceil_mode, str data_format) -> Tensor y` |
| shape_support | 输入shape: [batch, height, width, depth]，输出shape根据padding和stride决定 |
| inputs | x: float16 (输入图像)<br>filter: float16 (结构元素/卷积核) |
| attrs | strides: listInt (required=True; 滑动窗口的步长 [1, stride_h, stride_w, 1]，首尾固定为1)<br>rates: listInt (required=True; 膨胀率 [1, rate_h, rate_w, 1]，首尾固定为1，用于空洞膨胀)<br>padding_mode: string (required=False; default=SAME; 填充模式：'SAME' 或 'VALID')<br>pads: listInt (required=False; default=[0, 0, 0, 0]; 填充值 [pad_top, pad_bottom, pad_left, pad_right])<br>ceil_mode: bool (required=False; default=False; 是否向上取整计算输出尺寸)<br>data_format: string (required=False; default=NHWC; 数据格式，如 'NHWC') |
| outputs | y: float16 (膨胀后的图像) |
| golden functions | dilation_2d(x, filter, strides, rates, padding_mode, pads, ceil_mode, data_format) |
| attr value coverage | ceil_mode: false×18, true×2<br>data_format: "NHWC"×20<br>padding_mode: "SAME"×17, "VALID"×3<br>pads: [0, 0, 0, 0]×20<br>rates: [1, 1, 1, 1]×10, [1, 2, 2, 1]×5, [1, 3, 3, 1]×3, [1, 4, 4, 1]×2<br>strides: [1, 1, 1, 1]×15, [1, 2, 2, 1]×5 |

| case_id | input_shape | dtype | attrs | value_range | note | baseline_us / t_hw_us |
|---:|---|---|---|---|---|---|
| 1 | [[2, 64, 64, 64], [3, 3, 64]] | ["float16", "float16"] | {"ceil_mode": false, "data_format": "NHWC", "padding_mode": "SAME", "pads": [0, 0, 0, 0], "rates": [1, 1, 1, 1], "strides": [1, 1, 1, 1]} | [[-1, 1], [-0.1, 0.1]] | S-float16-512K-对齐-3x3-stride=1-dilation=1-SAME | None / 1.0 |
| 2 | [[4, 128, 128, 128], [5, 5, 128]] | ["float16", "float16"] | {"ceil_mode": false, "data_format": "NHWC", "padding_mode": "SAME", "pads": [0, 0, 0, 0], "rates": [1, 1, 1, 1], "strides": [1, 1, 1, 1]} | [[-2, 2], [-0.2, 0.2]] | M-float16-8M-对齐-5x5-stride=1-dilation=1-SAME | None / 34.25 |
| 3 | [[2, 256, 256, 256], [3, 3, 256]] | ["float16", "float16"] | {"ceil_mode": false, "data_format": "NHWC", "padding_mode": "SAME", "pads": [0, 0, 0, 0], "rates": [1, 2, 2, 1], "strides": [1, 2, 2, 1]} | [[-3, 3], [-0.3, 0.3]] | M-float16-33M-对齐-stride=2-dilation=2 | None / 34.95 |
| 4 | [[4, 509, 127, 131], [3, 3, 131]] | ["float16", "float16"] | {"ceil_mode": false, "data_format": "NHWC", "padding_mode": "VALID", "pads": [0, 0, 0, 0], "rates": [1, 3, 3, 1], "strides": [1, 1, 1, 1]} | [[-10, 10], [-1, 1]] | M-float16-33M-非对齐-dilation=3-VALID | None / 45.18 |
| 5 | [[7, 67, 251, 257], [3, 3, 257]] | ["float16", "float16"] | {"ceil_mode": true, "data_format": "NHWC", "padding_mode": "SAME", "pads": [0, 0, 0, 0], "rates": [1, 1, 1, 1], "strides": [1, 2, 2, 1]} | [[-100, 100], [-10, 10]] | M-float16-30M-非对齐-stride=2-ceil_mode=true | None / 31.52 |
| 6 | [[2, 128, 512, 512], [3, 3, 512]] | ["float16", "float16"] | {"ceil_mode": false, "data_format": "NHWC", "padding_mode": "SAME", "pads": [0, 0, 0, 0], "rates": [1, 4, 4, 1], "strides": [1, 1, 1, 1]} | [[-1000, 1000], [-100, 100]] | L-float16-268M-对齐-dilation=4-大值域 | None / 95.07 |
| 7 | [[3, 63, 63, 63], [3, 3, 63]] | ["float16", "float16"] | {"ceil_mode": false, "data_format": "NHWC", "padding_mode": "SAME", "pads": [0, 0, 0, 0], "rates": [1, 1, 1, 1], "strides": [1, 1, 1, 1]} | [[-0.1, 0.1], [-0.01, 0.01]] | S-float16-700K-非对齐-stride=1-dilation=1-微小值域 | None / 1.06 |
| 8 | [[2, 63, 61, 63], [3, 3, 63]] | ["float16", "float16"] | {"ceil_mode": false, "data_format": "NHWC", "padding_mode": "SAME", "pads": [0, 0, 0, 0], "rates": [1, 2, 2, 1], "strides": [1, 1, 1, 1]} | [[-1, 2], [-0.1, 0.2]] | S-float16-400K-质数非对齐-dilation=2-非对称 | None / 1.0 |
| 9 | [[3, 47, 23, 23], [3, 3, 23]] | ["float16", "float16"] | {"ceil_mode": false, "data_format": "NHWC", "padding_mode": "VALID", "pads": [0, 0, 0, 0], "rates": [1, 1, 1, 1], "strides": [1, 2, 2, 1]} | [[-5, 10], [-0.5, 1]] | S-float16-50K-质数非对齐-stride=2-VALID-非对称 | None / 1.0 |
| 10 | [[5, 97, 43, 43], [3, 3, 43]] | ["float16", "float16"] | {"ceil_mode": false, "data_format": "NHWC", "padding_mode": "SAME", "pads": [0, 0, 0, 0], "rates": [1, 3, 3, 1], "strides": [1, 1, 1, 1]} | [[-50, 100], [-5, 10]] | S-float16-4M-质数非对齐-dilation=3 | None / 1.27 |
| 11 | [[2, 65, 63, 63], [3, 3, 63]] | ["float16", "float16"] | {"ceil_mode": false, "data_format": "NHWC", "padding_mode": "SAME", "pads": [0, 0, 0, 0], "rates": [1, 1, 1, 1], "strides": [1, 1, 1, 1]} | [[-65504, 65504], [-100, 100]] | S-float16-500K-非对齐-float16边界值 | None / 1.0 |
| 12 | [[3, 47, 31, 97], [3, 3, 97]] | ["float16", "float16"] | {"ceil_mode": false, "data_format": "NHWC", "padding_mode": "SAME", "pads": [0, 0, 0, 0], "rates": [1, 2, 2, 1], "strides": [1, 1, 1, 1]} | [[-88, 88], [-8, 8]] | S-float16-300K-质数非对齐-float32边界值 | None / 1.0 |
| 13 | [[2, 63, 63, 63], [3, 3, 63]] | ["float16", "float16"] | {"ceil_mode": false, "data_format": "NHWC", "padding_mode": "SAME", "pads": [0, 0, 0, 0], "rates": [1, 1, 1, 1], "strides": [1, 1, 1, 1]} | [[-Infinity, Infinity], [-Infinity, Infinity]] | S-float16-500K-非对齐-inf特殊值 | None / 1.0 |
| 14 | [[2, 11, 13, 17], [3, 3, 17]] | ["float16", "float16"] | {"ceil_mode": false, "data_format": "NHWC", "padding_mode": "SAME", "pads": [0, 0, 0, 0], "rates": [1, 1, 1, 1], "strides": [1, 1, 1, 1]} | [[NaN, NaN], [NaN, NaN]] | S-float16-5K-质数非对齐-nan特殊值 | None / 1.0 |
| 15 | [[4, 63, 31, 31], [3, 3, 31]] | ["float16", "float16"] | {"ceil_mode": false, "data_format": "NHWC", "padding_mode": "SAME", "pads": [0, 0, 0, 0], "rates": [1, 1, 1, 1], "strides": [1, 1, 1, 1]} | [[0, 0], [0, 0]] | S-float16-200K-非对齐-零值 | None / 1.0 |
| 16 | [[2, 64, 63, 63], [3, 3, 63]] | ["float16", "float16"] | {"ceil_mode": false, "data_format": "NHWC", "padding_mode": "SAME", "pads": [0, 0, 0, 0], "rates": [1, 2, 2, 1], "strides": [1, 2, 2, 1]} | [[-0.5, 0.5], [-0.05, 0.05]] | S-float16-500K-混合非对齐-stride=2-dilation=2-微小值域 | None / 1.0 |
| 17 | [[3, 127, 63, 63], [3, 3, 63]] | ["float16", "float16"] | {"ceil_mode": false, "data_format": "NHWC", "padding_mode": "VALID", "pads": [0, 0, 0, 0], "rates": [1, 4, 4, 1], "strides": [1, 1, 1, 1]} | [[-1, 3], [-0.1, 0.3]] | S-float16-2M-非对齐-dilation=4-VALID-非对称 | None / 1.75 |
| 18 | [[2, 255, 127, 127], [3, 3, 127]] | ["float16", "float16"] | {"ceil_mode": true, "data_format": "NHWC", "padding_mode": "SAME", "pads": [0, 0, 0, 0], "rates": [1, 1, 1, 1], "strides": [1, 2, 2, 1]} | [[-1000, 1000], [-100, 100]] | M-float16-8M-非对齐-stride=2-ceil_mode-大值域 | None / 8.57 |
| 19 | [[4, 31, 31, 31], [3, 3, 31]] | ["float16", "float16"] | {"ceil_mode": false, "data_format": "NHWC", "padding_mode": "SAME", "pads": [0, 0, 0, 0], "rates": [1, 3, 3, 1], "strides": [1, 1, 1, 1]} | [[-0.2, 0.2], [-0.02, 0.02]] | S-float16-100K-质数非对齐-dilation=3-微小值域 | None / 1.0 |
| 20 | [[2, 127, 127, 127], [3, 3, 127]] | ["float16", "float16"] | {"ceil_mode": false, "data_format": "NHWC", "padding_mode": "SAME", "pads": [0, 0, 0, 0], "rates": [1, 2, 2, 1], "strides": [1, 1, 1, 1]} | [[-3, 6], [-0.3, 0.6]] | S-float16-4M-质数非对齐-dilation=2-非对称中值域 | None / 5.8 |

### `level3/engram_gate_fusion` - EngramGateFusion

| 项 | 内容 |
|---|---|
| difficulty/category | L3 / VVFusion |
| schema | `engram_gate_fusion(Tensor keys, Tensor hidden_states, Tensor value, Tensor norm1_weight, Tensor norm2_weight, Tensor conv_norm_weight, Tensor conv_weight, Tensor? conv_state=None, int hc_mult=4, int hidden_size=1024, int kernel_size=4, int dilation=3, float norm_eps=1e-5) -> (Tensor output, Tensor conv_state_out)` |
| shape_support | keys/hidden_states: [B, L, HC, D]，value: [B, L, D]，norm*_weight: [HC, D]，conv_weight: [HC*D, 1, K]，conv_state (可选): [B, HC*D, (K-1)*dil] |
| inputs | keys: bfloat16 (key_proj 输出，shape [B, L, HC, D])<br>hidden_states: bfloat16 (Transformer 隐层 (query)，shape [B, L, HC, D])<br>value: bfloat16 (value_proj 输出，shape [B, L, D])<br>norm1_weight: float32 (key-RMSNorm 的 γ 权重，shape [HC, D])<br>norm2_weight: float32 (query-RMSNorm 的 γ 权重，shape [HC, D])<br>conv_norm_weight: float32 (ShortConv 内 RMSNorm 的 γ 权重，shape [HC, D])<br>conv_weight: float32 (深度可分离 Conv1d 权重（无 bias），shape [HC*D, 1, K])<br>conv_state: bfloat16 (Decode 阶段的 ShortConv 历史缓存，shape [B, HC*D, (K-1)*dil]；Prefill 可为 None) |
| attrs | hc_mult: int (required=False; default=4; hyper-connection 通道数 HC，须等于 keys.shape[2])<br>hidden_size: int (required=False; default=1024; 每通道隐层维度 D，须等于 keys.shape[3])<br>kernel_size: int (required=False; default=4; ShortConv 卷积核大小 K)<br>dilation: int (required=False; default=3; ShortConv 扩张率（max_ngram_size）)<br>norm_eps: float (required=False; default=1e-05; 所有 RMSNorm 的 epsilon) |
| outputs | output: bfloat16 (融合后的 Engram 输出，shape [B, L, HC, D])<br>conv_state_out: bfloat16 (更新后的 ShortConv 缓存，shape [B, HC*D, (K-1)*dil]) |
| golden functions | engram_gate_fusion(keys, hidden_states, value, norm1_weight, norm2_weight, conv_norm_weight, conv_weight, conv_state, hc_mult, hidden_size, kernel_size, dilation, norm_eps) |
| attr value coverage | dilation: 3×19, 1×1<br>hc_mult: 4×18, 8×1, 2×1<br>hidden_size: 1024×17, 512×1, 769×1, 256×1<br>kernel_size: 4×19, 8×1<br>norm_eps: 1e-05×20 |

| case_id | input_shape | dtype | attrs | value_range | note | baseline_us / t_hw_us |
|---:|---|---|---|---|---|---|
| 1 | [[1, 13, 4, 1024], [1, 13, 4, 1024], [1, 13, 1024], [4, 1024], [4, 1024], [4, 1024], [4096, 1, 4], null] | ["bfloat16", "bfloat16", "bfloat16", "float32", "float32", "float32", "float32", null] | {"dilation": 3, "hc_mult": 4, "hidden_size": 1024, "kernel_size": 4, "norm_eps": 1e-05} | [[-0.1, 0.1], [-0.1, 0.1], [-0.1, 0.1], [-0.1, 0.1], [-0.1, 0.1], [-0.1, 0.1], [-0.1, 0.1], null] | demo_shape-B1L13HC4D1024K4dil3-原始 demo 配置 (B=1,L=13,HC=4,D=1024) | None / 1.0 |
| 2 | [[1, 1, 4, 1024], [1, 1, 4, 1024], [1, 1, 1024], [4, 1024], [4, 1024], [4, 1024], [4096, 1, 4], [1, 4096, 9]] | ["bfloat16", "bfloat16", "bfloat16", "float32", "float32", "float32", "float32", "bfloat16"] | {"dilation": 3, "hc_mult": 4, "hidden_size": 1024, "kernel_size": 4, "norm_eps": 1e-05} | [[-0.1, 0.1], [-0.1, 0.1], [-0.1, 0.1], [-0.1, 0.1], [-0.1, 0.1], [-0.1, 0.1], [-0.1, 0.1], [-0.1, 0.1]] | single_token_decode-B1L1HC4D1024K4dil3-decode-Decode 单步推理 (L=1, 需 conv_state) | None / 1.0 |
| 3 | [[1, 16, 4, 1024], [1, 16, 4, 1024], [1, 16, 1024], [4, 1024], [4, 1024], [4, 1024], [4096, 1, 4], null] | ["bfloat16", "bfloat16", "bfloat16", "float32", "float32", "float32", "float32", null] | {"dilation": 3, "hc_mult": 4, "hidden_size": 1024, "kernel_size": 4, "norm_eps": 1e-05} | [[-0.1, 0.1], [-0.1, 0.1], [-0.1, 0.1], [-0.1, 0.1], [-0.1, 0.1], [-0.1, 0.1], [-0.1, 0.1], null] | short_seq-B1L16HC4D1024K4dil3-短序列 (L=16) | None / 1.0 |
| 4 | [[1, 128, 4, 1024], [1, 128, 4, 1024], [1, 128, 1024], [4, 1024], [4, 1024], [4, 1024], [4096, 1, 4], null] | ["bfloat16", "bfloat16", "bfloat16", "float32", "float32", "float32", "float32", null] | {"dilation": 3, "hc_mult": 4, "hidden_size": 1024, "kernel_size": 4, "norm_eps": 1e-05} | [[-0.1, 0.1], [-0.1, 0.1], [-0.1, 0.1], [-0.1, 0.1], [-0.1, 0.1], [-0.1, 0.1], [-0.1, 0.1], null] | medium_seq_single-B1L128HC4D1024K4dil3-中等序列单 batch (L=128) | None / 1.2885 |
| 5 | [[4, 128, 4, 1024], [4, 128, 4, 1024], [4, 128, 1024], [4, 1024], [4, 1024], [4, 1024], [4096, 1, 4], null] | ["bfloat16", "bfloat16", "bfloat16", "float32", "float32", "float32", "float32", null] | {"dilation": 3, "hc_mult": 4, "hidden_size": 1024, "kernel_size": 4, "norm_eps": 1e-05} | [[-0.1, 0.1], [-0.1, 0.1], [-0.1, 0.1], [-0.1, 0.1], [-0.1, 0.1], [-0.1, 0.1], [-0.1, 0.1], null] | medium_seq_batch-B4L128HC4D1024K4dil3-中等序列批量 (B=4,L=128) | None / 4.9749 |
| 6 | [[4, 512, 4, 1024], [4, 512, 4, 1024], [4, 512, 1024], [4, 1024], [4, 1024], [4, 1024], [4096, 1, 4], null] | ["bfloat16", "bfloat16", "bfloat16", "float32", "float32", "float32", "float32", null] | {"dilation": 3, "hc_mult": 4, "hidden_size": 1024, "kernel_size": 4, "norm_eps": 1e-05} | [[-0.1, 0.1], [-0.1, 0.1], [-0.1, 0.1], [-0.1, 0.1], [-0.1, 0.1], [-0.1, 0.1], [-0.1, 0.1], null] | prefill_medium-B4L512HC4D1024K4dil3-Prefill 中等长度 (B=4,L=512) | None / 19.7205 |
| 7 | [[1, 2048, 4, 1024], [1, 2048, 4, 1024], [1, 2048, 1024], [4, 1024], [4, 1024], [4, 1024], [4096, 1, 4], null] | ["bfloat16", "bfloat16", "bfloat16", "float32", "float32", "float32", "float32", null] | {"dilation": 3, "hc_mult": 4, "hidden_size": 1024, "kernel_size": 4, "norm_eps": 1e-05} | [[-0.1, 0.1], [-0.1, 0.1], [-0.1, 0.1], [-0.1, 0.1], [-0.1, 0.1], [-0.1, 0.1], [-0.1, 0.1], null] | long_ctx-B1L2048HC4D1024K4dil3-长上下文 (L=2048) | None / 19.7205 |
| 8 | [[8, 256, 4, 1024], [8, 256, 4, 1024], [8, 256, 1024], [4, 1024], [4, 1024], [4, 1024], [4096, 1, 4], null] | ["bfloat16", "bfloat16", "bfloat16", "float32", "float32", "float32", "float32", null] | {"dilation": 3, "hc_mult": 4, "hidden_size": 1024, "kernel_size": 4, "norm_eps": 1e-05} | [[-0.1, 0.1], [-0.1, 0.1], [-0.1, 0.1], [-0.1, 0.1], [-0.1, 0.1], [-0.1, 0.1], [-0.1, 0.1], null] | large_batch-B8L256HC4D1024K4dil3-大批量推理 (B=8,L=256) | None / 19.7205 |
| 9 | [[2, 77, 4, 1024], [2, 77, 4, 1024], [2, 77, 1024], [4, 1024], [4, 1024], [4, 1024], [4096, 1, 4], null] | ["bfloat16", "bfloat16", "bfloat16", "float32", "float32", "float32", "float32", null] | {"dilation": 3, "hc_mult": 4, "hidden_size": 1024, "kernel_size": 4, "norm_eps": 1e-05} | [[-0.1, 0.1], [-0.1, 0.1], [-0.1, 0.1], [-0.1, 0.1], [-0.1, 0.1], [-0.1, 0.1], [-0.1, 0.1], null] | non_aligned_len-B2L77HC4D1024K4dil3-非对齐序列长度 (L=77 质数) | None / 1.5381 |
| 10 | [[1, 64, 4, 512], [1, 64, 4, 512], [1, 64, 512], [4, 512], [4, 512], [4, 512], [2048, 1, 4], null] | ["bfloat16", "bfloat16", "bfloat16", "float32", "float32", "float32", "float32", null] | {"dilation": 3, "hc_mult": 4, "hidden_size": 512, "kernel_size": 4, "norm_eps": 1e-05} | [[-0.1, 0.1], [-0.1, 0.1], [-0.1, 0.1], [-0.1, 0.1], [-0.1, 0.1], [-0.1, 0.1], [-0.1, 0.1], null] | small_hidden-B1L64HC4D512K4dil3-小 hidden size 变体 (D=512) | None / 1.0 |
| 11 | [[1, 8, 4, 1024], [1, 8, 4, 1024], [1, 8, 1024], [4, 1024], [4, 1024], [4, 1024], [4096, 1, 4], [1, 4096, 9]] | ["bfloat16", "bfloat16", "bfloat16", "float32", "float32", "float32", "float32", "bfloat16"] | {"dilation": 3, "hc_mult": 4, "hidden_size": 1024, "kernel_size": 4, "norm_eps": 1e-05} | [[-0.1, 0.1], [-0.1, 0.1], [-0.1, 0.1], [-0.1, 0.1], [-0.1, 0.1], [-0.1, 0.1], [-0.1, 0.1], [-0.1, 0.1]] | decode_state_prefill-B1L8HC4D1024K4dil3-decode-8-token chunk with state (Decode-after-Prefill 场景) | None / 1.0 |
| 12 | [[2, 64, 4, 1024], [2, 64, 4, 1024], [2, 64, 1024], [4, 1024], [4, 1024], [4, 1024], [4096, 1, 4], null] | ["bfloat16", "bfloat16", "bfloat16", "float32", "float32", "float32", "float32", null] | {"dilation": 3, "hc_mult": 4, "hidden_size": 1024, "kernel_size": 4, "norm_eps": 1e-05} | [[-0.1, 0.1], [-0.1, 0.1], [-0.1, 0.1], [-0.1, 0.1], [-0.1, 0.1], [-0.1, 0.1], [-0.1, 0.1], null] | alignment_aligned-B2L64HC4D1024K4dil3-标准对齐基线 (B=2,L=64,HC=4,D=1024) | None / 1.2885 |
| 13 | [[2, 127, 4, 769], [2, 127, 4, 769], [2, 127, 769], [4, 769], [4, 769], [4, 769], [3076, 1, 4], null] | ["bfloat16", "bfloat16", "bfloat16", "float32", "float32", "float32", "float32", null] | {"dilation": 3, "hc_mult": 4, "hidden_size": 769, "kernel_size": 4, "norm_eps": 1e-05} | [[-0.1, 0.1], [-0.1, 0.1], [-0.1, 0.1], [-0.1, 0.1], [-0.1, 0.1], [-0.1, 0.1], [-0.1, 0.1], null] | prime_seq_prime_D-B2L127HC4D769K4dil3-质数 L=127 + 质数 D=769 (kernel 边界) | None / 1.876 |
| 14 | [[1, 4, 4, 256], [1, 4, 4, 256], [1, 4, 256], [4, 256], [4, 256], [4, 256], [1024, 1, 4], null] | ["bfloat16", "bfloat16", "bfloat16", "float32", "float32", "float32", "float32", null] | {"dilation": 3, "hc_mult": 4, "hidden_size": 256, "kernel_size": 4, "norm_eps": 1e-05} | [[-0.1, 0.1], [-0.1, 0.1], [-0.1, 0.1], [-0.1, 0.1], [-0.1, 0.1], [-0.1, 0.1], [-0.1, 0.1], null] | tiny_smoke-B1L4HC4D256K4dil3-最小冒烟 (B=1,L=4,D=256) | None / 1.0 |
| 15 | [[1, 128, 8, 1024], [1, 128, 8, 1024], [1, 128, 1024], [8, 1024], [8, 1024], [8, 1024], [8192, 1, 4], null] | ["bfloat16", "bfloat16", "bfloat16", "float32", "float32", "float32", "float32", null] | {"dilation": 3, "hc_mult": 8, "hidden_size": 1024, "kernel_size": 4, "norm_eps": 1e-05} | [[-0.1, 0.1], [-0.1, 0.1], [-0.1, 0.1], [-0.1, 0.1], [-0.1, 0.1], [-0.1, 0.1], [-0.1, 0.1], null] | wide_HC-B1L128HC8D1024K4dil3-HC=8 hyper-connection 变体 | None / 2.4405 |
| 16 | [[1, 128, 2, 1024], [1, 128, 2, 1024], [1, 128, 1024], [2, 1024], [2, 1024], [2, 1024], [2048, 1, 4], null] | ["bfloat16", "bfloat16", "bfloat16", "float32", "float32", "float32", "float32", null] | {"dilation": 3, "hc_mult": 2, "hidden_size": 1024, "kernel_size": 4, "norm_eps": 1e-05} | [[-0.1, 0.1], [-0.1, 0.1], [-0.1, 0.1], [-0.1, 0.1], [-0.1, 0.1], [-0.1, 0.1], [-0.1, 0.1], null] | narrow_HC-B1L128HC2D1024K4dil3-HC=2 hyper-connection 变体 | None / 1.0 |
| 17 | [[1, 128, 4, 1024], [1, 128, 4, 1024], [1, 128, 1024], [4, 1024], [4, 1024], [4, 1024], [4096, 1, 8], null] | ["bfloat16", "bfloat16", "bfloat16", "float32", "float32", "float32", "float32", null] | {"dilation": 3, "hc_mult": 4, "hidden_size": 1024, "kernel_size": 8, "norm_eps": 1e-05} | [[-0.1, 0.1], [-0.1, 0.1], [-0.1, 0.1], [-0.1, 0.1], [-0.1, 0.1], [-0.1, 0.1], [-0.1, 0.1], null] | large_kernel-B1L128HC4D1024K8dil3-K=8 较大卷积核 | None / 1.3227 |
| 18 | [[1, 128, 4, 1024], [1, 128, 4, 1024], [1, 128, 1024], [4, 1024], [4, 1024], [4, 1024], [4096, 1, 4], null] | ["bfloat16", "bfloat16", "bfloat16", "float32", "float32", "float32", "float32", null] | {"dilation": 1, "hc_mult": 4, "hidden_size": 1024, "kernel_size": 4, "norm_eps": 1e-05} | [[-0.1, 0.1], [-0.1, 0.1], [-0.1, 0.1], [-0.1, 0.1], [-0.1, 0.1], [-0.1, 0.1], [-0.1, 0.1], null] | small_dilation-B1L128HC4D1024K4dil1-dilation=1 普通因果卷积 | None / 1.2885 |
| 19 | [[1, 64, 4, 1024], [1, 64, 4, 1024], [1, 64, 1024], [4, 1024], [4, 1024], [4, 1024], [4096, 1, 4], null] | ["bfloat16", "bfloat16", "bfloat16", "float32", "float32", "float32", "float32", null] | {"dilation": 3, "hc_mult": 4, "hidden_size": 1024, "kernel_size": 4, "norm_eps": 1e-05} | [[-0.1, 0.1], [-0.1, 0.1], [-0.1, 0.1], [-0.1, 0.1], [-0.1, 0.1], [-0.1, 0.1], [-0.1, 0.1], null] | boundary_bf16_values-B1L64HC4D1024K4dil3-bfloat16 大值域 (\|x\|<=100) | None / 1.0 |
| 20 | [[1, 64, 4, 1024], [1, 64, 4, 1024], [1, 64, 1024], [4, 1024], [4, 1024], [4, 1024], [4096, 1, 4], null] | ["bfloat16", "bfloat16", "bfloat16", "float32", "float32", "float32", "float32", null] | {"dilation": 3, "hc_mult": 4, "hidden_size": 1024, "kernel_size": 4, "norm_eps": 1e-05} | [[-0.01, 0.01], [-0.01, 0.01], [-0.01, 0.01], [-0.01, 0.01], [-0.01, 0.01], [-0.01, 0.01], [-0.01, 0.01], null] | tiny_values-B1L64HC4D1024K4dil3-微小值域，测试 RMSNorm + gate 数值稳定性 | None / 1.0 |

### `level3/grouped_matmul` - GroupedMatmul

| 项 | 内容 |
|---|---|
| difficulty/category | L3 / Contraction |
| schema | `grouped_matmul(Tensor x, Tensor weight, Tensor? bias, int[] group_list, int split_item=0, bool transpose_weight=False) -> Tensor[] y` |
| shape_support | x: [M, K], weight: [E, K, N] (transpose_weight=false) 或 [E, N, K] (transpose_weight=true), bias: [E, N]; 输出 y: [M, N] |
| inputs | x: float16/bfloat16/float32 (激活矩阵（GMM 左矩阵），所有组沿 M 轴合并为单 tensor)<br>weight: float16/bfloat16/float32 (专家权重（GMM 右矩阵），按 expert 维堆叠；transpose_weight=false 时为 [E, K, N]，true 时为 [E, N, K])<br>bias: float16/bfloat16/float32 (偏置（可选），按 expert 维堆叠) |
| attrs | group_list: List[int] (required=True; 每组 token 的累计行数（cumsum 语义），长度为 E，最后一个值等于 M；允许相邻值相等表示空组)<br>split_item: int (required=False; default=0; 输出切分模式，0/1=输出 List[Tensor] 长度 E（按 group_list 切回每组），2/3=输出单 tensor [M, N])<br>transpose_weight: bool (required=False; default=False; 是否转置权重，false 时 weight 为 [E, K, N]（直接 matmul），true 时为 [E, N, K]（需在最后两维 transpose 后 matmul）) |
| outputs | y: float16/bfloat16/float32 (输出 tensor list，split_item=0/1 时长度 E（每组 [m_i, N]），split_item=2/3 时长度 1（单 tensor [M, N]）) |
| golden functions | grouped_matmul(x, weight, bias, group_list, split_item, transpose_weight) |
| attr value coverage | group_list: [128, 256, 384, 512]×3, [32, 64, 96, 128]×1, [32, 64, 96, 128, 160, 192, 224, 256]×1, [256, 512, 768, 1024, 1280, 1536, 1792, 2048]×1, [253, 505, 757, 1009]×1, [22, 44, 44, 65, 86, 86, 107, 128]×1, [256]×1, [255, 511, 767, 1023]×1, ... (+10)<br>split_item: 0×13, 2×4, 3×3<br>transpose_weight: false×12, true×8 |

| case_id | input_shape | dtype | attrs | value_range | note | baseline_us / t_hw_us |
|---:|---|---|---|---|---|---|
| 1 | [[128, 256], [4, 256, 512], [4, 512]] | ["float16", "float16", "float16"] | {"group_list": [32, 64, 96, 128], "split_item": 0, "transpose_weight": false} | [[-1, 1], [-1, 1], [-0.1, 0.1]] | fp16-小规模均衡-E=4-M=128-K=256-N=512-带bias-split=0 \| baseline_kernels: GroupedMatmul×1 | 9.14 / 1.0 |
| 2 | [[256, 512], [8, 512, 1024]] | ["bfloat16", "bfloat16"] | {"group_list": [32, 64, 96, 128, 160, 192, 224, 256], "split_item": 0, "transpose_weight": false} | [[-2, 2], [-2, 2]] | bf16-8组均衡-M=256-K=512-N=1024-无bias-split=0 \| baseline_kernels: GroupedMatmul×1 | 14.5 / 4.5056 |
| 3 | [[2048, 1024], [8, 2048, 1024], [8, 2048]] | ["float16", "float16", "float16"] | {"group_list": [256, 512, 768, 1024, 1280, 1536, 1792, 2048], "split_item": 2, "transpose_weight": true} | [[-3, 3], [-3, 3], [-0.3, 0.3]] | fp16-大规模-E=8-M=2048-K=1024-N=2048-transpose_weight=true-split=2-单输出tensor \| baseline_kernels: GroupedMatmul×1 | 56.761 / 24.2654 |
| 4 | [[1009, 1024], [4, 1024, 1024], [4, 1024]] | ["float16", "float16", "float16"] | {"group_list": [253, 505, 757, 1009], "split_item": 0, "transpose_weight": false} | [[-1, 1], [-1, 1], [-0.1, 0.1]] | fp16-质数非对齐-M=1009(prime)-E=4-K=1024-N=1024-带bias \| baseline_kernels: GroupedMatmul×1 | 23.8 / 5.9775 |
| 5 | [[512, 1040], [4, 1040, 1024]] | ["bfloat16", "bfloat16"] | {"group_list": [128, 256, 384, 512], "split_item": 0, "transpose_weight": false} | [[-2, 2], [-2, 2]] | bf16-K=1040非2幂(16x65)-E=4-M=512-N=1024-无bias \| baseline_kernels: GroupedMatmul×1 | 22.68 / 4.992 |
| 6 | [[512, 1024], [4, 1056, 1024], [4, 1056]] | ["float16", "float16", "float16"] | {"group_list": [128, 256, 384, 512], "split_item": 3, "transpose_weight": true} | [[-0.5, 0.5], [-0.5, 0.5], [-0.05, 0.05]] | fp16-N=1056非2幂(32x33)-E=4-K=1024-tw=true-split=3-微小值域 \| baseline_kernels: GroupedMatmul×1 | 22.78 / 5.0561 |
| 7 | [[128, 512], [8, 512, 512], [8, 512]] | ["bfloat16", "bfloat16", "float32"] | {"group_list": [22, 44, 44, 65, 86, 86, 107, 128], "split_item": 0, "transpose_weight": false} | [[-2, 2], [-2, 2], [-0.2, 0.2]] | bf16-空组-E=8-M=128-含2个empty group(idx=2,5)-带bias \| baseline_kernels: GroupedMatmul×1 | 12.13 / 2.2571 |
| 8 | [[256, 256], [1, 256, 256], [1, 256]] | ["float32", "float32", "float32"] | {"group_list": [256], "split_item": 0, "transpose_weight": false} | [[-1, 1], [-1, 1], [-0.1, 0.1]] | fp32-单expert退化-E=1-M=256-K=256-N=256-纯GMM \| baseline_kernels: GroupedMatmul×1 | 11.76 / 1.0 |
| 9 | [[1023, 511], [4, 1023, 511], [4, 1023]] | ["float16", "float16", "float16"] | {"group_list": [255, 511, 767, 1023], "split_item": 2, "transpose_weight": true} | [[-1, 1], [-1, 1], [-0.1, 0.1]] | fp16-全质数非对齐-M=1023,K=511,N=1023-E=4-tw=true-split=2 \| baseline_kernels: GroupedMatmul×1 | 36.941 / 3.0213 |
| 10 | [[2047, 1023], [8, 1023, 2047]] | ["bfloat16", "bfloat16"] | {"group_list": [256, 512, 768, 1023, 1279, 1535, 1791, 2047], "split_item": 0, "transpose_weight": false} | [[-3, 3], [-3, 3]] | bf16-大尺寸全质数-M=2047,K=1023,N=2047-E=8-无bias \| baseline_kernels: GroupedMatmul×1 | 171.303 / 24.218 |
| 11 | [[512, 511], [4, 128, 511]] | ["float32", "float32"] | {"group_list": [128, 256, 384, 512], "split_item": 3, "transpose_weight": true} | [[-10, 10], [-10, 10]] | fp32-K=511质数-E=4-M=512-N=128-tw=true-split=3-无bias \| baseline_kernels: GroupedMatmul×1 | 29.061 / 1.0901 |
| 12 | [[64, 256], [2, 256, 512], [2, 512]] | ["float16", "float16", "float16"] | {"group_list": [32, 64], "split_item": 0, "transpose_weight": false} | [[-100, 100], [-100, 100], [-10, 10]] | fp16-小冒烟-E=2-M=64-K=256-N=512-中等值域-带bias \| baseline_kernels: GroupedMatmul×1 | 7.92 / 1.0 |
| 13 | [[4096, 1024], [8, 2048, 1024], [8, 2048]] | ["float16", "float16", "float16"] | {"group_list": [512, 1024, 1536, 2048, 2560, 3072, 3584, 4096], "split_item": 2, "transpose_weight": true} | [[-50, 50], [-50, 50], [-5, 5]] | fp16-大batch性能-E=8-M=4096-K=1024-N=2048-tw=true-split=2 \| baseline_kernels: GroupedMatmul×1 | 86.243 / 48.5307 |
| 14 | [[769, 127], [4, 127, 255], [4, 255]] | ["bfloat16", "bfloat16", "float32"] | {"group_list": [192, 385, 577, 769], "split_item": 0, "transpose_weight": false} | [[-5, 10], [-5, 10], [-1, 1]] | bf16-小尺寸全质数-M=769,K=127,N=255-E=4-非对称值域 \| baseline_kernels: GroupedMatmul×1 | 16.77 / 1.0 |
| 15 | [[1009, 1024], [8, 1024, 1024]] | ["float16", "float16"] | {"group_list": [307, 337, 367, 396, 425, 454, 483, 1009], "split_item": 3, "transpose_weight": true} | [[-0.1, 0.1], [-0.1, 0.1]] | fp16-不均衡分布+M质数-M=1009-E=8-K=1024-N=1024-tw=true-split=3-无bias \| baseline_kernels: GroupedMatmul×1 | 31.081 / 9.8144 |
| 16 | [[1031, 128], [4, 128, 128]] | ["float16", "float16"] | {"group_list": [258, 515, 772, 1031], "split_item": 0, "transpose_weight": false} | [[-65504, 65504], [-65504, 65504]] | fp16-边界值-M=1031(prime)-E=4-K=128-N=128-fp16-range-无bias \| baseline_kernels: GroupedMatmul×1 | 7.82 / 1.0 |
| 17 | [[1024, 127], [4, 127, 256], [4, 256]] | ["bfloat16", "bfloat16", "float32"] | {"group_list": [256, 512, 768, 1024], "split_item": 0, "transpose_weight": false} | [[-Infinity, Infinity], [-Infinity, Infinity], [-1, 1]] | bf16-inf特殊值-K=127质数-E=4-M=1024-N=256-带bias \| baseline_kernels: GroupedMatmul×1 | 11.61 / 1.0 |
| 18 | [[200, 64], [4, 64, 128]] | ["bfloat16", "bfloat16"] | {"group_list": [50, 100, 150, 200], "split_item": 0, "transpose_weight": false} | [[NaN, NaN], [NaN, NaN]] | bf16-nan特殊值-E=4-M=200-K=64-N=128-无bias \| baseline_kernels: GroupedMatmul×1 | 6.52 / 1.0 |
| 19 | [[64, 32], [4, 32, 32], [4, 32]] | ["float16", "float16", "float16"] | {"group_list": [16, 32, 48, 64], "split_item": 0, "transpose_weight": true} | [[0, 0], [0, 0], [0, 0]] | fp16-全零-E=4-M=64-K=32-N=32-tw=true-带bias \| baseline_kernels: GroupedMatmul×1 | 8.64 / 1.0 |
| 20 | [[7001, 127], [4, 255, 127], [4, 255]] | ["float16", "float16", "float16"] | {"group_list": [1750, 3500, 5250, 7001], "split_item": 2, "transpose_weight": true} | [[-3, 6], [-3, 6], [-0.3, 0.6]] | fp16-大-全质数-M=7001,K=127,N=255-E=4-tw=true-split=2-非对称值域 \| baseline_kernels: GroupedMatmul×1 | 44.021 / 1.2809 |

### `level3/mhc_sinkhorn` - MhcSinkhorn

| 项 | 内容 |
|---|---|
| difficulty/category | L3 / VVFusion |
| schema | `mhc_sinkhorn(Tensor comb, int iter_step=20, float eps=1e-6) -> Tensor comb_out` |
| shape_support | comb: [B, hc_mult, hc_mult]，inner 两维必须相等 (方阵)；B ∈ [1, 16384]，hc_mult ∈ [2, 16]，DSv4 实际取 hc_mult=4；fp32 only |
| inputs | comb: float32 (输入 hyper-connection 混合矩阵，shape [B, hc_mult, hc_mult]，inner 两维必须相等，fp32 only) |
| attrs | iter_step: int (required=False; default=20; Sinkhorn 总迭代轮数 (1 ~ 40)；第 1 轮含 softmax，其余轮次为纯 row/col normalize。DSv4 production 默认 20)<br>eps: float (required=False; default=1e-06; 数值稳定项，所有除法分母上加该常量；fp32 下典型 1e-6 ~ 1e-8) |
| outputs | comb_out: float32 (Sinkhorn 迭代后的双随机方阵，shape 与输入完全一致 (fp32)) |
| golden functions | mhc_sinkhorn(comb, iter_step, eps) |
| attr value coverage | eps: 1e-06×18, 1e-08×1, 1e-07×1<br>iter_step: 20×17, 1×1, 5×1, 40×1 |

| case_id | input_shape | dtype | attrs | value_range | note | baseline_us / t_hw_us |
|---:|---|---|---|---|---|---|
| 1 | [[1, 4, 4]] | ["float32"] | {"eps": 1e-06, "iter_step": 20} | [-1, 1] | S-fp32-128B-DSv4-decode-B=1-hc_mult=4 \| baseline_kernels: MhcSinkhorn×1 | None / 1.0 |
| 2 | [[64, 4, 4]] | ["float32"] | {"eps": 1e-06, "iter_step": 20} | [-1, 1] | S-fp32-8KB-DSv4-small-B=64-hc_mult=4 \| baseline_kernels: MhcSinkhorn×1 | None / 1.0 |
| 3 | [[512, 4, 4]] | ["float32"] | {"eps": 1e-06, "iter_step": 20} | [-1, 1] | S-fp32-66KB-DSv4-medium-B=512-hc_mult=4 \| baseline_kernels: MhcSinkhorn×1 | None / 1.0 |
| 4 | [[1024, 4, 4]] | ["float32"] | {"eps": 1e-06, "iter_step": 20} | [-1, 1] | S-fp32-131KB-DSv4-typical-prefill-B=1024-hc_mult=4 \| baseline_kernels: MhcSinkhorn×1 | None / 1.0 |
| 5 | [[4096, 4, 4]] | ["float32"] | {"eps": 1e-06, "iter_step": 20} | [-1, 1] | S-fp32-524KB-DSv4-large-prefill-B=4096-hc_mult=4 \| baseline_kernels: MhcSinkhorn×1 | None / 2.1955 |
| 6 | [[16384, 4, 4]] | ["float32"] | {"eps": 1e-06, "iter_step": 20} | [-1, 1] | S-fp32-2.10MB-DSv4-max-batch-B=16384-hc_mult=4 \| baseline_kernels: MhcSinkhorn×1 | None / 8.7818 |
| 7 | [[1024, 2, 2]] | ["float32"] | {"eps": 1e-06, "iter_step": 20} | [-1, 1] | S-fp32-33KB-hc_mult=2-下界-退化场景 \| baseline_kernels: MhcSinkhorn×1 | None / 1.0 |
| 8 | [[1024, 3, 3]] | ["float32"] | {"eps": 1e-06, "iter_step": 20} | [-1, 1] | S-fp32-74KB-hc_mult=3-奇数非对齐 \| baseline_kernels: MhcSinkhorn×1 | None / 1.0 |
| 9 | [[1024, 6, 6]] | ["float32"] | {"eps": 1e-06, "iter_step": 20} | [-1, 1] | S-fp32-295KB-hc_mult=6-非2幂 \| baseline_kernels: MhcSinkhorn×1 | None / 1.2349 |
| 10 | [[1024, 8, 8]] | ["float32"] | {"eps": 1e-06, "iter_step": 20} | [-1, 1] | S-fp32-524KB-hc_mult=8-2幂 \| baseline_kernels: MhcSinkhorn×1 | None / 2.1955 |
| 11 | [[1024, 12, 12]] | ["float32"] | {"eps": 1e-06, "iter_step": 20} | [-1, 1] | S-fp32-1.18MB-hc_mult=12-非2幂 \| baseline_kernels: MhcSinkhorn×1 | None / 4.9398 |
| 12 | [[1024, 16, 16]] | ["float32"] | {"eps": 1e-06, "iter_step": 20} | [-1, 1] | S-fp32-2.10MB-hc_mult=16-上界 \| baseline_kernels: MhcSinkhorn×1 | None / 8.7818 |
| 13 | [[1024, 4, 4]] | ["float32"] | {"eps": 1e-06, "iter_step": 1} | [-1, 1] | S-fp32-131KB-iter_step=1-退化为softmax+1次col_norm \| baseline_kernels: MhcSinkhorn×1 | None / 1.0 |
| 14 | [[1024, 4, 4]] | ["float32"] | {"eps": 1e-06, "iter_step": 5} | [-1, 1] | S-fp32-131KB-iter_step=5-少迭代收敛性测试 \| baseline_kernels: MhcSinkhorn×1 | None / 1.0 |
| 15 | [[1024, 4, 4]] | ["float32"] | {"eps": 1e-06, "iter_step": 40} | [-1, 1] | S-fp32-131KB-iter_step=40-上界深收敛 \| baseline_kernels: MhcSinkhorn×1 | None / 1.095 |
| 16 | [[1024, 4, 4]] | ["float32"] | {"eps": 1e-08, "iter_step": 20} | [-1, 1] | S-fp32-131KB-eps=1e-8-fp32紧致 \| baseline_kernels: MhcSinkhorn×1 | None / 1.0 |
| 17 | [[1024, 4, 4]] | ["float32"] | {"eps": 1e-07, "iter_step": 20} | [-1, 1] | S-fp32-131KB-eps=1e-7-中等 \| baseline_kernels: MhcSinkhorn×1 | None / 1.0 |
| 18 | [[1, 2, 2]] | ["float32"] | {"eps": 1e-06, "iter_step": 20} | [-1, 1] | S-fp32-32B-tiny-smoke-B=1-hc_mult=2-下界 \| baseline_kernels: MhcSinkhorn×1 | None / 1.0 |
| 19 | [[1024, 4, 4]] | ["float32"] | {"eps": 1e-06, "iter_step": 20} | [-Infinity, Infinity] | S-fp32-131KB-inf特殊值-row_max-shift防溢出 \| baseline_kernels: MhcSinkhorn×1 | None / 1.0 |
| 20 | [[1024, 4, 4]] | ["float32"] | {"eps": 1e-06, "iter_step": 20} | [NaN, NaN] | S-fp32-131KB-nan特殊值-精度比对边界 \| baseline_kernels: MhcSinkhorn×1 | None / 1.0 |

### `level3/moe_finalize_routing` - MoeFinalizeRouting

| 项 | 内容 |
|---|---|
| difficulty/category | L3 / FusedComposite |
| schema | `moe_finalize_routing(Tensor expanded_permuted_rows, Tensor expanded_src_to_dst_row, Tensor? skip1=None, Tensor? skip2=None, Tensor? bias=None, Tensor? scales=None, Tensor? expert_for_source_row=None, int drop_pad_mode=0) -> Tensor out` |
| shape_support | expanded_permuted_rows: (NUM_ROWS * K, H) 或 (E, C, H); skip1/skip2: (NUM_ROWS, H); bias: (E, H); scales: (NUM_ROWS, K) |
| inputs | expanded_permuted_rows: float32/float16/bfloat16 (MoE FFN 输出，经过专家处理的结果。drop_pad_mode=0/2 时 shape 为 (NUM_ROWS * K, H)，drop_pad_mode=1/3 时 shape 为 (E, C, H))<br>expanded_src_to_dst_row: int32 (行索引映射，保存每个专家处理结果的索引。shape 为 (NUM_ROWS * K)，dtype 为 int32。drop_pad_mode=0/2 时取值范围 [0, NUM_ROWS * K - 1]，drop_pad_mode=1/3 时取值范围 [-1, E * C - 1]（-1 表示丢弃）)<br>skip1: float32/float16/bfloat16 (共享专家1，残差连接。shape 为 (NUM_ROWS, H)，dtype 与 expanded_permuted_rows 一致)<br>skip2: float32/float16/bfloat16 (共享专家2，残差连接。shape 为 (NUM_ROWS, H)，dtype 与 expanded_permuted_rows 一致。skip1 为 None 时，skip2 必须也为 None)<br>bias: float32/float16/bfloat16 (专家偏置。shape 为 (E, H)，dtype 与 expanded_permuted_rows 一致。bias 存在时，expert_for_source_row 必须同时存在)<br>scales: float32/float16/bfloat16 (路由权重，专家缩放因子。shape 为 (NUM_ROWS, K)，dtype 与 expanded_permuted_rows 一致。scales 不存在时，K 默认为 1)<br>expert_for_source_row: int32 (专家索引，每行处理的专家号。shape 为 (NUM_ROWS, K)，dtype 为 int32，取值范围 [0, E - 1]) |
| attrs | drop_pad_mode: int (default=0; 模式选择，取值范围 [0, 3]。0: drop less 按列排列; 1: drop pad 按列排列; 2: drop less 按行排列; 3: drop pad 按行排列) |
| outputs | out: float32/float16/bfloat16 (输出张量，MoE FFN 合并的输出结果。shape 为 (NUM_ROWS, H)，dtype 与 expanded_permuted_rows 一致) |
| golden functions | moe_finalize_routing(expanded_permuted_rows, expanded_src_to_dst_row, skip1, skip2, bias, scales, expert_for_source_row, drop_pad_mode); generate_moe_finalize_routing_inputs(expert_num, hidden_dim, topk, num_rows, dtype, use_skip2, use_bias, use_scales, drop_pad_mode, expert_capacity, seed) |
| attr value coverage | drop_pad_mode: 0×16, 1×2, 2×1, 3×1 |

| case_id | input_shape | dtype | attrs | value_range | note | baseline_us / t_hw_us |
|---:|---|---|---|---|---|---|
| 1 | [[8192, 512], [8192], [1024, 512], [1024, 512], [16, 512], [1024, 8], [1024, 8]] | ["float16", "int32", "float16", "float16", "float16", "float16", "int32"] | {"drop_pad_mode": 0} | [[-1, 1], [0, 8191], [-1, 1], [-1, 1], [-1, 1], [0, 1], [0, 15]] | S-float16-完整参数-drop_less_列排列-对齐-K8-H512-E16 \| baseline_kernels: MoeFinalizeRoutingV2×1 | 40.98 / 5.51 |
| 2 | [[32768, 1024], [32768], [8192, 1024], [8192, 1024], [32, 1024], [8192, 4], [8192, 4]] | ["float32", "int32", "float32", "float32", "float32", "float32", "int32"] | {"drop_pad_mode": 0} | [[-2, 2], [0, 32767], [-2, 2], [-2, 2], [-2, 2], [0, 1], [0, 31]] | L-float32-完整参数-drop_less_列排列-对齐-K4-H1024-E32 \| baseline_kernels: MoeFinalizeRoutingV2×1 | 179.52 / 105.13 |
| 3 | [[8192, 2048], [8192], [4096, 2048], [4096, 2048], [8, 2048], [4096, 2], [4096, 2]] | ["bfloat16", "int32", "bfloat16", "bfloat16", "bfloat16", "bfloat16", "int32"] | {"drop_pad_mode": 2} | [[-3, 3], [0, 8191], [-3, 3], [-3, 3], [-3, 3], [0, 1], [0, 7]] | M-bfloat16-完整参数-drop_less_行排列-对齐-K2-H2048-E8 \| baseline_kernels: MoeFinalizeRoutingV2×1 | 84.0 / 35.01 |
| 4 | [[8192, 512], [8192], [2048, 512], null, [16, 512], [2048, 4], [2048, 4]] | ["float16", "int32", "float16", "float16", "float16", "float16", "int32"] | {"drop_pad_mode": 0} | [[-1, 1], [0, 8191], [-1, 1], null, [-1, 1], [0, 1], [0, 15]] | S-float16-无skip2-drop_less-对齐-K4 \| baseline_kernels: MoeFinalizeRoutingV2×1 | 41.82 / 5.51 |
| 5 | [[12288, 256], [12288], [1536, 256], [1536, 256], null, [1536, 8], null] | ["float32", "int32", "float32", "float32", "float32", "float32", "int32"] | {"drop_pad_mode": 0} | [[-1, 1], [0, 12287], [-1, 1], [-1, 1], null, [0, 1], null] | M-float32-无bias-drop_less-对齐-K8 \| baseline_kernels: MoeFinalizeRoutingV2×1 | 48.1 / 8.24 |
| 6 | [[512, 1024], [512], [512, 1024], [512, 1024], [8, 1024], null, [512, 1]] | ["float16", "int32", "float16", "float16", "float16", "float16", "int32"] | {"drop_pad_mode": 0} | [[-1, 1], [0, 511], [-1, 1], [-1, 1], [-1, 1], null, [0, 7]] | S-float16-无scales-K1-drop_less-对齐 \| baseline_kernels: MoeFinalizeRoutingV2×1 | 16.44 / 1.65 |
| 7 | [[4096, 256], [4096], null, null, [16, 256], [1024, 4], [1024, 4]] | ["bfloat16", "int32", "bfloat16", "bfloat16", "bfloat16", "bfloat16", "int32"] | {"drop_pad_mode": 0} | [[-1, 1], [0, 4095], null, null, [-1, 1], [0, 1], [0, 15]] | M-bfloat16-无skip-drop_less-对齐 \| baseline_kernels: MoeFinalizeRoutingV2×1 | 26.54 / 1.27 |
| 8 | [[8184, 511], [8184], [1023, 511], [1023, 511], [16, 511], [1023, 8], [1023, 8]] | ["float16", "int32", "float16", "float16", "float16", "float16", "int32"] | {"drop_pad_mode": 0} | [[-10, 10], [0, 8183], [-10, 10], [-10, 10], [-10, 10], [0, 1], [0, 15]] | S-float16-完整参数-质数非对齐-drop_less-K8 \| baseline_kernels: MoeFinalizeRoutingV2×1 | 116.9 / 5.5 |
| 9 | [[65536, 127], [65536], [4096, 127], [4096, 127], [32, 127], [4096, 16], [4096, 16]] | ["bfloat16", "int32", "bfloat16", "bfloat16", "bfloat16", "bfloat16", "int32"] | {"drop_pad_mode": 0} | [[-100, 100], [0, 65535], [-100, 100], [-100, 100], [-100, 100], [0, 1], [0, 31]] | M-bfloat16-大K16-对齐-drop_less \| baseline_kernels: MoeFinalizeRoutingV2×1 | 558.13 / 10.1 |
| 10 | [[16, 20, 512], [100], [100, 512], [100, 512], [16, 512], null, [100, 1]] | ["float16", "int32", "float16", "float16", "float16", "float16", "int32"] | {"drop_pad_mode": 1} | [[-1, 1], [-1, 319], [-1, 1], [-1, 1], [-1, 1], null, [0, 15]] | S-float16-drop_pad_列排列-3D-E16C20H512-K1 \| baseline_kernels: MoeFinalizeRoutingV2×1 | 9.0 / 1.0 |
| 11 | [[16, 40, 256], [400], [200, 256], [200, 256], [16, 256], [200, 2], [200, 2]] | ["float32", "int32", "float32", "float32", "float32", "float32", "int32"] | {"drop_pad_mode": 3} | [[-2, 2], [-1, 639], [-2, 2], [-2, 2], [-2, 2], [0, 1], [0, 15]] | M-float32-drop_pad_行排列-3D-E16C40H256-K2 \| baseline_kernels: MoeFinalizeRoutingV2×1 | 11.5 / 1.0 |
| 12 | [[8192, 512], [8192], [2048, 512], [2048, 512], [16, 512], [2048, 4], [2048, 4]] | ["bfloat16", "int32", "bfloat16", "bfloat16", "bfloat16", "float32", "int32"] | {"drop_pad_mode": 0} | [[-1, 1], [0, 8191], [-1, 1], [-1, 1], [-1, 1], [0, 1], [0, 15]] | M-bfloat16-fp32_scales-混合精度-drop_less \| baseline_kernels: MoeFinalizeRoutingV2×1 | 48.16 / 6.61 |
| 13 | [[1024, 128], [1024], [256, 128], [256, 128], [8, 128], [256, 4], [256, 4]] | ["float16", "int32", "float16", "float16", "float16", "float16", "int32"] | {"drop_pad_mode": 0} | [[-10, 10], [0, 1023], [-10, 10], [-10, 10], [-10, 10], [0, 1], [0, 7]] | S-float16-边界值-drop_less \| baseline_kernels: MoeFinalizeRoutingV2×1 | 16.8 / 1.0 |
| 14 | [[256, 64], [256], [64, 64], [64, 64], [8, 64], [64, 4], [64, 4]] | ["float32", "int32", "float32", "float32", "float32", "float32", "int32"] | {"drop_pad_mode": 0} | [[-1, 1], [0, 255], [-1, 1], [-1, 1], [-1, 1], [0, 1], [0, 7]] | XS-float32-小规模-完整参数-drop_less \| baseline_kernels: MoeFinalizeRoutingV2×1 | 9.14 / 1.0 |
| 15 | [[262144, 512], [262144], [32768, 512], [32768, 512], [64, 512], [32768, 8], [32768, 8]] | ["float16", "int32", "float16", "float16", "float16", "float16", "int32"] | {"drop_pad_mode": 0} | [[-1, 1], [0, 262143], [-1, 1], [-1, 1], [-1, 1], [0, 1], [0, 63]] | XL-float16-超大规模-drop_less-对齐-K8 \| baseline_kernels: MoeFinalizeRoutingV2×1 | 908.68 / 176.16 |
| 16 | [[2048, 32], [2048], [512, 32], null, [16, 32], [512, 4], [512, 4]] | ["float16", "int32", "float16", "float16", "float16", "float16", "int32"] | {"drop_pad_mode": 0} | [[-1, 1], [0, 2047], [-1, 1], null, [-1, 1], [0, 1], [0, 15]] | S-float16-H32最小值-无skip2 \| baseline_kernels: MoeFinalizeRoutingV2×1 | 47.78 / 1.0 |
| 17 | [[1024, 512], [1024], [1024, 512], [1024, 512], [8, 512], null, [1024, 1]] | ["float32", "int32", "float32", "float32", "float32", "float32", "int32"] | {"drop_pad_mode": 0} | [[-1, 1], [0, 1023], [-1, 1], [-1, 1], [-1, 1], null, [0, 7]] | M-float32-K1最小值-无scales \| baseline_kernels: MoeFinalizeRoutingV2×1 | 22.3 / 3.29 |
| 18 | [[4036, 1021], [4036], [1009, 1021], [1009, 1021], [16, 1021], [1009, 4], [1009, 4]] | ["float16", "int32", "float16", "float16", "float16", "float16", "int32"] | {"drop_pad_mode": 0} | [[-1, 1], [0, 4035], [-1, 1], [-1, 1], [-1, 1], [0, 1], [0, 15]] | M-float16-质数非对齐NUM_ROWS-H1021 \| baseline_kernels: MoeFinalizeRoutingV2×1 | 65.06 / 6.48 |
| 19 | [[1024, 128], [1024], [256, 128], [256, 128], [8, 128], [256, 4], [256, 4]] | ["float32", "int32", "float32", "float32", "float32", "float32", "int32"] | {"drop_pad_mode": 0} | [[0, 0], [0, 1023], [0, 0], [0, 0], [0, 0], [0, 0], [0, 7]] | S-float32-零值输入测试 \| baseline_kernels: MoeFinalizeRoutingV2×1 | 14.46 / 1.0 |
| 20 | [[16, 30, 256], [150], [150, 256], [150, 256], [16, 256], [150, 1], [150, 1]] | ["float16", "int32", "float16", "float16", "float16", "float16", "int32"] | {"drop_pad_mode": 1} | [[-1, 1], [-1, 479], [-1, 1], [-1, 1], [-1, 1], [0, 1], [0, 15]] | M-float16-drop_pad-3D-E16C30H256-含无效索引-1 \| baseline_kernels: MoeFinalizeRoutingV2×1 | 11.0 / 1.0 |

### `level3/moe_gating_top_k_softmax` - MoeGatingTopKSoftmax

| 项 | 内容 |
|---|---|
| difficulty/category | L3 / LayoutTransform |
| schema | `moe_gating_top_k_softmax(Tensor x, Tensor? finished=None, int k=1) -> (Tensor y, Tensor expert_idx, Tensor row_idx)` |
| shape_support | x: 2D或3D; finished: x_shape[:-1]; outputs: (..., k) |
| inputs | x: float16/bfloat16/float32 (输入张量，shape为(..., E)，E为专家数)<br>finished: bool (可选输入，标记哪些行参与计算，shape为x_shape[:-1]) |
| attrs | k: int (default=1; topK数量，要求0<k<=x最后一维大小，且k<=1024) |
| outputs | y: float16/bfloat16/float32 (topK结果值，shape为(..., k))<br>expert_idx: int32 (topK对应的专家索引，shape为(..., k)。)<br>row_idx: int32 (行位置索引，shape为(..., k)。) |
| golden functions | moe_gating_top_k_softmax(x, finished, k) |
| attr value coverage | k: 8×5, 2×4, 4×4, 16×3, 32×1, 64×1, 128×1, 1×1 |

| case_id | input_shape | dtype | attrs | value_range | note | baseline_us / t_hw_us |
|---:|---|---|---|---|---|---|
| 1 | [[1024, 16]] | ["float16"] | {"k": 2} | [[-1, 1]] | S-float16-2D-无finished-tokens1024-experts16-k2 \| baseline_kernels: MoeGatingTopKSoftmax×1 | 14.0 / 1.0 |
| 2 | [[16384, 32]] | ["float32"] | {"k": 4} | [[-2, 2]] | M-float32-2D-无finished-tokens16384-experts32-k4 \| baseline_kernels: MoeGatingTopKSoftmax×1 | 36.04 / 1.09 |
| 3 | [[131072, 64]] | ["bfloat16"] | {"k": 8} | [[-3, 3]] | L-bfloat16-2D-无finished-tokens131072-experts64-k8 \| baseline_kernels: MoeGatingTopKSoftmax×1 | 230.15 / 18.53 |
| 4 | [[4, 1024, 128]] | ["float16"] | {"k": 16} | [[-10, 10]] | M-float16-3D-无finished-B4-tokens1024-experts128-k16 \| baseline_kernels: MoeGatingTopKSoftmax×1 | 46.16 / 1.25 |
| 5 | [[8192, 256]] | ["float32"] | {"k": 32} | [[-100, 100]] | M-float32-2D-无finished-tokens8192-experts256-k32 \| baseline_kernels: MoeGatingTopKSoftmax×1 | 98.16 / 4.94 |
| 6 | [[1024, 16], [1024]] | ["float16", "bool"] | {"k": 2} | [[-1, 1], [0, 1]] | S-float16-2D-带finished-tokens1024-experts16-k2 \| baseline_kernels: MoeGatingTopKSoftmax×1 | 15.88 / 1.0 |
| 7 | [[4, 1024, 32], [4, 1024]] | ["float32", "bool"] | {"k": 4} | [[-2, 2], [0, 1]] | M-float32-3D-带finished-B4-tokens1024-experts32-k4 \| baseline_kernels: MoeGatingTopKSoftmax×1 | 18.28 / 1.0 |
| 8 | [[65536, 64], [65536]] | ["bfloat16", "bool"] | {"k": 8} | [[-3, 3], [0, 1]] | L-bfloat16-2D-带finished-tokens65536-experts64-k8 \| baseline_kernels: MoeGatingTopKSoftmax×1 | 137.48 / 9.35 |
| 9 | [[4096, 512]] | ["float16"] | {"k": 64} | [[-1000, 1000]] | M-float16-2D-无finished-tokens4096-experts512-k64 \| baseline_kernels: MoeGatingTopKSoftmax×1 | 101.34 / 5.68 |
| 10 | [[2048, 1024]] | ["bfloat16"] | {"k": 128} | [[-1, 1]] | M-bfloat16-2D-无finished-tokens2048-experts1024-k128 \| baseline_kernels: MoeGatingTopKSoftmax×1 | 110.78 / 6.03 |
| 11 | [[1009, 32]] | ["float16"] | {"k": 4} | [[-10, 10]] | S-float16-2D-质数tokens1009-experts32-k4 \| baseline_kernels: MoeGatingTopKSoftmax×1 | 13.7 / 1.0 |
| 12 | [[2048, 511]] | ["float32"] | {"k": 8} | [[-2, 2]] | M-float32-2D-质数experts511-tokens2048-k8 \| baseline_kernels: MoeGatingTopKSoftmax×1 | 63.9 / 2.18 |
| 13 | [[8, 1009, 127]] | ["bfloat16"] | {"k": 16} | [[-100, 100]] | M-bfloat16-3D-质数非对齐-B8-tokens1009-experts127-k16 \| baseline_kernels: MoeGatingTopKSoftmax×1 | 78.12 / 2.43 |
| 14 | [[64, 8]] | ["float16"] | {"k": 2} | [[-1, 1]] | XS-float16-2D-最小tokens64-experts8-k2 \| baseline_kernels: MoeGatingTopKSoftmax×1 | 7.88 / 1.0 |
| 15 | [[1024, 4]] | ["float32"] | {"k": 2} | [[-0.1, 0.1]] | S-float32-2D-最小experts4-tokens1024-k2 \| baseline_kernels: MoeGatingTopKSoftmax×1 | 21.28 / 1.0 |
| 16 | [[512, 16]] | ["bfloat16"] | {"k": 1} | [[-1, 1]] | XS-bfloat16-2D-k最小值1-tokens512-experts16 \| baseline_kernels: MoeGatingTopKSoftmax×1 | 10.6 / 1.0 |
| 17 | [[2048, 256]] | ["float16"] | {"k": 8} | [[-65504, 65504]] | M-float16-2D-边界值范围-tokens2048-experts256-k8 \| baseline_kernels: MoeGatingTopKSoftmax×1 | 31.88 / 1.14 |
| 18 | [[4096, 128]] | ["float32"] | {"k": 16} | [[-88, 88]] | M-float32-2D-float32边界值-tokens4096-experts128-k16 \| baseline_kernels: MoeGatingTopKSoftmax×1 | 47.74 / 1.15 |
| 19 | [[1024, 32]] | ["float16"] | {"k": 4} | [[-0.01, 0.01]] | S-float16-2D-微小值域-tokens1024-experts32-k4 \| baseline_kernels: MoeGatingTopKSoftmax×1 | 13.9 / 1.0 |
| 20 | [[512, 64]] | ["bfloat16"] | {"k": 8} | [[0, 0]] | XS-bfloat16-2D-零值输入-tokens512-experts64-k8 \| baseline_kernels: MoeGatingTopKSoftmax×1 | 12.04 / 1.0 |

### `level3/moe_re_routing` - MoeReRouting

| 项 | 内容 |
|---|---|
| difficulty/category | L3 / LayoutTransform |
| schema | `moe_re_routing(Tensor tokens, Tensor expert_token_num_per_rank, Tensor? per_token_scales=None, int expert_token_num_type=1, int idx_type=0) -> (Tensor permute_tokens, Tensor permute_per_token_scales, Tensor permute_token_idx, Tensor expert_token_num)` |
| shape_support | tokens: (A, H); expert_token_num_per_rank: (N, E); Sum(expert_token_num_per_rank)=A |
| inputs | tokens: float16/bfloat16/int8 (待重新排布的 token，shape 为 (A, H)，A 为 token 数量，H 为 token 长度)<br>expert_token_num_per_rank: int32/int64 (每张卡上各个专家处理的 token 数，矩阵元素 [i,j] 表示从卡 i 获取的专家 j 处理的 token 数。shape 为 (N, E)，元素必须大于 0，所有元素之和必须等于 A)<br>per_token_scales: float32 (每个 token 对应的 scale，需要随 token 同样进行重新排布。shape 为 (A)，dtype 为 float32) |
| attrs | expert_token_num_type: int (default=1; 输出 expert_token_num 的模式。0=cumsum 模式，1=count 模式。当前只支持为 1)<br>idx_type: int (default=0; 输出 permute_token_idx 的索引类型。0=gather 索引，1=scatter 索引。当前只支持为 0) |
| outputs | permute_tokens: float16/bfloat16/int8 (重新排布后的 token，shape 为 (A, H)，dtype 与 tokens 相同)<br>permute_per_token_scales: float32 (重新排布后的 per_token_scales。输入不携带 per_token_scales 时该输出无效。shape 为 (A)，dtype 为 float32)<br>permute_token_idx: int32 (每个 token 在原排布方式的索引。shape 为 (A)，dtype 为 int32)<br>expert_token_num: int32/int64 (每个专家处理的 token 数（按 count 模式，即 expert_token_num_per_rank 沿 rank 方向求和）。shape 为 (E)，dtype 与 expert_token_num_per_rank 相同) |
| golden functions | moe_re_routing(tokens, expert_token_num_per_rank, per_token_scales, expert_token_num_type, idx_type); get_input(tokens, expert_token_num_per_rank, per_token_scales, expert_token_num_type, idx_type) |
| attr value coverage | expert_token_num_type: 1×20<br>idx_type: 0×20 |

| case_id | input_shape | dtype | attrs | value_range | note | baseline_us / t_hw_us |
|---:|---|---|---|---|---|---|
| 1 | [[1024, 512], [8, 8], [1024]] | ["float16", "int32", "float32"] | {"expert_token_num_type": 1, "idx_type": 0} | [[-1, 1], [1, 128], [-1, 1]] | S-float16-完整参数-带scales-rank8-expert8-H512 \| baseline_kernels: MoeReRouting×1 | 6.5 / 1.0 |
| 2 | [[16384, 1024], [16, 16], [16384]] | ["bfloat16", "int64", "float32"] | {"expert_token_num_type": 1, "idx_type": 0} | [[-2, 2], [1, 1024], [-2, 2]] | M-bfloat16-完整参数-带scales-rank16-expert16-H1024 \| baseline_kernels: MoeReRouting×1 | 52.12 / 34.99 |
| 3 | [[131072, 2048], [32, 8], [131072]] | ["bfloat16", "int32", "float32"] | {"expert_token_num_type": 1, "idx_type": 0} | [[-3, 3], [1, 4096], [-3, 3]] | L-bfloat16-完整参数-带scales-rank32-expert8-H2048 \| baseline_kernels: MoeReRouting×1 | 798.64 / 279.89 |
| 4 | [[4096, 512], [8, 8], null] | ["float16", "int32", "float32"] | {"expert_token_num_type": 1, "idx_type": 0} | [[-1, 1], [1, 512], null] | M-float16-无scales-rank8-expert8-H512 \| baseline_kernels: MoeReRouting×1 | 12.8 / 2.18 |
| 5 | [[8192, 1024], [16, 16], null] | ["bfloat16", "int64", "float32"] | {"expert_token_num_type": 1, "idx_type": 0} | [[-2, 2], [1, 512], null] | M-bfloat16-无scales-rank16-expert16-H1024 \| baseline_kernels: MoeReRouting×1 | 29.66 / 8.74 |
| 6 | [[1024, 256], [8, 4], [1024]] | ["int8", "int32", "float32"] | {"expert_token_num_type": 1, "idx_type": 0} | [[-10, 10], [1, 128], [-1, 1]] | S-int8-完整参数-带scales-rank8-expert4-H256 \| baseline_kernels: MoeReRouting×1 | 4.4 / 1.0 |
| 7 | [[16384, 512], [16, 8], null] | ["int8", "int64", "float32"] | {"expert_token_num_type": 1, "idx_type": 0} | [[-100, 100], [1, 1024], null] | M-int8-无scales-rank16-expert8-H512 \| baseline_kernels: MoeReRouting×1 | 17.94 / 4.37 |
| 8 | [[1024, 512], [1, 8], [1024]] | ["float16", "int32", "float32"] | {"expert_token_num_type": 1, "idx_type": 0} | [[-1, 1], [1, 1024], [-1, 1]] | S-float16-单rank-expert8 \| baseline_kernels: MoeReRouting×1 | 19.28 / 1.0 |
| 9 | [[1024, 512], [8, 1], [1024]] | ["float16", "int32", "float32"] | {"expert_token_num_type": 1, "idx_type": 0} | [[-1, 1], [1, 128], [-1, 1]] | S-float16-rank8-单expert \| baseline_kernels: MoeReRouting×1 | 5.58 / 1.0 |
| 10 | [[32768, 256], [8, 64], [32768]] | ["bfloat16", "int32", "float32"] | {"expert_token_num_type": 1, "idx_type": 0} | [[-100, 100], [1, 512], [-100, 100]] | M-bfloat16-大expert64-rank8 \| baseline_kernels: MoeReRouting×1 | 47.06 / 8.81 |
| 11 | [[65536, 256], [64, 8], [65536]] | ["float16", "int64", "float32"] | {"expert_token_num_type": 1, "idx_type": 0} | [[-1000, 1000], [1, 128], [-1000, 1000]] | L-float16-大rank64-expert8 \| baseline_kernels: MoeReRouting×1 | 55.42 / 17.61 |
| 12 | [[2048, 511], [8, 8], [2048]] | ["float16", "int32", "float32"] | {"expert_token_num_type": 1, "idx_type": 0} | [[-1, 1], [1, 256], [-1, 1]] | M-float16-质数H511-rank8-expert8 \| baseline_kernels: MoeReRouting×1 | 8.54 / 1.09 |
| 13 | [[4096, 1021], [16, 8], [4096]] | ["bfloat16", "int64", "float32"] | {"expert_token_num_type": 1, "idx_type": 0} | [[-2, 2], [1, 256], [-2, 2]] | M-bfloat16-质数H1021-rank16-expert8 \| baseline_kernels: MoeReRouting×1 | 18.38 / 4.37 |
| 14 | [[1009, 512], [8, 8], [1009]] | ["float16", "int32", "float32"] | {"expert_token_num_type": 1, "idx_type": 0} | [[-10, 10], [1, 128], [-10, 10]] | S-float16-质数tokens1009-rank8-expert8 \| baseline_kernels: MoeReRouting×1 | 6.56 / 1.0 |
| 15 | [[2017, 256], [16, 16], [2017]] | ["bfloat16", "int64", "float32"] | {"expert_token_num_type": 1, "idx_type": 0} | [[-100, 100], [1, 128], [-100, 100]] | M-bfloat16-质数tokens2017-rank16-expert16 \| baseline_kernels: MoeReRouting×1 | 17.96 / 1.08 |
| 16 | [[1024, 32], [8, 8], [1024]] | ["float16", "int32", "float32"] | {"expert_token_num_type": 1, "idx_type": 0} | [[-0.1, 0.1], [1, 128], [-0.1, 0.1]] | S-float16-小H32-rank8-expert8 \| baseline_kernels: MoeReRouting×1 | 5.64 / 1.0 |
| 17 | [[2048, 64], [8, 16], null] | ["bfloat16", "int32", "float32"] | {"expert_token_num_type": 1, "idx_type": 0} | [[-1, 1], [1, 256], null] | M-bfloat16-小H64-无scales-rank8-expert16 \| baseline_kernels: MoeReRouting×1 | 9.32 / 1.0 |
| 18 | [[262144, 512], [32, 16], [262144]] | ["float16", "int32", "float32"] | {"expert_token_num_type": 1, "idx_type": 0} | [[-1, 1], [1, 8192], [-1, 1]] | XL-float16-超大规模-rank32-expert16-H512 \| baseline_kernels: MoeReRouting×1 | 370.95 / 140.36 |
| 19 | [[524288, 256], [64, 8], [524288]] | ["bfloat16", "int64", "float32"] | {"expert_token_num_type": 1, "idx_type": 0} | [[-1000, 1000], [1, 8192], [-1000, 1000]] | XL-bfloat16-超大规模-rank64-expert8-H256 \| baseline_kernels: MoeReRouting×1 | 379.91 / 140.9 |
| 20 | [[64, 128], [4, 4], [64]] | ["float16", "int32", "float32"] | {"expert_token_num_type": 1, "idx_type": 0} | [[-1, 1], [1, 16], [-1, 1]] | XS-float16-最小规模-rank4-expert4-tokens64 \| baseline_kernels: MoeReRouting×1 | 3.32 / 1.0 |

### `level3/nms` - NMS

| 项 | 内容 |
|---|---|
| difficulty/category | L3 / SortSelect |
| schema | `nms(Tensor boxes, Tensor scores, float iou_threshold) -> Tensor keep_indices` |
| shape_support | boxes: [N,4], scores: [N], keep_indices: [M] |
| inputs | boxes: float32 (输入候选框，格式为 [x1, y1, x2, y2])<br>scores: float32 (每个候选框的置信度分数) |
| attrs | iou_threshold: float (required=True; IoU 阈值，用于过滤重叠框) |
| outputs | keep_indices: int64 (NMS 后保留的框索引) |
| golden functions | nms(boxes, scores, iou_threshold) |
| attr value coverage | iou_threshold: 0.5×6, 0.3×2, 0.7×2, 0.1×1, 0.9×1, 0.05×1, 0.4×1, 0.6×1, ... (+5) |

| case_id | input_shape | dtype | attrs | value_range | note | baseline_us / t_hw_us |
|---:|---|---|---|---|---|---|
| 1 | [[1024, 4], [1024]] | ["float32", "float32"] | {"iou_threshold": 0.5} | [[-1, 1], [0, 1]] | S-float32-1K-对齐-iou=0.5 | None / 1.57 |
| 2 | [[4096, 4], [4096]] | ["float32", "float32"] | {"iou_threshold": 0.3} | [[-2, 2], [0, 1]] | S-float32-4K-对齐-iou=0.3 | None / 25.17 |
| 3 | [[4096, 4], [4096]] | ["float32", "float32"] | {"iou_threshold": 0.7} | [[-3, 3], [0, 1]] | S-float32-4K-对齐-iou=0.7 | None / 25.17 |
| 4 | [[4096, 4], [4096]] | ["float32", "float32"] | {"iou_threshold": 0.1} | [[-10, 10], [0, 1]] | S-float32-4K-对齐-iou=0.1极低阈值 | None / 25.17 |
| 5 | [[4096, 4], [4096]] | ["float32", "float32"] | {"iou_threshold": 0.9} | [[-100, 100], [0, 1]] | S-float32-4K-对齐-iou=0.9极高阈值 | None / 25.17 |
| 6 | [[4096, 4], [4096]] | ["float32", "float32"] | {"iou_threshold": 0.05} | [[-1000, 1000], [0, 1]] | S-float32-4K-对齐-iou=0.05-极低阈值 | None / 25.17 |
| 7 | [[1023, 4], [1023]] | ["float32", "float32"] | {"iou_threshold": 0.5} | [[-0.1, 0.1], [0, 1]] | S-float32-1K-非对齐-iou=0.5-微小值域 | None / 1.57 |
| 8 | [[1009, 4], [1009]] | ["float32", "float32"] | {"iou_threshold": 0.3} | [[-1, 2], [0, 1]] | S-float32-1K-质数非对齐-iou=0.3-非对称 | None / 1.53 |
| 9 | [[1537, 4], [1537]] | ["float32", "float32"] | {"iou_threshold": 0.7} | [[-5, 10], [0, 1]] | S-float32-2K-非对齐-iou=0.7-非对称 | None / 3.54 |
| 10 | [[3001, 4], [3001]] | ["float32", "float32"] | {"iou_threshold": 0.4} | [[-50, 100], [0, 1]] | S-float32-3K-质数非对齐-iou=0.4 | None / 13.51 |
| 11 | [[2049, 4], [2049]] | ["float32", "float32"] | {"iou_threshold": 0.5} | [[-65504, 65504], [0, 1]] | S-float32-2K-非对齐-float16边界值 | None / 6.3 |
| 12 | [[4001, 4], [4001]] | ["float32", "float32"] | {"iou_threshold": 0.6} | [[-88, 88], [0, 1]] | S-float32-4K-质数非对齐-float32边界值 | None / 24.02 |
| 13 | [[3001, 4], [3001]] | ["float32", "float32"] | {"iou_threshold": 0.5} | [[-Infinity, Infinity], [0, 1]] | S-float32-3K-质数非对齐-inf特殊值 | None / 13.51 |
| 14 | [[4096, 4], [4096]] | ["float32", "float32"] | {"iou_threshold": 0.5} | [[NaN, NaN], [0, 1]] | S-float32-5K-质数非对齐-nan特殊值 | None / 25.17 |
| 15 | [[4096, 4], [4096]] | ["float32", "float32"] | {"iou_threshold": 0.5} | [[0, 0], [0, 0]] | S-float32-4K-质数非对齐-零值 | None / 25.17 |
| 16 | [[511, 4], [511]] | ["float32", "float32"] | {"iou_threshold": 0.2} | [[-0.5, 0.5], [0, 1]] | S-float32-512-非对齐-iou=0.2-微小值域 | None / 1.0 |
| 17 | [[2047, 4], [2047]] | ["float32", "float32"] | {"iou_threshold": 0.8} | [[-1, 3], [0, 1]] | S-float32-2K-非对齐-iou=0.8-非对称 | None / 6.29 |
| 18 | [[4095, 4], [4095]] | ["float32", "float32"] | {"iou_threshold": 0.35} | [[-1000, 1000], [0, 1]] | S-float32-4K-非对齐-iou=0.35-大值域 | None / 25.16 |
| 19 | [[4096, 4], [4096]] | ["float32", "float32"] | {"iou_threshold": 0.45} | [[-0.2, 0.2], [0, 1]] | S-float32-4K-对齐-iou=0.45-微小值域 | None / 25.17 |
| 20 | [[4096, 4], [4096]] | ["float32", "float32"] | {"iou_threshold": 0.55} | [[-20, 40], [0, 1]] | S-float32-7K-质数非对齐-iou=0.55-非对称中值域 | None / 25.17 |

### `level3/quant_matmul` - QuantMatmul

| 项 | 内容 |
|---|---|
| difficulty/category | L3 / Contraction |
| schema | `quant_matmul(Tensor x1, Tensor x2, Tensor scale, *, Tensor? offset=None, Tensor? pertoken_scale=None, Tensor? bias=None, str? output_dtype=None) -> Tensor out` |
| shape_support | x1: [..., m, k]; x2: [..., k, n]; scale: [t]; 输出: [..., m, n] |
| inputs | x1: int8 (左矩阵，int8)<br>x2: int8 (右矩阵，与 x1 dtype 一致)<br>scale: float32/bfloat16 (量化缩放因子，per-tensor[t=1] 或 per-channel[t=n])<br>offset: float32 (非对称量化偏移 (zero-point 校正)，反量化时 out += offset；per-tensor[t=1] 或 per-channel[t=n])<br>pertoken_scale: float32 (per-token 缩放因子，shape=[m])<br>bias: int32/bfloat16/float16/float32 (偏置项，int32 走 pre-scale，浮点走 post-scale) |
| attrs | output_dtype: string (required=False; default=None; 输出数据类型，取值 "float16"（默认）或 "bfloat16") |
| outputs | out: float16/bfloat16 (计算结果) |
| golden functions | quant_matmul(x1, x2, scale, offset, pertoken_scale, bias, output_dtype) |
| attr value coverage | bias: null×16<br>offset: null×20<br>output_dtype: "float16"×13, "bfloat16"×7<br>pertoken_scale: null×17 |

| case_id | input_shape | dtype | attrs | value_range | note | baseline_us / t_hw_us |
|---:|---|---|---|---|---|---|
| 1 | [[1024, 3584], [3584, 3584], [3584]] | ["int8", "int8", "float32"] | {"bias": null, "offset": null, "output_dtype": "float16", "pertoken_scale": null} | [[-128, 127], [-128, 127], [0.001, 0.01]] | Qwen2-7B-o_proj-fp16-per-channel \| baseline_kernels: QuantBatchMatmulV3×1 | 71.28 / 37.16 |
| 2 | [[1024, 3584], [3584, 4608], [4608], null, null, [4608]] | ["int8", "int8", "float32", null, null, "int32"] | {"offset": null, "output_dtype": "float16", "pertoken_scale": null} | [[-128, 127], [-128, 127], [0.001, 0.01], null, null, [-100, 100]] | Qwen2-7B-qkv-fp16-int32-bias \| baseline_kernels: QuantBatchMatmulV3×1 | 83.98 / 47.77 |
| 3 | [[999, 4096], [4096, 4096], [4096]] | ["int8", "int8", "float32"] | {"bias": null, "offset": null, "output_dtype": "float16", "pertoken_scale": null} | [[-128, 127], [-128, 127], [0.001, 0.01]] | non-aligned-M=999-fp16 \| baseline_kernels: QuantBatchMatmulV3×1 | 93.94 / 48.53 |
| 4 | [[1024, 4096], [4096, 14336], [14336], null, null, [14336]] | ["int8", "int8", "float32", null, null, "int32"] | {"offset": null, "output_dtype": "float16", "pertoken_scale": null} | [[-128, 127], [-128, 127], [0.001, 0.01], null, null, [-100, 100]] | int32-bias-fp16-large-N \| baseline_kernels: QuantBatchMatmulV3×1 | 281.65 / 169.86 |
| 5 | [[1024, 4096], [4096, 11008], [11008], null, [1024]] | ["int8", "int8", "float32", null, "float32"] | {"bias": null, "offset": null, "output_dtype": "float16"} | [[-128, 127], [-128, 127], [0.001, 0.01], null, [0.001, 0.01]] | pertoken-scale-fp16 \| baseline_kernels: QuantBatchMatmulV3×1 | 242.66 / 130.43 |
| 6 | [[1024, 4096], [4096, 14336], [14336], null, [1024], [14336]] | ["int8", "int8", "float32", null, "float32", "int32"] | {"offset": null, "output_dtype": "float16"} | [[-128, 127], [-128, 127], [0.001, 0.01], null, [0.001, 0.01], [-100, 100]] | pertoken+int32-bias-fp16 \| baseline_kernels: QuantBatchMatmulV3×1 | 332.07 / 169.86 |
| 7 | [[1024, 3584], [3584, 3584], [3584]] | ["int8", "int8", "bfloat16"] | {"bias": null, "offset": null, "output_dtype": "bfloat16", "pertoken_scale": null} | [[-128, 127], [-128, 127], [0.001, 0.01]] | Qwen2-7B-o_proj-bf16-per-channel \| baseline_kernels: QuantBatchMatmulV3×1 | 87.82 / 37.16 |
| 8 | [[1024, 4096], [4096, 14336], [14336], null, [1024]] | ["int8", "int8", "float32", null, "float32"] | {"bias": null, "offset": null, "output_dtype": "bfloat16"} | [[-128, 127], [-128, 127], [0.001, 0.01], null, [0.001, 0.01]] | pertoken-bf16 \| baseline_kernels: QuantBatchMatmulV3×1 | 329.53 / 169.86 |
| 9 | [[1024, 4096], [4096, 4096], [4096], null, null, [4096]] | ["int8", "int8", "float32", null, null, "bfloat16"] | {"offset": null, "output_dtype": "bfloat16", "pertoken_scale": null} | [[-128, 127], [-128, 127], [0.001, 0.01], null, null, [-1, 1]] | bf16-bias-post-scale-bf16 \| baseline_kernels: QuantBatchMatmulV3×1 | 117.06 / 48.53 |
| 10 | [[1024, 2048], [2048, 2048], [2048]] | ["int8", "int8", "float32"] | {"bias": null, "offset": null, "output_dtype": "float16", "pertoken_scale": null} | [[-128, 127], [-128, 127], [0.001, 0.01]] | small-fp16 \| baseline_kernels: QuantBatchMatmulV3×1 | 31.88 / 12.13 |
| 11 | [[1024, 2048], [2048, 2048], [2048]] | ["int8", "int8", "bfloat16"] | {"bias": null, "offset": null, "output_dtype": "bfloat16", "pertoken_scale": null} | [[-128, 127], [-128, 127], [0.001, 0.01]] | bf16-scale-bf16-out \| baseline_kernels: QuantBatchMatmulV3×1 | 40.24 / 12.13 |
| 12 | [[1024, 4096], [4096, 4096], [4096]] | ["int8", "int8", "float32"] | {"bias": null, "offset": null, "output_dtype": "float16", "pertoken_scale": null} | [[-128, 127], [-128, 127], [0.001, 0.01]] | fp32-scale-fp16 \| baseline_kernels: QuantBatchMatmulV3×1 | 95.06 / 48.53 |
| 13 | [[8, 128, 2048], [8, 2048, 4096], [4096]] | ["int8", "int8", "float32"] | {"bias": null, "offset": null, "output_dtype": "float16", "pertoken_scale": null} | [[-128, 127], [-128, 127], [0.001, 0.01]] | 3D-batched-B=8-per-channel-fp16 \| baseline_kernels: QuantBatchMatmulV3×1 | 77.38 / 36.05 |
| 14 | [[1, 4096], [4096, 4096], [1]] | ["int8", "int8", "float32"] | {"bias": null, "offset": null, "output_dtype": "float16", "pertoken_scale": null} | [[-128, 127], [-128, 127], [0.001, 0.01]] | decode-M=1-per-tensor-fp16 \| baseline_kernels: QuantBatchMatmulV3×1 | 28.06 / 8.74 |
| 15 | [[1, 7168], [7168, 7168], [1]] | ["int8", "int8", "float32"] | {"bias": null, "offset": null, "output_dtype": "bfloat16", "pertoken_scale": null} | [[-128, 127], [-128, 127], [0.001, 0.01]] | decode-M=1-per-tensor-bf16 \| baseline_kernels: QuantBatchMatmulV3×1 | 81.74 / 26.76 |
| 16 | [[512, 513], [513, 1024], [1024]] | ["int8", "int8", "float32"] | {"bias": null, "offset": null, "output_dtype": "float16", "pertoken_scale": null} | [[-128, 127], [-128, 127], [0.001, 0.01]] | non-aligned-K=513-fp16 \| baseline_kernels: QuantBatchMatmulV3×1 | 18.82 / 1.0 |
| 17 | [[1024, 4096], [4096, 1025], [1025]] | ["int8", "int8", "float32"] | {"bias": null, "offset": null, "output_dtype": "bfloat16", "pertoken_scale": null} | [[-128, 127], [-128, 127], [0.001, 0.01]] | non-aligned-N=1025-bf16 \| baseline_kernels: QuantBatchMatmulV3×1 | 86.44 / 12.14 |
| 18 | [[32, 256], [256, 512], [512]] | ["int8", "int8", "float32"] | {"bias": null, "offset": null, "output_dtype": "float16", "pertoken_scale": null} | [[-128, 127], [-128, 127], [0.001, 0.01]] | small-smoke-M=32 \| baseline_kernels: QuantBatchMatmulV3×1 | 7.82 / 1.0 |
| 19 | [[4096, 4096], [4096, 4096], [4096]] | ["int8", "int8", "float32"] | {"bias": null, "offset": null, "output_dtype": "float16", "pertoken_scale": null} | [[-128, 127], [-128, 127], [0.001, 0.01]] | big-M=4096-fp16 \| baseline_kernels: QuantBatchMatmulV3×1 | 287.17 / 194.12 |
| 20 | [[4096, 4096], [4096, 4096], [4096]] | ["int8", "int8", "float32"] | {"bias": null, "offset": null, "output_dtype": "bfloat16", "pertoken_scale": null} | [[-128, 127], [-128, 127], [0.001, 0.01]] | big-M=4096-bf16 \| baseline_kernels: QuantBatchMatmulV3×1 | 310.07 / 194.12 |

### `level3/roi_align` - ROIAlign

| 项 | 内容 |
|---|---|
| difficulty/category | L3 / FusedComposite |
| schema | `roi_align(Tensor x, Tensor boxes, int outputHeight, int outputWidth, float spatial_scale, int sampling_ratio, bool aligned) -> Tensor y` |
| shape_support | x: [B, C, H, W], boxes: [numBoxes, 5] |
| inputs | x: float32/float16 (输入特征图 [B, C, H, W])<br>boxes: float32/float16 (ROI 框 [numBoxes, 5]，每行 (batch_idx, x0, y0, x1, y1)；col 0 为整数值的 batch 索引（同 features dtype）) |
| attrs | outputHeight: int (required=True; 输出高度)<br>outputWidth: int (required=True; 输出宽度)<br>spatial_scale: float (required=True; 空间缩放因子 (用于将 boxes 坐标映射到特征图尺度))<br>sampling_ratio: int (required=False; default=-1; 采样比率 (-1 或 0 表示自动计算))<br>aligned: bool (required=False; default=False; 是否对齐 (aligned=True 时 boxes 坐标偏移 -0.5 像素)) |
| outputs | y: float32/float16 (输出张量 [numBoxes, C, outputHeight, outputWidth]，ROI 对齐结果) |
| golden functions | _bilinear_interpolate(input, roi_batch_ind, y, x, ymask, xmask); _roi_align_fallback(x, boxes, outputHeight, outputWidth, spatial_scale, sampling_ratio, aligned); roi_align(x, boxes, outputHeight, outputWidth, spatial_scale, sampling_ratio, aligned) |
| attr value coverage | aligned: false×15, true×5<br>outputHeight: 7×10, 14×1, 3×1, 1×1, 28×1, 5×1, 11×1, 13×1, ... (+3)<br>outputWidth: 7×10, 14×1, 3×1, 1×1, 28×1, 5×1, 11×1, 13×1, ... (+3)<br>sampling_ratio: 2×14, 1×3, 0×2, 4×1<br>spatial_scale: 0.0625×14, 0.125×3, 0.25×2, 1.0×1 |

| case_id | input_shape | dtype | attrs | value_range | note | baseline_us / t_hw_us |
|---:|---|---|---|---|---|---|
| 1 | [[2, 256, 64, 64], [128, 5]] | ["float16", "float16"] | {"aligned": false, "outputHeight": 7, "outputWidth": 7, "sampling_ratio": 2, "spatial_scale": 0.0625} | [[-1, 1], [-1, 1]] | S-float16-1M-对齐-bilinear-7x7-scale=1/16 \| baseline_kernels: Cast×2 + TransData×1 + ROIAlign×1 | 183.48 / 9.98 |
| 2 | [[2, 256, 128, 128], [128, 5]] | ["float32", "float32"] | {"aligned": false, "outputHeight": 14, "outputWidth": 14, "sampling_ratio": 2, "spatial_scale": 0.0625} | [[-2, 2], [-1, 1]] | L-float32-4M-对齐-bilinear-14x14 \| baseline_kernels: TransData×1 + ROIAlign×1 | 904.26 / 38.7 |
| 3 | [[2, 128, 32, 32], [64, 5]] | ["float32", "float32"] | {"aligned": false, "outputHeight": 7, "outputWidth": 7, "sampling_ratio": 1, "spatial_scale": 0.125} | [[-3, 3], [-1, 1]] | S-float32-256K-对齐-bilinear-7x7-scale=1/8 \| baseline_kernels: TransData×1 + ROIAlign×1 | 40.1 / 1.0 |
| 4 | [[4, 256, 64, 64], [128, 5]] | ["float16", "float16"] | {"aligned": true, "outputHeight": 3, "outputWidth": 3, "sampling_ratio": 0, "spatial_scale": 0.25} | [[-10, 10], [-1, 1]] | S-float16-1M-对齐-bilinear-3x3-scale=1/4-aligned=true \| baseline_kernels: Cast×2 + TransData×1 + ROIAlign×1 | 40.86 / 4.37 |
| 5 | [[2, 128, 128, 128], [128, 5]] | ["float32", "float32"] | {"aligned": false, "outputHeight": 1, "outputWidth": 1, "sampling_ratio": 2, "spatial_scale": 1.0} | [[-100, 100], [-1, 1]] | M-float32-4M-对齐-bilinear-1x1全局池化-scale=1 \| baseline_kernels: TransData×1 + ROIAlign×1 | 40.84 / 8.74 |
| 6 | [[4, 251, 63, 67], [256, 5]] | ["float16", "float16"] | {"aligned": true, "outputHeight": 28, "outputWidth": 28, "sampling_ratio": 4, "spatial_scale": 0.0625} | [[-1000, 1000], [-1, 1]] | M-float16-4M-非对齐-bilinear-28x28-upsampling \| baseline_kernels: Cast×2 + TransData×3 + ROIAlign×1 + Slice×1 | 18488.95 / 1118.19 |
| 7 | [[3, 251, 63, 63], [100, 5]] | ["float16", "float16"] | {"aligned": false, "outputHeight": 7, "outputWidth": 7, "sampling_ratio": 2, "spatial_scale": 0.0625} | [[-0.1, 0.1], [-1, 1]] | S-float16-1M-质数非对齐-bilinear-7x7-微小值域 \| baseline_kernels: Cast×2 + TransData×3 + ROIAlign×1 + Slice×1 | 252.27 / 7.76 |
| 8 | [[2, 257, 65, 65], [97, 5]] | ["float32", "float32"] | {"aligned": true, "outputHeight": 7, "outputWidth": 7, "sampling_ratio": 2, "spatial_scale": 0.0625} | [[-1, 2], [-1, 1]] | S-float32-1M-非对齐-bilinear-7x7-aligned-非对称 \| baseline_kernels: TransData×1 + ROIAlign×1 | 172.82 / 7.36 |
| 9 | [[3, 127, 31, 31], [50, 5]] | ["float32", "float32"] | {"aligned": false, "outputHeight": 5, "outputWidth": 5, "sampling_ratio": 1, "spatial_scale": 0.125} | [[-5, 10], [-1, 1]] | S-float32-300K-质数非对齐-bilinear-5x5-非对称 \| baseline_kernels: TransData×1 + ROIAlign×1 | 29.3 / 1.0 |
| 10 | [[2, 509, 43, 43], [100, 5]] | ["float16", "float16"] | {"aligned": false, "outputHeight": 11, "outputWidth": 11, "sampling_ratio": 2, "spatial_scale": 0.0625} | [[-50, 100], [-1, 1]] | S-float16-2M-质数非对齐-bilinear-11x11 \| baseline_kernels: Cast×2 + TransData×3 + ROIAlign×1 + Slice×1 | 721.21 / 37.7 |
| 11 | [[2, 256, 65, 63], [100, 5]] | ["float16", "float16"] | {"aligned": false, "outputHeight": 7, "outputWidth": 7, "sampling_ratio": 2, "spatial_scale": 0.0625} | [[-65504, 65504], [-1, 1]] | S-float16-1M-非对齐-bilinear-7x7-float16边界值 \| baseline_kernels: Cast×2 + TransData×1 + ROIAlign×1 | 181.96 / 7.84 |
| 12 | [[2, 256, 97, 97], [193, 5]] | ["float32", "float32"] | {"aligned": false, "outputHeight": 13, "outputWidth": 13, "sampling_ratio": 2, "spatial_scale": 0.0625} | [[-88, 88], [-1, 1]] | M-float32-4M-质数非对齐-bilinear-13x13-float32边界值 \| baseline_kernels: TransData×1 + ROIAlign×1 | 1319.57 / 50.32 |
| 13 | [[2, 251, 63, 65], [100, 5]] | ["float32", "float32"] | {"aligned": false, "outputHeight": 7, "outputWidth": 7, "sampling_ratio": 2, "spatial_scale": 0.0625} | [[-Infinity, Infinity], [-1, 1]] | S-float32-2M-非对齐-bilinear-7x7-inf特殊值 \| baseline_kernels: TransData×1 + ROIAlign×1 | 185.58 / 7.41 |
| 14 | [[2, 127, 31, 33], [50, 5]] | ["float16", "float16"] | {"aligned": false, "outputHeight": 7, "outputWidth": 7, "sampling_ratio": 2, "spatial_scale": 0.0625} | [[NaN, NaN], [-1, 1]] | S-float16-258K-非对齐-bilinear-7x7-nan特殊值 \| baseline_kernels: Cast×2 + TransData×3 + ROIAlign×1 + Slice×1 | 130.62 / 1.93 |
| 15 | [[4, 251, 63, 65], [128, 5]] | ["float32", "float32"] | {"aligned": false, "outputHeight": 7, "outputWidth": 7, "sampling_ratio": 2, "spatial_scale": 0.0625} | [[0, 0], [0, 0]] | M-float32-4M-非对齐-bilinear-7x7-零值 \| baseline_kernels: TransData×1 + ROIAlign×1 | 196.36 / 9.49 |
| 16 | [[2, 255, 63, 63], [100, 5]] | ["float16", "float16"] | {"aligned": false, "outputHeight": 7, "outputWidth": 7, "sampling_ratio": 0, "spatial_scale": 0.0625} | [[-0.5, 0.5], [-1, 1]] | S-float16-1M-非对齐-bilinear-7x7-sampling_ratio=auto \| baseline_kernels: Cast×2 + TransData×3 + ROIAlign×1 + Slice×1 | 135.76 / 7.8 |
| 17 | [[3, 511, 31, 31], [50, 5]] | ["float32", "float32"] | {"aligned": true, "outputHeight": 15, "outputWidth": 15, "sampling_ratio": 2, "spatial_scale": 0.125} | [[-1, 3], [-1, 1]] | S-float32-3M-非对齐-bilinear-15x15-upsampling-aligned \| baseline_kernels: TransData×1 + ROIAlign×1 | 859.5 / 34.57 |
| 18 | [[2, 1023, 31, 31], [100, 5]] | ["float32", "float32"] | {"aligned": false, "outputHeight": 7, "outputWidth": 7, "sampling_ratio": 1, "spatial_scale": 0.0625} | [[-1000, 1000], [-1, 1]] | S-float32-2M-非对齐-bilinear-7x7-大值域 \| baseline_kernels: TransData×1 + ROIAlign×1 | 151.02 / 10.03 |
| 19 | [[2, 127, 63, 63], [64, 5]] | ["float16", "float16"] | {"aligned": true, "outputHeight": 4, "outputWidth": 4, "sampling_ratio": 2, "spatial_scale": 0.25} | [[-3, 6], [-1, 1]] | S-float16-1M-非对齐-bilinear-4x4-downsampling-aligned \| baseline_kernels: Cast×2 + TransData×3 + ROIAlign×1 + Slice×1 | 77.84 / 1.05 |
| 20 | [[2, 127, 127, 127], [100, 5]] | ["float32", "float32"] | {"aligned": false, "outputHeight": 21, "outputWidth": 21, "sampling_ratio": 2, "spatial_scale": 0.0625} | [[-20, 40], [-1, 1]] | M-float32-4M-非对齐-bilinear-21x21-非对称大值域 \| baseline_kernels: TransData×1 + ROIAlign×1 | 1057.36 / 33.9 |

### `level3/strided_slice` - StridedSlice

| 项 | 内容 |
|---|---|
| difficulty/category | L3 / LayoutTransform |
| schema | `strided_slice(Tensor x, int[] begin, int[] end, int[] strides, int begin_mask, int end_mask, int ellipsis_mask, int shrink_axis_mask, int new_axis_mask) -> Tensor y` |
| shape_support | 输入维度0-8维 |
| inputs | x: int8/uint8/int32/int64/float16/float32/bfloat16 (输入张量) |
| attrs | begin: int[] (required=True; 切片起始位置数组，长度等于输入维度数)<br>end: int[] (required=True; 切片结束位置数组，长度等于输入维度数)<br>strides: int[] (required=True; 切片步长数组，长度等于输入维度数，支持负数步长)<br>begin_mask: int64_t (begin_mask为二进制掩码，位1表示该维度从0开始，位0使用begin值)<br>end_mask: int64_t (end_mask为二进制掩码，位1表示该维度切到末尾，位0使用end值)<br>ellipsis_mask: int64_t (ellipsis_mask为二进制掩码，位1表示该维度使用省略号标记)<br>shrink_axis_mask: int64_t (shrink_axis_mask为二进制掩码，位1表示该维度被收缩掉（维度大小为1）)<br>new_axis_mask: int64_t (new_axis_mask为二进制掩码，位1表示该位置插入大小为1的新维度) |
| outputs | y: int8/uint8/int32/int64/float16/float32/bfloat16 (输出张量，切片结果) |
| golden functions | strided_slice(x, begin, end, strides, begin_mask, end_mask, ellipsis_mask, shrink_axis_mask, new_axis_mask) |
| attr value coverage | begin: [0, 0]×11, [512, 0]×2, [0]×1, [0, 0, 0]×1, [512, 256]×1, [1024, 512]×1, [0, 1024]×1, [256, 0]×1, ... (+1)<br>begin_mask: 1×1, 3×1<br>ellipsis_mask: 1×1<br>end: [-1, -1]×5, [2048, 2048]×2, [1024, 1024]×2, [524288]×1, [8192, 8192]×1, [500, 500]×1, [100, 100, 100]×1, [512, 256]×1, ... (+6)<br>end_mask: 1×1, 2×1<br>new_axis_mask: 2×2, 1×1<br>shrink_axis_mask: 1×3, 2×1<br>strides: [1, 1]×10, [2, 2]×4, [2]×1, [1, 2]×1, [2, 4]×1, [1, 3]×1, [1, 1, 1]×1, [1, 1, 1, 1]×1 |

| case_id | input_shape | dtype | attrs | value_range | note | baseline_us / t_hw_us |
|---:|---|---|---|---|---|---|
| 1 | [[1048576]] | ["float16"] | {"begin": [0], "end": [524288], "strides": [2]} | [-1, 1] | S-float16-1M-对齐-1D-stride=2 | None / 1.09 |
| 2 | [[2048, 2048]] | ["float32"] | {"begin": [0, 0], "end": [-1, -1], "strides": [1, 1]} | [-2, 2] | M-float32-4M-对齐-2D-全切片 | None / 8.74 |
| 3 | [[4096, 4096]] | ["bfloat16"] | {"begin": [0, 0], "end": [2048, 2048], "strides": [2, 2]} | [-3, 3] | M-bfloat16-16M-对齐-2D-stride=2 | None / 17.48 |
| 4 | [[8192, 8192]] | ["int32"] | {"begin": [0, 0], "end": [-1, -1], "strides": [1, 2]} | [-10000, 10000] | L-int32-67M-对齐-2D-非对称stride | None / 139.81 |
| 5 | [[4096, 8192]] | ["int64"] | {"begin": [0, 0], "end": [8192, 8192], "strides": [2, 2]} | [-100000, 100000] | L-int64-268M-对齐-2D-stride=2 | None / 139.81 |
| 6 | [[8192, 8192]] | ["float32"] | {"begin": [0, 0], "end": [-1, -1], "strides": [2, 4]} | [-1000, 1000] | L-float32-1G-对齐-2D-stride=2,4 | None / 139.81 |
| 7 | [[1023, 1023]] | ["float16"] | {"begin": [0, 0], "end": [-1, -1], "strides": [1, 1]} | [-0.1, 0.1] | S-float16-1M-非对齐-2D-全切片-微小值域 | None / 1.09 |
| 8 | [[1009, 1021]] | ["float32"] | {"begin": [0, 0], "end": [500, 500], "strides": [2, 2]} | [-1, 2] | S-float32-1M-质数非对齐-2D-stride=2-非对称 | None / 2.15 |
| 9 | [[1537, 769]] | ["bfloat16"] | {"begin": [0, 0], "end": [-1, -1], "strides": [1, 3]} | [-5, 10] | S-bfloat16-1M-非对齐-2D-stride=1,3-非对称 | None / 1.23 |
| 10 | [[363, 367, 373]] | ["int32"] | {"begin": [0, 0, 0], "end": [100, 100, 100], "strides": [1, 1, 1]} | [-50, 100] | L-int32-50M-质数非对齐-3D-局部切片 | None / 103.52 |
| 11 | [[1024, 1024]] | ["float16"] | {"begin": [512, 256], "begin_mask": 1, "end": [1024, 1024], "strides": [1, 1]} | [-1, 1] | S-float16-1M-2D-begin_mask=1(维度0从0开始) | None / 1.09 |
| 12 | [[2048, 2048]] | ["float32"] | {"begin": [1024, 512], "begin_mask": 3, "end": [2048, 2048], "strides": [2, 2]} | [-2, 2] | M-float32-4M-2D-begin_mask=3(维度0,1从0开始)-stride=2 | None / 8.74 |
| 13 | [[1024, 1024]] | ["bfloat16"] | {"begin": [0, 0], "end": [512, 256], "end_mask": 1, "strides": [1, 1]} | [-3, 3] | S-bfloat16-1M-2D-end_mask=1(维度0切到末尾) | None / 1.09 |
| 14 | [[1024, 1024]] | ["float16"] | {"begin": [512, 0], "end": [513, 1024], "shrink_axis_mask": 1, "strides": [1, 1]} | [-1, 1] | S-float16-1M-2D-shrink_axis_mask=1(收缩维度0)-输出shape=[1024] | None / 1.09 |
| 15 | [[2048, 2048]] | ["float32"] | {"begin": [0, 1024], "end": [2048, 1025], "shrink_axis_mask": 2, "strides": [1, 1]} | [-2, 2] | M-float32-4M-2D-shrink_axis_mask=2(收缩维度1)-输出shape=[2048] | None / 8.74 |
| 16 | [[512, 512]] | ["bfloat16"] | {"begin": [0, 0], "end": [512, 512], "new_axis_mask": 1, "strides": [1, 1]} | [-3, 3] | S-bfloat16-256K-2D-new_axis_mask=1(在维度0插入新维度)-输出shape=[1,512,512] | None / 1.0 |
| 17 | [[1024, 1024]] | ["int32"] | {"begin": [0, 0], "end": [1024, 1024], "new_axis_mask": 2, "strides": [1, 1]} | [-1000, 1000] | S-int32-1M-2D-new_axis_mask=2(在维度1插入新维度)-输出shape=[1024,1,1024] | None / 2.18 |
| 18 | [[1024, 1024]] | ["float16"] | {"begin": [512, 0], "end": [513, 512], "end_mask": 2, "shrink_axis_mask": 1, "strides": [1, 1]} | [-1, 1] | S-float16-1M-2D-shrink_axis_mask=1+end_mask=2(收缩维度0+维度1切到末尾) | None / 1.09 |
| 19 | [[512, 512]] | ["float32"] | {"begin": [256, 0], "end": [257, 512], "new_axis_mask": 2, "shrink_axis_mask": 1, "strides": [1, 1]} | [-2, 2] | S-float32-256K-2D-shrink_axis_mask=1+new_axis_mask=2(收缩维度0+在维度1插入新维度) | None / 1.0 |
| 20 | [[64, 128, 128, 128]] | ["bfloat16"] | {"begin": [0, 0, 0, 0], "ellipsis_mask": 1, "end": [64, -1, -1, -1], "strides": [1, 1, 1, 1]} | [-3, 3] | L-bfloat16-64M-4D-ellipsis_mask=1(维度0省略号展开中间维度) | None / 139.81 |

### `level3/top_k` - TopK

| 项 | 内容 |
|---|---|
| difficulty/category | L3 / SortSelect |
| schema | `top_k(Tensor x, int k, int dim, bool largest) -> (Tensor y, Tensor idx)` |
| shape_support | 输入1-8维 |
| inputs | x: int8/uint8/int32/int64/float16/float32/bfloat16 (输入张量) |
| attrs | k: int64 (required=True; 返回的topk数量 (取值范围: 1 <= k <= dim_size))<br>dim: int64 (required=True; 排序维度 (取值范围: -ndim ~ ndim-1))<br>largest: bool (required=False; default=True; 是否返回最大值 (false时返回最小值)) |
| outputs | y: int8/uint8/int32/int64/float16/float32/bfloat16 (输出张量，topk值)<br>idx: int64 (输出索引张量，始终为 int64 类型) |
| golden functions | top_k(x, k, dim, largest) |
| attr value coverage | dim: -1×12, 0×4, 1×3, 2×1<br>k: 10×3, 100×3, 256×3, 512×2, 128×2, 64×1, 1024×1, 50×1, ... (+4)<br>largest: true×16, false×4 |

| case_id | input_shape | dtype | attrs | value_range | note | baseline_us / t_hw_us |
|---:|---|---|---|---|---|---|
| 1 | [[1048576]] | ["float16"] | {"dim": -1, "k": 10, "largest": true} | [-1, 1] | S-float16-1M-对齐-1D-k=10-dim=-1-largest | 57.54 / 1.09 |
| 2 | [[2048, 2048]] | ["int8"] | {"dim": -1, "k": 100, "largest": true} | [[-127, 127]] | M-int8-4M-对齐-2D-k=100-dim=-1 | 13832.82 / 2.18 |
| 3 | [[4096, 4096]] | ["bfloat16"] | {"dim": -1, "k": 64, "largest": true} | [-3, 3] | M-bfloat16-16M-对齐-2D-k=64-dim=-1 | 748.24 / 17.48 |
| 4 | [[8192, 8192]] | ["int32"] | {"dim": 0, "k": 256, "largest": true} | [-10000, 10000] | L-int32-67M-对齐-2D-k=256-dim=0 | 172079.51 / 139.81 |
| 5 | [[4096, 8192]] | ["int64"] | {"dim": -1, "k": 512, "largest": false} | [-100000, 100000] | L-int64-268M-对齐-2D-k=512-dim=-1-smallest | 150769.28 / 139.81 |
| 6 | [[8192, 8192]] | ["float32"] | {"dim": 0, "k": 1024, "largest": true} | [-1000, 1000] | L-float32-1G-对齐-2D-k=1024-dim=0 | 4196.85 / 139.81 |
| 7 | [[1023, 1023]] | ["float16"] | {"dim": -1, "k": 10, "largest": true} | [-0.1, 0.1] | S-float16-1M-非对齐-2D-k=10-微小值域 | 54.87 / 1.09 |
| 8 | [[1009, 1021]] | ["float32"] | {"dim": 0, "k": 50, "largest": false} | [-1, 2] | S-float32-1M-质数非对齐-2D-k=50-dim=0-smallest | 123.25 / 2.15 |
| 9 | [[1537, 769]] | ["bfloat16"] | {"dim": -1, "k": 128, "largest": true} | [-5, 10] | S-bfloat16-1M-非对齐-2D-k=128-非对称 | 64.54 / 1.38 |
| 10 | [[363, 367, 373]] | ["int32"] | {"dim": 1, "k": 20, "largest": true} | [-50, 100] | L-int32-50M-质数非对齐-3D-k=20-dim=1 | 122618.87 / 103.52 |
| 11 | [[2049, 513]] | ["float16"] | {"dim": -1, "k": 256, "largest": true} | [-65504, 65504] | S-float16-1M-非对齐-2D-k=256-float16边界值 | 62.08 / 1.09 |
| 12 | [[3, 7, 13, 4001]] | ["float32"] | {"dim": -1, "k": 2000, "largest": true} | [-88, 88] | S-float32-1M-质数非对齐-4D-k=2000-float32边界值 | 62.09 / 2.28 |
| 13 | [[2, 7, 256, 256]] | ["bfloat16"] | {"dim": 1, "k": 7, "largest": false} | [-0.01, 0.01] | S-bfloat16-917K-对齐-4D-k=7-dim=1-smallest-微小值域 | 801.85 / 1.43 |
| 14 | [[1000003]] | ["float32"] | {"dim": -1, "k": 100, "largest": true} | [-Infinity, Infinity] | S-float32-1M-质数非对齐-1D-k=100-inf特殊值 | 59.41 / 2.08 |
| 15 | [[11, 13, 17, 67, 67]] | ["float16"] | {"dim": 2, "k": 17, "largest": true} | [NaN, NaN] | M-float16-10M-质数非对齐-5D-k=17-dim=2-nan特殊值 | 3571.78 / 17.05 |
| 16 | [[3, 7, 11, 13, 1013]] | ["int64"] | {"dim": -1, "k": 10, "largest": true} | [0, 0] | M-int64-3M-质数非对齐-5D-k=10-零值 | 1335.07 / 12.68 |
| 17 | [[512, 2049]] | ["float32"] | {"dim": -1, "k": 512, "largest": true} | [-0.5, 0.5] | S-float32-1M-非对齐-2D-k=512-微小值域 | 62.6 / 2.19 |
| 18 | [[255, 8193]] | ["bfloat16"] | {"dim": 0, "k": 128, "largest": false} | [-1, 3] | S-bfloat16-2M-非对齐-2D-k=128-dim=0-smallest | 179.58 / 2.44 |
| 19 | [[4097, 511]] | ["uint8"] | {"dim": -1, "k": 256, "largest": true} | [[0, 255]] | S-uint8-2M-非对齐-2D-k=256-大值域 | 31384.27 / 1.09 |
| 20 | [[2, 511, 2049]] | ["float16"] | {"dim": 1, "k": 100, "largest": true} | [-3, 6] | S-float16-2M-非对齐-3D-k=100-dim=1-非对称中值域 | 167.24 / 2.18 |

### `level3/transpose` - Transpose

| 项 | 内容 |
|---|---|
| difficulty/category | L3 / LayoutTransform |
| schema | `transpose(Tensor x, int[] perm) -> Tensor y` |
| shape_support | 输入维度<=8维 |
| inputs | x: float16/float32/bfloat16/int8/int16/int32/int64 (输入张量) |
| attrs | perm: int[] (维度置换顺序) |
| outputs | y: float16/float32/bfloat16/int8/int16/int32/int64 (输出张量，转置后的结果) |
| golden functions | transpose(x, perm) |
| attr value coverage | perm: [1, 0]×11, [0, 2, 1, 3]×2, [4, 3, 2, 1, 0]×2, [0, 2, 3, 1]×1, [2, 0, 1]×1, [0, 3, 1, 2]×1, [0, 1, 3, 2]×1, [2, 1, 0]×1 |

| case_id | input_shape | dtype | attrs | value_range | note | baseline_us / t_hw_us |
|---:|---|---|---|---|---|---|
| 1 | [[64, 32, 512, 128]] | ["float16"] | {"perm": [0, 2, 1, 3]} | [-1, 1] | M-float16-16M-对齐-4D-Attention-BSHD转BHSD \| baseline_kernels: Transpose×1 | 978.82 / 1.09 |
| 2 | [[2048, 2048]] | ["float32"] | {"perm": [1, 0]} | [-2, 2] | M-float32-4M-对齐-2D-矩阵转置 \| baseline_kernels: Transpose×1 | 40.32 / 8.74 |
| 3 | [[4096, 4096]] | ["bfloat16"] | {"perm": [1, 0]} | [-3, 3] | M-bfloat16-16M-对齐-2D-矩阵转置 \| baseline_kernels: Transpose×1 | 70.641 / 17.48 |
| 4 | [[8192, 8192]] | ["int32"] | {"perm": [1, 0]} | [-10000, 10000] | L-int32-67M-对齐-2D-矩阵转置-中值域 \| baseline_kernels: Transpose×1 | 555.031 / 139.81 |
| 5 | [[4096, 8192]] | ["int64"] | {"perm": [1, 0]} | [-100000, 100000] | L-int64-268M-对齐-2D-矩阵转置-大值域 \| baseline_kernels: Transpose×1 | 814.896 / 139.81 |
| 6 | [[2, 9, 256, 256]] | ["int16"] | {"perm": [0, 2, 3, 1]} | [-1000, 1000] | S-int16-1.2M-对齐-4D-NCHW转NHWC \| baseline_kernels: Transpose×1 | 14.9 / 1.23 |
| 7 | [[1023, 1023]] | ["float16"] | {"perm": [1, 0]} | [-0.1, 0.1] | S-float16-1M-非对齐-2D-微小值域 \| baseline_kernels: Transpose×1 | 29.32 / 1.09 |
| 8 | [[1009, 1021]] | ["float32"] | {"perm": [1, 0]} | [-1, 2] | S-float32-1M-质数非对齐-2D-非对称 \| baseline_kernels: Transpose×1 | 33.08 / 2.15 |
| 9 | [[1537, 769]] | ["bfloat16"] | {"perm": [1, 0]} | [-5, 10] | S-bfloat16-1M-非对齐-2D-非对称 \| baseline_kernels: Transpose×1 | 25.3 / 1.23 |
| 10 | [[363, 367, 373]] | ["int32"] | {"perm": [2, 0, 1]} | [-50, 100] | L-int32-50M-质数非对齐-3D-循环置换 \| baseline_kernels: Transpose×1 | 651.273 / 103.52 |
| 11 | [[2049, 513]] | ["float16"] | {"perm": [1, 0]} | [-65504, 65504] | S-float16-1M-非对齐-2D-float16边界值 \| baseline_kernels: Transpose×1 | 22.66 / 1.09 |
| 12 | [[3, 7, 13, 4001]] | ["float32"] | {"perm": [0, 3, 1, 2]} | [-88, 88] | S-float32-1M-质数非对齐-4D-float32边界值 \| baseline_kernels: Transpose×1 | 27.381 / 2.28 |
| 13 | [[2, 7, 256, 256]] | ["bfloat16"] | {"perm": [0, 1, 3, 2]} | [-0.01, 0.01] | S-bfloat16-917K-对齐-4D-后两维交换-微小值域 \| baseline_kernels: Transpose×1 | 15.2 / 1.0 |
| 14 | [[2, 511, 7, 127]] | ["float32"] | {"perm": [0, 2, 1, 3]} | [-Infinity, Infinity] | S-float32-7M-质数非对齐-4D-Attention-BSHD转BHSD-inf特殊值 \| baseline_kernels: Transpose×1 | 85.961 / 2.08 |
| 15 | [[11, 13, 17, 67, 67]] | ["float16"] | {"perm": [4, 3, 2, 1, 0]} | [NaN, NaN] | M-float16-10M-质数非对齐-5D-全反转-nan特殊值 \| baseline_kernels: Transpose×1 | 124.703 / 11.37 |
| 16 | [[3, 7, 11, 13, 1013]] | ["int64"] | {"perm": [4, 3, 2, 1, 0]} | [0, 0] | M-int64-3M-质数非对齐-5D-全反转-零值 \| baseline_kernels: Transpose×1 | 94.642 / 12.68 |
| 17 | [[512, 2049]] | ["float32"] | {"perm": [1, 0]} | [-0.5, 0.5] | S-float32-1M-非对齐-2D-细长-微小值域 \| baseline_kernels: Transpose×1 | 26.44 / 2.19 |
| 18 | [[255, 8193]] | ["bfloat16"] | {"perm": [1, 0]} | [-1, 3] | S-bfloat16-2M-非对齐-2D-非对称 \| baseline_kernels: Transpose×1 | 33.901 / 2.18 |
| 19 | [[4097, 511]] | ["int8"] | {"perm": [1, 0]} | [-128, 127] | S-int8-2M-非对齐-2D-int8全范围 \| baseline_kernels: Transpose×1 | 238.484 / 1.09 |
| 20 | [[2, 511, 2049]] | ["float16"] | {"perm": [2, 1, 0]} | [-3, 6] | S-float16-2M-非对齐-3D-全反转-非对称中值域 \| baseline_kernels: Transpose×1 | 47.181 / 2.18 |

### `level3/unique` - Unique

| 项 | 内容 |
|---|---|
| difficulty/category | L3 / SortSelect |
| schema | `unique(Tensor x, bool return_inverse) -> (Tensor y, Tensor inverse)` |
| shape_support | 输入 ND 格式 |
| inputs | x: bfloat16/float16/float32/int8/int32/int64/uint8 (输入张量) |
| attrs | return_inverse: bool (required=False; default=False; 是否返回逆索引，用于重建原始张量) |
| outputs | y: bfloat16/float16/float32/int8/int32/int64/uint8 (输出张量，唯一值)<br>inverse: int64 (逆索引，满足 x = y[inverse]) |
| golden functions | unique(x, return_inverse) |
| attr value coverage | return_inverse: false×11, true×9 |

| case_id | input_shape | dtype | attrs | value_range | note | baseline_us / t_hw_us |
|---:|---|---|---|---|---|---|
| 1 | [[1048576]] | ["float16"] | {"return_inverse": false} | [-1, 1] | S-float16-1M-对齐-1D-无逆索引 | 41008.78 / 1.84 |
| 2 | [[2048, 2048]] | ["float32"] | {"return_inverse": true} | [-2, 2] | M-float32-4M-对齐-2D-带逆索引 | 9977178.7 / 17.48 |
| 3 | [[4096, 4096]] | ["bfloat16"] | {"return_inverse": false} | [-3, 3] | M-bfloat16-16M-对齐-2D-无逆索引 | 367944.16 / 69.91 |
| 4 | [[8192, 8192]] | ["int32"] | {"return_inverse": true} | [-10000, 10000] | L-int32-67M-对齐-2D-带逆索引-中值域 | 2604790.83 / 349.43 |
| 5 | [[4096, 8192]] | ["int64"] | {"return_inverse": false} | [-100000, 100000] | L-int64-33M元素-256MB-对齐-2D-无逆索引-大值域 | 1064174.66 / 290.81 |
| 6 | [[16384, 16384]] | ["uint8"] | {"return_inverse": true} | [0, 255] | L-uint8-268M元素-对齐-2D-带逆索引-全范围 | 4739643.14 / 1188.29 |
| 7 | [[1023, 1023]] | ["float16"] | {"return_inverse": false} | [-0.1, 0.1] | S-float16-1M-非对齐-2D-微小值域 | 40249.46 / 1.83 |
| 8 | [[1009, 1021]] | ["float32"] | {"return_inverse": true} | [-1, 2] | S-float32-1M-质数非对齐-2D-非对称-带逆索引 | 2281554.69 / 3.94 |
| 9 | [[1537, 769]] | ["bfloat16"] | {"return_inverse": false} | [-5, 10] | S-bfloat16-1M-非对齐-2D-非对称 | 19161.66 / 4.17 |
| 10 | [[363, 367, 373]] | ["int8"] | {"return_inverse": true} | [-128, 127] | M-int8-50M-质数非对齐-3D-int8全范围-带逆索引 | 1008661.79 / 162.93 |
| 11 | [[2049, 513]] | ["float16"] | {"return_inverse": false} | [-65504, 65504] | S-float16-1M-非对齐-2D-float16边界值 | 35441.71 / 1.84 |
| 12 | [[3, 7, 13, 4001]] | ["float32"] | {"return_inverse": true} | [-88, 88] | S-float32-1M-质数非对齐-4D-exp溢出边界-带逆索引 | 1904639.46 / 4.2 |
| 13 | [[2, 7, 256, 256]] | ["bfloat16"] | {"return_inverse": false} | [-0.01, 0.01] | S-bfloat16-917K-对齐-4D-微小值域 | 19281.56 / 3.18 |
| 14 | [[1000003]] | ["float32"] | {"return_inverse": false} | [-Infinity, Infinity] | S-float32-1M-质数非对齐-1D-inf特殊值 | 457725.47 / 3.49 |
| 15 | [[11, 13, 17, 67, 67]] | ["float16"] | {"return_inverse": true} | [-Infinity, Infinity] | M-float16-10M-质数非对齐-5D-inf极值-带逆索引 | 610030.82 / 27.2 |
| 16 | [[3, 7, 11, 13, 1013]] | ["int32"] | {"return_inverse": false} | [0, 0] | M-int32-3M-质数非对齐-5D-零值 | 37461.72 / 11.36 |
| 17 | [[512, 2049]] | ["float32"] | {"return_inverse": true} | [-0.5, 0.5] | S-float32-1M-非对齐-2D-细长-微小值域-带逆索引 | 2767875.76 / 4.02 |
| 18 | [[255, 8193]] | ["bfloat16"] | {"return_inverse": false} | [-1, 3] | S-bfloat16-2M-非对齐-2D-非对称 | 60138.72 / 7.66 |
| 19 | [[4097, 511]] | ["int64"] | {"return_inverse": true} | [-1000, 1000] | M-int64-2M-非对齐-2D-大值域-带逆索引 | 72620.34 / 16.02 |
| 20 | [[2, 511, 2049]] | ["float16"] | {"return_inverse": false} | [-3, 6] | S-float16-2M-非对齐-3D-非对称中值域 | 45153.47 / 3.83 |

### `level3/weight_quant_batch_matmul` - WeightQuantBatchMatmul

| 项 | 内容 |
|---|---|
| difficulty/category | L3 / Contraction |
| schema | `weight_quant_batch_matmul(Tensor x, Tensor weight, Tensor antiquantScale, Tensor? antiquantOffset=None, Tensor? bias=None) -> Tensor y` |
| shape_support | x: [M, K], weight: [K, N], antiquantScale: [N], y: [M, N] |
| inputs | x: float16/bfloat16 (左输入矩阵，shape 为 [M, K])<br>weight: int8 (右输入矩阵（量化权重），shape 为 [K, N])<br>antiquantScale: float16/bfloat16 (反量化scale参数，shape 为 [N] 或 [1, N])<br>antiquantOffset: float16/bfloat16 (反量化offset参数（可选），shape 与 antiquantScale 相同)<br>bias: float16/float32 (偏置张量（可选），shape 为 [N] 或 [1, N]；x=float16 时为 float16，x=bfloat16 时为 float32) |
| attrs | - |
| outputs | y: float16/bfloat16 (输出张量，shape 为 [M, N]) |
| golden functions | weight_quant_batch_matmul(x, weight, antiquantScale, antiquantOffset, bias) |
| attr value coverage | - |

| case_id | input_shape | dtype | attrs | value_range | note | baseline_us / t_hw_us |
|---:|---|---|---|---|---|---|
| 1 | [[1, 2048], [2048, 2048], [2048], [2048], [2048]] | ["float16", "int8", "float16", "float16", "float16"] | {} | [[-1, 1], [-128, 127], [0.001, 0.1], [-0.1, 0.1], [-0.1, 0.1]] | M=1-K=2048-N=2048-fp16-2k*2k-attnO-基线 | 18.8 / 2.19 |
| 2 | [[4, 2048], [2048, 4096], [4096], [4096], [4096]] | ["bfloat16", "int8", "bfloat16", "bfloat16", "float32"] | {} | [[-1, 1], [-128, 127], [0.001, 0.1], [-0.1, 0.1], [-0.1, 0.1]] | M=4-K=2048-N=4096-bf16-小模型-FFN-up | 22.821 / 4.38 |
| 3 | [[8, 4096], [4096, 2048], [2048]] | ["float16", "int8", "float16"] | {} | [[-1, 1], [-128, 127], [0.001, 0.1]] | M=8-K=4096-N=2048-fp16-小模型-FFN-down-无offset无bias | 29.321 / 4.4 |
| 4 | [[1, 2048], [2048, 1408], [1408], [1408]] | ["float16", "int8", "float16", "float16"] | {} | [[-1, 1], [-128, 127], [0.001, 0.1], [-0.1, 0.1]] | M=1-K=2048-N=1408-fp16-Qwen1.5-MoE-A2.7B-routed-expert-有offset无bias | 22.88 / 1.5 |
| 5 | [[2, 5120], [5120, 1536], [1536], [1536], [1536]] | ["bfloat16", "int8", "bfloat16", "bfloat16", "float32"] | {} | [[-1, 1], [-128, 127], [0.001, 0.1], [-0.1, 0.1], [-0.1, 0.1]] | M=2-K=5120-N=1536-bf16-DeepSeek-V2-routed-expert | 37.581 / 4.11 |
| 6 | [[4, 7168], [7168, 2048], [2048], [2048], [2048]] | ["float16", "int8", "float16", "float16", "float16"] | {} | [[-1, 1], [-128, 127], [0.001, 0.1], [-0.1, 0.1], [-0.1, 0.1]] | M=4-K=7168-N=2048-fp16-DeepSeek-V3-routed-expert | 42.141 / 7.68 |
| 7 | [[8, 4096], [4096, 6400], [6400], null, [6400]] | ["bfloat16", "int8", "bfloat16", null, "float32"] | {} | [[-1, 1], [-128, 127], [0.001, 0.1], null, [-0.1, 0.1]] | M=8-K=4096-N=6400-bf16-Phi-3.5-MoE-expert-无offset有bias | 44.56 / 13.69 |
| 8 | [[1, 4096], [4096, 4096], [4096], [4096], [4096]] | ["float16", "int8", "float16", "float16", "float16"] | {} | [[-1, 1], [-128, 127], [0.001, 0.1], [-0.1, 0.1], [-0.1, 0.1]] | M=1-K=4096-N=4096-fp16-LLaMA-7B-attnO-single-decode | 33.181 / 8.74 |
| 9 | [[2, 4096], [4096, 12288], [12288], [12288], [12288]] | ["bfloat16", "int8", "bfloat16", "bfloat16", "float32"] | {} | [[-1, 1], [-128, 127], [0.001, 0.1], [-0.1, 0.1], [-0.1, 0.1]] | M=2-K=4096-N=12288-bf16-LLaMA-7B-QKV-MHA | 56.441 / 26.22 |
| 10 | [[4, 4096], [4096, 6144], [6144], [6144]] | ["float16", "int8", "float16", "float16"] | {} | [[-1, 1], [-128, 127], [0.001, 0.1], [-0.1, 0.1]] | M=4-K=4096-N=6144-fp16-LLaMA3-8B-GQA-QKV-有offset无bias | 45.661 / 13.12 |
| 11 | [[8, 3584], [3584, 4608], [4608], [4608], [4608]] | ["bfloat16", "int8", "bfloat16", "bfloat16", "float32"] | {} | [[-1, 1], [-128, 127], [0.001, 0.1], [-0.1, 0.1], [-0.1, 0.1]] | M=8-K=3584-N=4608-bf16-Qwen2-7B-GQA-QKV | 38.44 / 8.63 |
| 12 | [[16, 4096], [4096, 11008], [11008], [11008]] | ["float16", "int8", "float16", "float16"] | {} | [[-1, 1], [-128, 127], [0.001, 0.1], [-0.1, 0.1]] | M=16-K=4096-N=11008-fp16-LLaMA-7B-FFN-gate-up-有offset无bias | 59.682 / 23.55 |
| 13 | [[32, 11008], [11008, 4096], [4096], [4096], [4096]] | ["bfloat16", "int8", "bfloat16", "bfloat16", "float32"] | {} | [[-1, 1], [-128, 127], [0.001, 0.1], [-0.1, 0.1], [-0.1, 0.1]] | M=32-K=11008-N=4096-bf16-LLaMA-7B-FFN-down | 86.802 / 23.85 |
| 14 | [[64, 4096], [4096, 14336], [14336]] | ["float16", "int8", "float16"] | {} | [[-1, 1], [-128, 127], [0.001, 0.1]] | M=64-K=4096-N=14336-fp16-Qwen2-7B-FFN-gate-无offset无bias | 106.282 / 30.86 |
| 15 | [[96, 5120], [5120, 13824], [13824], null, [13824]] | ["bfloat16", "int8", "bfloat16", null, "float32"] | {} | [[-1, 1], [-128, 127], [0.001, 0.1], null, [-0.1, 0.1]] | M=96-K=5120-N=13824-bf16-LLaMA-13B-FFN-gate-up-无offset有bias | 134.183 / 38.39 |
| 16 | [[128, 5120], [5120, 5120], [5120], [5120], [5120]] | ["float16", "int8", "float16", "float16", "float16"] | {} | [[-1, 1], [-128, 127], [0.001, 0.1], [-0.1, 0.1], [-0.1, 0.1]] | M=128-K=5120-N=5120-fp16-LLaMA-13B-attnO-decode-边界 | 75.662 / 18.96 |
| 17 | [[64, 14336], [14336, 4096], [4096], [4096]] | ["bfloat16", "int8", "bfloat16", "bfloat16"] | {} | [[-1, 1], [-128, 127], [0.001, 0.1], [-0.1, 0.1]] | M=64-K=14336-N=4096-bf16-Qwen2-7B-FFN-down-有offset无bias | 128.483 / 31.54 |
| 18 | [[1, 8192], [8192, 8192], [8192], [8192], [8192]] | ["bfloat16", "int8", "bfloat16", "bfloat16", "float32"] | {} | [[-1, 1], [-128, 127], [0.001, 0.1], [-0.1, 0.1], [-0.1, 0.1]] | M=1-K=8192-N=8192-bf16-LLaMA-70B-attnO-single-decode | 73.041 / 34.96 |
| 19 | [[8, 8192], [8192, 10240], [10240], [10240]] | ["float16", "int8", "float16", "float16"] | {} | [[-1, 1], [-128, 127], [0.001, 0.1], [-0.1, 0.1]] | M=8-K=8192-N=10240-fp16-LLaMA-70B-GQA-QKV-有offset无bias | 90.642 / 43.76 |
| 20 | [[32, 28672], [28672, 8192], [8192], [8192], [8192]] | ["bfloat16", "int8", "bfloat16", "bfloat16", "float32"] | {} | [[-1, 1], [-128, 127], [0.001, 0.1], [-0.1, 0.1], [-0.1, 0.1]] | M=32-K=28672-N=8192-bf16-LLaMA-70B-FFN-down-最大K | 281.605 / 123.29 |

### `level4/gqa` - GQA

| 项 | 内容 |
|---|---|
| difficulty/category | L4 / FusedComposite |
| schema | `gqa(Tensor query, Tensor key, Tensor value, float scaleValue=-1.0, bool is_causal=False) -> Tensor y` |
| shape_support | query [B, S, N_q, D]，key/value [B, S_kv, N_kv, D]，N_q 整除 N_kv |
| inputs | query: float16/bfloat16 (查询张量（已分头），N_q 个 query head)<br>key: float16/bfloat16 (键张量（已分头），N_kv 个 KV head)<br>value: float16/bfloat16 (值张量（已分头），N_kv 个 KV head) |
| attrs | scaleValue: float (required=False; default=-1.0; 缩放因子，<=0 时自动使用 1/sqrt(D))<br>is_causal: bool (required=False; default=False; 是否启用因果掩码（右下角对齐），True 时仅计算 attention 矩阵中 j <= i + (S_kv - S) 的位置) |
| outputs | y: float16/bfloat16 (注意力输出张量) |
| golden functions | gqa(query, key, value, scaleValue, is_causal) |
| attr value coverage | is_causal: true×10, false×10<br>scaleValue: -1.0×19, 0.08838×1 |

| case_id | input_shape | dtype | attrs | value_range | note | baseline_us / t_hw_us |
|---:|---|---|---|---|---|---|
| 1 | [[2, 128, 32, 128], [2, 128, 8, 128], [2, 128, 8, 128]] | ["float16", "float16", "float16"] | {"is_causal": true, "scaleValue": -1.0} | [-1, 1] | S-float16-B2S128Nq32Nkv8D128-G4-prefill-causal \| baseline_kernels: FusedInferAttentionScore×1 | 41.98 / 1.64 |
| 2 | [[2, 128, 48, 128], [2, 128, 4, 128], [2, 128, 4, 128]] | ["float16", "float16", "float16"] | {"is_causal": false, "scaleValue": -1.0} | [-1, 1] | S-float16-B2S128Nq48Nkv4D128-G12-prefill \| baseline_kernels: FusedInferAttentionScore×1 | 40.0 / 2.27 |
| 3 | [[2, 128, 128, 128], [2, 128, 8, 128], [2, 128, 8, 128]] | ["float16", "float16", "float16"] | {"is_causal": true, "scaleValue": -1.0} | [-1, 1] | S-float16-B2S128Nq128Nkv8D128-G16-prefill-causal \| baseline_kernels: FusedInferAttentionScore×1 | 71.84 / 4.92 |
| 4 | [[4, 256, 64, 128], [4, 256, 8, 128], [4, 256, 8, 128]] | ["bfloat16", "bfloat16", "bfloat16"] | {"is_causal": false, "scaleValue": -1.0} | [-1, 1] | M-bfloat16-B4S256Nq64Nkv8D128-G8-prefill \| baseline_kernels: FusedInferAttentionScore×1 | 103.72 / 24.27 |
| 5 | [[2, 128, 32, 256], [2, 128, 8, 256], [2, 128, 8, 256]] | ["float16", "float16", "float16"] | {"is_causal": true, "scaleValue": -1.0} | [-1, 1] | S-float16-B2S128Nq32Nkv8D256-G4-D256-causal \| baseline_kernels: FusedInferAttentionScore×1 | 48.76 / 3.28 |
| 6 | [[2, 256, 128, 256], [2, 256, 8, 256], [2, 256, 8, 256]] | ["bfloat16", "bfloat16", "bfloat16"] | {"is_causal": true, "scaleValue": -1.0} | [-1, 1] | M-bfloat16-B2S256Nq128Nkv8D256-G16-D256-causal \| baseline_kernels: FusedInferAttentionScore×1 | 175.65 / 24.36 |
| 7 | [[2, 128, 32, 128], [2, 256, 8, 128], [2, 256, 8, 128]] | ["bfloat16", "bfloat16", "bfloat16"] | {"is_causal": false, "scaleValue": -1.0} | [-1, 1] | S-bfloat16-B2Sq128Skv256Nq32Nkv8D128-G4-cross \| baseline_kernels: FusedInferAttentionScore×1 | 44.54 / 3.03 |
| 8 | [[4, 1024, 32, 128], [4, 1024, 8, 128], [4, 1024, 8, 128]] | ["float16", "float16", "float16"] | {"is_causal": true, "scaleValue": -1.0} | [-1, 1] | L-float16-B4S1024Nq32Nkv8D128-G4-long-prefill-causal \| baseline_kernels: FusedInferAttentionScore×1 | 389.69 / 97.16 |
| 9 | [[4, 512, 64, 128], [4, 512, 8, 128], [4, 512, 8, 128]] | ["bfloat16", "bfloat16", "bfloat16"] | {"is_causal": false, "scaleValue": -1.0} | [-1, 1] | L-bfloat16-B4S512Nq64Nkv8D128-G8-long-prefill \| baseline_kernels: FusedInferAttentionScore×1 | 257.79 / 97.06 |
| 10 | [[4, 512, 128, 128], [4, 512, 8, 128], [4, 512, 8, 128]] | ["bfloat16", "bfloat16", "bfloat16"] | {"is_causal": true, "scaleValue": -1.0} | [-1, 1] | L-bfloat16-B4S512Nq128Nkv8D128-G16-long-prefill-causal \| baseline_kernels: FusedInferAttentionScore×1 | 685.34 / 97.25 |
| 11 | [[16, 1, 32, 128], [16, 2048, 8, 128], [16, 2048, 8, 128]] | ["float16", "float16", "float16"] | {"is_causal": false, "scaleValue": -1.0} | [-1, 1] | L-float16-B16S1Skv2048Nq32Nkv8D128-G4-decode \| baseline_kernels: FusedInferAttentionScore×1 | 146.06 / 69.97 |
| 12 | [[16, 1, 96, 128], [16, 2048, 8, 128], [16, 2048, 8, 128]] | ["bfloat16", "bfloat16", "bfloat16"] | {"is_causal": false, "scaleValue": -1.0} | [-1, 1] | L-bfloat16-B16S1Skv2048Nq96Nkv8D128-G12-decode \| baseline_kernels: FusedInferAttentionScore×1 | 145.54 / 70.11 |
| 13 | [[60, 1, 32, 128], [60, 2048, 8, 128], [60, 2048, 8, 128]] | ["float16", "float16", "float16"] | {"is_causal": false, "scaleValue": -1.0} | [-1, 1] | L-float16-B60S1Skv2048Nq32Nkv8D128-G4-decode-large-batch \| baseline_kernels: FusedInferAttentionScore×1 | 488.29 / 262.4 |
| 14 | [[128, 1, 128, 128], [128, 512, 8, 128], [128, 512, 8, 128]] | ["float16", "float16", "float16"] | {"is_causal": false, "scaleValue": -1.0} | [-1, 1] | L-float16-B128S1Skv4096Nq128Nkv8D128-G16-decode-large-batch \| baseline_kernels: FusedInferAttentionScore×1 | 290.79 / 141.99 |
| 15 | [[60, 1, 32, 256], [60, 1024, 8, 256], [60, 1024, 8, 256]] | ["float16", "float16", "float16"] | {"is_causal": false, "scaleValue": -1.0} | [-1, 1] | L-float16-B60S1Skv2048Nq32Nkv8D256-G4-decode-large-batch-D256 \| baseline_kernels: FusedInferAttentionScore×1 | 433.87 / 262.66 |
| 16 | [[60, 2, 32, 128], [60, 2048, 8, 128], [60, 2048, 8, 128]] | ["float16", "float16", "float16"] | {"is_causal": true, "scaleValue": -1.0} | [-1, 1] | L-float16-B60Sq2Skv2048Nq32Nkv8D128-G4-MTP-large-batch-causal \| baseline_kernels: FusedInferAttentionScore×1 | 443.29 / 262.66 |
| 17 | [[128, 4, 128, 128], [128, 512, 8, 128], [128, 512, 8, 128]] | ["float16", "float16", "float16"] | {"is_causal": true, "scaleValue": -1.0} | [-1, 1] | L-float16-B128Sq4Skv4096Nq128Nkv8D128-G16-MTP-large-batch-causal \| baseline_kernels: FusedInferAttentionScore×1 | 413.25 / 148.55 |
| 18 | [[2, 128, 32, 128], [2, 128, 1, 128], [2, 128, 1, 128]] | ["float16", "float16", "float16"] | {"is_causal": false, "scaleValue": -1.0} | [-1, 1] | S-float16-B2S128Nq32Nkv1D128-G32-MQA-degenerate \| baseline_kernels: FusedInferAttentionScore×1 | 38.6 / 1.52 |
| 19 | [[2, 128, 32, 128], [2, 128, 32, 128], [2, 128, 32, 128]] | ["bfloat16", "bfloat16", "bfloat16"] | {"is_causal": true, "scaleValue": -1.0} | [-1, 1] | S-bfloat16-B2S128Nq32Nkv32D128-G1-MHA-degenerate-causal \| baseline_kernels: FusedInferAttentionScore×1 | 45.11 / 3.28 |
| 20 | [[2, 128, 32, 128], [2, 128, 8, 128], [2, 128, 8, 128]] | ["bfloat16", "bfloat16", "bfloat16"] | {"is_causal": true, "scaleValue": 0.08838} | [-1, 1] | S-bfloat16-B2S128Nq32Nkv8D128-G4-explicit-scale-causal \| baseline_kernels: FusedInferAttentionScore×1 | 41.8 / 1.64 |

### `level4/grouped_matmul_swiglu_quant` - GroupedMatmulSwigluQuant

| 项 | 内容 |
|---|---|
| difficulty/category | L4 / FusedComposite |
| schema | `grouped_matmul_swiglu_quant(Tensor x, Tensor weight, Tensor weight_scale, Tensor x_scale, Tensor group_list) -> (Tensor y, Tensor y_scale)` |
| shape_support | x: [M, K], weight: [E, K, N], weight_scale: [E, N], x_scale: [M]; 输出 y: [M, N/2], y_scale: [M] |
| inputs | x: int8 (矩阵乘法左矩阵（激活，已完成 per-token 量化），支持非连续 Tensor)<br>weight: int8 (矩阵乘法右矩阵（权重），FRACTAL_NZ 格式)<br>weight_scale: float32 (权重反量化因子（per-channel）)<br>x_scale: float32 (激活 per-token 反量化因子) |
| attrs | group_list: Tensor (required=True; 每个专家的 token 累计和（cumsum），shape [E]，int32/int64) |
| outputs | y: int8 (SwiGLU 后的 per-token int8 量化输出)<br>y_scale: float32 (输出 per-token 反量化因子) |
| golden functions | grouped_matmul_swiglu_quant(x, weight, weight_scale, x_scale, group_list) |
| attr value coverage | group_list: [128, 256, 384, 512]×4, [128, 256, 384, 512, 640, 768, 896, 1024]×3, [16, 32, 48, 64, 80, 96, 112, 128]×1, [32, 64, 96, 128, 160, 192, 224, 256]×1, [256, 512, 768, 1024, 1280, 1536, 1792, 2048]×1, [512, 1024, 1536, 2048, 2560, 3072, 3584, 4096]×1, [307, 337, 367, 396, 425, 454, 483, 512]×1, [22, 44, 44, 65, 86, 86, 107, 128]×1, ... (+7) |

| case_id | input_shape | dtype | attrs | value_range | note | baseline_us / t_hw_us |
|---:|---|---|---|---|---|---|
| 1 | [[128, 7168], [8, 7168, 4096], [8, 4096], [128]] | ["int8", "int8", "float32", "float32"] | {"group_list": [16, 32, 48, 64, 80, 96, 112, 128]} | [[-128, 127], [-128, 127], [0.001, 0.01], [0.001, 0.01]] | L-DSv3-EP16-per-card-decode-M=128-E=8-K=7168-N=4096-balanced(~16/expert) \| baseline_kernels: TransData×1 + GroupedMatmulSwigluQuantV2×1 | 772.76 / 122.88 |
| 2 | [[256, 7168], [8, 7168, 4096], [8, 4096], [256]] | ["int8", "int8", "float32", "float32"] | {"group_list": [32, 64, 96, 128, 160, 192, 224, 256]} | [[-128, 127], [-128, 127], [0.001, 0.01], [0.001, 0.01]] | L-DSv3-EP16-per-card-decode-M=256-E=8-K=7168-N=4096-balanced(~32/expert) \| baseline_kernels: TransData×1 + GroupedMatmulSwigluQuantV2×1 | 773.95 / 123.36 |
| 3 | [[1024, 7168], [8, 7168, 4096], [8, 4096], [1024]] | ["int8", "int8", "float32", "float32"] | {"group_list": [128, 256, 384, 512, 640, 768, 896, 1024]} | [[-128, 127], [-128, 127], [0.001, 0.01], [0.001, 0.01]] | L-DSv3-EP16-per-card-prefill-M=1024-E=8-K=7168-N=4096-balanced(~128/expert) \| baseline_kernels: TransData×1 + GroupedMatmulSwigluQuantV2×1 | 824.66 / 126.23 |
| 4 | [[2048, 7168], [8, 7168, 4096], [8, 4096], [2048]] | ["int8", "int8", "float32", "float32"] | {"group_list": [256, 512, 768, 1024, 1280, 1536, 1792, 2048]} | [[-128, 127], [-128, 127], [0.001, 0.01], [0.001, 0.01]] | L-DSv3-EP16-per-card-prefill-M=2048-E=8-K=7168-N=4096-balanced(~256/expert) \| baseline_kernels: TransData×1 + GroupedMatmulSwigluQuantV2×1 | 904.88 / 169.86 |
| 5 | [[4096, 7168], [8, 7168, 4096], [8, 4096], [4096]] | ["int8", "int8", "float32", "float32"] | {"group_list": [512, 1024, 1536, 2048, 2560, 3072, 3584, 4096]} | [[-128, 127], [-128, 127], [0.001, 0.01], [0.001, 0.01]] | L-DSv3-EP16-per-card-big-batch-M=4096-E=8-K=7168-N=4096 \| baseline_kernels: TransData×1 + GroupedMatmulSwigluQuantV2×1 | 1112.92 / 339.71 |
| 6 | [[512, 7168], [8, 7168, 4096], [8, 4096], [512]] | ["int8", "int8", "float32", "float32"] | {"group_list": [307, 337, 367, 396, 425, 454, 483, 512]} | [[-128, 127], [-128, 127], [0.001, 0.01], [0.001, 0.01]] | L-DSv3-EP16-per-card-imbalanced-M=512-E=8-one-hot-expert-token-skew \| baseline_kernels: TransData×1 + GroupedMatmulSwigluQuantV2×1 | 803.92 / 124.31 |
| 7 | [[128, 7168], [8, 7168, 4096], [8, 4096], [128]] | ["int8", "int8", "float32", "float32"] | {"group_list": [22, 44, 44, 65, 86, 86, 107, 128]} | [[-128, 127], [-128, 127], [0.001, 0.01], [0.001, 0.01]] | L-DSv3-EP16-per-card-empty-expert-M=128-E=8-含2个空group(idx2和idx5) \| baseline_kernels: TransData×1 + GroupedMatmulSwigluQuantV2×1 | 706.21 / 122.88 |
| 8 | [[512, 7168], [16, 7168, 4096], [16, 4096], [512]] | ["int8", "int8", "float32", "float32"] | {"group_list": [32, 64, 96, 128, 160, 192, 224, 256, 288, 320, 352, 384, 416, 448, 480, 512]} | [[-128, 127], [-128, 127], [0.001, 0.01], [0.001, 0.01]] | L-DSv3-EP8-per-card-128专家8卡-M=512-E=16-K=7168-N=4096-balanced-32-per-expert \| baseline_kernels: TransData×1 + GroupedMatmulSwigluQuantV2×1 | 1725.63 / 246.72 |
| 9 | [[32, 4096], [8, 4096, 10240], [8, 10240], [32]] | ["int8", "int8", "float32", "float32"] | {"group_list": [4, 8, 12, 16, 20, 24, 28, 32]} | [[-128, 127], [-128, 127], [0.001, 0.01], [0.001, 0.01]] | L-Mixtral-like-scaled-M=32-E=8-K=4096-N=10240-受硬件N<=10240约束的缩减版 \| baseline_kernels: TransData×1 + GroupedMatmulSwigluQuantV2×1 | 2021.14 / 175.0 |
| 10 | [[1024, 3584], [8, 3584, 2816], [8, 2816], [1024]] | ["int8", "int8", "float32", "float32"] | {"group_list": [128, 256, 384, 512, 640, 768, 896, 1024]} | [[-128, 127], [-128, 127], [0.001, 0.01], [0.001, 0.01]] | M-Qwen2-MoE-like-M=1024-E=8-K=3584-N=2816-moe_inter=1408 \| baseline_kernels: TransData×1 + GroupedMatmulSwigluQuantV2×1 | 170.64 / 44.01 |
| 11 | [[256, 4096], [1, 4096, 4096], [1, 4096], [256]] | ["int8", "int8", "float32", "float32"] | {"group_list": [256]} | [[-128, 127], [-128, 127], [0.001, 0.01], [0.001, 0.01]] | M-single-expert退化-E=1-M=256-K=4096-N=4096-纯GMM \| baseline_kernels: TransData×1 + GroupedMatmulSwigluQuantV2×1 | 78.46 / 12.13 |
| 12 | [[64, 256], [2, 256, 512], [2, 512], [64]] | ["int8", "int8", "float32", "float32"] | {"group_list": [32, 64]} | [[-128, 127], [-128, 127], [0.001, 0.01], [0.001, 0.01]] | S-small-aligned-M=64-E=2-K=256-N=512-小规模冒烟 \| baseline_kernels: TransData×1 + GroupedMatmulSwigluQuantV2×1 | 26.34 / 1.0 |
| 13 | [[1024, 2048], [4, 2048, 4096], [4, 4096], [1024]] | ["int8", "int8", "float32", "float32"] | {"group_list": [256, 512, 768, 1024]} | [[-128, 127], [-128, 127], [0.001, 0.01], [0.001, 0.01]] | M-medium-aligned-M=1024-E=4-K=2048-N=4096-对齐中规模 \| baseline_kernels: TransData×1 + GroupedMatmulSwigluQuantV2×1 | 127.82 / 24.27 |
| 14 | [[2048, 4096], [16, 4096, 4096], [16, 4096], [2048]] | ["int8", "int8", "float32", "float32"] | {"group_list": [128, 256, 384, 512, 640, 768, 896, 1024, 1152, 1280, 1408, 1536, 1664, 1792, 1920, 2048]} | [[-128, 127], [-128, 127], [0.001, 0.01], [0.001, 0.01]] | L-large-aligned-M=2048-E=16-K=4096-N=4096-多专家大规模 \| baseline_kernels: TransData×1 + GroupedMatmulSwigluQuantV2×1 | 1069.76 / 144.32 |
| 15 | [[1009, 1024], [4, 1024, 1024], [4, 1024], [1009]] | ["int8", "int8", "float32", "float32"] | {"group_list": [253, 505, 757, 1009]} | [[-128, 127], [-128, 127], [0.001, 0.01], [0.001, 0.01]] | S-prime-M-M=1009-E=4-K=1024-N=1024-M质数非对齐 \| baseline_kernels: TransData×1 + GroupedMatmulSwigluQuantV2×1 | 45.16 / 2.99 |
| 16 | [[512, 1040], [4, 1040, 1024], [4, 1024], [512]] | ["int8", "int8", "float32", "float32"] | {"group_list": [128, 256, 384, 512]} | [[-128, 127], [-128, 127], [0.001, 0.01], [0.001, 0.01]] | S-non-pow2-K-M=512-E=4-K=1040(16x65)-N=1024-K非2幂但16对齐 \| baseline_kernels: TransData×1 + GroupedMatmulSwigluQuantV2×1 | 40.62 / 2.51 |
| 17 | [[512, 1024], [4, 1024, 1056], [4, 1056], [512]] | ["int8", "int8", "float32", "float32"] | {"group_list": [128, 256, 384, 512]} | [[-128, 127], [-128, 127], [0.001, 0.01], [0.001, 0.01]] | S-non-pow2-N-M=512-E=4-K=1024-N=1056(32x33)-SwiGLU拆分后=528 \| baseline_kernels: TransData×1 + GroupedMatmulSwigluQuantV2×1 | 43.2 / 2.54 |
| 18 | [[512, 1024], [4, 1024, 1024], [4, 1024], [512]] | ["int8", "int8", "float32", "float32"] | {"group_list": [128, 256, 384, 512]} | [[-128, 127], [-128, 127], [0.0001, 0.001], [0.0001, 0.001]] | S-micro-dequant-scale-M=512-E=4-两端scale=1e-4到1e-3-微小反量化 \| baseline_kernels: TransData×1 + GroupedMatmulSwigluQuantV2×1 | 38.04 / 2.47 |
| 19 | [[512, 1024], [4, 1024, 1024], [4, 1024], [512]] | ["int8", "int8", "float32", "float32"] | {"group_list": [128, 256, 384, 512]} | [[-128, 127], [-128, 127], [0.01, 0.1], [0.01, 0.1]] | S-large-dequant-scale-M=512-E=4-两端scale=0.01到0.1-大反量化 \| baseline_kernels: TransData×1 + GroupedMatmulSwigluQuantV2×1 | 38.34 / 2.47 |
| 20 | [[1024, 4096], [8, 4096, 4096], [8, 4096], [1024]] | ["int8", "int8", "float32", "float32"] | {"group_list": [128, 256, 384, 512, 640, 768, 896, 1024]} | [[-32, 32], [-128, 127], [0.001, 0.01], [0.001, 0.01]] | L-narrow-activation-range-M=1024-E=8-x限定±32防止K=4096累加溢出 \| baseline_kernels: TransData×1 + GroupedMatmulSwigluQuantV2×1 | 439.31 / 72.16 |

### `level4/gru` - GRU

| 项 | 内容 |
|---|---|
| difficulty/category | L4 / FusedComposite |
| schema | `gru(Tensor x, Tensor[] weight_ih, Tensor[] weight_hh, int inputSize, int hiddenSize, int numLayers, bool bias=True, bool batchFirst=False, float dropout=0.0, bool bidirectional=False, Tensor[]? bias_ih=None, Tensor[]? bias_hh=None, Tensor? h0=None) -> (Tensor y, Tensor hn)` |
| shape_support | x: (S, B, input_size), h0: (num_layers * num_directions, B, hidden_size) |
| inputs | x: float32/float16/bfloat16 (输入序列张量，shape 为 (S, B, input_size) 或 (B, S, input_size) if batch_first)<br>weight_ih: float32/float16/bfloat16 (输入到隐藏层权重列表（TensorList），每层/每个方向独立 tensor:<br>- 单向 numLayers=1: [weight_ih_l0], shape=(3*hiddenSize, inputSize)<br>- 双向 numLayers=1: [weight_ih_l0, weight_ih_l0_reverse], 每个 shape=(3*hiddenSize, inputSize)<br>- 单向 numLayers=2: [weight_ih_l0, weight_ih_l1], shape 分别为 (3*hiddenSize, inputSize), (3*hiddenSize, hiddenSize)<br>- 双向 numLayers=2: [weight_ih_l0, weight_ih_l0_reverse, weight_ih_l1, weight_ih_l1_reverse]<br>列表长度 = numLayers * num_directions<br>)<br>weight_hh: float32/float16/bfloat16 (隐藏层到隐藏层权重列表（TensorList），每层/每个方向独立 tensor:<br>- 每个 tensor shape: (3*hiddenSize, hiddenSize)<br>列表长度 = numLayers * num_directions<br>)<br>bias_ih: float32/float16/bfloat16 (输入到隐藏层偏置列表（可选），每个 tensor shape: (3*hiddenSize)，列表长度 = numLayers * num_directions)<br>bias_hh: float32/float16/bfloat16 (隐藏层到隐藏层偏置列表（可选），每个 tensor shape: (3*hiddenSize)，列表长度 = numLayers * num_directions)<br>h0: float32/float16/bfloat16 (初始隐藏状态 (可选，默认全 0)，shape 为 (num_layers * num_directions, B, hidden_size)) |
| attrs | inputSize: int (required=True; 输入特征维度)<br>hiddenSize: int (required=True; 隐藏状态特征维度)<br>numLayers: int (required=False; default=1; 循环层数)<br>bias: bool (required=False; default=True; 是否使用偏置)<br>batchFirst: bool (required=False; default=False; 输入是否为 (batch, seq, feature) 格式)<br>dropout: float (required=False; default=0.0; Dropout 概率)<br>bidirectional: bool (required=False; default=False; 是否双向 GRU) |
| outputs | y: float32/float16/bfloat16 (输出序列 (S, B, num_directions * hiddenSize) 或 (B, S, num_directions * hiddenSize))<br>hn: float32/float16/bfloat16 (最终隐藏状态 (num_layers * num_directions, B, hiddenSize)) |
| golden functions | gru(x, weight_ih, weight_hh, inputSize, hiddenSize, numLayers, bias, batchFirst, dropout, bidirectional, bias_ih, bias_hh, h0) |
| attr value coverage | batchFirst: false×18, true×2<br>bias: true×18, false×2<br>bidirectional: false×13, true×7<br>dropout: 0.0×19, 0.1×1<br>hiddenSize: 64×8, 32×5, 128×3, 256×1, 127×1, 31×1, 16×1<br>inputSize: 128×6, 64×5, 256×3, 96×2, 512×1, 127×1, 63×1, 32×1<br>numLayers: 1×15, 2×4, 3×1 |

| case_id | input_shape | dtype | attrs | value_range | note | baseline_us / t_hw_us |
|---:|---|---|---|---|---|---|
| 1 | [[10, 4, 64], [[96, 64]], [[96, 32]], [[96]], [[96]], null] | ["float32", ["float32"], ["float32"], ["float32"], ["float32"], null] | {"batchFirst": false, "bias": true, "bidirectional": false, "dropout": 0.0, "hiddenSize": 32, "inputSize": 64, "numLayers": 1} | [[-0.1, 0.1], [[-0.1, 0.1]], [[-0.1, 0.1]], [[-0.01, 0.01]], [[-0.01, 0.01]], null] | S-float32-case1 | None / 1.0 |
| 2 | [[20, 16, 128], [[192, 128]], [[192, 64]], [[192]], [[192]]] | ["float16", ["float16"], ["float16"], ["float16"], ["float16"]] | {"batchFirst": false, "bias": true, "bidirectional": false, "dropout": 0.0, "hiddenSize": 64, "inputSize": 128, "numLayers": 1} | [[-0.2, 0.2], [[-0.2, 0.2]], [[-0.2, 0.2]], [[-0.02, 0.02]], [[-0.02, 0.02]]] | S-float16-case2 | None / 1.0 |
| 3 | [[50, 32, 256], [[384, 256]], [[384, 128]], [[384]], [[384]]] | ["bfloat16", ["bfloat16"], ["bfloat16"], ["bfloat16"], ["bfloat16"]] | {"batchFirst": false, "bias": true, "bidirectional": false, "dropout": 0.0, "hiddenSize": 128, "inputSize": 256, "numLayers": 1} | [[-0.30000000000000004, 0.30000000000000004], [[-0.30000000000000004, 0.30000000000000004]], [[-0.30000000000000004, 0.30000000000000004]], [[-0.03, 0.03]], [[-0.03, 0.03]]] | S-bfloat16-case3 | None / 1.332936 |
| 4 | [[12, 5, 64], [[96, 64], [96, 64]], [[96, 32], [96, 32]], [[96], [96]], [[96], [96]]] | ["float32", ["float32", "float32"], ["float32", "float32"], ["float32", "float32"], ["float32", "float32"]] | {"batchFirst": false, "bias": true, "bidirectional": true, "dropout": 0.0, "hiddenSize": 32, "inputSize": 64, "numLayers": 1} | [[-0.4, 0.4], [[-0.4, 0.4], [-0.4, 0.4]], [[-0.4, 0.4], [-0.4, 0.4]], [[-0.04, 0.04], [-0.04, 0.04]], [[-0.04, 0.04], [-0.04, 0.04]]] | S-float32-case4 | None / 1.0 |
| 5 | [[24, 8, 128], [[192, 128], [192, 128]], [[192, 64], [192, 64]], [[192], [192]], [[192], [192]]] | ["float16", ["float16", "float16"], ["float16", "float16"], ["float16", "float16"], ["float16", "float16"]] | {"batchFirst": false, "bias": true, "bidirectional": true, "dropout": 0.0, "hiddenSize": 64, "inputSize": 128, "numLayers": 1} | [[-0.5, 0.5], [[-0.5, 0.5], [-0.5, 0.5]], [[-0.5, 0.5], [-0.5, 0.5]], [[-0.05, 0.05], [-0.05, 0.05]], [[-0.05, 0.05], [-0.05, 0.05]]] | S-float16-case5 | None / 1.0 |
| 6 | [[8, 8, 96], [[192, 96], [192, 64]], [[192, 64], [192, 64]], [[192], [192]], [[192], [192]]] | ["float16", ["float16", "float16"], ["float16", "float16"], ["float16", "float16"], ["float16", "float16"]] | {"batchFirst": false, "bias": true, "bidirectional": false, "dropout": 0.0, "hiddenSize": 64, "inputSize": 96, "numLayers": 2} | [[-0.6000000000000001, 0.6000000000000001], [[-0.5, 0.5], [-0.5, 0.5]], [[-0.5, 0.5], [-0.5, 0.5]], [[-0.05, 0.05], [-0.05, 0.05]], [[-0.05, 0.05], [-0.05, 0.05]]] | S-float16-case6 | None / 1.0 |
| 7 | [[30, 16, 256], [[384, 256], [384, 128], [384, 128]], [[384, 128], [384, 128], [384, 128]], [[384], [384], [384]], [[384], [384], [384]]] | ["float16", ["float16", "float16", "float16"], ["float16", "float16", "float16"], ["float16", "float16", "float16"], ["float16", "float16", "float16"]] | {"batchFirst": false, "bias": true, "bidirectional": false, "dropout": 0.1, "hiddenSize": 128, "inputSize": 256, "numLayers": 3} | [[-0.7000000000000001, 0.7000000000000001], [[-0.5, 0.5], [-0.5, 0.5], [-0.5, 0.5]], [[-0.5, 0.5], [-0.5, 0.5], [-0.5, 0.5]], [[-0.05, 0.05], [-0.05, 0.05], [-0.05, 0.05]], [[-0.05, 0.05], [-0.05, 0.05], [-0.05, 0.05]]] | S-float16-case7 | None / 1.0 |
| 8 | [[16, 6, 96], [[192, 96], [192, 96], [192, 128], [192, 128]], [[192, 64], [192, 64], [192, 64], [192, 64]], [[192], [192], [192], [192]], [[192], [192], [192], [192]]] | ["float16", ["float16", "float16", "float16", "float16"], ["float16", "float16", "float16", "float16"], ["float16", "float16", "float16", "float16"], ["float16", "float16", "float16", "float16"]] | {"batchFirst": false, "bias": true, "bidirectional": true, "dropout": 0.0, "hiddenSize": 64, "inputSize": 96, "numLayers": 2} | [[-0.8, 0.8], [[-0.5, 0.5], [-0.5, 0.5], [-0.5, 0.5], [-0.5, 0.5]], [[-0.5, 0.5], [-0.5, 0.5], [-0.5, 0.5], [-0.5, 0.5]], [[-0.05, 0.05], [-0.05, 0.05], [-0.05, 0.05], [-0.05, 0.05]], [[-0.05, 0.05], [-0.05, 0.05], [-0.05, 0.05], [-0.05, 0.05]]] | S-float16-case8 | None / 1.0 |
| 9 | [[15, 12, 128], [[192, 128], [192, 128], [192, 128], [192, 128]], [[192, 64], [192, 64], [192, 64], [192, 64]], [[192], [192], [192], [192]], [[192], [192], [192], [192]]] | ["bfloat16", ["bfloat16", "bfloat16", "bfloat16", "bfloat16"], ["bfloat16", "bfloat16", "bfloat16", "bfloat16"], ["bfloat16", "bfloat16", "bfloat16", "bfloat16"], ["bfloat16", "bfloat16", "bfloat16", "bfloat16"]] | {"batchFirst": false, "bias": true, "bidirectional": true, "dropout": 0.0, "hiddenSize": 64, "inputSize": 128, "numLayers": 2} | [[-0.9, 0.9], [[-0.5, 0.5], [-0.5, 0.5], [-0.5, 0.5], [-0.5, 0.5]], [[-0.5, 0.5], [-0.5, 0.5], [-0.5, 0.5], [-0.5, 0.5]], [[-0.05, 0.05], [-0.05, 0.05], [-0.05, 0.05], [-0.05, 0.05]], [[-0.05, 0.05], [-0.05, 0.05], [-0.05, 0.05], [-0.05, 0.05]]] | S-bfloat16-case9 | None / 1.0 |
| 10 | [[6, 8, 64], [[96, 64]], [[96, 32]], [[96]], [[96]]] | ["float16", ["float16"], ["float16"], ["float16"], ["float16"]] | {"batchFirst": true, "bias": true, "bidirectional": false, "dropout": 0.0, "hiddenSize": 32, "inputSize": 64, "numLayers": 1} | [[-1.0, 1.0], [[-0.5, 0.5]], [[-0.5, 0.5]], [[-0.05, 0.05]], [[-0.05, 0.05]]] | S-float16-case10 | None / 1.0 |
| 11 | [[14, 10, 128], [[192, 128], [192, 128]], [[192, 64], [192, 64]], [[192], [192]], [[192], [192]]] | ["float16", ["float16", "float16"], ["float16", "float16"], ["float16", "float16"], ["float16", "float16"]] | {"batchFirst": true, "bias": true, "bidirectional": true, "dropout": 0.0, "hiddenSize": 64, "inputSize": 128, "numLayers": 1} | [[-1.1, 1.1], [[-0.5, 0.5], [-0.5, 0.5]], [[-0.5, 0.5], [-0.5, 0.5]], [[-0.05, 0.05], [-0.05, 0.05]], [[-0.05, 0.05], [-0.05, 0.05]]] | S-float16-case11 | None / 1.0 |
| 12 | [[8, 3, 64], [[96, 64]], [[96, 32]], null, null, null] | ["float16", ["float16"], ["float16"], null, null, null] | {"batchFirst": false, "bias": false, "bidirectional": false, "dropout": 0.0, "hiddenSize": 32, "inputSize": 64, "numLayers": 1} | [[-1.2000000000000002, 1.2000000000000002], [[-0.5, 0.5]], [[-0.5, 0.5]], null, null, null] | S-float16-case12 | None / 1.0 |
| 13 | [[18, 7, 128], [[192, 128], [192, 128]], [[192, 64], [192, 64]]] | ["bfloat16", ["bfloat16", "bfloat16"], ["bfloat16", "bfloat16"]] | {"batchFirst": false, "bias": false, "bidirectional": true, "dropout": 0.0, "hiddenSize": 64, "inputSize": 128, "numLayers": 1} | [[-1.3, 1.3], [[-0.5, 0.5], [-0.5, 0.5]], [[-0.5, 0.5], [-0.5, 0.5]]] | S-bfloat16-case13 | None / 1.0 |
| 14 | [[100, 8, 256], [[384, 256]], [[384, 128]], [[384]], [[384]]] | ["float16", ["float16"], ["float16"], ["float16"], ["float16"]] | {"batchFirst": false, "bias": true, "bidirectional": false, "dropout": 0.0, "hiddenSize": 128, "inputSize": 256, "numLayers": 1} | [[-1.4000000000000001, 1.4000000000000001], [[-0.5, 0.5]], [[-0.5, 0.5]], [[-0.05, 0.05]], [[-0.05, 0.05]]] | S-float16-case14 | None / 1.0 |
| 15 | [[200, 3, 512], [[768, 512]], [[768, 256]], [[768]], [[768]]] | ["float16", ["float16"], ["float16"], ["float16"], ["float16"]] | {"batchFirst": false, "bias": true, "bidirectional": false, "dropout": 0.0, "hiddenSize": 256, "inputSize": 512, "numLayers": 1} | [[-1.5, 1.5], [[-0.5, 0.5]], [[-0.5, 0.5]], [[-0.05, 0.05]], [[-0.05, 0.05]]] | S-float16-case15 | None / 1.999403 |
| 16 | [[10, 4, 127], [[381, 127]], [[381, 127]], [[381]], [[381]]] | ["float16", ["float16"], ["float16"], ["float16"], ["float16"]] | {"batchFirst": false, "bias": true, "bidirectional": false, "dropout": 0.0, "hiddenSize": 127, "inputSize": 127, "numLayers": 1} | [[-1.6, 1.6], [[-0.5, 0.5]], [[-0.5, 0.5]], [[-0.05, 0.05]], [[-0.05, 0.05]]] | S-float16-case16 | None / 1.0 |
| 17 | [[15, 6, 63], [[93, 63]], [[93, 31]], [[93]], [[93]]] | ["bfloat16", ["bfloat16"], ["bfloat16"], ["bfloat16"], ["bfloat16"]] | {"batchFirst": false, "bias": true, "bidirectional": false, "dropout": 0.0, "hiddenSize": 31, "inputSize": 63, "numLayers": 1} | [[-1.7000000000000002, 1.7000000000000002], [[-0.5, 0.5]], [[-0.5, 0.5]], [[-0.05, 0.05]], [[-0.05, 0.05]]] | S-bfloat16-case17 | None / 1.0 |
| 18 | [[7, 6, 64], [[96, 64]], [[96, 32]], [[96]], [[96]], [1, 6, 32]] | ["float16", ["float16"], ["float16"], ["float16"], ["float16"], "float16"] | {"batchFirst": false, "bias": true, "bidirectional": false, "dropout": 0.0, "hiddenSize": 32, "inputSize": 64, "numLayers": 1} | [[-1.8, 1.8], [[-0.5, 0.5]], [[-0.5, 0.5]], [[-0.05, 0.05]], [[-0.05, 0.05]], [-0.1, 0.1]] | S-float16-case18 | None / 1.0 |
| 19 | [[22, 10, 128], [[192, 128], [192, 128], [192, 128], [192, 128]], [[192, 64], [192, 64], [192, 64], [192, 64]], [[192], [192], [192], [192]], [[192], [192], [192], [192]], [4, 10, 64]] | ["float16", ["float16", "float16", "float16", "float16"], ["float16", "float16", "float16", "float16"], ["float16", "float16", "float16", "float16"], ["float16", "float16", "float16", "float16"], "float16"] | {"batchFirst": false, "bias": true, "bidirectional": true, "dropout": 0.0, "hiddenSize": 64, "inputSize": 128, "numLayers": 2} | [[-1.9000000000000001, 1.9000000000000001], [[-0.5, 0.5], [-0.5, 0.5], [-0.5, 0.5], [-0.5, 0.5]], [[-0.5, 0.5], [-0.5, 0.5], [-0.5, 0.5], [-0.5, 0.5]], [[-0.05, 0.05], [-0.05, 0.05], [-0.05, 0.05], [-0.05, 0.05]], [[-0.05, 0.05], [-0.05, 0.05], [-0.05, 0.05], [-0.05, 0.05]], [-0.1, 0.1]] | S-float16-case19 | None / 1.0 |
| 20 | [[5, 2, 32], [[48, 32]], [[48, 16]], [[48]], [[48]]] | ["float16", ["float16"], ["float16"], ["float16"], ["float16"]] | {"batchFirst": false, "bias": true, "bidirectional": false, "dropout": 0.0, "hiddenSize": 16, "inputSize": 32, "numLayers": 1} | [[-2.0, 2.0], [[-0.5, 0.5]], [[-0.5, 0.5]], [[-0.05, 0.05]], [[-0.05, 0.05]]] | S-float16-case20 | None / 1.0 |

### `level4/lstm` - LSTM

| 项 | 内容 |
|---|---|
| difficulty/category | L4 / FusedComposite |
| schema | `lstm(Tensor x, Tensor[] weight_ih, Tensor[] weight_hh, int inputSize, int hiddenSize, int numLayers, bool bias=True, bool batchFirst=False, float dropout=0.0, bool bidirectional=False, int projSize=0, Tensor[]? bias_ih=None, Tensor[]? bias_hh=None, Tensor? h0=None, Tensor? c0=None) -> (Tensor y, Tensor hn, Tensor cn)` |
| shape_support | x: (S, B, input_size), (h0, c0): (num_layers * num_directions, B, hidden_size) |
| inputs | x: float32/float16/bfloat16 (输入序列张量，shape 为 (S, B, input_size) 或 (B, S, input_size) if batch_first)<br>weight_ih: float32/float16/bfloat16 (输入到隐藏层权重列表（TensorList），每层/每个方向独立 tensor:<br>- 单向 numLayers=1: [weight_ih_l0], shape=(4*hiddenSize, inputSize)<br>- 双向 numLayers=1: [weight_ih_l0, weight_ih_l0_reverse], 每个 shape=(4*hiddenSize, inputSize)<br>- 单向 numLayers=2: [weight_ih_l0, weight_ih_l1], shape 分别为 (4*hiddenSize, inputSize), (4*hiddenSize, hiddenSize)<br>- 双向 numLayers=2: [weight_ih_l0, weight_ih_l0_reverse, weight_ih_l1, weight_ih_l1_reverse]<br>列表长度 = numLayers * num_directions<br>)<br>weight_hh: float32/float16/bfloat16 (隐藏层到隐藏层权重列表（TensorList），每层/每个方向独立 tensor:<br>- 每个 tensor shape: (4*hiddenSize, hiddenSize) 或 (4*hiddenSize, projSize) if projSize>0<br>列表长度 = numLayers * num_directions<br>)<br>bias_ih: float32/float16/bfloat16 (输入到隐藏层偏置列表（可选），每个 tensor shape: (4*hiddenSize)，列表长度 = numLayers * num_directions)<br>bias_hh: float32/float16/bfloat16 (隐藏层到隐藏层偏置列表（可选），每个 tensor shape: (4*hiddenSize)，列表长度 = numLayers * num_directions)<br>h0: float32/float16/bfloat16 (初始隐藏状态 (可选，默认全 0)，shape 为 (num_layers * num_directions, B, hiddenSize 或 projSize))<br>c0: float32/float16/bfloat16 (初始细胞状态 (可选，默认全 0)，shape 为 (num_layers * num_directions, B, hiddenSize)) |
| attrs | inputSize: int (required=True; 输入特征维度)<br>hiddenSize: int (required=True; 隐藏状态特征维度)<br>numLayers: int (required=False; default=1; 循环层数)<br>bias: bool (required=False; default=True; 是否使用偏置)<br>batchFirst: bool (required=False; default=False; 输入是否为 (batch, seq, feature) 格式)<br>dropout: float (required=False; default=0.0; Dropout 概率（层间）)<br>bidirectional: bool (required=False; default=False; 是否双向 LSTM)<br>projSize: int (required=False; default=0; 投影维度（>0 时启用 LSTM with Projection）) |
| outputs | y: float32/float16/bfloat16 (输出序列 (S, B, num_directions * hiddenSize) 或 (B, S, num_directions * hiddenSize))<br>hn: float32/float16/bfloat16 (最终隐藏状态 (num_layers * num_directions, B, hiddenSize 或 projSize))<br>cn: float32/float16/bfloat16 (最终细胞状态 (num_layers * num_directions, B, hiddenSize)) |
| golden functions | lstm(x, weight_ih, weight_hh, inputSize, hiddenSize, numLayers, bias, batchFirst, dropout, bidirectional, projSize, bias_ih, bias_hh, h0, c0) |
| attr value coverage | batchFirst: false×19, true×1<br>bias: true×18, false×2<br>bidirectional: false×15, true×5<br>dropout: 0.0×19, 0.1×1<br>hiddenSize: 64×8, 32×5, 128×3, 256×1, 16×1, 127×1, 31×1<br>inputSize: 128×6, 64×5, 256×3, 96×2, 512×1, 32×1, 127×1, 63×1<br>numLayers: 1×15, 2×4, 3×1<br>projSize: 0×18, 16×2 |

| case_id | input_shape | dtype | attrs | value_range | note | baseline_us / t_hw_us |
|---:|---|---|---|---|---|---|
| 1 | [[10, 4, 64], [[128, 64]], [[128, 32]], [[128]], [[128]], null, null] | ["float32", ["float32"], ["float32"], ["float32"], ["float32"], null, null] | {"batchFirst": false, "bias": true, "bidirectional": false, "dropout": 0.0, "hiddenSize": 32, "inputSize": 64, "numLayers": 1, "projSize": 0} | [[-1.0, 1.0], [[-0.1, 0.1]], [[-0.1, 0.1]], [[-0.01, 0.01]], [[-0.01, 0.01]], null, null] | S-float32-case1 \| baseline_kernels: ZerosLike×3 + ConcatD×1 + Add×1 + Transpose×1 + DynamicRNN×1 + TransData×5 | 150.1 / 1.0 |
| 2 | [[20, 16, 128], [[256, 128]], [[256, 64]], [[256]], [[256]]] | ["float16", ["float16"], ["float16"], ["float16"], ["float16"]] | {"batchFirst": false, "bias": true, "bidirectional": false, "dropout": 0.0, "hiddenSize": 64, "inputSize": 128, "numLayers": 1, "projSize": 0} | [[-1.0, 1.0], [[-0.1, 0.1]], [[-0.1, 0.1]], [[-0.01, 0.01]], [[-0.01, 0.01]]] | S-float16-case2 \| baseline_kernels: ZerosLike×3 + ConcatD×1 + Add×1 + Transpose×1 + DynamicRNN×1 + TransData×5 | 188.78 / 1.0 |
| 3 | [[50, 32, 256], [[512, 256]], [[512, 128]], [[512]], [[512]]] | ["bfloat16", ["bfloat16"], ["bfloat16"], ["bfloat16"], ["bfloat16"]] | {"batchFirst": false, "bias": true, "bidirectional": false, "dropout": 0.0, "hiddenSize": 128, "inputSize": 256, "numLayers": 1, "projSize": 0} | [[-1.0, 1.0], [[-0.1, 0.1]], [[-0.1, 0.1]], [[-0.01, 0.01]], [[-0.01, 0.01]]] | S-bfloat16-case3 \| baseline_kernels: ZerosLike×3 + ConcatD×1 + Add×1 + Transpose×1 + Cast×13 + DynamicRNN×1 + TransData×5 | 621.33 / 1.7772 |
| 4 | [[12, 5, 64], [[128, 64], [128, 64]], [[128, 32], [128, 32]], [[128], [128]], [[128], [128]]] | ["float32", ["float32", "float32"], ["float32", "float32"], ["float32", "float32"], ["float32", "float32"]] | {"batchFirst": false, "bias": true, "bidirectional": true, "dropout": 0.0, "hiddenSize": 32, "inputSize": 64, "numLayers": 1, "projSize": 0} | [[-1.0, 1.0], [[-0.1, 0.1], [-0.1, 0.1]], [[-0.1, 0.1], [-0.1, 0.1]], [[-0.01, 0.01], [-0.01, 0.01]], [[-0.01, 0.01], [-0.01, 0.01]]] | S-float32-case4 \| baseline_kernels: ZerosLike×3 + ConcatD×5 + Add×2 + Transpose×2 + DynamicRNN×2 + TransData×10 + ReverseV2×4 | 377.07 / 1.0 |
| 5 | [[24, 8, 128], [[256, 128], [256, 128]], [[256, 64], [256, 64]], [[256], [256]], [[256], [256]]] | ["float16", ["float16", "float16"], ["float16", "float16"], ["float16", "float16"], ["float16", "float16"]] | {"batchFirst": false, "bias": true, "bidirectional": true, "dropout": 0.0, "hiddenSize": 64, "inputSize": 128, "numLayers": 1, "projSize": 0} | [[-1.0, 1.0], [[-0.1, 0.1], [-0.1, 0.1]], [[-0.1, 0.1], [-0.1, 0.1]], [[-0.01, 0.01], [-0.01, 0.01]], [[-0.01, 0.01], [-0.01, 0.01]]] | S-float16-case5 \| baseline_kernels: ZerosLike×3 + ConcatD×5 + Add×2 + Transpose×2 + DynamicRNN×2 + TransData×10 + ReverseV2×4 | 468.57 / 1.0 |
| 6 | [[8, 8, 96], [[256, 96], [256, 64]], [[256, 64], [256, 64]], [[256], [256]], [[256], [256]]] | ["float32", ["float32", "float32"], ["float32", "float32"], ["float32", "float32"], ["float32", "float32"]] | {"batchFirst": false, "bias": true, "bidirectional": false, "dropout": 0.0, "hiddenSize": 64, "inputSize": 96, "numLayers": 2, "projSize": 0} | [[-1.0, 1.0], [[-0.1, 0.1], [-0.1, 0.1]], [[-0.1, 0.1], [-0.1, 0.1]], [[-0.01, 0.01], [-0.01, 0.01]], [[-0.01, 0.01], [-0.01, 0.01]]] | S-float32-case6 \| baseline_kernels: ZerosLike×3 + ConcatD×1 + Add×1 + Transpose×1 + DynamicRNN×1 + TransData×5 | 143.36 / 1.0 |
| 7 | [[30, 16, 256], [[512, 256], [512, 128], [512, 128]], [[512, 128], [512, 128], [512, 128]], [[512], [512], [512]], [[512], [512], [512]]] | ["float16", ["float16", "float16", "float16"], ["float16", "float16", "float16"], ["float16", "float16", "float16"], ["float16", "float16", "float16"]] | {"batchFirst": false, "bias": true, "bidirectional": false, "dropout": 0.1, "hiddenSize": 128, "inputSize": 256, "numLayers": 3, "projSize": 0} | [[-1.0, 1.0], [[-0.1, 0.1], [-0.1, 0.1], [-0.1, 0.1]], [[-0.1, 0.1], [-0.1, 0.1], [-0.1, 0.1]], [[-0.01, 0.01], [-0.01, 0.01], [-0.01, 0.01]], [[-0.01, 0.01], [-0.01, 0.01], [-0.01, 0.01]]] | S-float16-case7 \| baseline_kernels: ZerosLike×3 + ConcatD×1 + Add×1 + Transpose×1 + DynamicRNN×1 + TransData×5 | 287.85 / 1.5155 |
| 8 | [[16, 6, 96], [[256, 96], [256, 96], [256, 128], [256, 128]], [[256, 64], [256, 64], [256, 64], [256, 64]], [[256], [256], [256], [256]], [[256], [256], [256], [256]]] | ["float32", ["float32", "float32", "float32", "float32"], ["float32", "float32", "float32", "float32"], ["float32", "float32", "float32", "float32"], ["float32", "float32", "float32", "float32"]] | {"batchFirst": false, "bias": true, "bidirectional": true, "dropout": 0.0, "hiddenSize": 64, "inputSize": 96, "numLayers": 2, "projSize": 0} | [[-1.0, 1.0], [[-0.1, 0.1], [-0.1, 0.1], [-0.1, 0.1], [-0.1, 0.1]], [[-0.1, 0.1], [-0.1, 0.1], [-0.1, 0.1], [-0.1, 0.1]], [[-0.01, 0.01], [-0.01, 0.01], [-0.01, 0.01], [-0.01, 0.01]], [[-0.01, 0.01], [-0.01, 0.01], [-0.01, 0.01], [-0.01, 0.01]]] | S-float32-case8 \| baseline_kernels: ZerosLike×3 + ConcatD×5 + Add×2 + Transpose×2 + DynamicRNN×2 + TransData×10 + ReverseV2×4 | 461.63 / 1.0 |
| 9 | [[15, 12, 128], [[256, 128], [256, 128], [256, 128], [256, 128]], [[256, 64], [256, 64], [256, 64], [256, 64]], [[256], [256], [256], [256]], [[256], [256], [256], [256]]] | ["bfloat16", ["bfloat16", "bfloat16", "bfloat16", "bfloat16"], ["bfloat16", "bfloat16", "bfloat16", "bfloat16"], ["bfloat16", "bfloat16", "bfloat16", "bfloat16"], ["bfloat16", "bfloat16", "bfloat16", "bfloat16"]] | {"batchFirst": false, "bias": true, "bidirectional": true, "dropout": 0.0, "hiddenSize": 64, "inputSize": 128, "numLayers": 2, "projSize": 0} | [[-1.0, 1.0], [[-0.1, 0.1], [-0.1, 0.1], [-0.1, 0.1], [-0.1, 0.1]], [[-0.1, 0.1], [-0.1, 0.1], [-0.1, 0.1], [-0.1, 0.1]], [[-0.01, 0.01], [-0.01, 0.01], [-0.01, 0.01], [-0.01, 0.01]], [[-0.01, 0.01], [-0.01, 0.01], [-0.01, 0.01], [-0.01, 0.01]]] | S-bfloat16-case9 \| baseline_kernels: ZerosLike×3 + ConcatD×5 + Add×2 + Transpose×2 + Cast×26 + DynamicRNN×2 + TransData×10 + ReverseV2×4 | 787.14 / 1.0 |
| 10 | [[6, 8, 64], [[128, 64]], [[128, 32]], [[128]], [[128]]] | ["float32", ["float32"], ["float32"], ["float32"], ["float32"]] | {"batchFirst": true, "bias": true, "bidirectional": false, "dropout": 0.0, "hiddenSize": 32, "inputSize": 64, "numLayers": 1, "projSize": 0} | [[-1.0, 1.0], [[-0.1, 0.1]], [[-0.1, 0.1]], [[-0.01, 0.01]], [[-0.01, 0.01]]] | S-float32-case10 \| baseline_kernels: ZerosLike×3 + ConcatD×1 + Add×1 + Transpose×1 + DynamicRNN×1 + TransData×5 | 122.38 / 1.0 |
| 11 | [[8, 3, 64], [[128, 64]], [[128, 32]], null, null, null, null] | ["float32", ["float32"], ["float32"], null, null, null, null] | {"batchFirst": false, "bias": false, "bidirectional": false, "dropout": 0.0, "hiddenSize": 32, "inputSize": 64, "numLayers": 1, "projSize": 0} | [[-1.0, 1.0], [[-0.1, 0.1]], [[-0.1, 0.1]], null, null, null, null] | S-float32-case11 \| baseline_kernels: ZerosLike×3 + ConcatD×1 + Add×1 + Transpose×1 + DynamicRNN×1 + TransData×5 | 135.7 / 1.0 |
| 12 | [[18, 7, 128], [[256, 128], [256, 128]], [[256, 64], [256, 64]]] | ["bfloat16", ["bfloat16", "bfloat16"], ["bfloat16", "bfloat16"]] | {"batchFirst": false, "bias": false, "bidirectional": true, "dropout": 0.0, "hiddenSize": 64, "inputSize": 128, "numLayers": 1, "projSize": 0} | [[-1.0, 1.0], [[-0.1, 0.1], [-0.1, 0.1]], [[-0.1, 0.1], [-0.1, 0.1]]] | S-bfloat16-case12 \| baseline_kernels: ZerosLike×3 + ConcatD×5 + Add×2 + Transpose×2 + Cast×26 + DynamicRNN×2 + TransData×10 + ReverseV2×4 | 760.6 / 1.0 |
| 13 | [[100, 8, 256], [[512, 256]], [[512, 128]], [[512]], [[512]]] | ["float32", ["float32"], ["float32"], ["float32"], ["float32"]] | {"batchFirst": false, "bias": true, "bidirectional": false, "dropout": 0.0, "hiddenSize": 128, "inputSize": 256, "numLayers": 1, "projSize": 0} | [[-1.0, 1.0], [[-0.1, 0.1]], [[-0.1, 0.1]], [[-0.01, 0.01]], [[-0.01, 0.01]]] | S-float32-case13 \| baseline_kernels: ZerosLike×3 + ConcatD×1 + Add×1 + Transpose×1 + DynamicRNN×1 + TransData×5 | 1028.46 / 3.6578 |
| 14 | [[200, 3, 512], [[1024, 512]], [[1024, 256]], [[1024]], [[1024]]] | ["float16", ["float16"], ["float16"], ["float16"], ["float16"]] | {"batchFirst": false, "bias": true, "bidirectional": false, "dropout": 0.0, "hiddenSize": 256, "inputSize": 512, "numLayers": 1, "projSize": 0} | [[-1.0, 1.0], [[-0.1, 0.1]], [[-0.1, 0.1]], [[-0.01, 0.01]], [[-0.01, 0.01]]] | S-float16-case14 \| baseline_kernels: ZerosLike×3 + ConcatD×1 + Add×1 + Transpose×1 + DynamicRNN×1 + TransData×5 | 1559.71 / 2.6659 |
| 15 | [[7, 6, 64], [[128, 64]], [[128, 32]], [[128]], [[128]], [1, 6, 32], [1, 6, 32]] | ["float32", ["float32"], ["float32"], ["float32"], ["float32"], "float32", "float32"] | {"batchFirst": false, "bias": true, "bidirectional": false, "dropout": 0.0, "hiddenSize": 32, "inputSize": 64, "numLayers": 1, "projSize": 0} | [[-1.0, 1.0], [[-0.1, 0.1]], [[-0.1, 0.1]], [[-0.01, 0.01]], [[-0.01, 0.01]], [-0.1, 0.1], [-0.1, 0.1]] | S-float32-case15 \| baseline_kernels: ZerosLike×3 + ConcatD×1 + Add×1 + Transpose×1 + DynamicRNN×1 + TransData×5 | 127.4 / 1.0 |
| 16 | [[5, 2, 32], [[64, 32]], [[64, 16]], [[64]], [[64]]] | ["float16", ["float16"], ["float16"], ["float16"], ["float16"]] | {"batchFirst": false, "bias": true, "bidirectional": false, "dropout": 0.0, "hiddenSize": 16, "inputSize": 32, "numLayers": 1, "projSize": 0} | [[-1.0, 1.0], [[-0.1, 0.1]], [[-0.1, 0.1]], [[-0.01, 0.01]], [[-0.01, 0.01]]] | S-float16-case16 \| baseline_kernels: ZerosLike×3 + ConcatD×1 + Add×1 + Transpose×1 + DynamicRNN×1 + TransData×5 | 97.28 / 1.0 |
| 17 | [[10, 4, 127], [[508, 127]], [[508, 127]], [[508]], [[508]]] | ["float32", ["float32"], ["float32"], ["float32"], ["float32"]] | {"batchFirst": false, "bias": true, "bidirectional": false, "dropout": 0.0, "hiddenSize": 127, "inputSize": 127, "numLayers": 1, "projSize": 0} | [[-1.0, 1.0], [[-0.1, 0.1]], [[-0.1, 0.1]], [[-0.01, 0.01]], [[-0.01, 0.01]]] | S-float32-case17 \| baseline_kernels: ZerosLike×3 + ConcatD×1 + Add×1 + Transpose×1 + DynamicRNN×1 + TransData×5 | 207.54 / 1.0 |
| 18 | [[15, 6, 63], [[124, 63]], [[124, 31]], [[124]], [[124]]] | ["bfloat16", ["bfloat16"], ["bfloat16"], ["bfloat16"], ["bfloat16"]] | {"batchFirst": false, "bias": true, "bidirectional": false, "dropout": 0.0, "hiddenSize": 31, "inputSize": 63, "numLayers": 1, "projSize": 0} | [[-1.0, 1.0], [[-0.1, 0.1]], [[-0.1, 0.1]], [[-0.01, 0.01]], [[-0.01, 0.01]]] | S-bfloat16-case18 \| baseline_kernels: ZerosLike×3 + ConcatD×1 + Add×1 + Transpose×1 + Cast×13 + DynamicRNN×1 + TransData×5 | 224.14 / 1.0 |
| 19 | [[14, 10, 128], [[256, 128]], [[256, 16]], [[256]], [[256]]] | ["float32", ["float32"], ["float32"], ["float32"], ["float32"]] | {"batchFirst": false, "bias": true, "bidirectional": false, "dropout": 0.0, "hiddenSize": 64, "inputSize": 128, "numLayers": 1, "projSize": 16} | [[-1.0, 1.0], [[-0.1, 0.1]], [[-0.1, 0.1]], [[-0.01, 0.01]], [[-0.01, 0.01]]] | S-float32-case19 \| baseline_kernels: ZerosLike×3 + ConcatD×1 + Add×1 + Transpose×1 + DynamicRNN×1 + TransData×5 | 190.86 / 1.0 |
| 20 | [[22, 10, 128], [[256, 128], [256, 16]], [[256, 16], [256, 16]], [[256], [256]], [[256], [256]]] | ["float32", ["float32", "float32"], ["float32", "float32"], ["float32", "float32"], ["float32", "float32"]] | {"batchFirst": false, "bias": true, "bidirectional": false, "dropout": 0.0, "hiddenSize": 64, "inputSize": 128, "numLayers": 2, "projSize": 16} | [[-1.0, 1.0], [[-0.1, 0.1], [-0.1, 0.1]], [[-0.1, 0.1], [-0.1, 0.1]], [[-0.01, 0.01], [-0.01, 0.01]], [[-0.01, 0.01], [-0.01, 0.01]]] | S-float32-case20 \| baseline_kernels: ZerosLike×3 + ConcatD×1 + Add×1 + Transpose×1 + DynamicRNN×1 + TransData×5 | 249.12 / 1.0 |

### `level4/mha` - MHA

| 项 | 内容 |
|---|---|
| difficulty/category | L4 / FusedComposite |
| schema | `mha(Tensor query, Tensor key, Tensor value, float scaleValue=-1.0, bool is_causal=False) -> Tensor y` |
| shape_support | query [B, S, N, D]，key/value [B, S_kv, N, D] |
| inputs | query: float16/bfloat16 (查询张量（已分头）)<br>key: float16/bfloat16 (键张量（已分头）)<br>value: float16/bfloat16 (值张量（已分头）) |
| attrs | scaleValue: float (required=False; default=-1.0; 缩放因子，<=0 时自动使用 1/sqrt(D))<br>is_causal: bool (required=False; default=False; 是否启用因果掩码（右下角对齐），True 时仅计算 attention 矩阵中 j <= i + (S_kv - S) 的位置) |
| outputs | y: float16/bfloat16 (注意力输出张量) |
| golden functions | mha(query, key, value, scaleValue, is_causal) |
| attr value coverage | is_causal: true×10, false×10<br>scaleValue: -1.0×19, 0.08838×1 |

| case_id | input_shape | dtype | attrs | value_range | note | baseline_us / t_hw_us |
|---:|---|---|---|---|---|---|
| 1 | [[2, 128, 8, 64], [2, 128, 8, 64], [2, 128, 8, 64]] | ["float16", "float16", "float16"] | {"is_causal": true, "scaleValue": -1.0} | [-1, 1] | S-float16-B2S128N8D64-prefill-causal \| baseline_kernels: FusedInferAttentionScore×1 | 30.08 / 1.0 |
| 2 | [[4, 256, 16, 64], [4, 256, 16, 64], [4, 256, 16, 64]] | ["bfloat16", "bfloat16", "bfloat16"] | {"is_causal": true, "scaleValue": -1.0} | [-1, 1] | M-bfloat16-B4S256N16D64-prefill-causal \| baseline_kernels: FusedInferAttentionScore×1 | 58.71 / 3.28 |
| 3 | [[2, 512, 32, 128], [2, 512, 32, 128], [2, 512, 32, 128]] | ["bfloat16", "bfloat16", "bfloat16"] | {"is_causal": true, "scaleValue": -1.0} | [-1, 1] | M-bfloat16-B2S512N32D128-prefill-causal \| baseline_kernels: FusedInferAttentionScore×1 | 140.06 / 13.11 |
| 4 | [[2, 256, 8, 256], [2, 256, 8, 256], [2, 256, 8, 256]] | ["float16", "float16", "float16"] | {"is_causal": true, "scaleValue": -1.0} | [-1, 1] | S-float16-B2S256N8D256-D256-causal \| baseline_kernels: FusedInferAttentionScore×1 | 42.23 / 3.28 |
| 5 | [[2, 128, 12, 64], [2, 256, 12, 64], [2, 256, 12, 64]] | ["float16", "float16", "float16"] | {"is_causal": false, "scaleValue": -1.0} | [-1, 1] | S-float16-B2Sq128Skv256N12D64-cross \| baseline_kernels: FusedInferAttentionScore×1 | 26.76 / 1.05 |
| 6 | [[2, 512, 16, 128], [2, 128, 16, 128], [2, 128, 16, 128]] | ["bfloat16", "bfloat16", "bfloat16"] | {"is_causal": false, "scaleValue": -1.0} | [-1, 1] | S-bfloat16-B2Sq512Skv128N16D128-cross \| baseline_kernels: FusedInferAttentionScore×1 | 50.4 / 3.28 |
| 7 | [[4, 1024, 32, 128], [4, 1024, 32, 128], [4, 1024, 32, 128]] | ["float16", "float16", "float16"] | {"is_causal": true, "scaleValue": -1.0} | [-1, 1] | L-float16-B4S1024N32D128-long-prefill-causal \| baseline_kernels: FusedInferAttentionScore×1 | 432.83 / 97.16 |
| 8 | [[4, 1024, 32, 128], [4, 1024, 32, 128], [4, 1024, 32, 128]] | ["bfloat16", "bfloat16", "bfloat16"] | {"is_causal": true, "scaleValue": -1.0} | [-1, 1] | L-bfloat16-B4S1024N32D128-very-long-prefill-causal \| baseline_kernels: FusedInferAttentionScore×1 | 429.63 / 97.16 |
| 9 | [[4, 1024, 16, 256], [4, 1024, 16, 256], [4, 1024, 16, 256]] | ["float16", "float16", "float16"] | {"is_causal": true, "scaleValue": -1.0} | [-1, 1] | L-float16-B4S1024N16D256-long-prefill-D256-causal \| baseline_kernels: FusedInferAttentionScore×1 | 337.63 / 97.16 |
| 10 | [[1, 1, 32, 128], [1, 2048, 32, 128], [1, 2048, 32, 128]] | ["float16", "float16", "float16"] | {"is_causal": false, "scaleValue": -1.0} | [-1, 1] | M-float16-B1S1Skv2048N32D128-decode-single-batch \| baseline_kernels: FusedInferAttentionScore×1 | 53.44 / 17.48 |
| 11 | [[16, 1, 32, 128], [16, 1024, 32, 128], [16, 1024, 32, 128]] | ["float16", "float16", "float16"] | {"is_causal": false, "scaleValue": -1.0} | [-1, 1] | L-float16-B16S1Skv2048N32D128-decode \| baseline_kernels: FusedInferAttentionScore×1 | 285.67 / 139.88 |
| 12 | [[32, 1, 32, 128], [32, 512, 32, 128], [32, 512, 32, 128]] | ["bfloat16", "bfloat16", "bfloat16"] | {"is_causal": false, "scaleValue": -1.0} | [-1, 1] | L-bfloat16-B32S1Skv2048N32D128-decode \| baseline_kernels: FusedInferAttentionScore×1 | 272.27 / 139.95 |
| 13 | [[60, 1, 32, 128], [60, 512, 32, 128], [60, 512, 32, 128]] | ["float16", "float16", "float16"] | {"is_causal": false, "scaleValue": -1.0} | [-1, 1] | L-float16-B60S1Skv2048N32D128-decode-large-batch \| baseline_kernels: FusedInferAttentionScore×1 | 494.09 / 262.4 |
| 14 | [[128, 1, 32, 128], [128, 128, 32, 128], [128, 128, 32, 128]] | ["float16", "float16", "float16"] | {"is_causal": false, "scaleValue": -1.0} | [-1, 1] | L-float16-B128S1Skv4096N32D128-decode-large-batch \| baseline_kernels: FusedInferAttentionScore×1 | 527.55 / 140.36 |
| 15 | [[60, 1, 16, 256], [60, 512, 16, 256], [60, 512, 16, 256]] | ["float16", "float16", "float16"] | {"is_causal": false, "scaleValue": -1.0} | [-1, 1] | L-float16-B60S1Skv2048N16D256-decode-large-batch-D256 \| baseline_kernels: FusedInferAttentionScore×1 | 345.29 / 262.4 |
| 16 | [[60, 2, 32, 128], [60, 512, 32, 128], [60, 512, 32, 128]] | ["float16", "float16", "float16"] | {"is_causal": true, "scaleValue": -1.0} | [-1, 1] | L-float16-B60Sq2Skv2048N32D128-MTP-large-batch-causal \| baseline_kernels: FusedInferAttentionScore×1 | 439.39 / 262.66 |
| 17 | [[96, 2, 32, 128], [96, 256, 32, 128], [96, 256, 32, 128]] | ["bfloat16", "bfloat16", "bfloat16"] | {"is_causal": true, "scaleValue": -1.0} | [-1, 1] | L-bfloat16-B96Sq2Skv4096N32D128-MTP-large-batch-causal \| baseline_kernels: FusedInferAttentionScore×1 | 564.31 / 210.53 |
| 18 | [[60, 2, 16, 256], [60, 512, 16, 256], [60, 512, 16, 256]] | ["float16", "float16", "float16"] | {"is_causal": false, "scaleValue": -1.0} | [-1, 1] | L-float16-B60Sq2Skv2048N16D256-MTP-large-batch-D256 \| baseline_kernels: FusedInferAttentionScore×1 | 408.79 / 262.66 |
| 19 | [[2, 128, 32, 128], [2, 128, 32, 128], [2, 128, 32, 128]] | ["float16", "float16", "float16"] | {"is_causal": true, "scaleValue": 0.08838} | [-1, 1] | S-float16-B2S128N32D128-explicit-scale-causal \| baseline_kernels: FusedInferAttentionScore×1 | 45.14 / 3.28 |
| 20 | [[2, 128, 32, 128], [2, 128, 32, 128], [2, 128, 32, 128]] | ["float16", "float16", "float16"] | {"is_causal": false, "scaleValue": -1.0} | [0, 0] | S-float16-B2S128N32D128-zero-input \| baseline_kernels: FusedInferAttentionScore×1 | 40.78 / 3.28 |

### `level4/mla` - MLA

| 项 | 内容 |
|---|---|
| difficulty/category | L4 / FusedComposite |
| schema | `mla(Tensor q_nope, Tensor q_rope, Tensor k_nope, Tensor k_rope, Tensor v, int numKVHeads=1, float scaleValue=-1.0, str inputLayout="BSND", bool is_causal=False) -> Tensor y` |
| shape_support | BSND: q_nope/v [B, S, N, d_nope]，q_rope [B, S, N, d_rope]，k_nope [B, S_kv, N_kv, d_nope]，k_rope [B, S_kv, N_kv, d_rope]；BNSD 对应交换 S 和 N 维度 |
| inputs | q_nope: float16/bfloat16 (query 的 nope 部分)<br>q_rope: float16/bfloat16 (query 的 rope 部分)<br>k_nope: float16/bfloat16 (key 的 nope 部分)<br>k_rope: float16/bfloat16 (key 的 rope 部分)<br>v: float16/bfloat16 (值张量，head dim 为 d_nope。语义上 v 与 k_nope 数值完全相同 (共享同一份 latent KV cache，生产环境中即同一段 HBM)；接口保留独立入参以兼容通用 attention API) |
| attrs | numKVHeads: int (required=True; default=1; KV 头数)<br>scaleValue: float (required=False; default=-1.0; 缩放因子，<=0 时自动使用 1/sqrt(d_nope + d_rope))<br>inputLayout: str (required=False; default=BSND; 输入输出 layout，"BSND" 或 "BNSD")<br>is_causal: bool (required=False; default=False; 是否启用因果掩码（右下角对齐），True 时仅计算 attention 矩阵中 j <= i + (S_kv - S) 的位置) |
| outputs | y: float16/bfloat16 (注意力输出张量，head dim 为 d_nope) |
| golden functions | mla(q_nope, q_rope, k_nope, k_rope, v, numKVHeads, scaleValue, inputLayout, is_causal) |
| attr value coverage | inputLayout: "BSND"×15, "BNSD"×5<br>is_causal: true×10, false×10<br>numKVHeads: 1×20<br>scaleValue: -1.0×20 |

| case_id | input_shape | dtype | attrs | value_range | note | baseline_us / t_hw_us |
|---:|---|---|---|---|---|---|
| 1 | [[2, 128, 128, 512], [2, 128, 128, 64], [2, 128, 1, 512], [2, 128, 1, 64], [2, 128, 1, 512]] | ["float16", "float16", "float16", "float16", "float16"] | {"inputLayout": "BSND", "is_causal": true, "numKVHeads": 1, "scaleValue": -1.0} | [-1, 1] | M-float16-BSND-B2S128Nq128Nkv1-dnope512drope64-prefill-causal \| baseline_kernels: FusedInferAttentionScore×1 | 122.25 / 19.81 |
| 2 | [[4, 256, 128, 512], [4, 256, 128, 64], [4, 256, 1, 512], [4, 256, 1, 64], [4, 256, 1, 512]] | ["bfloat16", "bfloat16", "bfloat16", "bfloat16", "bfloat16"] | {"inputLayout": "BSND", "is_causal": true, "numKVHeads": 1, "scaleValue": -1.0} | [-1, 1] | L-bfloat16-BSND-B4S256Nq128Nkv1-dnope512drope64-prefill-causal \| baseline_kernels: FusedInferAttentionScore×1 | 473.57 / 103.53 |
| 3 | [[2, 128, 64, 448], [2, 128, 64, 64], [2, 128, 1, 448], [2, 128, 1, 64], [2, 128, 1, 448]] | ["bfloat16", "bfloat16", "bfloat16", "bfloat16", "bfloat16"] | {"inputLayout": "BSND", "is_causal": true, "numKVHeads": 1, "scaleValue": -1.0} | [-1, 1] | M-bfloat16-BSND-B2S128Nq64Nkv1-dnope448drope64-causal | None / 8.87 |
| 4 | [[2, 256, 128, 512], [2, 256, 128, 64], [2, 128, 1, 512], [2, 128, 1, 64], [2, 128, 1, 512]] | ["float16", "float16", "float16", "float16", "float16"] | {"inputLayout": "BSND", "is_causal": false, "numKVHeads": 1, "scaleValue": -1.0} | [-1, 1] | M-float16-BSND-B2Sq256Skv128Nq128-dnope512-cross \| baseline_kernels: FusedInferAttentionScore×1 | 159.44 / 51.56 |
| 5 | [[2, 256, 128, 512], [2, 256, 128, 64], [2, 256, 1, 512], [2, 256, 1, 64], [2, 256, 1, 512]] | ["float16", "float16", "float16", "float16", "float16"] | {"inputLayout": "BSND", "is_causal": true, "numKVHeads": 1, "scaleValue": -1.0} | [-1, 1] | L-float16-BSND-B2S256Nq128-dnope512-long-prefill-causal \| baseline_kernels: FusedInferAttentionScore×1 | 247.82 / 51.77 |
| 6 | [[2, 256, 128, 448], [2, 256, 128, 64], [2, 256, 1, 448], [2, 256, 1, 64], [2, 256, 1, 448]] | ["float16", "float16", "float16", "float16", "float16"] | {"inputLayout": "BSND", "is_causal": false, "numKVHeads": 1, "scaleValue": -1.0} | [-1, 1] | L-float16-BSND-B2S256Nq128-dnope448-long-prefill | None / 91.0 |
| 7 | [[1, 1, 128, 512], [1, 1, 128, 64], [1, 2048, 1, 512], [1, 2048, 1, 64], [1, 2048, 1, 512]] | ["float16", "float16", "float16", "float16", "float16"] | {"inputLayout": "BSND", "is_causal": false, "numKVHeads": 1, "scaleValue": -1.0} | [-1, 1] | S-float16-BSND-B1S1Skv2048Nq128-decode-single-batch \| baseline_kernels: FusedInferAttentionScore×1 | 43.54 / 1.61 |
| 8 | [[16, 1, 128, 512], [16, 1, 128, 64], [16, 2048, 1, 512], [16, 2048, 1, 64], [16, 2048, 1, 512]] | ["float16", "float16", "float16", "float16", "float16"] | {"inputLayout": "BSND", "is_causal": false, "numKVHeads": 1, "scaleValue": -1.0} | [-1, 1] | M-float16-BSND-B16S1Skv2048Nq128-decode \| baseline_kernels: FusedInferAttentionScore×1 | 117.96 / 25.78 |
| 9 | [[32, 1, 128, 512], [32, 1, 128, 64], [32, 2048, 1, 512], [32, 2048, 1, 64], [32, 2048, 1, 512]] | ["bfloat16", "bfloat16", "bfloat16", "bfloat16", "bfloat16"] | {"inputLayout": "BSND", "is_causal": false, "numKVHeads": 1, "scaleValue": -1.0} | [-1, 1] | L-bfloat16-BSND-B32S1Skv2048Nq128-decode \| baseline_kernels: FusedInferAttentionScore×1 | 187.72 / 51.56 |
| 10 | [[60, 1, 128, 512], [60, 1, 128, 64], [60, 2048, 1, 512], [60, 2048, 1, 64], [60, 2048, 1, 512]] | ["float16", "float16", "float16", "float16", "float16"] | {"inputLayout": "BSND", "is_causal": false, "numKVHeads": 1, "scaleValue": -1.0} | [-1, 1] | L-float16-BSND-B60S1Skv2048Nq128-dnope512-decode-large-batch \| baseline_kernels: FusedInferAttentionScore×1 | 287.75 / 96.68 |
| 11 | [[128, 1, 128, 512], [128, 1, 128, 64], [128, 1024, 1, 512], [128, 1024, 1, 64], [128, 1024, 1, 512]] | ["float16", "float16", "float16", "float16", "float16"] | {"inputLayout": "BSND", "is_causal": false, "numKVHeads": 1, "scaleValue": -1.0} | [-1, 1] | L-float16-BSND-B128S1Skv4096Nq128-dnope512-decode-large-batch \| baseline_kernels: FusedInferAttentionScore×1 | 322.85 / 103.13 |
| 12 | [[60, 1, 64, 512], [60, 1, 64, 64], [60, 2048, 1, 512], [60, 2048, 1, 64], [60, 2048, 1, 512]] | ["float16", "float16", "float16", "float16", "float16"] | {"inputLayout": "BSND", "is_causal": false, "numKVHeads": 1, "scaleValue": -1.0} | [-1, 1] | L-float16-BSND-B60S1Skv2048Nq64-dnope512-decode-large-batch \| baseline_kernels: FusedInferAttentionScore×1 | 272.99 / 76.03 |
| 13 | [[2, 128, 128, 512], [2, 128, 128, 64], [2, 1, 128, 512], [2, 1, 128, 64], [2, 1, 128, 512]] | ["float16", "float16", "float16", "float16", "float16"] | {"inputLayout": "BNSD", "is_causal": true, "numKVHeads": 1, "scaleValue": -1.0} | [-1, 1] | M-float16-BNSD-B2Nq128S128-dnope512drope64-prefill-causal \| baseline_kernels: FusedInferAttentionScore×1 | 128.7 / 19.81 |
| 14 | [[2, 128, 128, 448], [2, 128, 128, 64], [2, 1, 128, 448], [2, 1, 128, 64], [2, 1, 128, 448]] | ["float16", "float16", "float16", "float16", "float16"] | {"inputLayout": "BNSD", "is_causal": true, "numKVHeads": 1, "scaleValue": -1.0} | [-1, 1] | M-float16-BNSD-B2Nq128S128-dnope448drope64-prefill-causal | None / 17.61 |
| 15 | [[2, 128, 512, 512], [2, 128, 512, 64], [2, 1, 512, 512], [2, 1, 512, 64], [2, 1, 512, 512]] | ["bfloat16", "bfloat16", "bfloat16", "bfloat16", "bfloat16"] | {"inputLayout": "BNSD", "is_causal": true, "numKVHeads": 1, "scaleValue": -1.0} | [-1, 1] | L-bfloat16-BNSD-B2Nq128S512-dnope512-long-prefill-causal \| baseline_kernels: FusedInferAttentionScore×1 | 706.15 / 206.66 |
| 16 | [[60, 128, 1, 512], [60, 128, 1, 64], [60, 1, 2048, 512], [60, 1, 2048, 64], [60, 1, 2048, 512]] | ["float16", "float16", "float16", "float16", "float16"] | {"inputLayout": "BNSD", "is_causal": false, "numKVHeads": 1, "scaleValue": -1.0} | [-1, 1] | L-float16-BNSD-B60Nq128S1Skv2048-decode-large-batch \| baseline_kernels: FusedInferAttentionScore×1 | 293.71 / 96.68 |
| 17 | [[16, 2, 128, 512], [16, 2, 128, 64], [16, 2048, 1, 512], [16, 2048, 1, 64], [16, 2048, 1, 512]] | ["float16", "float16", "float16", "float16", "float16"] | {"inputLayout": "BSND", "is_causal": true, "numKVHeads": 1, "scaleValue": -1.0} | [-1, 1] | L-float16-BSND-B16Sq2Skv2048Nq128-dnope512-MTP-causal \| baseline_kernels: FusedInferAttentionScore×1 | 145.84 / 51.55 |
| 18 | [[96, 2, 128, 512], [96, 2, 128, 64], [96, 2048, 1, 512], [96, 2048, 1, 64], [96, 2048, 1, 512]] | ["bfloat16", "bfloat16", "bfloat16", "bfloat16", "bfloat16"] | {"inputLayout": "BSND", "is_causal": true, "numKVHeads": 1, "scaleValue": -1.0} | [-1, 1] | L-bfloat16-BSND-B96Sq2Skv4096Nq128-dnope512-MTP-large-batch-causal \| baseline_kernels: FusedInferAttentionScore×1 | 548.55 / 309.31 |
| 19 | [[16, 128, 2, 512], [16, 128, 2, 64], [16, 1, 2048, 512], [16, 1, 2048, 64], [16, 1, 2048, 512]] | ["float16", "float16", "float16", "float16", "float16"] | {"inputLayout": "BNSD", "is_causal": false, "numKVHeads": 1, "scaleValue": -1.0} | [-1, 1] | L-float16-BNSD-B16Nq128Sq2Skv2048-dnope512-MTP \| baseline_kernels: FusedInferAttentionScore×1 | 140.66 / 51.56 |
| 20 | [[2, 128, 128, 512], [2, 128, 128, 64], [2, 128, 1, 512], [2, 128, 1, 64], [2, 128, 1, 512]] | ["float16", "float16", "float16", "float16", "float16"] | {"inputLayout": "BSND", "is_causal": true, "numKVHeads": 1, "scaleValue": -1.0} | [0, 0] | M-float16-BSND-zero-input-causal \| baseline_kernels: FusedInferAttentionScore×1 | 123.15 / 19.81 |

### `level4/mla_prolog` - MlaProlog

| 项 | 内容 |
|---|---|
| difficulty/category | L4 / FusedComposite |
| schema | `mla_prolog(Tensor token_x, Tensor w_dq, Tensor w_uq_qr, Tensor w_uk, Tensor w_dkv_kr, Tensor rmsnorm_gamma_cq, Tensor rmsnorm_gamma_ckv, Tensor rope_sin, Tensor rope_cos, int n_heads, float rmsnorm_epsilon_cq=1e-5, float rmsnorm_epsilon_ckv=1e-5) -> (Tensor query, Tensor query_rope, Tensor c_kv, Tensor k_rope)` |
| shape_support | token_x [B, S, He]，输出 4 个张量 |
| inputs | token_x: bfloat16 (输入 hidden states)<br>w_dq: bfloat16 (Query 下投影权重 W^DQ)<br>w_uq_qr: bfloat16 (Query 上投影 + RoPE 权重（W^UQ 和 W^QR 合并）)<br>w_uk: bfloat16 (Key 上投影权重 W^UK（吸收到 Query 侧）)<br>w_dkv_kr: bfloat16 (KV 下投影 + Key RoPE 权重（W^DKV 和 W^KR 合并）)<br>rmsnorm_gamma_cq: bfloat16 (Query 路径 RMSNorm 缩放参数 γ)<br>rmsnorm_gamma_ckv: bfloat16 (Key 路径 RMSNorm 缩放参数 γ)<br>rope_sin: bfloat16 (RoPE 正弦值（已按位置索引）)<br>rope_cos: bfloat16 (RoPE 余弦值（已按位置索引）) |
| attrs | n_heads: int (required=True; 注意力头数 N)<br>rmsnorm_epsilon_cq: float (required=False; default=1e-5; Query 路径 RMSNorm 的 epsilon)<br>rmsnorm_epsilon_ckv: float (required=False; default=1e-5; Key 路径 RMSNorm 的 epsilon) |
| outputs | query: bfloat16 (吸收 W_UK 后的 Query)<br>query_rope: bfloat16 (Query 位置编码)<br>c_kv: bfloat16 (归一化后的压缩 KV)<br>k_rope: bfloat16 (Key 位置编码) |
| golden functions | rms_norm(x, gamma, epsilon); apply_rope(x, rope_cos, rope_sin); mla_prolog(token_x, w_dq, w_uq_qr, w_uk, w_dkv_kr, rmsnorm_gamma_cq, rmsnorm_gamma_ckv, rope_sin, rope_cos, n_heads, rmsnorm_epsilon_cq, rmsnorm_epsilon_ckv) |
| attr value coverage | n_heads: 128×20<br>rmsnorm_epsilon_ckv: 1e-05×19, 1e-08×1<br>rmsnorm_epsilon_cq: 1e-05×19, 1e-06×1 |

| case_id | input_shape | dtype | attrs | value_range | note | baseline_us / t_hw_us |
|---:|---|---|---|---|---|---|
| 1 | [[1, 1, 7168], [7168, 1536], [1536, 24576], [128, 128, 512], [7168, 576], [1536], [512], [1, 1, 64], [1, 1, 64]] | ["bfloat16", "bfloat16", "bfloat16", "bfloat16", "bfloat16", "bfloat16", "bfloat16", "bfloat16", "bfloat16"] | {"n_heads": 128, "rmsnorm_epsilon_ckv": 1e-05, "rmsnorm_epsilon_cq": 1e-05} | [-1, 1] | bfloat16-DSv3-B1S1-decode | 98.3 / 63.84 |
| 2 | [[4, 1, 7168], [7168, 1536], [1536, 24576], [128, 128, 512], [7168, 576], [1536], [512], [4, 1, 64], [4, 1, 64]] | ["bfloat16", "bfloat16", "bfloat16", "bfloat16", "bfloat16", "bfloat16", "bfloat16", "bfloat16", "bfloat16"] | {"n_heads": 128, "rmsnorm_epsilon_ckv": 1e-05, "rmsnorm_epsilon_cq": 1e-05} | [-1, 1] | bfloat16-DSv3-B4S1-decode | 106.68 / 63.86 |
| 3 | [[32, 1, 7168], [7168, 1536], [1536, 24576], [128, 128, 512], [7168, 576], [1536], [512], [32, 1, 64], [32, 1, 64]] | ["bfloat16", "bfloat16", "bfloat16", "bfloat16", "bfloat16", "bfloat16", "bfloat16", "bfloat16", "bfloat16"] | {"n_heads": 128, "rmsnorm_epsilon_ckv": 1e-05, "rmsnorm_epsilon_cq": 1e-05} | [-1, 1] | bfloat16-DSv3-B32S1-decode | 111.36 / 64.07 |
| 4 | [[64, 1, 7168], [7168, 1536], [1536, 24576], [128, 128, 512], [7168, 576], [1536], [512], [64, 1, 64], [64, 1, 64]] | ["bfloat16", "bfloat16", "bfloat16", "bfloat16", "bfloat16", "bfloat16", "bfloat16", "bfloat16", "bfloat16"] | {"n_heads": 128, "rmsnorm_epsilon_ckv": 1e-05, "rmsnorm_epsilon_cq": 1e-05} | [-1, 1] | bfloat16-DSv3-B64S1-decode | 121.3 / 64.32 |
| 5 | [[128, 1, 7168], [7168, 1536], [1536, 24576], [128, 128, 512], [7168, 576], [1536], [512], [128, 1, 64], [128, 1, 64]] | ["bfloat16", "bfloat16", "bfloat16", "bfloat16", "bfloat16", "bfloat16", "bfloat16", "bfloat16", "bfloat16"] | {"n_heads": 128, "rmsnorm_epsilon_ckv": 1e-05, "rmsnorm_epsilon_cq": 1e-05} | [-1, 1] | bfloat16-DSv3-B128S1-decode-large-batch | 149.68 / 64.8 |
| 6 | [[1, 4, 7168], [7168, 1536], [1536, 24576], [128, 128, 512], [7168, 576], [1536], [512], [1, 4, 64], [1, 4, 64]] | ["bfloat16", "bfloat16", "bfloat16", "bfloat16", "bfloat16", "bfloat16", "bfloat16", "bfloat16", "bfloat16"] | {"n_heads": 128, "rmsnorm_epsilon_ckv": 1e-05, "rmsnorm_epsilon_cq": 1e-05} | [-1, 1] | bfloat16-DSv3-B1S4-prefill | 99.5 / 63.86 |
| 7 | [[1, 16, 7168], [7168, 1536], [1536, 24576], [128, 128, 512], [7168, 576], [1536], [512], [1, 16, 64], [1, 16, 64]] | ["bfloat16", "bfloat16", "bfloat16", "bfloat16", "bfloat16", "bfloat16", "bfloat16", "bfloat16", "bfloat16"] | {"n_heads": 128, "rmsnorm_epsilon_ckv": 1e-05, "rmsnorm_epsilon_cq": 1e-05} | [-1, 1] | bfloat16-DSv3-B1S16-prefill | 102.96 / 63.95 |
| 8 | [[4, 4, 7168], [7168, 1536], [1536, 24576], [128, 128, 512], [7168, 576], [1536], [512], [4, 4, 64], [4, 4, 64]] | ["bfloat16", "bfloat16", "bfloat16", "bfloat16", "bfloat16", "bfloat16", "bfloat16", "bfloat16", "bfloat16"] | {"n_heads": 128, "rmsnorm_epsilon_ckv": 1e-05, "rmsnorm_epsilon_cq": 1e-05} | [-1, 1] | bfloat16-DSv3-B4S4-prefill | 100.28 / 63.95 |
| 9 | [[4, 16, 7168], [7168, 1536], [1536, 24576], [128, 128, 512], [7168, 576], [1536], [512], [4, 16, 64], [4, 16, 64]] | ["bfloat16", "bfloat16", "bfloat16", "bfloat16", "bfloat16", "bfloat16", "bfloat16", "bfloat16", "bfloat16"] | {"n_heads": 128, "rmsnorm_epsilon_ckv": 1e-05, "rmsnorm_epsilon_cq": 1e-05} | [-1, 1] | bfloat16-B4S16-prefill \| baseline_kernels: MlaProlog×1 | 115.12 / 64.32 |
| 10 | [[2, 16, 7168], [7168, 1536], [1536, 24576], [128, 128, 512], [7168, 576], [1536], [512], [2, 16, 64], [2, 16, 64]] | ["bfloat16", "bfloat16", "bfloat16", "bfloat16", "bfloat16", "bfloat16", "bfloat16", "bfloat16", "bfloat16"] | {"n_heads": 128, "rmsnorm_epsilon_ckv": 1e-05, "rmsnorm_epsilon_cq": 1e-05} | [-1, 1] | bfloat16-B2S16-prefill \| baseline_kernels: MlaProlog×1 | 108.88 / 63.95 |
| 11 | [[1, 1, 6144], [6144, 1536], [1536, 24576], [128, 128, 512], [6144, 576], [1536], [512], [1, 1, 64], [1, 1, 64]] | ["bfloat16", "bfloat16", "bfloat16", "bfloat16", "bfloat16", "bfloat16", "bfloat16", "bfloat16", "bfloat16"] | {"n_heads": 128, "rmsnorm_epsilon_ckv": 1e-05, "rmsnorm_epsilon_cq": 1e-05} | [-1, 1] | bfloat16-compact-B1S1-decode \| baseline_kernels: MlaProlog×1 | None / 59.33 |
| 12 | [[32, 1, 6144], [6144, 1536], [1536, 24576], [128, 128, 512], [6144, 576], [1536], [512], [32, 1, 64], [32, 1, 64]] | ["bfloat16", "bfloat16", "bfloat16", "bfloat16", "bfloat16", "bfloat16", "bfloat16", "bfloat16", "bfloat16"] | {"n_heads": 128, "rmsnorm_epsilon_ckv": 1e-05, "rmsnorm_epsilon_cq": 1e-05} | [-1, 1] | bfloat16-compact-B32S1-decode \| baseline_kernels: MlaProlog×1 | None / 59.5 |
| 13 | [[128, 1, 6144], [6144, 1536], [1536, 24576], [128, 128, 512], [6144, 576], [1536], [512], [128, 1, 64], [128, 1, 64]] | ["bfloat16", "bfloat16", "bfloat16", "bfloat16", "bfloat16", "bfloat16", "bfloat16", "bfloat16", "bfloat16"] | {"n_heads": 128, "rmsnorm_epsilon_ckv": 1e-05, "rmsnorm_epsilon_cq": 1e-05} | [-1, 1] | bfloat16-compact-B128S1-decode-large-batch \| baseline_kernels: MlaProlog×1 | None / 60.03 |
| 14 | [[1, 16, 6144], [6144, 1536], [1536, 24576], [128, 128, 512], [6144, 576], [1536], [512], [1, 16, 64], [1, 16, 64]] | ["bfloat16", "bfloat16", "bfloat16", "bfloat16", "bfloat16", "bfloat16", "bfloat16", "bfloat16", "bfloat16"] | {"n_heads": 128, "rmsnorm_epsilon_ckv": 1e-05, "rmsnorm_epsilon_cq": 1e-05} | [-1, 1] | bfloat16-compact-B1S16-prefill \| baseline_kernels: MlaProlog×1 | 99.04 / 59.41 |
| 15 | [[4, 16, 6144], [6144, 1536], [1536, 24576], [128, 128, 512], [6144, 576], [1536], [512], [4, 16, 64], [4, 16, 64]] | ["bfloat16", "bfloat16", "bfloat16", "bfloat16", "bfloat16", "bfloat16", "bfloat16", "bfloat16", "bfloat16"] | {"n_heads": 128, "rmsnorm_epsilon_ckv": 1e-05, "rmsnorm_epsilon_cq": 1e-05} | [-1, 1] | bfloat16-compact-B4S16-prefill \| baseline_kernels: MlaProlog×1 | 110.74 / 60.3 |
| 16 | [[60, 2, 7168], [7168, 1536], [1536, 24576], [128, 128, 512], [7168, 576], [1536], [512], [60, 2, 64], [60, 2, 64]] | ["bfloat16", "bfloat16", "bfloat16", "bfloat16", "bfloat16", "bfloat16", "bfloat16", "bfloat16", "bfloat16"] | {"n_heads": 128, "rmsnorm_epsilon_ckv": 1e-05, "rmsnorm_epsilon_cq": 1e-05} | [-1, 1] | bfloat16-DSv3-B60S2-MTP-large-batch | 146.4 / 64.74 |
| 17 | [[128, 4, 7168], [7168, 1536], [1536, 24576], [128, 128, 512], [7168, 576], [1536], [512], [128, 4, 64], [128, 4, 64]] | ["bfloat16", "bfloat16", "bfloat16", "bfloat16", "bfloat16", "bfloat16", "bfloat16", "bfloat16", "bfloat16"] | {"n_heads": 128, "rmsnorm_epsilon_ckv": 1e-05, "rmsnorm_epsilon_cq": 1e-05} | [-1, 1] | bfloat16-DSv3-B128S4-MTP-large-batch | 423.85 / 177.25 |
| 18 | [[96, 2, 6144], [6144, 1536], [1536, 24576], [128, 128, 512], [6144, 576], [1536], [512], [96, 2, 64], [96, 2, 64]] | ["bfloat16", "bfloat16", "bfloat16", "bfloat16", "bfloat16", "bfloat16", "bfloat16", "bfloat16", "bfloat16"] | {"n_heads": 128, "rmsnorm_epsilon_ckv": 1e-05, "rmsnorm_epsilon_cq": 1e-05} | [-1, 1] | bfloat16-compact-B96S2-MTP-large-batch \| baseline_kernels: MlaProlog×1 | 195.64 / 61.78 |
| 19 | [[1, 1, 7168], [7168, 1536], [1536, 24576], [128, 128, 512], [7168, 576], [1536], [512], [1, 1, 64], [1, 1, 64]] | ["bfloat16", "bfloat16", "bfloat16", "bfloat16", "bfloat16", "bfloat16", "bfloat16", "bfloat16", "bfloat16"] | {"n_heads": 128, "rmsnorm_epsilon_ckv": 1e-08, "rmsnorm_epsilon_cq": 1e-06} | [-1, 1] | bfloat16-DSv3-B1S1-different-epsilon | None / 63.84 |
| 20 | [[1, 1, 7168], [7168, 1536], [1536, 24576], [128, 128, 512], [7168, 576], [1536], [512], [1, 1, 64], [1, 1, 64]] | ["bfloat16", "bfloat16", "bfloat16", "bfloat16", "bfloat16", "bfloat16", "bfloat16", "bfloat16", "bfloat16"] | {"n_heads": 128, "rmsnorm_epsilon_ckv": 1e-05, "rmsnorm_epsilon_cq": 1e-05} | [0, 0] | bfloat16-DSv3-B1S1-zero-input | None / 63.84 |

### `level4/sparse_flash_attention` - SparseFlashAttention

| 项 | 内容 |
|---|---|
| difficulty/category | L4 / FusedComposite |
| schema | `sparse_flash_attention(Tensor query, Tensor key, Tensor value, Tensor sparseIndices, float scaleValue, str inputLayout="BSND", bool is_causal=False) -> Tensor y` |
| shape_support | BSND: query [B,S1,N1,Dk], key [B,S2,N2,Dk], value [B,S2,N2,Dv], sparseIndices [B,S1,N2,topK]; BNSD: 对应 permute |
| inputs | query: float16/bfloat16 (查询张量)<br>key: float16/bfloat16 (键张量，head dim 与 query 一致)<br>value: float16/bfloat16 (值张量，head dim 可与 key 不同。语义上 value == key[..., :Dv]（同一份 latent KV cache 的前缀视图）；Dk==Dv 时退化为 value == key；接口保留独立入参以兼容通用 attention API)<br>sparseIndices: int32 (按 KV 头分组的稀疏索引，同组内 N1/N2 个 query 头共享，前三维布局与 inputLayout 一致) |
| attrs | scaleValue: float (required=True; 缩放因子，通常为 1/sqrt(Dk))<br>inputLayout: str (required=False; default=BSND; 张量布局格式，"BSND" 或 "BNSD"，所有张量（含 sparseIndices 和输出）的布局保持一致)<br>is_causal: bool (required=False; default=False; 是否启用因果掩码（右下角对齐），True 时在稀疏 gather 之上额外屏蔽 sparseIndices[..., s1, i] > s1 + (S2 - S1) 的位置) |
| outputs | y: float16/bfloat16 (稀疏注意力计算输出张量，布局与输入一致) |
| golden functions | sparse_flash_attention(query, key, value, sparseIndices, scaleValue, inputLayout, is_causal) |
| attr value coverage | inputLayout: "BSND"×13, "BNSD"×7<br>is_causal: true×10, false×10<br>scaleValue: 0.08838×7, 0.04419×6, 0.04167×4, 0.07217×3 |

| case_id | input_shape | dtype | attrs | value_range | note | baseline_us / t_hw_us |
|---:|---|---|---|---|---|---|
| 1 | [[2, 256, 32, 128], [2, 4096, 8, 128], [2, 4096, 8, 128], [2, 256, 8, 512]] | ["float16", "float16", "float16", "int32"] | {"inputLayout": "BSND", "is_causal": true, "scaleValue": 0.08838} | [-1, 1] | float16-BSND-GQA-B2S256Skv4096N32Nkv8Dk128-top512-causal | None / 24.03 |
| 2 | [[2, 256, 32, 192], [2, 4096, 8, 192], [2, 4096, 8, 128], [2, 256, 8, 512]] | ["float16", "float16", "float16", "int32"] | {"inputLayout": "BSND", "is_causal": false, "scaleValue": 0.07217} | [-1, 1] | float16-BSND-GQA-Dk192Dv128-top512 | None / 29.49 |
| 3 | [[2, 32, 1024, 128], [2, 8, 8192, 128], [2, 8, 8192, 128], [2, 8, 1024, 1024]] | ["bfloat16", "bfloat16", "bfloat16", "int32"] | {"inputLayout": "BNSD", "is_causal": true, "scaleValue": 0.08838} | [-1, 1] | bfloat16-BNSD-GQA-top1024-causal | None / 123.03 |
| 4 | [[2, 32, 512, 192], [2, 8, 4096, 192], [2, 8, 4096, 128], [2, 8, 512, 512]] | ["float16", "float16", "float16", "int32"] | {"inputLayout": "BNSD", "is_causal": false, "scaleValue": 0.07217} | [-1, 1] | float16-BNSD-GQA-Dk192-top512 | None / 37.14 |
| 5 | [[1, 256, 64, 128], [1, 4096, 8, 128], [1, 4096, 8, 128], [1, 256, 8, 512]] | ["float16", "float16", "float16", "int32"] | {"inputLayout": "BSND", "is_causal": true, "scaleValue": 0.08838} | [-1, 1] | float16-BSND-GQA-N64Nkv8-top512-causal | None / 15.38 |
| 6 | [[16, 1, 32, 128], [16, 8192, 8, 128], [16, 8192, 8, 128], [16, 1, 8, 512]] | ["float16", "float16", "float16", "int32"] | {"inputLayout": "BSND", "is_causal": false, "scaleValue": 0.08838} | [-1, 1] | float16-BSND-GQA-B16S1-decode-top512 | None / 17.68 |
| 7 | [[32, 32, 1, 192], [32, 8, 8192, 192], [32, 8, 8192, 128], [32, 8, 1, 1024]] | ["bfloat16", "bfloat16", "bfloat16", "int32"] | {"inputLayout": "BNSD", "is_causal": false, "scaleValue": 0.07217} | [-1, 1] | bfloat16-BNSD-GQA-B32S1-decode-Dk192-top1024 | None / 88.13 |
| 8 | [[8, 4, 64, 128], [8, 4096, 8, 128], [8, 4096, 8, 128], [8, 4, 8, 512]] | ["float16", "float16", "float16", "int32"] | {"inputLayout": "BSND", "is_causal": true, "scaleValue": 0.08838} | [-1, 1] | float16-BSND-GQA-B8S4-MTP-top512-causal | None / 35.5 |
| 9 | [[1, 128, 128, 512], [1, 2048, 1, 512], [1, 2048, 1, 512], [1, 128, 1, 512]] | ["float16", "float16", "float16", "int32"] | {"inputLayout": "BSND", "is_causal": true, "scaleValue": 0.04419} | [-1, 1] | float16-BSND-MLA-Dk512Dv512-top512-causal \| baseline_kernels: SparseFlashAttention×1 | 115.52 / 48.53 |
| 10 | [[1, 128, 128, 576], [1, 2048, 1, 576], [1, 2048, 1, 512], [1, 128, 1, 512]] | ["float16", "float16", "float16", "int32"] | {"inputLayout": "BSND", "is_causal": true, "scaleValue": 0.04167} | [-1, 1] | float16-BSND-MLA-Dk576Dv512-top512-causal \| baseline_kernels: Slice×4 + SparseFlashAttention×1 | 158.52 / 51.56 |
| 11 | [[2, 128, 256, 512], [2, 1, 2048, 512], [2, 1, 2048, 512], [2, 1, 256, 512]] | ["bfloat16", "bfloat16", "bfloat16", "int32"] | {"inputLayout": "BNSD", "is_causal": true, "scaleValue": 0.04419} | [-1, 1] | bfloat16-BNSD-MLA-Dk512-top512-causal \| baseline_kernels: Transpose×2 + SparseFlashAttention×1 | 449.41 / 194.12 |
| 12 | [[2, 128, 128, 576], [2, 1, 1024, 576], [2, 1, 1024, 512], [2, 1, 128, 512]] | ["float16", "float16", "float16", "int32"] | {"inputLayout": "BNSD", "is_causal": false, "scaleValue": 0.04167} | [-1, 1] | float16-BNSD-MLA-Dk576-top512 \| baseline_kernels: Transpose×2 + Slice×4 + SparseFlashAttention×1 | 255.07 / 103.13 |
| 13 | [[1, 128, 128, 512], [1, 2048, 1, 512], [1, 2048, 1, 512], [1, 128, 1, 512]] | ["float16", "float16", "float16", "int32"] | {"inputLayout": "BSND", "is_causal": true, "scaleValue": 0.04419} | [-1, 1] | float16-BSND-MLA-top512-long-causal \| baseline_kernels: SparseFlashAttention×1 | 104.12 / 48.53 |
| 14 | [[16, 1, 128, 512], [16, 8192, 1, 512], [16, 8192, 1, 512], [16, 1, 1, 512]] | ["float16", "float16", "float16", "int32"] | {"inputLayout": "BSND", "is_causal": false, "scaleValue": 0.04419} | [-1, 1] | float16-BSND-MLA-B16S1-decode-top512 \| baseline_kernels: SparseFlashAttention×1 | 48.18 / 9.85 |
| 15 | [[32, 64, 1, 576], [32, 1, 8192, 576], [32, 1, 8192, 512], [32, 1, 1, 1024]] | ["bfloat16", "bfloat16", "bfloat16", "int32"] | {"inputLayout": "BNSD", "is_causal": false, "scaleValue": 0.04167} | [-1, 1] | bfloat16-BNSD-MLA-B32S1-decode-Dk576-top1024 | 703.57 / 38.43 |
| 16 | [[8, 4, 128, 512], [8, 4096, 1, 512], [8, 4096, 1, 512], [8, 4, 1, 512]] | ["float16", "float16", "float16", "int32"] | {"inputLayout": "BSND", "is_causal": false, "scaleValue": 0.04419} | [-1, 1] | float16-BSND-MLA-B8S4-MTP-top512 \| baseline_kernels: SparseFlashAttention×1 | 59.9 / 19.69 |
| 17 | [[16, 64, 4, 576], [16, 1, 8192, 576], [16, 1, 8192, 512], [16, 1, 4, 512]] | ["float16", "float16", "float16", "int32"] | {"inputLayout": "BNSD", "is_causal": true, "scaleValue": 0.04167} | [-1, 1] | float16-BNSD-MLA-B16S4-MTP-Dk576-top512-causal | 450.06 / 39.66 |
| 18 | [[32, 1, 128, 512], [32, 4096, 1, 512], [32, 4096, 1, 512], [32, 1, 1, 512]] | ["float16", "float16", "float16", "int32"] | {"inputLayout": "BSND", "is_causal": false, "scaleValue": 0.04419} | [-1, 1] | float16-BSND-MLA-B32S1-decode-large-batch \| baseline_kernels: SparseFlashAttention×1 | 59.18 / 19.69 |
| 19 | [[8, 2, 32, 128], [8, 4096, 8, 128], [8, 4096, 8, 128], [8, 2, 8, 512]] | ["float16", "float16", "float16", "int32"] | {"inputLayout": "BSND", "is_causal": true, "scaleValue": 0.08838} | [-1, 1] | float16-BSND-GQA-B8S2-MTP-large-batch-causal | None / 17.68 |
| 20 | [[2, 256, 32, 128], [2, 4096, 8, 128], [2, 4096, 8, 128], [2, 256, 8, 512]] | ["float16", "float16", "float16", "int32"] | {"inputLayout": "BSND", "is_causal": false, "scaleValue": 0.08838} | [0, 0] | float16-BSND-GQA-zero-input | None / 24.03 |

