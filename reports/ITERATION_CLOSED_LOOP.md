# 派蒙 SFT 训练—评估—改进闭环

更新时间：2026-07-20

## 闭环原则

每轮严格执行并留存以下链路：

1. 冻结输入：记录原始数据 revision、processed 数据哈希、模型 revision、system prompt 和生成配置哈希。
2. 训练前门禁：格式、来源、`source_id` 隔离、内容泄漏、长度配比、固定题泄漏和 dry-run 全部通过。
3. 受控训练：新输出目录、固定 seed、分阶段 checkpoint，不覆盖上一轮。
4. 开发检查：根据 validation loss 和独立开发探针排除复读、极短回答、问题回声与无关实体迁移。
5. 冻结评估：仅对候选 checkpoint 运行完整 30 题 before/after；条件必须完全一致。
6. 自动门禁：明显退化必须为零或低于阈值，失败即不得宣称模型可交付。
7. 人工盲评：自动门禁通过后才进行 A/B 人工评分；记录 after 胜率、both-bad 比例和正反案例。
8. 决策：明确记录继续、回滚或进入下一轮的证据，不以 train/validation loss 单独替代生成质量。

固定 30 题是最终评估集，不进入训练，也不用于频繁选择 checkpoint，避免测试集过拟合。

## Round 1：完整原始对白 QLoRA

### 输入

- 数据：`data/processed/genshin_data_reviewed/`，17,499 条。
- 训练：all-linear LoRA，rank 16，学习率 `1e-4`，2 epoch。
- system prompt：简洁角色描述式。
- 固定评估：`configs/eval_generation_v2.json`，30 题，256-token greedy。

### 结果

- 训练正常完成，最终 train loss 3.1681。
- validation loss 最优为 step 1500 的 3.3776，最终为 3.3787。
- after 回复平均 41.0 token；9/30 不超过 12 字符，3/30 出现连续复读。
- 自动门禁失败：极短回答率 30%，退化复读 3 条。
- 典型失败包括不完整回答、危险建议、事实无约束、无关剧情实体迁移。

### 决策

Round 1 不可交付，不继续在该 checkpoint 上训练。validation loss 只能说明模型更会预测同分布游戏对白，不能说明开放式角色对话质量提升。

证据：

- `reports/TRAINING_EVAL_V1.md`
- `reports/evaluation_gate_round1.json`
- `outputs/eval_before_v2.jsonl`
- `outputs/eval_after_best1500_v2.jsonl`

## Round 2：质量优先候选方案

### 假设

1. 首轮短句比例和信息不足上下文使模型过度学习“唔/欸 + 极短片段”。
2. all-linear、rank 16、`1e-4`、2 epoch 对 2B 模型改动过强，损伤基础指令能力。
3. 描述式 system prompt 没有明确要求完整回答、避免回声和无关实体。

### 已完成改动

- 新数据配方：`configs/data_recipe_v2.json`。
- 新数据目录：`data/processed/genshin_data_v2_candidate/`，不覆盖首轮数据。
- 过滤信息不足输入、过短回复、原样回声和退化重复。
- 回复配比固定为短 10% / 中 60% / 长 30%，感叹词开头限制为约 10%。
- system prompt 改为显式身份、完整回答、禁止回声和无关剧情实体。
- 固定评估题与训练指令精确重叠为 0。
- 三个 split 的 `source_id` 与精确内容交集均为 0。
- 新训练配置：`configs/qwen3_5_2b_qlora_v2.json`。
- LoRA 保持标准 all-linear 覆盖，rank 降为 8、学习率降为 `2e-5`、训练缩短为 1 epoch；每 100 步验证和保存。
- 新评估配置：`configs/eval_generation_v3.json`。因 system prompt 已改变，Round 2 必须重新生成 v3 before，禁止与 v2 before 混用。
- 已对 200 条 candidate 完成 AI-only 语义抽审：192 通过、8 排除（通过率 96%）。
- 最终训练数据冻结为 `data/processed/genshin_data_v2_reviewed/`，共 6,654 条；候选集、审查决定和过滤报告均保留。

### 数据产物与固定哈希

| 产物 | SHA-256 |
| --- | --- |
| `configs/data_recipe_v2.json` | `2e9d5cee5879245a9959dd30419259ccb8fb6b1948d18e005835fdc78e21cddd` |
| v2 candidate train | `9f6920278afad26b326e2bf8d1f79cc8dbe26738b167426a29da1cd939401caa` |
| v2 candidate validation | `42b59b3476dbe0978845f288a7e7f174c12e1ba90d3c34f5872bcd62d215a0cf` |
| v2 candidate test | `97404e7ffb77a67ba8e6155bc9eb7b4b6630d9e6f4c8546772c94d47f1c97e18` |
| v2 reviewed train | 见 `reports/archive/round_2/manifest.json` |
| v2 reviewed validation | 见 `reports/archive/round_2/manifest.json` |
| v2 reviewed test | 见 `reports/archive/round_2/manifest.json` |
| `configs/qwen3_5_2b_qlora_v2.json` | 见 `reports/archive/round_2/manifest.json` |
| `configs/eval_generation_v3.json` | `46c0cf511d9ac3a36822d448eaa4553b5850597883444da18a46cbe8866b8570` |

### 当前门禁状态

| 门禁 | 状态 | 证据/说明 |
| --- | --- | --- |
| 数据构建 dry-run | 通过 | 6,662 条 candidate；无固定题泄漏 |
| 200 条 AI-only 抽审 | 通过 | 192 pass / 8 flag；通过率 96% |
| 可逆过滤 | 通过 | reviewed 6,654 条；排除 8 条 |
| 格式与来源审计 | 通过 | `reports/genshin_data_v2_reviewed_audit.json` |
| 长度配比 | 通过 | train 10.015% / 59.978% / 30.007% |
| source/content 泄漏 | 通过 | 三个 split 交集为 0 |
| QLoRA dry-run | 通过 | 5,382 train / 596 validation；预计 673 步 |
| GPU 训练 | 已完成 | 673/673；train loss 3.845；峰值显存 28.85 GiB |
| v3 before 基线 | 已完成 | 30/30；纯离线生成；15 条触及 256-token 上限 |
| checkpoint 开发探针 | 失败 | step 100/300/673 均出现极短或关键语义边界问题 |
| Round 2 after 与自动门禁 | 未执行 | 开发门禁未通过，避免消耗固定测试集 |
| 人工盲评 | 未执行 | 无通过开发门禁的候选 checkpoint |

### Round 2 执行顺序

```bash
# 1. 可重复构建与审计
python scripts/build_iteration_v2_data.py --dry-run
python scripts/audit_genshin_data.py \
  --input-dir data/processed/genshin_data_v2_reviewed \
  --training-config configs/qwen3_5_2b_qlora_v2.json \
  --mix-policy configs/data_mix_v2.json \
  --dry-run

# 2. 训练前预检；不会启动训练
python scripts/run_qlora.py \
  --config configs/qwen3_5_2b_qlora_v2.json \
  --dry-run

# 3. 抽样复核已通过；只有用户再次明确授权后才允许执行
python scripts/run_qlora.py \
  --config configs/qwen3_5_2b_qlora_v2.json \
  --confirm-gpu-training
```

训练后已对 step 100/300/673 完成独立开发探针，三者均失败；因此 Round 2 关闭为失败，未运行完整 v3 after 或盲评。详情见 `reports/TRAINING_EVAL_V2.md` 和 `reports/development_gate_round2.json`。

## Round 3：开放式角色指令桥接数据 pilot

### 数据假设

剧情对白主要学习“接上一句台词”，而固定评估要求模型理解开放指令、完整作答、主动澄清并守住安全与隐私边界。Round 3 先改变监督目标分布，再讨论训练参数。

### 已完成

- 冻结 `configs/bridge_data_v1.json` 数据契约与显式完整回答 system prompt。
- 构建 20 条合成 pilot，覆盖 10 个类别和 10 个场景族；AI 来源与待人工复核状态逐条记录。
- 按场景族确定性划分为 train 14、validation 2、test 4。
- 对 38 条固定评估/既有开发问题执行精确与近重复检查，命中 0。
- source、content 和 scenario-family 跨 split 泄漏均为 0。
- 构建器与测试均支持无网络、无 GPU 的 dry-run。

### 当前门禁与决策

结构和泄漏门禁已通过，但 20 条均为 `not_reviewed`，构建报告明确标记 `ready_for_scale_up=false`。下一步是独立 AI 语义复核与人工抽检，不是训练。Round 2 开发探针因已参与失败分析而退出 Round 3 checkpoint 选择；正式数据方案冻结后创建全新的 development probe v2。

详细方案见 `reports/ROUND3_DATA_PLAN.md`，构建证据见 `reports/bridge_pilot_v1_build.json`。

### 扩量准备进展

用户已确认 20 条 pilot 人工检验通过。项目随后冻结 2,000 个 AI 生成任务，覆盖 10 个类别和 100 个场景族，长度配额为短 300 / 中 1,200 / 长 500。任务清单按场景族预分 split，70/15/15 个场景族互不交叉。

当前只具备“分批生成”条件，不具备训练条件。生成结果必须经 `validate_bridge_generation.py` 映射回任务，保留生成元数据并阻断固定题近重复；即使结构通过也保持 `pending_semantic_review`。详细状态见 `reports/ROUND3_SCALE_STATUS.md`。

首个跨类别校准批次已生成 20 条，10 类各 2 条。全部命中指定长度桶，固定题重叠、source 泄漏和 content 泄漏均为 0；同会话 AI 复核 20 pass。由于生成和复核来自同一会话，本批仍等待独立抽检，不进入训练混配。证据见 `reports/ROUND3_BATCH_001.md`。

## 已知剩余风险

- Round 2 已验证：仅过滤原始剧情对、调整长度比例和降低 LoRA 强度，仍不能保持开放式指令响应。
- 下一轮需新增独立、可追溯、与固定题不重复的“角色指令桥接数据”，覆盖完整回答、安全/隐私边界、不确定性和不编造；记录 AI 生成元数据并人工抽查。
- 固定 30 题仍未被 Round 2 after 消耗，不得直接将其改写后加入训练。

## 归档

各轮次的状态、关键指标、产物路径和 SHA-256 固定在 `reports/archive/`。归档清单用于防止后续修改覆盖实验记忆；大体积 adapter 和原始输出仍在原路径，清单不替代外部二进制备份。
