# Round 3 桥接数据扩量状态

更新时间：2026-07-20

## 当前结论

Round 3 已完成训练前数据闭环，可以进入 GPU 训练，但尚未启动训练，也没有下载模型。

- 冻结生成任务：2,000 条，10 类、100 个场景族，短/中/长严格为 300/1,200/500。
- 生成候选：2,000 条；跨批次精确复用 9 条已隔离并重新生成。
- DeepSeek 全量语义审查：1,934 pass、66 rewrite；rewrite 仅隔离，不采用自动改写。
- 确定性语义规则复查：再隔离 56 条 AI 漏判；最终桥接数据 1,878 条。
- 游戏原句：从 `genshin_data_v2_reviewed` 确定性抽取 1,000 条，短/中/长为 100/600/300。
- 最终混合集：2,878 条；train 2,003、validation 412、test 463。
- 泄漏：`source_id`、精确内容、固定 30 题和开发探针 v2 重合均为 0。
- 本地 Qwen tokenizer 精确计数：完整样本平均 133.555、最大 246 tokens，全部不超过 256。
- 派蒙自然风格信号覆盖率：68%，无禁语、过量感叹或开头集中问题。

## 关键质量处理

本地基础模型生成烟测因角色关系、虚构地点和现实能力错误被整体隔离。DeepSeek 初始烟测也暴露危险替代建议、虚假浏览/记忆和编造经历，提示词随后加入能力、安全、变化角度与长度约束。生成累计保守费用约 1.847 美元。

语义审查单独设置 0.60 美元上限，实际约 0.259 美元。审查模型的自动改写不直接进入训练；只有 `pass` 记录可进入 reviewed 数据。随后用确定性规则继续拦截“我包里有伞”“我帮你看时间”、未提示的共同经历和主动引入的世界实体。完整过程见 `reports/ROUND3_CLOSED_LOOP.md`。

## 训练前配置

`configs/qwen3_5_2b_qlora_v3.json` 固定：

- 本地 `Qwen/Qwen3.5-2B` revision，不访问 Hub；
- 4-bit BNB NF4 QLoRA；
- LoRA 仅 `q_proj/k_proj/v_proj/o_proj`，rank 8、alpha 16；
- 学习率 `2e-5`、1 epoch、micro-batch 8；
- `max_length=256`，non-thinking，packing/padding-free 关闭；
- 训练产物目录 `outputs/qwen3_5_2b_qlora_v3_mixed/`。

dry-run 已确认本地模型与 `.venv/bin/swift` 均可用，且未启动 GPU。真正训练仍必须显式传入 `--confirm-gpu-training`。

## 复现命令

```bash
python scripts/filter_bridge_reviewed.py --dry-run
python scripts/filter_bridge_semantic_rules.py --dry-run
python scripts/build_mixed_dataset.py --dry-run
python scripts/audit_training_tokens.py --dry-run
python scripts/validate_development_probes.py \
  --training-data data/processed/paimon_mixed_v3/train.jsonl \
  --training-data data/processed/paimon_mixed_v3/validation.jsonl \
  --training-data data/processed/paimon_mixed_v3/test.jsonl \
  --dry-run
python scripts/run_qlora.py --config configs/qwen3_5_2b_qlora_v3.json --dry-run
```

## 剩余风险

- 1,878 条桥接数据是 AI-only 全量审查加确定性规则，没有 100% 人工逐条复核。
- 规则偏保守，可能隔离少量本来可用的角色化表达；但没有为凑满 2,000 条而回填风险样本。
- 训练后必须先跑 development probe v2，再决定是否消耗固定 30 题；最终交付仍需 before/after 和人工盲评。
