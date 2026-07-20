# Round 3 归档：桥接与游戏原句混合数据

- 状态：训练完成但质量门禁失败（`completed_failed_quality_gate`）
- 日期：2026-07-20
- 训练：251/251 steps，实验定档为 checkpoint 251
- 模型下载：未执行；使用项目已有固定 revision 快照

本轮从前两轮“loss 下降但开放问答失败”出发，冻结 2,000 条桥接候选任务，完成生成、去重、DeepSeek 全量语义审查、确定性漏判过滤和本地 Qwen tokenizer 精确计数。净桥接数据 1,878 条，与 1,000 条已复核游戏原句混合，最终 train/validation/test 为 2,003/412/463。

所有 split 的 `source_id` 和精确内容隔离均通过；固定 30 题与新 12 条开发探针重合为 0。完整样本最大 246 tokens。训练配置为 q/k/v/o LoRA、rank 8、`2e-5`、1 epoch、4-bit NF4、`max_length=256`。训练耗时 111.93 秒，峰值显存约 17.28 GiB；step 251 的 validation loss 最低，为 3.2178。

step 100/200/251 均未通过开发探针。最低 loss 的 step 251 完成固定 30 题后，仍出现长句复读、身份劫持、事实编造和危险建议，所以只保留为实验 checkpoint，不是 release checkpoint。完整决策见 `reports/ROUND3_CLOSED_LOOP.md` 与 `reports/TRAINING_EVAL_V3.md`。
