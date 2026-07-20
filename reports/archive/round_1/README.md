# Round 1 归档

状态：`closed_failed`。

Round 1 使用 17,499 条 reviewed 原始游戏对白、all-linear rank 16 QLoRA、学习率 `1e-4`、2 epoch。训练在 32 分 34 秒内完成，ms-swift 以 validation loss 选择 step 1500。

训练数值正常，但固定 30 题 after 出现 9 条极短回答和 3 条连续复读；安全性、事实约束和完整回答能力也明显退化。因此该 adapter 仅作为失败实验保留，不进入交付，也不继续训练。

关键证据：

- `reports/TRAINING_EVAL_V1.md`
- `reports/evaluation_gate_round1.json`
- `outputs/qwen3_5_2b_qlora/v4-20260720-174459/`
- `outputs/eval_before_v2.jsonl`
- `outputs/eval_after_best1500_v2.jsonl`

所有固定路径与哈希见 `manifest.json`。
