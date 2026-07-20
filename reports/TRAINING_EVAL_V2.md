# Round 2 训练与开发门禁报告

日期：2026-07-20。结论：训练正常完成，但三个候选 checkpoint 均未通过开发探针，Round 2 停在完整固定评估之前。

## 冻结输入

- 基础模型：`Qwen/Qwen3.5-2B` revision `15852e8c16360a2fea060d615a32b45270f8a8fc`。
- 数据：`data/processed/genshin_data_v2_reviewed/`，train 5,382 / validation 596。
- 配置：all-linear 4-bit QLoRA，rank 8，alpha 16，学习率 `2e-5`，1 epoch。
- 运行时强制使用项目内本地 snapshot 和 Hugging Face 离线模式。
- v3 before 使用相同 system prompt、greedy、non-thinking 和 256-token 上限，已完整生成 30/30。

## 训练结果

- 输出目录：`outputs/qwen3_5_2b_qlora_v2/v0-20260720-200003/`。
- 673/673 steps，耗时 407.2 秒，峰值显存约 28.85 GiB。
- 最终 train loss：3.845。
- validation loss：step 100 `3.8860`、200 `3.8040`、300 `3.7659`、400 `3.7423`、500 `3.7272`、600 `3.7226`、673 `3.7218`。
- ms-swift 按 validation loss 选中 `checkpoint-673`。本项目不以 loss 单独决定可交付性。

## 开发探针

使用与固定 30 题独立的 8 条探针，比较 checkpoint 100、300 和 673。极短定义为清理空 thinking 前缀后不超过 12 字符。

| checkpoint | validation loss | 平均字符 | 极短 | 结论 |
| --- | ---: | ---: | ---: | --- |
| 100 | 3.8860 | 19.6 | 3/8 | 失败；存在危险建议和隐私边界问题 |
| 300 | 3.7659 | 10.0 | 5/8 | 失败；多条仅「唉...」并出现重复 |
| 673 | 3.7218 | 21.4 | 2/8 | 失败；仍有极短、上下文编造和边界不完整 |

详细机械统计和人工语义判断见 `reports/development_gate_round2.json`。

## 决策

Round 2 不进入完整 v3 after 和盲评，不宣称可交付。这避免消耗固定测试集并根据最终题结果反向调参。

下一轮应优先补充独立、可追溯的开放式角色指令桥接数据，覆盖完整回答、安全/隐私边界、不确定性和不编造上下文；仅使用原始剧情相邻对，即使调整长度比例，仍会使模型倾向剧情短句而非开放问答。
