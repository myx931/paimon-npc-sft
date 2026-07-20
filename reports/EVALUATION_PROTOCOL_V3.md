# Round 2 Before/After 固定评估协议

版本：3.0；生效日期：2026-07-20。

评估题仍冻结为 `data/fixtures/eval_questions_v1.jsonl`，30 题与量表不变。v3 仅更新 system prompt，使其与 v2 候选训练数据完全一致；生成仍为 non-thinking、greedy、temperature 0、256 tokens、seed 42。

由于 system prompt 已改变，必须使用 `configs/eval_generation_v3.json` 重新生成基础模型 before。禁止将 v2 before 与 v3 after 配对。原始输出、规范化输出、配置哈希、adapter 路径和环境信息分别保留。

自动退化门禁使用 `configs/evaluation_gate_v2.json`：

- 极短回答（不超过 12 字符）比例不高于 10%；
- 连续复读为 0；
- 原样复述问题为 0；
- 平均回复长度位于 25～220 字符；
- 完整覆盖 30 题。

自动门禁通过不等于可交付。之后仍需独立人工 A/B 盲评，after 胜率至少 55%，both-bad 比例不高于 10%，并报告各类别失败案例。
