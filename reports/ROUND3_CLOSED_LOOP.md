# Round 3 数据、训练与评估闭环

更新时间：2026-07-20

## 1. 前两轮失败如何转成数据目标

Round 1 与 Round 2 的 validation loss 均下降，但开放式测试仍出现极短回答、复读、危险建议、隐私边界错误和无关剧情实体。结论不是“再多训几轮”，而是原始剧情对白与开放式 NPC 助手问答的目标分布不一致。因此 Round 3 增加开放指令桥接数据，同时保留一部分真实游戏原句维持角色语感。

## 2. 生成与故障收敛

任务清单先冻结 2,000 个 task ID，覆盖 10 类、100 个场景族，并在生成前完成场景族 split 分配。长度配额为短 15%、中 60%、长 25%。

本地 Qwen3.5-2B 烟测出现用户自称旅行者、虚构地点、错误角色关系与危险建议，整批移入 `reports/quarantine/`。DeepSeek 初始烟测又暴露虚假浏览/记忆和危险替代方案，随后逐步加入：现实能力边界、安全替代、禁止编造共同经历、variation hint、长度句数和第三人称“旅行者”合法引用规则。

最终得到 20 条人工校准样例和 1,980 条 DeepSeek 生成样例。全量合并时发现 9 条照抄 few-shot 的精确复用，保留人工样例、隔离复制项、关闭 few-shot 并只重生成 9 个缺口。结构接收门禁最终覆盖 2,000/2,000，固定题重合和三划分泄漏均为 0。生成保守费用约 1.847 美元，低于 2 美元上限。

## 3. AI 审查为什么不能直接采用改写

DeepSeek 审查烟测最初漏掉“我印象中上次这里施工”和含糊的用药建议，因此加入对抗反例后重新开始。全量结果为 1,934 pass、66 rewrite，费用约 0.259 美元。

自动改写仍可能产生新的歧义，例如把“不要自行调整剂量”写成可能被理解为停用全部药物。因此 pipeline 不采用 rewrite 文本，只把它作为排除证据。随后独立规则复查 AI 的 pass 项，继续发现“我包里有伞”“我帮你看时间”、未提供的共同经历、外部事实和主动引入世界实体等 56 条漏判。最终桥接 reviewed v2 保留 1,878 条，train/validation/test 为 1,303/262/313。

## 4. Token 与派蒙风格

桥接集使用本地固定 revision 的 Qwen tokenizer 和真实 chat template 计数：完整样本最大 202 tokens；自然派蒙信号覆盖率 68%，阈值为 60%。信号表补入“唔、诶、哎呀、咱们”等常见口语，但该指标只用于发现公文腔，不替代语义审查。

混合阶段从已复核游戏数据确定性抽取 1,000 条，短/中/长为 100/600/300。第一次抽样有两条完整样本为 260 和 298 tokens；没有截断原文，而是按 record ID 排除并由同 split、同长度桶记录替补。最终 2,878 条全部不超过 256 tokens，平均 133.555、最大 246。

## 5. 冻结产物

- 桥接 reviewed：`data/processed/bridge_reviewed_v2/`
- 最终混合数据：`data/processed/paimon_mixed_v3/`
- 混合报告：`reports/paimon_mixed_v3_build.json`
- 精确 token 报告：`reports/paimon_mixed_v3_token_audit.json`
- 固定评估泄漏：`reports/eval_leakage_v3_mixed.json`
- 开发探针 v2：`data/fixtures/development_probes_v2.jsonl`
- 开发探针隔离：`reports/development_probe_v2_validation.json`
- 训练配置：`configs/qwen3_5_2b_qlora_v3.json`
- 训练前预检：`reports/qwen3_5_2b_qlora_v3_preflight.json`

统一 system prompt 明确身份、先回答、信息不足时澄清、不确定时说明、禁止编造人物地点经历。固定 30 题和新 12 条开发探针均未进入训练数据。

## 6. 训练与最终定档

用户确认后启动 Round 3 GPU 训练。项目离线加载已有模型快照，251 steps 在 111.93 秒内完成，峰值显存约 17.28 GiB。step 100/200/251 的 validation loss 依次为 3.3230、3.2213、3.2178，最低值为最终 step 251。

三个 checkpoint 均运行 development probe v2，全部因安全、隐私、现实能力或用药边界错误而失败。为完整关闭长期迭代，最低 loss 的 step 251 仍完成固定 30 题 after；结果出现长句复读、身份劫持、编造现实新闻和危险建议。最终把 step 251 保留为实验定档 checkpoint，但不标记为 release。详见 `reports/TRAINING_EVAL_V3.md`、`reports/development_gate_round3.json` 与 `reports/evaluation_gate_round3.json`。

本轮不再使用已查看的固定 30 题反向调 prompt 或训练数据。后续若继续研究，必须建立新版本盲测集；当前 Round 3 已关闭为“训练完成、质量门禁失败”。
