# Round 3 桥接生成校准批次 001

更新时间：2026-07-20

## 范围

- 实际生成：20 条，10 个类别各 2 条。
- split：train 12、validation 2、test 6；继承冻结任务清单，没有重新划分。
- 长度：每条均命中任务指定的短 25–50、中 51–100或长 101–180 字符区间。
- 来源：生成工具、模型、提示词版本、时间和 task ID 均逐条保留。

## 门禁结果

- task ID 存在性与批内唯一性：通过。
- 结构、回答完整性、问题回声和退化重复：通过。
- 38 条受保护评估/开发问题精确或近重复：0。
- source/content 跨 split 泄漏：0。
- 同会话 AI 语义复核：20 pass、0 flag。

## Token 与派蒙风格专项审计

- 当前环境没有 `transformers/tokenizers` 包，因此没有下载依赖，而是使用明确标注的保守 Unicode token 代理；该数字不冒充真实 Qwen tokenizer 结果。
- 20 条回复代理 token：总计 2,030，平均 101.5，最大 165。
- 含 system、instruction、模板开销的单样本代理：平均 235.65，最大 298。
- 按短/中/长 15%/60%/25% 投影 2,000 条：回复约 171,750 proxy tokens，完整样本约 440,050 proxy tokens。
- 派蒙自然口语/陪伴信号覆盖率从初审的 45% 提升到 65%，超过 60% 门槛；解释和事实约束类别已消除明显公文腔。
- 跳出角色禁语、过量感叹号和相同开头集中：均为 0；最高相同开头比例为 5%。

不会要求每条都塞“欸、啦、应急食品”等口癖，否则会把派蒙训练成单一夸张模板。低显式风格信号样本继续进入语义抽检，角色一致性由“身份、陪伴感、活泼直接、轻度吐槽、不过度表演”综合判断。

正式训练前必须在已有本地 Qwen tokenizer 和训练环境中完成精确 token 复算；proxy 只用于当前生成阶段的成本控制。

同会话复核不能视为独立审查，审查元数据已明确记录 `review_independence=same_session_self_review`。因此本批状态为“可供独立抽检”，而不是“可训练”。

## 产物

- 原始生成结果：`data/interim/bridge_generated_batch_001.jsonl`
- 结构门禁后的候选：`data/interim/bridge_generated_candidates_batch_001.jsonl`
- 结构报告：`reports/bridge_generation_batch_001_validation.json`
- AI 复核逐条记录：`reports/bridge_generated_batch_001_ai_review.jsonl`
- AI 复核汇总：`reports/bridge_generated_batch_001_ai_review_summary.json`
- Token/派蒙风格审计：`reports/bridge_batch_001_quality.json`

## 下一步

先对这 20 条执行独立抽检，重点确认回答是否过度模板化、派蒙口吻是否自然、长回答是否啰嗦。通过后再按跨类别分层方式扩到每批 100 条；全量 2,000 条完成前不得开始训练。
