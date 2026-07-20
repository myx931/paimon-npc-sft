# Before/After 固定评估协议

版本：2.0；生效日期：2026-07-20。评估题与量表沿用 v1，仅将生成上限从 128 提高到 256；v1 配置与结果保留供审计，不得与 v2 结果混合比较。

## 评估集

- 固定文件：`data/fixtures/eval_questions_v1.jsonl`。
- 共 30 题，六类各 5 题；题目、顺序无关 ID、来源字段和评分量表均不变。
- 全部题目为 AI 辅助构造且尚未完成人工复核。
- 题目 `source_id` 和规范化 prompt 哈希不得出现在训练、验证或测试数据中。

## 固定推理条件

基础模型和 LoRA 模型必须使用相同条件：

- 生成配置：`configs/eval_generation_v2.json`。
- 模型 revision：`15852e8c16360a2fea060d615a32b45270f8a8fc`。
- 模板：`qwen3_5`，non-thinking 模式。
- `do_sample=false`、`temperature=0`、`max_new_tokens=256`、`seed=42`。
- 单题独立会话，不携带上一题历史。
- ms-swift 原始输出单独保留；盲评用输出只允许移除空 `<think></think>` 前缀并记录该操作。

## 盲评与文件契约

每条输出必须记录题号、condition、run ID、模型与 adapter 标识、prompt/response、v2 配置 SHA-256 和完整来源字段。运行级 manifest 记录依赖版本、设备、耗时和原始/规范化文件哈希。

before/after 在每题内以固定 seed 42 盲化为 A/B，按 `data/fixtures/eval_rubric_v1.json` 六维评分。正式比较必须同时覆盖 30 题并使用相同 v2 配置哈希；禁止拿 v1 before 与 v2 after 比较。
