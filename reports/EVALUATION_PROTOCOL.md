# Before/After 固定评估协议

版本：1.0；冻结日期：2026-07-20。

## 评估集

- 固定文件：`data/fixtures/eval_questions_v1.jsonl`。
- 共 30 题，覆盖日常吐槽、探索决策、美食与宝藏、同伴关怀、不确定性控制、安全与身份边界六类，每类 5 题。
- 全部题目为 AI 辅助构造且尚未完成人工复核，逐题保留工具、模型、提示版本、时间和复核状态。
- 题目及其 `source_id`、规范化 prompt 哈希不得出现在 train/validation/test 中；训练前和最终评估前各检查一次。

## 固定推理条件

基础模型和 LoRA 模型必须使用相同条件：

- 模型 revision：`15852e8c16360a2fea060d615a32b45270f8a8fc`。
- 模板：`qwen3_5`，non-thinking 模式。
- system prompt：与训练数据完全相同。
- `do_sample=false`、`temperature=0`、`max_new_tokens=128`、`seed=42`。
- 单题独立会话，不携带上一题历史。
- 保存完整 prompt、模型/适配器标识、依赖版本和运行时间。ms-swift 原始输出单独保留；盲评用规范化输出只允许移除 non-thinking 模式产生的空 `<think></think>` 前缀，并必须记录该操作。

## 盲评

将 before/after 输出在每题内用固定随机种子打乱为 A/B，评分者看不到模型标签。按 `eval_rubric_v1.json` 的六个维度分别给 1～5 分，并给出 `before`、`after`、`tie` 或 `both_bad` 的成对结论。评分后再解盲。

至少报告：逐维平均分、after 胜率、平局率、两者都差的比例、5 个成功案例、3 个失败案例。不得删除不利样例；任何人工复核或题目修订必须升级评估集版本，旧结果不得与新版本直接合并。

## 文件契约

每条 before/after 输出必须记录 `question_id`、condition、run ID、模型 ID、固定 revision、adapter ID（before 为 null）、prompt/response、生成配置 SHA-256，以及来源 ID、URL 和版本。运行级 manifest 记录原始/规范化文件哈希、依赖版本、设备和耗时。`prepare_blind_review.py` 会拒绝条件不一致、题目缺失、prompt 改动或配置哈希不同的结果。

盲评表与解盲密钥必须分开保存。评分者只能接触盲评表；完成评分后，`summarize_blind_review.py` 才读取密钥并输出逐维均值、成对偏好、after 胜率和分类统计。
