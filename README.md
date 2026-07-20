# Paimon SFT

一个用于面试展示的、可审计的派蒙角色对话微调项目脚手架。计划从公开结构化对话语料构建 SFT 数据，并以 `Qwen/Qwen3.5-2B` 和 ms-swift 进行 4-bit QLoRA 微调，最后用固定问题比较 before/after 表现。

> GitHub：[`myx931/paimon-npc-sft`](https://github.com/myx931/paimon-npc-sft)
> 完整作业报告：[实验结果、Loss、对话、目录、迭代与难点](reports/PAIMON_SFT_HOMEWORK_REPORT.md)

当前状态：已完成初始化、来源审计、完整 GenshinData 派蒙上下文对 pipeline、SFT 构建器、首轮 QLoRA 训练和 30 题 before/after 固定评估。首轮训练的最佳 checkpoint 为 step 1500，但初步评估发现极短回答、连续复读和无关剧情实体迁移，尚未达到可交付标准；详见 `reports/TRAINING_EVAL_V1.md`。模型缓存与运行产物均被 Git 忽略。

Round 2 已完成 200 条 AI-only 抽审、数据冻结、v3 before 和 673-step GPU 训练；但 step 100/300/673 均未通过独立开发探针，本轮已关闭为失败，未消耗完整 30 题 after 或进入盲评。完整的“训练→评估→失败分析→数据/参数改进→再次验收”记录见 `reports/ITERATION_CLOSED_LOOP.md`。

Round 3 已建立 20 条开放式角色指令桥接数据 pilot，以及场景族隔离、受保护问题近重复检查和来源元数据契约。pilot 的结构门禁和用户人工检查均已通过；原始方案见 `reports/ROUND3_DATA_PLAN.md`。

Round 3 已完成 2,000 条桥接候选生成、全量 DeepSeek 语义审查、确定性漏判过滤、1,000 条游戏原句混配和 251-step GPU 训练。最终 step 251 的 validation loss 最低（3.2178），但 step 100/200/251 均未通过开发探针；固定 30 题还发现长句复读、身份劫持、事实编造和危险建议。因此 step 251 只作为实验定档，不是 release checkpoint。详见 `reports/TRAINING_EVAL_V3.md` 和 `reports/ROUND3_CLOSED_LOOP.md`。

按轮次整理的轻量归档索引位于 `reports/archive/`；其中记录每轮状态、配置、数据、checkpoint、评估产物和 SHA-256，防止后续迭代覆盖实验记忆。

## 目录

```text
configs/          配置文件
data/raw/         不可修改的原始数据快照
data/interim/     中间数据
data/processed/   可训练/评估数据
data/fixtures/    小型测试夹具与固定问题
src/paimon_sft/   Python 包
scripts/          命令行入口
tests/            pytest 测试
outputs/          本地运行产物
reports/          质检与评估报告
```

## 本地开发

要求 Python 3.10 或更高版本。当前最小测试只需 pytest：

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
pytest -q
```

## 原始数据可行性检查

将内部使用的 JSON、JSONL 或 CSV 文件放入 `data/raw/` 后，先执行不写文件的预览：

```bash
python scripts/inspect_raw_data.py --dry-run --limit 100 --seed 42
```

确认结果后写入正式报告：

```bash
python scripts/inspect_raw_data.py --output reports/raw_data_profile.json
```

检查器只读取原始数据，统计字段、空值率、说话人分布、派蒙样本、文本长度、精确重复率、上下文缺失率和来源字段完整率。`--limit` 是所有输入文件共享的记录上限。仓库内的 `data/fixtures/raw_profile_sample.jsonl` 是纯合成测试数据，可用于无外部数据的 dry-run。

## SFT 数据构建

项目已经在本地完成三轮数据构建和训练。正式数据位于被 Git 忽略的 `data/processed/`；GitHub 仓库仅提交构建代码、配置、审计报告和合成测试夹具，不直接提交正式训练语料。可入库并适合人工查看的 fixture 包括：

- `data/fixtures/sft_build_sample.jsonl`：7 条构建器输入，包含重复样本等失败路径。
- `data/fixtures/ms_swift_train_sample.jsonl`：2 条 ms-swift messages 格式训练样例。
- `data/fixtures/ms_swift_validation_sample.jsonl`：1 条验证样例。

它们都是合成夹具，只用于测试，不能作为正式训练集。最终 Round 3 数据在本地位于 `data/processed/paimon_mixed_v3/{train,validation,test}.jsonl`，共 2,878 条，详细数据和训练结果统一见完整作业报告。

### GenshinDialog 内部样本 pipeline

固定版本的 CHS 样本保存在本地 `data/raw/genshin_dialog_c06fa26/`，原始文件只读且被 Git 忽略。先运行不写文件的解析预览：

```bash
python scripts/import_genshin_dialog.py \
  --input-dir data/raw/genshin_dialog_c06fa26 \
  --dry-run
```

确认后写入中间数据与导入报告：

```bash
python scripts/import_genshin_dialog.py \
  --input-dir data/raw/genshin_dialog_c06fa26 \
  --output data/interim/genshin_dialog_paimon.jsonl \
  --report reports/genshin_dialog_import.json
```

导入器支持普通 `role/content` 会话、带 `id/nextDialogs` 的 raw/talk 图和任务 `item/nextItemId` 图。只接受具有明确非派蒙前驱的派蒙回复；不根据文件顺序臆造分支上下文。当前仓库仅含小样本，构建出的 `data/processed/genshin_dialog_sample/` 用于 pipeline 与训练冒烟测试，不代表完整语料。

### GenshinData 完整派蒙上下文对 pipeline

完整数据固定为 GitLab 镜像 revision `7ad6457973f718484ef8b36569b5f76fab628084`，只读取 `TextMapCHS.json`、`NpcExcelConfigData.json` 和 `DialogExcelConfigData.json`。本地快照位于 `data/raw/genshin_data_7ad64579/`，pipeline 启动时强制校验三个文件的大小和 SHA-256。

先运行不写业务产物的完整预览：

```bash
python scripts/build_genshin_data_pipeline.py \
  --input-dir data/raw/genshin_data_7ad64579 \
  --dry-run
```

确认后生成中间上下文对、提取报告、三个确定性划分和构建报告：

```bash
python scripts/build_genshin_data_pipeline.py \
  --input-dir data/raw/genshin_data_7ad64579
```

提取器优先使用 `talkRole.id → Npc` 映射识别角色，从显式的 `nextDialogs` 边提取“非派蒙上下文 → 派蒙回复”；连续派蒙节点合并为一次回复，分支路径分别保留。缺少前驱、未知说话人或空文本的节点不会被臆造为样本。弱连通对话分量的最小节点 ID 作为稳定 `source_id`，随后全局去重、按 `source_id` 整组划分并强制执行来源与精确内容泄漏检查。

产物位置：

- `data/interim/genshin_data_paimon.jsonl`：保留原节点定位的上下文对。
- `data/processed/genshin_data_full/{train,validation,test}.jsonl`：可供后续训练审核的 messages 数据。
- `reports/genshin_data_extract.json`：文件校验、图解析、拒绝原因和回复合并统计。
- `reports/genshin_data_build.json`：去重、划分和泄漏检查结果。

完整构建当前得到 17,504 条去重样本：train 14,018 条、validation 1,803 条、test 1,683 条。processed 记录除统一 messages 格式外，还保留 `raw_locator`，可回查对话分量、前驱节点和全部回复节点。提取阶段会排除 `$UNRELEASED` 内容并单独计数。

训练前运行全量格式审计；dry-run 不写报告或复核表：

```bash
python scripts/audit_genshin_data.py --dry-run
```

确认后生成 [格式审计报告](reports/genshin_data_quality_audit.json) 和 200 条确定性分层 [复核表](reports/genshin_data_review_sample.jsonl)：

```bash
python scripts/audit_genshin_data.py
```

审计覆盖必需字段与类型、messages 角色顺序、标准字段一致性、原节点定位、记录 ID 唯一性、`source_id` 隔离及精确内容跨集合泄漏。长度策略见 `configs/data_mix_v1.json`：短回复 2～10 字、中回复 11～50 字、长回复 51 字以上；分别允许 12%～25%、60%～78%、8%～20%，以保留自然分布并阻止重建漂移。

本轮经用户确认采用 AI-only 复核。审查配置完整记录工具、模型、提示词版本与哈希、时间和复核状态：

```bash
python scripts/apply_ai_review.py --dry-run
python scripts/apply_ai_review.py
```

200 条样本中 195 条通过、5 条标记。逐条结果见 [AI 审查结果](reports/genshin_data_ai_review.jsonl)，汇总见 [AI 审查报告](reports/genshin_data_ai_review_summary.json)。标记记录通过独立、可回滚的过滤步骤生成 reviewed 数据：

```bash
python scripts/filter_ai_reviewed_data.py --dry-run
python scripts/filter_ai_reviewed_data.py
```

最终 `data/processed/genshin_data_reviewed/` 共 17,499 条：train 14,015、validation 1,802、test 1,682。原 `genshin_data_full` 不被覆盖。

在原始数据画像和来源复核通过后，先对合成 fixture 运行完整 dry-run：

```bash
python scripts/build_sft_dataset.py \
  --input-dir data/fixtures \
  --dry-run \
  --seed 42
```

真实数据构建命令如下；默认拒绝覆盖已有产物：

```bash
python scripts/build_sft_dataset.py \
  --input-dir data/raw \
  --output-dir data/processed \
  --report reports/data_build_report.json \
  --seed 42
```

构建器只保留来源字段完整的派蒙记录，进行非语义文本规范化、全局精确去重，并按 `source_id` 整组划分 train/validation/test。划分后强制检查来源和精确内容哈希是否跨集合；任何泄漏都会使任务失败。缺少上下文的孤立台词暂不进入 SFT，等待人工补充或带完整 AI 标记的辅助构造流程。

## 固定评估集

训练前先验证固定 30 题的结构和训练数据泄漏：

```bash
python scripts/validate_eval_set.py \
  --training-data data/processed/train.jsonl \
  --training-data data/processed/validation.jsonl \
  --dry-run
```

评估题和量表位于 `data/fixtures/eval_questions_v1.jsonl`、`data/fixtures/eval_rubric_v1.json`。当前生成参数为 `configs/eval_generation_v2.json`（上限 256），详细规则见 `reports/EVALUATION_PROTOCOL_V2.md`；v1 配置与结果仅供审计。

## QLoRA 训练预检

下列命令只检查配置、messages schema、来源字段和 train/validation 的 `source_id` 隔离，并打印 ms-swift 命令；不会检查或下载模型，也不会启动 GPU：

```bash
python scripts/run_qlora.py \
  --dataset data/fixtures/ms_swift_train_sample.jsonl \
  --val-dataset data/fixtures/ms_swift_validation_sample.jsonl \
  --dry-run
```

Round 3 正式配置位于 `configs/qwen3_5_2b_qlora_v3.json`，输入为 `paimon_mixed_v3`，固定本地模型 revision、4-bit BNB NF4、`q_proj/k_proj/v_proj/o_proj` LoRA、rank 8、学习率 `2e-5`、1 epoch 和 `max_length=256`。训练前命令为：

```bash
python scripts/run_qlora.py --config configs/qwen3_5_2b_qlora_v3.json --dry-run
```

非 dry-run 仍必须显式提供 `--confirm-gpu-training`；未经本轮用户确认不得使用该参数。

## Before/After 盲评

ms-swift 原始推理结果需要先转换为项目评估格式。转换过程按唯一 prompt 回连固定评估集的题号与来源字段，并仅移除 non-thinking 模板产生的空 `<think></think>` 前缀：

```bash
python scripts/format_inference_results.py \
  --raw-input outputs/swift_before_raw_v1.jsonl \
  --eval-set data/fixtures/eval_questions_v1.jsonl \
  --generation-config configs/eval_generation_v1.json \
  --condition before \
  --run-id qwen3.5-2b-before-v1-20260720 \
  --output outputs/eval_before_v1.jsonl \
  --dry-run
```

2026-07-20 的 v1 before 运行覆盖 30/30 固定题并通过契约校验，但全部响应触及 128-token 上限。经确认已升级至 v2（256 token）并重新生成 before；未来 after 必须使用同一 v2 配置，不能跨版本比较。

模型推理完成后，先严格检查两次运行的题目集合、模型 revision、生成配置哈希和来源字段，再生成不含条件标签的 A/B 盲评表：

```bash
python scripts/prepare_blind_review.py \
  --before outputs/before.jsonl \
  --after outputs/after.jsonl \
  --review-output outputs/blind_review.jsonl \
  --key-output outputs/blind_key.jsonl \
  --dry-run
```

人工填写 `scores_a`、`scores_b`、`pairwise_choice` 和 `notes` 后再解盲汇总：

```bash
python scripts/summarize_blind_review.py \
  --review outputs/blind_review.jsonl \
  --key outputs/blind_key.jsonl \
  --output reports/eval_summary.json \
  --dry-run
```

仓库中的 `eval_outputs_before_sample.jsonl` 和 `eval_outputs_after_sample.jsonl` 只是三题合成测试夹具，带有 `synthetic_fixture=true`，不得作为真实实验结果。正式评估不允许 `--allow-partial`，必须覆盖全部 30 题。

复制 `.env.example` 为 `.env` 后按需配置本地路径；不要提交 `.env`。后续脚本必须支持 dry-run。任何数据/模型下载及 GPU 训练都应先得到明确确认。

项目范围、数据契约和验收标准见 `PROJECT_SPEC.md`，协作硬性规则见 `AGENTS.md`，关键取舍见 `DECISIONS.md`，当前数据源与模型兼容性结论见 `reports/SOURCE_AUDIT.md`。
