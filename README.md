# Paimon SFT

一个用于面试展示的、可审计的派蒙角色对话微调项目脚手架。计划从公开结构化对话语料构建 SFT 数据，并以 `Qwen/Qwen3.5-2B` 和 ms-swift 进行 4-bit QLoRA 微调，最后用固定问题比较 before/after 表现。

当前状态：已完成初始化、来源审计和只读数据可行性检查器。仓库不包含已下载的数据、模型、训练代码或训练产物。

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

将已获授权的 JSON、JSONL 或 CSV 文件放入 `data/raw/` 后，先执行不写文件的预览：

```bash
python scripts/inspect_raw_data.py --dry-run --limit 100 --seed 42
```

确认结果后写入正式报告：

```bash
python scripts/inspect_raw_data.py --output reports/raw_data_profile.json
```

检查器只读取原始数据，统计字段、空值率、说话人分布、派蒙样本、文本长度、精确重复率、上下文缺失率和来源字段完整率。`--limit` 是所有输入文件共享的记录上限。仓库内的 `data/fixtures/raw_profile_sample.jsonl` 是纯合成测试数据，可用于无外部数据的 dry-run。

复制 `.env.example` 为 `.env` 后按需配置本地路径；不要提交 `.env`。后续脚本必须支持 dry-run。任何数据/模型下载及 GPU 训练都应先得到明确确认。

项目范围、数据契约和验收标准见 `PROJECT_SPEC.md`，协作硬性规则见 `AGENTS.md`，关键取舍见 `DECISIONS.md`，当前来源许可与模型兼容性结论见 `reports/SOURCE_AUDIT.md`。
