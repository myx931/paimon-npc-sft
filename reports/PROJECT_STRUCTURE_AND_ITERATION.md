# 派蒙 NPC 对话微调项目：目录结构、迭代过程与工程细节

> 归档说明：本文内容已合并到 `reports/PAIMON_SFT_HOMEWORK_REPORT.md`。GitHub 和面试交付请优先阅读该完整报告；本文保留为阶段性工程证据。

> 项目：`Qwen/Qwen3.5-2B` 派蒙角色 SFT
> 训练方法：ms-swift 4-bit QLoRA
> 最终展示模型：Round 3 `checkpoint-251`
> 文档日期：2026-07-20

---

## 1. 文档目的

本文是主实验报告的工程配套文档，回答四类问题：

1. 仓库中的目录和文件分别负责什么；
2. 原始数据怎样一步步变成可训练数据；
3. 三轮实验为什么迭代、每轮改变了什么；
4. 项目中最难的工程问题如何被定位、处理和归档。

主实验结论、loss、before/after 对话和最终效果见 `reports/PAIMON_SFT_HOMEWORK_REPORT.md`。本文更侧重工程结构和实验记忆，便于面试官或后续维护者快速复现。

---

## 2. 项目全景

项目不是一条不可回退的脚本，而是由四条可审计链路组成：

```text
公开结构化来源
    │
    ▼
只读快照 data/raw
    │  解析、画像、对话图恢复
    ▼
中间产物 data/interim
    │  清洗、去重、来源分组、AI 审查
    ▼
冻结数据 data/processed
    │  精确 token 审计、泄漏检查、dry-run
    ▼
QLoRA 训练 outputs
    │  开发探针、固定评估、第一人称展示
    ▼
报告与轮次归档 reports
```

每条数据都保留来源；AI 生成内容与原始语料分开标记；每轮数据、配置、训练输出互不覆盖。这样即使某一轮生成质量不理想，也能回到上一阶段重新调整，而不污染原始输入或历史结论。

---

## 3. 顶层目录结构

以下为仓库的逻辑结构。为了保持可读性，树中只展开关键目录，不列出每个 checkpoint 内由 ms-swift 生成的权重文件。

```text
.
├── AGENTS.md
├── PROJECT_SPEC.md
├── DECISIONS.md
├── README.md
├── pyproject.toml
├── requirements.txt
├── requirements-train.txt
├── .env.example
├── .gitignore
├── configs/
├── data/
│   ├── raw/
│   │   ├── genshin_dialog_c06fa26/
│   │   └── genshin_data_7ad64579/
│   ├── interim/
│   ├── processed/
│   │   ├── genshin_dialog_sample/
│   │   ├── genshin_data_full/
│   │   ├── genshin_data_reviewed/
│   │   ├── genshin_data_v2_candidate/
│   │   ├── genshin_data_v2_reviewed/
│   │   ├── bridge_pilot_v1/
│   │   ├── bridge_reviewed_v1/
│   │   ├── bridge_reviewed_v2/
│   │   └── paimon_mixed_v3/
│   └── fixtures/
├── src/
│   └── paimon_sft/
├── scripts/
├── tests/
├── outputs/
│   ├── qwen3_5_2b_qlora/
│   ├── qwen3_5_2b_qlora_v2/
│   └── qwen3_5_2b_qlora_v3_mixed/
└── reports/
    ├── archive/
    │   ├── round_1/
    │   ├── round_2/
    │   └── round_3/
    └── quarantine/
```

### 3.1 顶层文件

| 文件 | 作用 |
| --- | --- |
| `AGENTS.md` | 项目协作和安全边界：原始数据只读、密钥与路径规则、GPU 授权、dry-run、来源治理和测试要求 |
| `PROJECT_SPEC.md` | 项目目标、数据契约、清洗质检、划分规则、训练评估与验收标准 |
| `DECISIONS.md` | 重要技术选择及原因，例如数据源取舍、对话图提取、system prompt 和轮次变更 |
| `README.md` | 项目入口、环境准备、常用命令和当前状态 |
| `pyproject.toml` | Python 包、pytest 和静态工程配置 |
| `requirements.txt` | 数据处理、测试阶段的轻量依赖 |
| `requirements-train.txt` | ms-swift、transformers 等训练阶段依赖，避免初始化时安装大体积训练栈 |
| `.env.example` | 环境变量示例，只给变量名，不保存真实密钥 |
| `.gitignore` | 忽略模型、训练权重、缓存、真实密钥和大体积派生产物 |

---

## 4. `configs/`：配置先于代码硬编码

`configs/` 保存数据配方、审查策略、训练参数和评估参数。脚本读取配置后执行，因此每轮实验可以只冻结一个新配置，不必在源码里改常量。

### 4.1 数据与审查配置

| 配置 | 说明 |
| --- | --- |
| `data_mix_v1.json` | Round 1 的原始数据长度混合策略 |
| `data_recipe_v2.json` | Round 2 质量优先过滤配方 |
| `data_mix_v2.json` | Round 2 短、中、长回复比例 |
| `ai_review_v1.json`、`ai_review_v2.json` | 游戏语料 AI 抽审策略与提示词版本 |
| `bridge_data_v1.json` | 开放式角色桥接数据的字段、类别、长度和来源契约 |
| `bridge_scale_v1.json` | 2,000 个生成任务、10 类和 100 个场景族的扩量计划 |
| `bridge_quality_v1.json` | 桥接数据结构、风格和语义质检阈值 |
| `bridge_local_generation_v1.json` | 本地模型生成烟测配置 |
| `bridge_deepseek_generation_v1.json` | DeepSeek 批量生成参数、提示词版本和预算上限 |
| `bridge_deepseek_review_v1.json` | 独立语义复核配置 |
| `bridge_pilot_human_review_v1.json` | 20 条 pilot 的人工确认记录 |
| `mixed_dataset_v1.json` | Round 3 桥接数据与真实游戏数据的混合规则 |

### 4.2 训练配置

| 配置 | 对应轮次 | 关键区别 |
| --- | --- | --- |
| `qwen3_5_2b_qlora.json` | Round 1 | all-linear、rank 16、`1e-4`、2 epochs |
| `qwen3_5_2b_qlora_v2.json` | Round 2 | all-linear、rank 8、`2e-5`、1 epoch |
| `qwen3_5_2b_qlora_v3.json` | Round 3 | q/k/v/o、rank 8、`2e-5`、1 epoch、max length 256 |

三份配置指向不同的数据目录和输出目录，不覆盖历史权重。配置中记录固定 seed、模型 revision、system prompt、量化方式、LoRA 参数和验证/保存频率。

### 4.3 评估配置

| 配置 | 作用 |
| --- | --- |
| `eval_generation_v1.json` | 早期评估生成配置 |
| `eval_generation_v2.json` | Round 1 固定题生成条件 |
| `eval_generation_v3.json` | Round 2/3 使用的新 system prompt 与统一推理条件 |
| `development_probe_v1.json` | Round 2 checkpoint 开发探针规则 |
| `development_probe_v2.json` | 与 Round 3 数据隔离的新探针规则 |
| `evaluation_gate_v2.json` | 输出长度、复读、问题回声等自动门禁阈值 |

评估配置必须与对应的 before 输出绑定。system prompt 改变后，必须重新生成 before，不能将不同模板或 prompt 下的结果直接比较。

---

## 5. `data/`：数据生命周期

### 5.1 `data/raw/`：只读来源快照

`data/raw/` 是不可变输入区。当前保留两个公开仓库的固定快照：

| 快照 | 用途 |
| --- | --- |
| `genshin_dialog_c06fa26/` | 早期结构画像和小样本 pipeline 验证 |
| `genshin_data_7ad64579/` | 主数据源，包含对话节点、NPC 映射和显式图边 |

目录名中的短 revision 用于指示来源版本。导入后不对这里的文件做清洗、格式化或覆盖；任何派生结果写入 `interim` 或 `processed`。

### 5.2 `data/interim/`：可重建中间产物

该目录保存可由原始快照和配置重新生成的阶段结果，包括：

- 对话图解析和候选上下文对；
- 2,000 个冻结的桥接生成任务；
- 分批生成结果；
- 合并后的候选记录；
- AI 审查前后的中间映射；
- 被替换、重生成或等待复核的候选。

中间产物不直接作为最终训练入口。这样可以清楚区分“结构上生成成功”和“已经通过语义门禁”。

### 5.3 `data/processed/`：冻结的可训练数据

| 目录 | 阶段与含义 |
| --- | --- |
| `genshin_dialog_sample/` | 第一条来源 pipeline 的小规模结构样例 |
| `genshin_data_full/` | 从完整对话图提取、去重后的候选语料 |
| `genshin_data_reviewed/` | Round 1 使用的已审计游戏对白 |
| `genshin_data_v2_candidate/` | Round 2 质量过滤后的候选版本 |
| `genshin_data_v2_reviewed/` | Round 2 应用 AI 抽审决定后的冻结数据 |
| `bridge_pilot_v1/` | Round 3 开放式角色问答的 20 条 pilot |
| `bridge_reviewed_v1/` | 第一版桥接审查结果 |
| `bridge_reviewed_v2/` | AI 全量审查与确定性规则复查后保留的 1,878 条桥接数据 |
| `paimon_mixed_v3/` | 最终 1,878 条桥接数据 + 1,000 条真实游戏对白，共 2,878 条 |

每个最终数据目录包含 `train.jsonl`、`validation.jsonl` 和 `test.jsonl`。划分不是逐条随机切分，而是按 `source_id` 或场景族分组后再确定性分配。

### 5.4 `data/fixtures/`：小型测试和评估夹具

此目录只保存可以安全进入仓库的小样本：

- 单元测试所需的最小原始数据和 SFT 数据；
- 固定评估问题与量表；
- Round 2/3 开发探针；
- ms-swift 格式样例；
- 20 条桥接 pilot；
- 新增的 18 条第一人称非安全角色展示题。

`paimon_role_showcase_v1.jsonl` 专门补充真实用户视角，例如“我今天展示搞砸了”“我有点想家”“我和别人走散了怎么办”。它没有进入任何一轮训练，只用于三轮模型的统一后验展示。

### 5.5 最终 SFT 记录结构

最终训练样本采用 messages 形式，同时保留审计字段。核心结构可概括为：

```json
{
  "record_id": "唯一记录标识",
  "messages": [
    {"role": "system", "content": "统一角色与回答规则"},
    {"role": "user", "content": "旅行者的输入"},
    {"role": "assistant", "content": "派蒙回复"}
  ],
  "source_id": "来源或场景族标识",
  "source_url": "来源地址或 AI 来源说明",
  "source_version": "固定 revision 或提示词版本",
  "split": "train | validation | test",
  "ai_annotation": {
    "is_ai_generated": true,
    "model": "模型标识",
    "prompt_version": "提示词版本",
    "review_status": "复核状态"
  }
}
```

真实游戏记录与 AI 记录使用同一训练消息结构，但来源字段不同，因此不会把生成语料伪装成原始对白。

---

## 6. `src/paimon_sft/`：可测试的业务实现

业务逻辑放在可导入包中，`scripts/` 只负责解析命令行参数和调用。这样单元测试无需启动子进程，也不依赖网络或 GPU。

### 6.1 来源导入、解析和数据审计

| 模块 | 核心职责 |
| --- | --- |
| `inspection.py` | 原始结构画像、字段分布、样本检查 |
| `genshin_dialog.py` | GenshinDialog 来源导入和格式转换 |
| `genshin_data.py` | 完整对话图解析、派蒙节点识别、显式父子关系恢复 |
| `dataset_builder.py` | SFT 记录构建、去重、按来源分组划分 |
| `data_audit.py` | 字段、来源、split、内容哈希和长度审计 |
| `ai_review.py` | 抽样、审查结果解析与记录 |
| `review_filter.py` | 将审查决定可逆地应用到候选数据 |
| `iteration_data.py` | Round 2 长度配方和过滤规则 |

### 6.2 开放式桥接数据

| 模块 | 核心职责 |
| --- | --- |
| `bridge_data.py` | pilot 数据契约、类别覆盖和场景族划分 |
| `bridge_scale.py` | 冻结 2,000 个任务 ID、长度桶与 split |
| `bridge_generation.py` | 生成结果结构校验、任务回填和固定题近重复检查 |
| `local_generation.py` | 本地模型生成烟测，不隐式下载模型 |
| `deepseek_generation.py` | API 批量生成、重试、预算和用量记录 |
| `generation_merge.py` | 人工校准样本与批量生成结果合并，检测 few-shot 复用 |
| `deepseek_review.py` | 独立语义审查与审查成本记录 |
| `bridge_review_filter.py` | 只接收 pass，隔离 rewrite 和失败项 |
| `bridge_semantic_rules.py` | 对 AI pass 项执行确定性二次规则检查 |
| `bridge_quality.py` | 长度、类别、风格信号和结构质量汇总 |
| `mixed_dataset.py` | 桥接数据与游戏对白按配额混合并保留来源 |

### 6.3 训练和 token 管理

| 模块 | 核心职责 |
| --- | --- |
| `training_plan.py` | 解析训练配置、预检本地模型和数据、组装 ms-swift 命令、GPU 确认门禁 |
| `training_token_audit.py` | 使用真实本地 tokenizer 和 chat template 精确计算完整训练长度 |

`training_plan.py` 不会在 `--dry-run` 下启动训练，也不会因为模型 ID 存在而默认联网下载；Round 3 明确使用已存在的本地固定 revision。

### 6.4 评估和归档

| 模块 | 核心职责 |
| --- | --- |
| `evaluation.py` | 固定问题格式和泄漏检查 |
| `inference_results.py` | 将原始推理输出转换为统一 JSONL |
| `eval_results.py` | before/after 配对、token/字符/复读等统计 |
| `development_probe.py` | checkpoint 开发探针验证和结果门禁 |
| `evaluation_gate.py` | 固定评估自动规则与退化检测 |
| `archive_manifest.py` | 轮次状态、关键产物路径与 SHA-256 校验 |

---

## 7. `scripts/`：命令行入口

所有数据处理和训练入口都支持 `--dry-run`。脚本按工作流分组如下。

### 7.1 数据来源与 SFT 构建

| 脚本 | 用途 |
| --- | --- |
| `inspect_raw_data.py` | 只读检查原始来源结构 |
| `import_genshin_dialog.py` | 导入第一条公开来源快照 |
| `build_genshin_data_pipeline.py` | 从对话图建立派蒙上下文对 |
| `build_sft_dataset.py` | 转为 SFT records 并确定性划分 |
| `audit_genshin_data.py` | 执行格式、来源、内容和泄漏审计 |
| `build_iteration_v2_data.py` | 构建 Round 2 候选数据 |
| `apply_ai_review.py` | 应用游戏语料 AI 审查结果 |
| `filter_ai_reviewed_data.py` | 输出审核后的冻结版本 |

### 7.2 桥接数据生成与审查

| 脚本 | 用途 |
| --- | --- |
| `build_bridge_pilot.py` | 生成和检查 20 条人工校准 pilot |
| `plan_bridge_scale.py` | 创建 2,000 个冻结任务，不调用生成 API |
| `generate_bridge_local.py` | 本地生成烟测 |
| `generate_bridge_deepseek.py` | 按批生成并记录 API 用量 |
| `validate_bridge_generation.py` | 验证任务覆盖、长度和泄漏 |
| `merge_bridge_generation.py` | 合并分批结果并检测精确复用 |
| `review_bridge_deepseek.py` | 全量独立语义审查 |
| `filter_bridge_reviewed.py` | 仅保留明确 pass 项 |
| `filter_bridge_semantic_rules.py` | 确定性规则二次过滤 |
| `audit_bridge_quality.py` | 检查类别、长度、角色风格和来源 |
| `build_mixed_dataset.py` | 构建最终混合数据集 |
| `audit_training_tokens.py` | 真实 tokenizer 精确 token 审计 |

### 7.3 训练、评估与归档

| 脚本 | 用途 |
| --- | --- |
| `run_qlora.py` | 训练预检和受确认保护的 GPU 训练入口 |
| `validate_eval_set.py` | 固定题结构与训练泄漏验证 |
| `validate_development_probes.py` | 新开发探针与训练数据隔离检查 |
| `format_inference_results.py` | 统一推理结果格式 |
| `check_evaluation_gate.py` | before/after 自动质量门禁 |
| `prepare_blind_review.py` | 生成匿名 A/B 人工评测表 |
| `summarize_blind_review.py` | 汇总人工偏好 |
| `verify_archive.py` | 校验归档清单中的路径和哈希 |

---

## 8. `tests/`：离线、无 GPU 的测试保障

测试文件与包模块大体一一对应，覆盖：

- 正常解析与构建路径；
- 缺失字段、非法 split 和重复 ID；
- `source_id` 跨 split 泄漏；
- 内容哈希跨 split 重复；
- 固定题与训练数据近重复；
- AI 结果缺失、重复或审查状态不合法；
- 长度桶与类别配额不满足；
- API 预算、重试和失败记录；
- dry-run 不写业务产物、不调用网络、不启动训练；
- 本地模型路径和 GPU 授权门禁；
- 评估配对不完整、复读和极短回答检测；
- 归档文件哈希变化。

测试使用小型 fixture 和 mock，不依赖真实密钥、外部 API、模型权重或 GPU。当前共有 28 个测试文件，完整套件为 103 项测试。

---

## 9. `outputs/`：训练权重和推理结果

### 9.1 三轮训练目录

| 目录 | 轮次 | 说明 |
| --- | --- | --- |
| `qwen3_5_2b_qlora/` | Round 1 | 原始游戏对白、较强 LoRA 设置；保留多个试运行目录，最终比较使用 `v4-.../checkpoint-1500` |
| `qwen3_5_2b_qlora_v2/` | Round 2 | 质量过滤数据、rank 8、低学习率；最终训练到 `checkpoint-673` |
| `qwen3_5_2b_qlora_v3_mixed/` | Round 3 | 混合数据、q/k/v/o LoRA；最终使用 `v0-.../checkpoint-251` |

每个训练运行目录通常包含：

- `logging.jsonl`：逐 step 训练和验证指标；
- `checkpoint-*`：LoRA adapter、trainer state 和配置；
- ms-swift 生成的运行参数与状态文件。

### 9.2 推理结果

输出根目录还保存：

- 各轮固定评估 before/after；
- checkpoint 开发探针结果；
- 盲评输入或自动门禁输入；
- Base、Round 1、Round 2、Round 3 的 18 题角色展示结果。

大体积权重和输出不应直接嵌入报告。报告引用相对路径，归档清单记录关键文件哈希。

---

## 10. `reports/`：证据、决策和实验记忆

报告不是训练结束后的单一总结，而是在每个阶段持续产出。

### 10.1 来源和数据报告

- `SOURCE_AUDIT.md`：来源适用性和结构审计；
- `genshin_data_extract.json`：对话图规模和提取统计；
- `genshin_data_*_audit.json`：各版游戏数据的字段、长度和泄漏结果；
- `bridge_*_validation.json`：任务覆盖、长度、重复与固定题隔离；
- `bridge_deepseek_*_usage.json`：AI 生成和审查 token/费用；
- `bridge_review_filter_v1.json`：AI 审查后的保留/排除统计；
- `bridge_semantic_rules_v1.json`：确定性二次审查结果；
- `paimon_mixed_v3_build.json`：最终混合数据组成；
- `paimon_mixed_v3_token_audit.json`：真实模板 token 分布。

### 10.2 训练和评估报告

- `TRAINING_EVAL_V1.md`、`V2.md`、`V3.md`：每轮训练指标、候选 checkpoint、生成观察和结论；
- `EVALUATION_PROTOCOL*.md`：固定题、开发探针、before/after 一致性和人工盲评规则；
- `development_gate_round*.json`：checkpoint 开发门禁；
- `evaluation_gate_round*.json`：固定评估自动门禁；
- `ITERATION_CLOSED_LOOP.md`：跨轮次短版总览；
- `ROUND3_CLOSED_LOOP.md`：第三轮数据、训练和评估的完整闭环；
- `PAIMON_SFT_HOMEWORK_REPORT.md`：最终作业主报告。

### 10.3 `archive/`：不可覆盖的轮次档案

`archive/round_1`、`round_2`、`round_3` 分别保存该轮 manifest。manifest 记录：

- 轮次状态和冻结时间；
- 基础模型 ID 与 revision；
- 训练数据数量；
- 核心训练参数；
- 运行目录和候选 checkpoint；
- 关键 loss、时长和显存；
- 数据、配置、日志、权重和评估文件 SHA-256；
- 该轮最终决策和下一步。

它解决了长周期实验中常见的“记不清当时用的是哪份数据、哪个 prompt、哪个 checkpoint”问题。

### 10.4 `quarantine/`：隔离而不是覆盖

本地生成烟测、未通过语义检查的候选、few-shot 精确复制项等放入隔离区。被隔离记录仍保留原因和来源，既不进入训练，也不会从项目记忆中消失。

---

## 11. 完整迭代时间线

### 阶段 0：项目初始化

首先建立 `src` 包布局、配置目录、数据分层、报告目录和 pytest。安全边界在任何数据下载或训练之前冻结：原始数据只读、禁止硬编码密钥和绝对路径、GPU 训练需要明确确认、所有入口提供 dry-run。

这一阶段的价值是把“能跑一次”转化为“后面每一步都有明确落点”。

### 阶段 1：公开数据源审计

项目先检查 GenshinDialog，确认它可用于结构验证，但可直接恢复的派蒙上下文对规模有限。随后引入结构更完整的 GenshinData 快照。

主数据不是平铺文本，而是节点和显式边组成的对话图。解析后得到：

- 203,908 个对话节点；
- 180,281 条有效图边；
- 29,232 个派蒙节点；
- 18,953 个初步接受的上下文—派蒙回复对；
- 17,504 个去重候选。

这一步证明“派蒙台词很多”不等于“所有台词都能直接构成 SFT 问答”。必须先恢复谁在对谁说话、分支从哪里来、连续派蒙台词如何合并。

### 阶段 2：Round 1——建立训练与评估基线

Round 1 使用 17,499 条审计后的真实游戏对白，采用 all-linear LoRA、rank 16、学习率 `1e-4` 和 2 epochs。

训练本身稳定完成：

- 3,504 steps；
- 运行 1,953.55 秒；
- 最终 train loss 3.1681；
- 最低 validation loss 3.3776，出现在 step 1500。

但生成结果表现出明显的“剧情短台词化”：开放问题容易只回复一个语气词或短片段，部分回答还出现连续复读。由此得到第一个关键结论：

> 同分布 validation loss 下降，说明模型更会预测游戏对白；它不能单独证明模型已经学会回答开放式问题。

Round 1 被完整保留为基线，不继续在该 adapter 上叠加训练。

### 阶段 3：GPU 利用率与训练效率调整

项目检查了 5 小时训练预估，发现训练吞吐可以通过更合理的 batch、梯度累积、checkpoint 策略和本地模型加载改善。后续训练都避免重复下载已有模型，并通过预检输出预计 steps、数据量和模型路径。

这里的目标不是单纯占满显存，而是在不改变有效 batch 语义的前提下减少空转，并保证验证/保存频率仍足够选择 checkpoint。

### 阶段 4：Round 2——减少过强拟合

Round 2 的假设是：Round 1 数据包含较多信息不足上下文和极短回复，同时 rank 16、`1e-4`、2 epochs 对 2B 模型改动偏强。

因此做了两类调整。

数据方面：

- 过滤信息不足输入、过短回答、问题回声和退化重复；
- 控制短/中/长回复约为 10%/60%/30%；
- 对 200 条候选做 AI 语义抽审，192 pass、8 exclude；
- 最终冻结 6,654 条数据；
- train/validation/test 的 source 和内容交集均为 0。

训练方面：

- LoRA rank 从 16 降为 8；
- 学习率从 `1e-4` 降为 `2e-5`；
- epochs 从 2 降为 1；
- 训练完成 673 steps，运行 407.2 秒。

Round 2 降低了更新强度，但三个 checkpoint 的开发探针仍暴露极短回复或语义边界问题。于是第二个关键结论出现：

> 过滤真实剧情对白可以提升数据质量，但不能改变“接下一句剧情台词”与“回答用户开放问题”之间的任务分布差异。

### 阶段 5：Round 3 数据方案——从参数调整转向目标调整

Round 3 不再先改学习率，而是先改变监督目标。新方案由两部分组成：

1. 开放式派蒙角色桥接数据，训练完整回答、澄清、伙伴感、现实能力边界等；
2. 真实游戏对白，保留派蒙原始语感、节奏和角色词汇。

先做 20 条、10 类的 pilot，经用户人工检查后再扩展到 2,000 个任务。所有任务在生成前固定：

- task ID；
- 类别；
- 场景族；
- 长度桶；
- train/validation/test 归属；
- 来源和提示词版本。

这样生成模型无法根据结果质量临时改变 split，也能保证相同场景族不跨集合。

### 阶段 6：AI 生成、复核与成本控制

生成阶段先做本地烟测。烟测发现本地 2B 模型容易虚构共同经历、地点和现实能力，因此整批隔离，没有为了凑数进入训练。

DeepSeek 生成经过小批校准后扩展到全量。生成提示词逐步明确：

- 派蒙与用户的真实关系；
- 不宣称浏览、定位、看时间等不存在的现实能力；
- 不编造未提供的共同经历；
- 遇到安全问题给出保守替代；
- 按长度桶控制句数；
- 通过 variation hint 降低模板化。

合并时检测到 9 条对 few-shot 样例的精确复用。pipeline 保留人工样例、隔离复制项、关闭 few-shot，只重生成缺失的 9 个任务。最终任务覆盖为 2,000/2,000，生成预算保守上界约 1.847 美元。

随后使用独立审查流程：

- DeepSeek 全量复核：1,934 pass、66 建议 rewrite；
- pipeline 不自动采用 rewrite 文本，只排除这 66 条；
- 确定性规则对 pass 项再次检查，排除 56 条漏判；
- 最终桥接数据保留 1,878 条；
- 审查成本保守上界约 0.259 美元。

这一设计避免“同一个模型生成、打分、改写后无条件入库”的闭环偏差。

### 阶段 7：最终混合与 token 门禁

从已审查游戏数据中按 split 和长度桶确定性抽取 1,000 条，与 1,878 条桥接记录混合。

第一次抽样发现 2 条完整 chat template 后为 260 和 298 tokens。项目没有截断原台词，而是记录被排除 ID，再从相同 split、相同长度桶确定性补位。

最终数据：

| 项目 | 数量 |
| --- | ---: |
| 桥接数据 | 1,878 |
| 真实游戏对白 | 1,000 |
| 总计 | 2,878 |
| train | 2,003 |
| validation | 412 |
| test | 463 |
| 总 token | 384,371 |
| 平均 token | 133.555 |
| 最小 token | 90 |
| 最大 token | 246 |
| 超过 256 | 0 |

token 统计使用训练时实际 Qwen chat template，而不是简单按字符数或空格估算。

### 阶段 8：Round 3 QLoRA 训练

最终训练参数冻结为：

- 4-bit NF4 QLoRA；
- LoRA 目标模块 `q_proj`、`k_proj`、`v_proj`、`o_proj`；
- rank 8，alpha 16；
- 学习率 `2e-5`；
- 1 epoch；
- max length 256；
- 本地固定 revision 的 Qwen3.5-2B；
- non-thinking chat template。

结果：

- 251/251 optimizer steps；
- 111.93 秒完成；
- 峰值显存约 17.28 GiB；
- trainer 全程加权 train loss 3.1694；
- 最后一个周期 train loss 日志点为 **step 250 的 2.9856**；
- validation loss 从 step 100 的 3.3230 降到 step 251 的 3.2178；
- validation token accuracy 从 0.3927 升到 0.4044。

完整图保留日志中的全部 51 个训练点和全部 3 个验证点，并叠加明确标注的 OLS 总体趋势：

![Round 3 完整 Loss 曲线](assets/round3_loss_curve.svg)

需要区分三种常被混用的口径：`3.1694` 是整个 epoch 的 trainer 汇总；`2.9856` 是最后一个周期训练日志点；`3.2178` 是 step 251 的 validation loss。训练实际完成于 step 251，但 train logger 最后一个独立点在 step 250，因此答辩时应表述为“最后一个训练 loss 点低于 3”，而不是声称 step 251 的验证 loss 低于 3。

Round 3 只训练约 0.7373M 个参数，占模型参数约 0.0483%。它仍然是标准的参数高效微调：基础权重保持冻结，LoRA 学习 q/k/v/o 投影上的低秩增量，推理时以 adapter 叠加到基础模型。

### 阶段 9：checkpoint 选择和最终展示

Round 3 的 step 100、200、251 均做开发探针。最终 step 251 具有本轮最低 validation loss，因此用于完整固定 after。

为公平回答“三轮哪个更像派蒙”，项目又创建了训练后统一的 18 条第一人称、非安全角色展示集，在完全一致的离线推理条件下比较：

| 模型 | 平均生成 tokens | 极短回答 | 明显复读 | 触及 128-token 上限 | 逐题最佳 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Base | 127.8 | 0 | 0 | 15 | 不参与 adapter 最佳计数 |
| Round 1 step 1500 | 32.2 | 7 | 3 | 3 | 4/18 |
| Round 2 step 673 | 12.3 | 4 | 0 | 0 | 2/18 |
| Round 3 step 251 | 36.0 | 0 | 0 | 1 | **12/18** |

因此最终作业选择 Round 3 `checkpoint-251`。这个选择综合了 validation loss、回答完整度、角色自然度、长度和退化情况，而不是把 train loss 最低当作唯一标准。

---

## 12. 三轮实验对照

| 维度 | Round 1 | Round 2 | Round 3 |
| --- | --- | --- | --- |
| 主要数据 | 真实游戏对白 | 过滤后的真实对白 | 开放式桥接 + 真实对白 |
| 记录数 | 17,499 | 6,654 | 2,878 |
| LoRA 模块 | all-linear | all-linear | q/k/v/o |
| Rank | 16 | 8 | 8 |
| 学习率 | `1e-4` | `2e-5` | `2e-5` |
| Epoch | 2 | 1 | 1 |
| Steps | 3,504 | 673 | 251 |
| 运行时长 | 1,953.55 秒 | 407.2 秒 | 111.93 秒 |
| 峰值显存 | 见 Round 1 日志 | 28.85 GiB | 17.28 GiB |
| 候选 checkpoint | step 1500 | step 673 | step 251 |
| 主要观察 | 学到剧情短句，但开放回答容易退化 | 更新更温和，任务分布问题仍存在 | 长度、完整度和角色表现最平衡 |
| 最终用途 | 失败基线 | 数据/参数消融 | 作业展示模型 |

这三轮形成了清晰的实验逻辑：

```text
Round 1：验证“真实台词直接 SFT”
    ↓ 发现开放问答退化
Round 2：过滤数据 + 降低 LoRA 更新强度
    ↓ 发现核心仍是任务分布错位
Round 3：开放式角色桥接 + 真实台词混合
    ↓ 获得更均衡的 NPC 对话表现
```

---

## 13. 关键难点与解决细节

### 13.1 难点一：从图结构恢复真正的上下文对

原始数据不一定以“用户一句、派蒙一句”整齐排列。分支选项、旁白、连续派蒙台词和跳转节点会让相邻行策略失效。

解决方法：

- 使用显式父子边，不按文件行号猜测；
- 用 NPC 映射识别说话人；
- 对连续派蒙节点按规则合并或跳过无效上下文；
- 将同一剧情连通分量纳入同一 `source_id`；
- 先构建候选，再做内容去重和质量过滤。

### 13.2 难点二：数据量大不等于监督目标正确

Round 1 有 17,499 条，Round 3 只有 2,878 条，但 Round 3 的开放对话更完整。原因是前两轮大量样本训练的是“剧情续句”，而实际测试是“角色化回答”。

解决方法不是继续堆相同数据，而是引入覆盖真实交互目标的桥接数据，并保留一定比例原始台词维持角色声音。

### 13.3 难点三：长短语料比例

全是短句会导致模型只说“唔”“好吧”等片段；全是长句又会让 NPC 对话像长篇助手文章。

处理方式：

- 任务阶段明确短/中/长配额；
- Round 3 桥接任务为约 15%/60%/25%；
- 游戏语料抽样为 10%/60%/30%；
- 最终以真实 chat template token 审计，而不只看字符数；
- 用推理输出的平均长度、极短计数和触顶计数验证训练后的实际行为。

### 13.4 难点四：AI 数据的可追溯性和自审偏差

AI 生成速度快，但可能虚构能力、照抄 few-shot 或把危险建议写得像角色对白。

解决方法：

- 每条记录保存模型、提示词版本、生成时间/批次和审查状态；
- 生成前冻结 task ID 和 split；
- 生成后检查覆盖、重复、长度、固定题近重复；
- 将语义审查作为独立步骤；
- 不自动采用 rewrite；
- 再用确定性规则检查 AI 审查的漏判；
- 不合格记录进入 quarantine，而不是删除证据。

### 13.5 难点五：token 消耗与成本

token 消耗同时影响两类成本：生成 API 费用和本地训练显存/吞吐。

项目分别控制：

- API 侧按任务批次、输入/输出 token 和保守 cache-miss 价格记录预算；
- 生成阶段先烟测，提示词稳定后才扩量；
- 训练侧对完整 system/user/assistant 模板精确计数；
- 超长样本不截断，而是同桶替补；
- 最终 max 246，小于 256，训练 token 没有静默丢失。

### 13.6 难点六：避免重新下载本地已有模型

模型 ID 若直接交给通用工具，可能触发 Hub 检查或下载。项目在训练前预检本地 snapshot，并使用固定 revision 和 offline 环境变量执行训练/推理。

这既节省时间，也防止同一模型 ID 的远端版本变化破坏复现。

### 13.7 难点七：system prompt 与训练目标的一致性

早期 system prompt 只描述“你是派蒙、语气活泼”，容易把模型推向表演口癖，却没有约束完整回答、澄清和不编造。

最终 prompt 明确：

- 派蒙是旅行者的旅伴和向导；
- 先直接回答，再补必要说明；
- 活泼、自然、偶尔吐槽但关心同伴；
- 信息不足时澄清；
- 不确定时说明；
- 不复述问题；
- 不编造未提供的人物、地点或经历。

同一 prompt 同时用于训练数据和对应推理评估，减少训练—推理模板漂移。

### 13.8 难点八：loss 与真实生成质量不完全一致

三轮都出现 loss 正常下降，但角色回答质量差异明显。loss 适合观察优化是否稳定、选择同一轮内的候选点，却不适合跨不同数据分布直接判断“谁更像派蒙”。

最终采用三层证据：

1. loss 和 token accuracy 检查训练是否收敛；
2. 开发探针排查极短、复读、回声和边界问题；
3. 固定题与第一人称角色题检查实际对话体验。

### 13.9 难点九：测试集被迭代过程污染

固定 30 题一旦被反复查看，就不能继续被当作完全盲测题反向调数据。项目把频繁 checkpoint 选择放到独立 development probe，固定题只在候选通过后使用。

新增的 18 题明确标注为训练后的统一展示集，不冒充事前冻结盲测。若继续研究，应创建新的未查看第一人称盲测集。

### 13.10 难点十：长周期项目的实验记忆

多轮训练很容易混淆数据版本、prompt、checkpoint 和结果。项目通过独立目录、轮次报告、manifest、SHA-256 和明确状态解决这一问题。

归档记录的不只是“成功”，也记录为什么某轮停止、下一轮假设从哪里来。这样第三轮的数据方案可以被追溯到前两轮的具体表现，而不是事后叙述。

---

## 14. 可复现执行顺序

以下命令展示推荐的验证顺序。默认先 dry-run，不写业务产物、不调用网络、不启动训练。

### 14.1 环境和单元测试

```bash
python -m pip install -e .
pytest -q
```

### 14.2 原始数据只读检查

```bash
python scripts/inspect_raw_data.py --dry-run
python scripts/build_genshin_data_pipeline.py \
  --input-dir data/raw/genshin_data_7ad64579 \
  --dry-run
python scripts/audit_genshin_data.py \
  --input-dir data/processed/genshin_data_v2_reviewed \
  --dry-run
```

### 14.3 Round 3 数据预检

```bash
python scripts/plan_bridge_scale.py --dry-run
python scripts/validate_bridge_generation.py \
  --input data/interim/bridge_generated_merged_v1.jsonl \
  --dry-run
python scripts/audit_bridge_quality.py \
  --input data/processed/bridge_reviewed_v2/train.jsonl \
          data/processed/bridge_reviewed_v2/validation.jsonl \
          data/processed/bridge_reviewed_v2/test.jsonl \
  --dry-run
python scripts/build_mixed_dataset.py --dry-run
python scripts/audit_training_tokens.py --dry-run
```

### 14.4 评估泄漏和训练预检

```bash
python scripts/validate_eval_set.py \
  --training-data data/processed/paimon_mixed_v3/train.jsonl \
  --training-data data/processed/paimon_mixed_v3/validation.jsonl \
  --training-data data/processed/paimon_mixed_v3/test.jsonl \
  --dry-run

python scripts/validate_development_probes.py \
  --training-data data/processed/paimon_mixed_v3/train.jsonl \
  --training-data data/processed/paimon_mixed_v3/validation.jsonl \
  --training-data data/processed/paimon_mixed_v3/test.jsonl \
  --dry-run

python scripts/run_qlora.py \
  --config configs/qwen3_5_2b_qlora_v3.json \
  --dry-run
```

### 14.5 实际 GPU 训练

下列命令会真实占用 GPU，只能在明确确认资源后使用：

```bash
python scripts/run_qlora.py \
  --config configs/qwen3_5_2b_qlora_v3.json \
  --confirm-gpu-training
```

当前最佳 adapter 已存在，不需要为了阅读或复核报告重新训练。

### 14.6 归档校验

```bash
python scripts/verify_archive.py \
  --manifest reports/archive/round_3/manifest.json \
  --dry-run
```

---

## 15. 推荐阅读和检查路径

如果面试时间有限，可以按以下顺序检查：

1. `reports/PAIMON_SFT_HOMEWORK_REPORT.md`：先看最终结论、曲线和真实对话；
2. `configs/qwen3_5_2b_qlora_v3.json`：确认训练方法和参数；
3. `reports/paimon_mixed_v3_build.json`：确认最终数据组成；
4. `reports/paimon_mixed_v3_token_audit.json`：确认没有超长截断；
5. `reports/ROUND3_CLOSED_LOOP.md`：理解生成、审查、混合和训练链路；
6. `outputs/role_showcase_round3_checkpoint251_v1.jsonl`：直接查看真实展示输出；
7. `reports/archive/round_3/manifest.json`：核对关键产物与哈希；
8. `src/paimon_sft/genshin_data.py` 和 `mixed_dataset.py`：查看最有代表性的工程实现；
9. `tests/`：查看关键失败路径如何被自动化覆盖。

---

## 16. 当前规模与存储说明

在本文生成时，仓库主要目录体积约为：

| 目录 | 体积 | 主要内容 |
| --- | ---: | --- |
| `data/raw/` | 122 MiB | 两个只读公开来源快照 |
| `data/interim/` | 22 MiB | 候选、任务、生成和审查中间产物 |
| `data/processed/` | 82 MiB | 多轮冻结训练数据 |
| `data/fixtures/` | 96 KiB | 测试与评估小样本 |
| `outputs/` | 1.1 GiB | 三轮 adapter、日志和推理输出 |
| `reports/` | 2.5 MiB | 审计、闭环、归档和最终报告 |

体积最大的 `outputs/` 主要是多个 checkpoint 的 adapter 和 optimizer/trainer 状态。为了保留迭代证据，本项目没有覆盖旧 checkpoint；实际交付若只保留最终模型，可以另做可恢复备份后精简，但不能在没有确认的情况下删除。

---

## 17. 工程原则总结

本项目最终沉淀了以下可复用原则：

1. 原始数据快照不可变，派生数据按阶段分层；
2. 来源、AI 生成元数据和人工复核状态跟随每条记录；
3. `source_id` 或场景族先分组，再做 train/validation/test 划分；
4. 生成、审查、规则过滤和混合是独立步骤；
5. 不自动采用 AI rewrite，避免不可控语义变化；
6. 所有数据和训练入口先 dry-run；
7. 使用实际 tokenizer 和 chat template 做 token 门禁；
8. 本地已有模型固定 revision，离线加载，避免隐式下载；
9. loss 负责监控训练，真实生成负责判断角色效果；
10. 每轮独立输出并用 manifest、哈希和决策文本归档。

三轮实验最有价值的部分，是把一次结果不理想的训练转换成可验证的新数据假设：从“增加真实对白、降低学习率”逐步转向“让训练监督真正覆盖开放式 NPC 交互”。最终 Round 3 使用更少的数据和更短的训练时间，获得了三轮中最均衡的派蒙对话表现，也形成了一套可以迁移到其他游戏 NPC 的完整微调 pipeline。
