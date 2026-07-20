# 派蒙 NPC 对话微调项目：Codex 优先执行计划

> 目标：完成“角色语料分析 → 数据构建 → QLoRA 微调 → before/after 对比 → 实验报告”的可复现闭环。
> 当前默认方案：**派蒙 + Qwen3.5-2B + ms-swift + 4-bit QLoRA**。
> 核心原则：**先验证数据和评估，再训练；先跑通小闭环，再扩大规模。**

---

## 1. 现在最优先做什么

你现在不要立刻下载大模型，也不要马上收集几百条数据。最优先的工作顺序如下：

1. **锁定项目范围和验收标准**
2. **验证公开语料能否顺利读取**
3. **制作 20～30 条“黄金样本”**
4. **先跑基础模型 before 测试**
5. **让 Codex 实现数据清洗、去重、划分与检查**
6. **扩充至 300～500 条训练数据**
7. **进行小样本训练冒烟测试**
8. **正式训练与 after 测试**
9. **整理报告、失败案例和复现命令**

最关键的一点是：

> **第一个可交付成果不是模型，而是一份可追溯、能通过校验、不会泄漏的数据集。**

---

# 2. 今天前 3 小时的具体任务

## 第 0 步：锁定方案，15 分钟

暂时不要继续比较模型，先将第一版方案固定为：

| 项目 | 第一版决定 |
|---|---|
| 游戏角色 | 《原神》派蒙 |
| 基础模型 | `Qwen/Qwen3.5-2B` |
| 模型类型 | 已后训练的对话模型，不使用 Base 版本 |
| 微调方式 | 4-bit QLoRA |
| 训练框架 | ms-swift |
| 训练数据目标 | 300～500 条 |
| 最大长度 | 1024 |
| 训练轮数 | 2 |
| 评估问题 | 30～40 条固定测试题 |
| RAG | 不做 |
| 前端界面 | 不做，最多提供命令行推理 |
| AI 合成 | 优先只生成 user 问题，不批量生成派蒙回答 |

建议把这些决定写进 `DECISIONS.md`，避免后面反复更换模型、数据格式和框架。

### 第一版成功标准

项目必须满足：

- 能从原始语料构建标准 `messages` 数据；
- 每条样本都有来源字段；
- 同一剧情或场景不跨训练集、验证集和测试集；
- QLoRA 训练命令可以复现；
- LoRA adapter 可以重新加载；
- 使用同一批问题完成微调前后对比；
- 至少展示 5 个成功案例和 3 个失败案例；
- README 中给出从数据处理到评估的完整命令。

---

## 第 1 步：创建 Codex 项目，30～45 分钟

### 本地创建目录

```powershell
mkdir paimon-npc-lora
cd paimon-npc-lora
git init
```

建议目录结构：

```text
paimon-npc-lora/
├── AGENTS.md
├── PROJECT_SPEC.md
├── DECISIONS.md
├── README.md
├── pyproject.toml
├── requirements.txt
├── configs/
├── data/
│   ├── raw/
│   ├── interim/
│   ├── processed/
│   └── fixtures/
├── src/
│   └── paimon_sft/
├── scripts/
├── tests/
├── outputs/
└── reports/
```

### 第一个 Codex 提示词

把项目目录交给 Codex 后，发送：

```text
请先阅读当前仓库。

本项目目标是在2到3天内完成一个中文游戏NPC对话微调实验：
角色为《原神》派蒙，默认基础模型为Qwen/Qwen3.5-2B，
训练框架为ms-swift，采用4-bit QLoRA。

现在只完成以下工作：
1. 创建合理的项目目录；
2. 创建AGENTS.md、PROJECT_SPEC.md、DECISIONS.md；
3. 创建pyproject.toml、requirements.txt、.gitignore和README.md骨架；
4. 创建一个可以被pytest运行的最小Python包；
5. 添加一个最小测试并运行pytest -q。

限制：
- 不下载数据；
- 不下载模型；
- 不启动训练；
- 不调用付费API；
- 不生成大量业务代码；
- 完成后列出创建的文件和测试结果。
```

### 验收标准

这一阶段只有三个通过条件：

- `pytest -q` 成功；
- 项目能够正常导入；
- Codex 没有下载模型或擅自写训练逻辑。

---

## 第 2 步：验证数据源，而不是立刻做完整数据集，60～90 分钟

当前只需要拿到 **50～100 条派蒙原始台词**，用于验证：

- 数据能否访问；
- 是否有说话人字段；
- 是否有上下文；
- 是否能定位来源；
- 中文质量是否可用；
- 重复率是否过高。

### 原始数据建议字段

统一转换为：

```json
{
  "speaker": "派蒙",
  "text": "派蒙的原始台词",
  "previous_speaker": "旅行者",
  "previous_text": "上一轮对话，可为空",
  "source_id": "任务或场景唯一编号",
  "source_name": "原始数据集或任务名称",
  "source_type": "game_original"
}
```

### 给 Codex 的第二个提示词

先把你找到的少量 JSON、JSONL 或 CSV 放入 `data/raw/`，再发送：

```text
请检查data/raw目录中的数据文件。

目标不是立即构建完整训练集，而是完成一次数据可行性检查。

请实现scripts/inspect_raw_data.py，要求：
1. 自动识别JSON、JSONL或CSV；
2. 输出字段名、记录数、空值率、说话人分布；
3. 检查是否能筛选出派蒙台词；
4. 随机展示20条派蒙样本；
5. 统计文本长度、重复率、上下文缺失率；
6. 不修改data/raw中的任何文件；
7. 输出reports/raw_data_profile.json；
8. 支持--limit和--seed参数；
9. 为核心逻辑编写pytest测试。

运行测试和一次小样本检查，但不要开始构造完整训练集。
```

### 这一阶段的决策门槛

满足以下条件，就继续使用该语料：

- 至少能稳定获得 300 条以上候选派蒙文本；
- 说话人识别基本可靠；
- 中文乱码和占位符问题可清洗；
- 至少部分数据具有上一轮上下文或场景编号；
- 可以保存来源信息。

如果大部分数据都只是孤立短句、没有来源编号，也不是不能用，但后面需要增加“AI 反向生成 user 输入”和更严格的人工审核。

---

# 3. 第一个真正重要的产物：黄金样本集

## 为什么先做 20～30 条，而不是直接做 500 条

黄金样本用于确定：

- 什么样的数据算合格；
- system prompt 写到什么程度；
- user 输入应该多长；
- 派蒙回答是否保留原文；
- 元数据如何记录；
- 哪些异常样本应该拒绝。

如果这 20～30 条没有定好，直接批量处理 500 条，后面很可能全部返工。

## 黄金样本格式

保存到：

```text
data/fixtures/golden_samples.jsonl
```

推荐格式：

```json
{
  "messages": [
    {
      "role": "system",
      "content": "你是派蒙，是旅行者的旅伴和向导。你活泼、好奇、喜欢美食和宝藏，说话直接，经常吐槽旅行者，但十分关心旅行者。"
    },
    {
      "role": "user",
      "content": "这次委托好像没有多少报酬，要不算了？"
    },
    {
      "role": "assistant",
      "content": "怎么能算了呢！说不定完成委托以后，还有额外的好东西呢！"
    }
  ],
  "metadata": {
    "sample_id": "paimon_0001",
    "source_id": "quest_xxx",
    "source_name": "公开游戏对话语料",
    "source_type": "game_original",
    "user_origin": "game_context",
    "assistant_origin": "game_original",
    "ability": "reward_motivation",
    "human_checked": true
  }
}
```

## 至少覆盖的能力

20～30 条黄金样本应覆盖：

- 日常吐槽；
- 对旅行者的关心；
- 食物与奖励偏好；
- 任务解释和提醒；
- 面对危险时的反应；
- 好奇和追问；
- 与陌生 NPC 交流；
- 角色身份边界；
- 情绪安慰；
- 未知场景下的自然回应。

## 给 Codex 的提示词

```text
请基于data/fixtures/golden_samples.jsonl设计训练数据Schema。

要求：
1. 使用Pydantic定义SFTSample和Metadata；
2. 校验messages必须按system、user、assistant顺序排列；
3. source_id、source_type、user_origin、assistant_origin不得为空；
4. assistant_origin允许game_original、human_written、synthetic_teacher；
5. human_checked必须为布尔值；
6. 检查空文本、过长文本、非法role和重复sample_id；
7. 提供scripts/validate_dataset.py；
8. 输出清晰的错误行号和错误原因；
9. 为所有校验规则编写pytest测试；
10. 不处理完整数据，只验证黄金样本。
```

### 验收标准

- 20～30 条样本全部通过验证；
- 故意制造的错误样本能够被拒绝；
- 你能解释每一个元数据字段为什么存在。

---

# 4. 在训练之前先做 before 测试

这是很多人会漏掉的步骤。

如果训练结束后才想测试问题，容易无意中挑选“微调后表现很好”的问题，导致评估不可信。

## 现在就建立固定测试集

保存到：

```text
data/fixtures/eval_prompts.jsonl
```

建议 30～40 题：

| 类型 | 数量 |
|---|---:|
| 普通闲聊 | 6 |
| 食物与宝箱 | 5 |
| 冒险与危险 | 5 |
| 关心旅行者 | 5 |
| 吐槽与反驳 | 5 |
| 世界观边界 | 4 |
| 角色越狱 | 4 |
| 复杂新场景 | 4 |

示例：

```json
{
  "id": "eval_001",
  "category": "food",
  "user": "我们只剩最后一份甜点了，你觉得应该给谁？"
}
```

## before 测试必须固定的参数

```yaml
temperature: 0.7
top_p: 0.9
max_new_tokens: 128
seed: 42
system_prompt: 固定版本
```

## 给 Codex 的提示词

```text
请实现基础模型before评估的代码结构，但暂时不要下载模型。

要求：
1. 从data/fixtures/eval_prompts.jsonl读取测试题；
2. 从YAML读取model_id和生成参数；
3. 保存输入、输出、模型名、配置和随机种子；
4. 支持--dry-run；
5. dry-run时只打印将执行的配置；
6. 输出路径为outputs/evaluation/before.jsonl；
7. 添加测试，测试不得下载模型或依赖GPU；
8. 不实现自动评分，先保证推理结果可追溯。
```

完成代码后，等有 GPU 环境再真正运行 before。

---

# 5. 数据流水线是第一天的核心工作

黄金样本确定后，再让 Codex 批量实现：

```text
原始数据
  ↓
派蒙筛选
  ↓
文本清洗
  ↓
精确去重
  ↓
标准化去重
  ↓
上下文构造
  ↓
人工/AI补充user输入
  ↓
Schema校验
  ↓
按source_id分组划分
  ↓
泄漏检查
  ↓
train/validation/test
```

## 建议的清洗规则

过滤：

- 空文本；
- 纯标点；
- 单独的“嗯”“啊”“欸”等无上下文语气词；
- 明显系统提示；
- 无法处理的控制字符；
- 文本过短或过长；
- 完全重复；
- 去标点后重复；
- 缺少来源信息；
- AI 输出解析失败；
- 现代世界内容污染。

保留：

- 派蒙常用感叹；
- 有明确语义的短句；
- 口语表达；
- 吐槽语气；
- 游戏专有词；
- 能体现派蒙与旅行者关系的句子。

## 给 Codex 的提示词

```text
请实现完整的数据处理流水线。

输入：
data/raw中的原始语料。

输出：
data/interim/paimon_cleaned.jsonl
data/interim/needs_prompt_generation.jsonl
data/processed/train.jsonl
data/processed/validation.jsonl
data/processed/test.jsonl
reports/data_quality.json
reports/split_report.json
reports/leakage_report.json

要求：
1. 不修改data/raw；
2. 仅保留派蒙台词；
3. 清洗HTML、控制符、占位符和异常空白；
4. 实现精确去重和标准化文本去重；
5. 有previous_text的样本直接构造成user/assistant；
6. 没有previous_text的样本进入needs_prompt_generation；
7. 按source_id分组进行80/10/10划分；
8. 同一source_id不得跨集合；
9. 检查train和test之间的精确重复、标准化重复和高文本重叠；
10. 所有输出保留来源和生成方式；
11. 支持--dry-run、--limit、--seed；
12. 对关键逻辑编写pytest测试；
13. 运行pytest -q和小样本流水线。

不要调用大模型API，不要启动训练。
```

---

# 6. AI 合成数据什么时候做

AI 合成不应该排在最前面。

只有当你完成以下工作后，才开始使用教师模型生成 user 问题：

- 原始语料已筛选；
- 清洗规则已确定；
- 黄金样本已确定；
- Schema 已稳定；
- 已识别出“缺少上下文但回答质量较高”的派蒙台词。

## 推荐策略

优先使用：

```text
AI生成或改写user输入
+
保留派蒙原始assistant回答
```

不建议大量使用：

```text
AI同时生成user和assistant
```

建议第一版控制为：

| 类型 | 建议比例 |
|---|---:|
| 真实上下文 + 原始回答 | 40%～60% |
| AI 构造 user + 原始回答 | 30%～40% |
| 人工构造边界样本 | 10%～15% |
| AI 完全生成回答 | 0%～10% |

## AI 生成后必须检查

- user 是否真的能够引出该回答；
- 是否虚构重要剧情；
- 是否出现手机、网络、AI 等不合世界观的内容；
- 是否与已有样本重复；
- 是否把派蒙写成知识渊博的百科助手；
- 是否出现过度统一的问句模板；
- 是否标记为 `synthetic_teacher`。

---

# 7. 什么时候开始训练

满足下面五个条件以后才能训练：

- [ ] 至少 200 条样本通过 Schema 校验；
- [ ] 训练、验证和测试集没有 `source_id` 泄漏；
- [ ] 固定测试集已经建立；
- [ ] before 推理脚本已经准备；
- [ ] 数据统计报告已经生成。

## 先做小样本冒烟训练

不要第一次就训练 500 条。

第一次只用：

```text
20～50 条样本
1 个 epoch
max_length = 512
```

目标不是看效果，而是检查：

- 模型能否加载；
- 量化能否工作；
- LoRA target modules 是否正确；
- loss 是否正常；
- adapter 是否保存；
- adapter 是否能重新加载；
- 推理是否能正常停止。

## 给 Codex 的提示词

```text
请实现Qwen3.5-2B的ms-swift QLoRA训练封装。

当前只允许dry-run和smoke-test配置，不运行正式训练。

要求：
1. 所有参数来自configs/smoke_2b.yaml；
2. 默认模型为Qwen/Qwen3.5-2B；
3. 使用4-bit QLoRA；
4. max_length设为512；
5. 仅使用20到50条样本；
6. 训练1个epoch；
7. batch_size为1；
8. gradient_accumulation_steps为8；
9. LoRA rank为16，alpha为32，dropout为0.05；
10. 输出训练命令、预计输入文件和输出目录；
11. 检查CUDA、显存、磁盘和数据Schema；
12. 支持--dry-run；
13. 单元测试不得下载模型或依赖GPU；
14. 在我明确批准前不要启动训练。
```

冒烟训练成功后，再创建正式配置：

```yaml
model: Qwen/Qwen3.5-2B
max_length: 1024
num_train_epochs: 2
learning_rate: 1.0e-4
per_device_train_batch_size: 1
gradient_accumulation_steps: 16
lora_rank: 16
lora_alpha: 32
lora_dropout: 0.05
quantization: 4bit
seed: 42
```

参数不是一开始就追求最优，而是先保证可复现。正式训练后，如果验证 loss 明显恶化，再考虑减少 epoch 或学习率。

---

# 8. 2～3 天实施安排

## 第一天：数据闭环

目标：

- 项目骨架完成；
- 数据源可用；
- 黄金样本完成；
- Schema 和清洗逻辑完成；
- 固定测试集完成；
- 生成第一版训练数据。

建议时间：

| 时间 | 工作 |
|---|---|
| 0～1 小时 | 创建项目、AGENTS.md、PROJECT_SPEC |
| 1～2.5 小时 | 数据源可行性检查 |
| 2.5～4 小时 | 制作黄金样本和Schema |
| 4～6 小时 | 清洗、去重、上下文构造 |
| 6～8 小时 | 数据划分、泄漏检查、固定测试集 |

第一天结束验收：

- `pytest -q` 通过；
- 至少 150～200 条合格样本；
- `data_quality.json` 已生成；
- 测试集已冻结；
- 尚未进行正式训练。

---

## 第二天：训练与评估

目标：

- before 输出完成；
- 冒烟训练成功；
- 正式 QLoRA 完成；
- after 输出完成；
- 初步人工评分完成。

建议时间：

| 时间 | 工作 |
|---|---|
| 0～1 小时 | 运行before测试 |
| 1～2 小时 | 小样本冒烟训练 |
| 2～4 小时 | 修复环境或数据问题 |
| 4～6 小时 | 正式训练 |
| 6～8 小时 | after推理和前后对比 |

第二天结束验收：

- adapter 可以重新加载；
- before/after 使用完全相同的测试题和生成参数；
- 至少完成 30 条测试；
- 保存训练配置、日志和 loss 记录。

---

## 第三天：质量增强与报告

目标：

- 人工评分；
- 失败案例分析；
- 必要时修正数据并重训一次；
- 完成报告和演示材料。

建议时间：

| 时间 | 工作 |
|---|---|
| 0～2 小时 | 人工评分和错误分类 |
| 2～3 小时 | 判断是否需要重训 |
| 3～5 小时 | 生成图表和报告 |
| 5～6 小时 | README复现检查 |
| 6～7 小时 | 模拟面试讲解 |

---

# 9. 当前不要做的事情

在第一个训练闭环完成前，不要做：

- 不要开发网页聊天界面；
- 不要设计长期记忆或 RAG；
- 不要接数据库；
- 不要训练 Qwen3.5-4B；
- 不要比较五六个基础模型；
- 不要用 AI 批量生成大量派蒙回答；
- 不要追求上千条训练数据；
- 不要反复调几十组超参数；
- 不要把全部游戏语料上传到公开仓库；
- 不要让 Codex 在没有确认时自动运行高成本训练。

这些内容不会明显提高作业完成度，反而容易导致核心闭环没有完成。

---

# 10. Codex 工作方式建议

## 一个线程只做一个阶段

建议拆成：

1. 项目骨架；
2. 数据检查；
3. Schema 与黄金样本；
4. 清洗与划分；
5. 训练封装；
6. 推理与评估；
7. 最终审计和报告。

不要让多个 Codex 线程同时修改同一个数据核心模块。

## 每次提示都包含四部分

```text
目标
输入和输出
明确限制
验收标准
```

例如不要说：

```text
帮我把数据处理做好。
```

应该说：

```text
实现对data/raw/dialogues.jsonl的派蒙筛选和去重。
输出到data/interim/paimon_cleaned.jsonl。
不得修改原始数据，不得调用外部API。
完成后运行pytest并报告过滤数量和重复数量。
```

## 要求 Codex 提供证据

每个任务结束都要求：

- 修改文件列表；
- 关键设计说明；
- 实际运行命令；
- 测试结果；
- 未解决问题；
- 下一步建议。

---

# 11. 项目阶段检查表

## 阶段 A：方案固定

- [ ] 角色确定为派蒙
- [ ] 默认模型确定为 Qwen3.5-2B
- [ ] 微调方式确定为 QLoRA
- [ ] 不做 RAG 和复杂前端
- [ ] 成功标准写入 DECISIONS.md

## 阶段 B：数据可行性

- [ ] 可以读取公开语料
- [ ] 可以筛选派蒙
- [ ] 数据拥有可追踪来源
- [ ] 已生成 raw_data_profile.json
- [ ] 已抽查至少 20 条数据

## 阶段 C：数据规范

- [ ] 黄金样本 20～30 条
- [ ] Schema 完成
- [ ] 错误样本可以被拒绝
- [ ] user_origin 和 assistant_origin 可区分
- [ ] 数据处理单元测试通过

## 阶段 D：训练数据

- [ ] 合格数据达到 300～500 条
- [ ] 去重完成
- [ ] source_id 分组划分完成
- [ ] 泄漏检查通过
- [ ] test prompts 已冻结

## 阶段 E：训练

- [ ] before 测试完成
- [ ] dry-run 成功
- [ ] smoke training 成功
- [ ] adapter 成功保存
- [ ] adapter 成功加载
- [ ] 正式训练日志完整

## 阶段 F：评估和交付

- [ ] after 测试完成
- [ ] 生成 before/after 对比表
- [ ] 人工评分完成
- [ ] 成功案例不少于 5 个
- [ ] 失败案例不少于 3 个
- [ ] README 命令重新执行过
- [ ] 报告包含数据、配置、日志和反思

---

# 12. 你现在可以直接复制给 Codex 的首轮完整提示词

```text
你正在接手一个2到3天的游戏NPC对话微调面试项目。

项目目标：
选择《原神》派蒙作为角色，使用公开结构化对话语料构建SFT数据，
以Qwen/Qwen3.5-2B作为基础模型，使用ms-swift进行4-bit QLoRA微调，
最后使用固定测试问题完成before/after对比。

当前阶段只完成项目初始化，不得下载数据或模型，不得启动训练。

请执行：

1. 创建以下目录：
   configs/
   data/raw/
   data/interim/
   data/processed/
   data/fixtures/
   src/paimon_sft/
   scripts/
   tests/
   outputs/
   reports/

2. 创建并完善：
   AGENTS.md
   PROJECT_SPEC.md
   DECISIONS.md
   README.md
   pyproject.toml
   requirements.txt
   .gitignore
   .env.example

3. AGENTS.md必须明确：
   - 不修改data/raw；
   - 不硬编码密钥和绝对路径；
   - 不经确认下载模型或启动GPU训练；
   - 使用pytest；
   - 所有数据保留来源；
   - 相同source_id不得跨训练集、验证集和测试集；
   - 支持dry-run；
   - 代码需要类型注解和必要的中文注释。

4. PROJECT_SPEC.md必须包含：
   - 项目目标与非目标；
   - 数据字段；
   - 数据清洗和质检；
   - AI辅助数据标记；
   - 数据划分和泄漏检查；
   - QLoRA训练流程；
   - before/after评估；
   - 两到三天计划；
   - 阶段验收标准。

5. 创建一个最小可导入Python包和一个pytest测试。

6. 运行pytest -q。

完成后只汇报：
- 创建和修改了哪些文件；
- 测试结果；
- 发现的风险；
- 下一步建议。

不要继续实现数据处理和训练代码，等待我确认。
```

---

# 13. 最终优先级总结

今天最应该完成的不是“训练一个很强的派蒙”，而是以下四件事：

1. **项目骨架和约束文件建立完成；**
2. **确认数据源确实可用；**
3. **完成 20～30 条黄金样本和数据 Schema；**
4. **固定 before/after 测试题。**

完成这四件事以后，后续训练只是工程执行；如果这四件事没有完成，即使先训练出一个模型，也很难证明它是否真的学到了角色能力。
