# 数据源与模型兼容性审计

审计日期：2026-07-20。此文档仅记录公开页面核验结果；本阶段未下载数据或模型。

## 结论

- 模型方案可保留：`Qwen/Qwen3.5-2B` 的官方模型仓库存在，是后训练的 2B 模型。
- ms-swift 方案可行：当前环境已经固定依赖版本并完成基础模型推理；正式训练前仍需做数据模板和小样本 QLoRA 冒烟测试。
- `mrzjy/GenshinDialog` 可作为内部训练 pipeline 的结构化输入候选，但仓库只带样本、版本停留在游戏 4.5，完整语料需要额外上游数据。应先用样本验证解析、分支和来源分组，再决定训练规模。

## 候选语料

| 候选 | 结构与规模 | 技术风险 | 决策 |
| --- | --- | --- | --- |
| [mrzjy/GenshinDialog](https://github.com/mrzjy/GenshinDialog) | 提供 CHS 会话、原始分支和任务上下文；README 称 CHS 有 170,202 条唯一发言 | 项目已过时；仓库仅带样本；分支恢复方式较简单；完整数据依赖另一个上游 | 适合内部 pipeline 与小样本实验，正式训练前需确认数据量 |
| [mrzjy/multimodal-genshin-impact](https://github.com/mrzjy/multimodal-genshin-impact) | Fandom Wiki 页面集合，主要为英文，约 90GB，包含部分任务对话 | 体量过大、主要语言不匹配、处理链复杂 | 不适合 2～3 天项目 |
| [simon3000/genshin-voice](https://huggingface.co/datasets/simon3000/genshin-voice) | 多语言语音及转写，可按 speaker 筛选 | 包含音频，下载与预处理成本高于纯文本任务需求 | 暂不采用 |

## 模型与框架

| 项目 | 核验结果 | 后续控制 |
| --- | --- | --- |
| [Qwen/Qwen3.5-2B](https://huggingface.co/Qwen/Qwen3.5-2B) | 官方仓库存在；后训练模型；2B；包含 chat template | 固定 commit revision；文本 SFT 不引入图像字段；将上下文限制在 1024 |
| [modelscope/ms-swift](https://github.com/modelscope/ms-swift) | 官方说明支持 Qwen3.5、LoRA 和 BNB | 在隔离环境固定版本；先运行 dataset/template dry-run，再做 GPU 冒烟测试 |
| [Qwen3.5 packing 注意事项](https://github.com/modelscope/ms-swift/blob/main/docs/source_en/Instruction/Frequently-asked-questions.md#q15-issues-related-to-packing) | 官方 FAQ 说明线性注意力不支持 var_len，不建议启用 packing | 第一版配置显式关闭 packing |

## 数据接入门槛

语料进入 `data/raw/` 前必须记录来源 URL、获取日期、固定 commit/revision、文件 SHA-256 和获取方式。原始文件保持只读且不提交到 Git；解析后按任务或对话根 ID 生成稳定 `source_id`，同一来源组不得跨 train/validation/test。
