# 数据源与模型兼容性审计

审计日期：2026-07-20。此文档仅记录公开页面核验结果；本阶段未下载数据或模型。

## 结论

- 模型方案可保留：`Qwen/Qwen3.5-2B` 的官方模型仓库存在，是后训练的 2B 模型，许可证标为 Apache-2.0。
- ms-swift 方案原则上可行：官方仓库列出 Qwen3.5 和 BNB 量化支持，但正式训练前仍需在目标 GPU 环境做版本锁定和小样本兼容性测试。
- 当前候选语料尚未通过许可门槛，不应直接下载或用于训练。优先等待用户提供有明确使用授权的本地结构化语料，或进一步获得数据版权/许可确认。

## 候选语料

| 候选 | 结构与规模 | 许可核验 | 决策 |
| --- | --- | --- | --- |
| [mrzjy/GenshinDialog](https://github.com/mrzjy/GenshinDialog) | 提供 CHS 对话、原始分支和任务上下文；README 称 CHS 有 170,202 条唯一发言 | 仓库页面未显示 LICENSE 或数据使用条款；内容来自游戏数据抽取，底层文本版权未授权给本项目 | 暂不采用、不下载 |
| [mrzjy/multimodal-genshin-impact](https://github.com/mrzjy/multimodal-genshin-impact) | Fandom Wiki 页面集合，主要为英文，约 90GB，包含部分任务对话 | 仓库标 CC0，但 README 明确指出 Fandom 内容仍受原站许可条款约束 | 体量、语言和许可链均不适合当前项目 |
| [simon3000/genshin-voice](https://huggingface.co/datasets/simon3000/genshin-voice) | 多语言语音及转写，可按 speaker 筛选 | 数据集卡说明内容从游戏解包获得；当前公开说明不足以证明项目可再分发/训练 | 暂不采用、不下载 |

## 模型与框架

| 项目 | 核验结果 | 后续控制 |
| --- | --- | --- |
| [Qwen/Qwen3.5-2B](https://huggingface.co/Qwen/Qwen3.5-2B) | 官方仓库存在；后训练模型；2B；Apache-2.0；包含 chat template | 下载前锁定 commit revision；文本 SFT 不引入图像字段；将上下文限制在 1024 |
| [modelscope/ms-swift](https://github.com/modelscope/ms-swift) | 官方说明支持 Qwen3.5、LoRA 和 BNB | 在隔离环境固定版本；先运行 dataset/template dry-run，再做 GPU 冒烟测试 |
| [Qwen3.5 packing 注意事项](https://github.com/modelscope/ms-swift/blob/main/docs/source_en/Instruction/Frequently-asked-questions.md#q15-issues-related-to-packing) | 官方 FAQ 说明线性注意力不支持 var_len，不建议启用 packing | 第一版配置显式关闭 packing |

## 数据接入门槛

真实语料进入 `data/raw/` 前必须记录：来源 URL、获取日期或 revision、明确许可证/授权文本、文件 SHA-256 和获取方式。若只有“仓库公开”而没有许可证，不视为可训练授权；若仓库许可证只覆盖抽取代码，不自动推定覆盖游戏台词。未通过许可审计的数据只能隔离评估，不能进入 train/validation/test。
