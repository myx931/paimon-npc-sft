# 项目迭代归档索引

本目录按训练轮次保存轻量、可提交的归档清单。大体积数据、模型 adapter 和原始推理输出仍保留在各自原路径，清单通过相对路径与 SHA-256 固定它们，避免复制大文件或混淆版本。

| 轮次 | 状态 | 结论 | 归档 |
| --- | --- | --- | --- |
| Round 1 | 已关闭，失败 | 学到短对白形式，但开放问答严重退化 | `round_1/README.md`、`round_1/manifest.json` |
| Round 2 | 已关闭，失败 | 训练 loss 下降，但 step 100/300/673 均未通过开发探针 | `round_2/README.md`、`round_2/manifest.json` |
| Round 3 | 已关闭，质量失败 | 最低 loss 为 step 251，但开发探针与固定评估未通过 | `round_3/README.md`、`round_3/manifest.json` |

归档规则：

1. 每轮使用独立数据目录、训练配置、输出目录和评估配置。
2. 已结束轮次的产物不得原地覆盖；如需修改，创建下一轮。
3. 每轮结束后更新 manifest 的状态、关键指标、产物路径和 SHA-256。
4. `outputs/` 和模型文件通常被 Git 忽略，manifest 是审计索引而不是二进制备份；重要 adapter 仍需另行持久化。
5. 跨轮比较必须使用相同固定题和同版本生成配置；system prompt 变化时必须重新生成 before。

可随时检查归档引用是否仍完整：

```bash
python scripts/verify_archive.py --dry-run
```
