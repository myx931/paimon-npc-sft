# Round 2 归档

状态：`closed_failed_development_gate`。

Round 2 保持标准 all-linear 4-bit QLoRA，同时将 rank 降为 8、学习率降为 `2e-5`、训练缩短为 1 epoch。候选数据从首轮 reviewed 数据确定性派生，保留 6,662 条，短/中/长回复约为 10%/60%/30%，并使用显式要求完整回答的 system prompt。

当前已通过：

- 数据构建 dry-run；
- 全量格式、来源、长度配比和泄漏审计；
- 固定 30 题训练泄漏检查；
- ms-swift QLoRA dry-run；
- 200 条分层 AI-only 语义抽审（192 pass / 8 flag）；
- 可逆过滤后的 6,654 条 reviewed 数据审计；
- 单元测试。

训练与评估结果：

- GPU 训练完成 673/673，最终 train loss 3.845，validation loss 3.7218；
- v3 before 完成 30/30；
- step 100/300/673 的 8 条开发探针全部失败；
- 因极短回复、危险建议、隐私边界和上下文编造问题，没有候选 checkpoint 进入完整 v3 after 或盲评。

训练输入与所有 checkpoint 已保留，但本轮不可交付。下一轮需在不污染固定测试集的前提下引入可追溯的开放式角色指令桥接数据。
