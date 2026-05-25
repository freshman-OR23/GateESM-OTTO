

## 核心方法

- **PLE 多任务骨干**：shared experts + task-specific experts + gates，负责融合三任务共享信息和差异信息。
- **ESM2-lite 依赖建模**：显式建模 `click -> cart -> order` 的路径概率，同时保留 direct head，避免对业务链路做硬约束。
- **sample-level gate**：按样本学习 direct / path 的融合权重，而不是手工固定比例。
- **pairwise rank loss**：在 BCE 主损失之外加入组内排序约束，提升候选排序稳定性。

## 最终结果

在固定 1k 测试口径上的结果如下：

| 指标 | 数值 |
| --- | ---: |
| weighted Recall@20 | 0.4978 |
| clicks Recall@20 | 0.3340 |
| carts Recall@20 | 0.1949 |
| orders Recall@20 | 0.6765 |
| clicks AUC | 0.7876 |
| carts AUC | 0.7863 |
| orders AUC | 0.9405 |



