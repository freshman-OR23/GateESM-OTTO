# GateESM-OTTO

基于**样本级门控 ESM** 的 OTTO 多目标排序实验仓库。

## 项目概览

- 任务目标：联合优化 clicks / carts / orders 三个目标。
- 召回策略：复用当前最优多路召回缓存，不重跑召回、不重算特征。
- 排序策略：在 5 层 PLE backbone 上叠加 ESM2-lite 依赖建模、sample-level gate 和 rank loss。
- 训练策略：使用 1000k PLE checkpoint warm start，继续在更大的训练缓存上微调。

## 核心方法

- **PLE 多任务骨干**：shared experts + task-specific experts + gates，负责融合三任务共享信息和差异信息。
- **ESM2-lite 依赖建模**：显式建模 `click -> cart -> order` 的路径概率，同时保留 direct head，避免对业务链路做硬约束。
- **sample-level gate**：按样本学习 direct / path 的融合权重，而不是手工固定比例。
- **pairwise rank loss**：在 BCE 主损失之外加入组内排序约束，提升候选排序稳定性。

## 最终结果

当前最优实验为 `ple419_1100k_fixed1k_esm2lite_gatev2_rankloss_v1`，在固定 1k 测试口径上的结果如下：

| 指标 | 数值 |
| --- | ---: |
| weighted Recall@20 | 0.4978 |
| clicks Recall@20 | 0.3340 |
| carts Recall@20 | 0.1949 |
| orders Recall@20 | 0.6765 |
| clicks AUC | 0.7876 |
| carts AUC | 0.7863 |
| orders AUC | 0.9405 |

## 简历版描述

- 负责 OTTO 电商推荐多目标排序实验，基于 5 层 PLE + ESM2-lite 设计样本级门控机制，联合建模 clicks / carts / orders 三任务依赖关系。
- 在复用最优召回缓存与 1000k warm start 的前提下，通过 direct/path 融合、pairwise rank loss 和参数分组优化，将 fixed1k weighted Recall@20 提升至 0.4978。
- 输出训练日志、评估指标、预测文件与 best checkpoint，形成可复现实验闭环。

## 代码入口

- `model_4.19/run_ple_ranker.py`
- `model_4.19/ple_ranker/`

## 说明

- 仓库只提交代码、配置和说明文档。
- 原始数据、缓存、checkpoint 和训练输出均在 `.gitignore` 中排除。
- 本地训练推荐使用 `E:\Anaconda\envs\torch_gpu\python.exe`。
