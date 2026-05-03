# PLE 多任务排序实验

本模块用于在 OTTO `model_4.19` 的现有最佳 20k 缓存上训练 PLE 排序器。召回、候选池和特征构造全部复用已有缓存，不重新计算。

## 当前默认结构

- `ple_layers=5`
- 每个 CGC block 使用 task-specific experts、shared experts 和 gate 融合。
- 每个 CGC block 输出后默认启用 residual projection、LayerNorm 和 dropout，缓解深层 PLE 的梯度衰减与过拟合。
- 可用 `--disable-residual` 或 `--disable-layer-norm` 做消融。

## 默认数据源

- 训练缓存：`model_4.19/outputs/baseline419_v2_20k_fixed1k_external_full_ytdnn_multi_backend_negmix_v2/models/xgb419_cache_train_split_all`
- 固定 1k 测试缓存：`model_4.19/outputs/baseline419_v2_20k_fixed1k_external_full_ytdnn_multi_backend_negmix_v2/models/xgb419_eval_cache_valid_split_all`

## Smoke Test

```powershell
& 'E:\Anaconda\envs\torch_gpu\python.exe' .\model_4.19\run_ple_ranker.py --train-row-limit 5000 --valid-row-limit 3000 --eval-session-limit 50 --epochs 1
```

## 完整实验

```powershell
& 'E:\Anaconda\envs\torch_gpu\python.exe' .\model_4.19\run_ple_ranker.py
```

## 输出

默认输出目录为 `model_4.19/outputs/ple419_20k_fixed1k_cache5layer_resnorm_v1/`，包含配置、union feature schema、最佳 checkpoint、训练日志、固定 1k 指标、预测明细和最终报告。
