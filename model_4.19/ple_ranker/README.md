# PLE 多任务排序实验

本模块用于在 OTTO `model_4.19` 的现有排序特征缓存上训练 PLE 排序器。召回、候选池和特征构造全部复用已有缓存，不重新计算。

## 当前默认结构

- `ple_layers=5`
- 每个 CGC block 使用 task-specific experts、shared experts 和 gate 融合。
- 每个 CGC block 输出后默认启用 residual projection、LayerNorm 和 dropout，缓解深层 PLE 的梯度衰减与过拟合。
- 默认 `dropout=0.20`、`learning_rate=3e-4`、`patience=4`。
- 默认使用 100w 训练缓存，并启用分块流式训练，避免为几百万候选行保存 Python row 引用。
- 可用 `--disable-residual` 或 `--disable-layer-norm` 做消融。

## 评估与选模口径

- `fixed1k_weighted_recall` 是主指标：每个 epoch 都评估固定 1k split，并用它做 checkpoint 保存和 early stopping。
- `cache_holdout` 是诊断指标：它来自训练缓存内部切分，标签由缓存候选行的 `y=1` 构造，容易偏乐观，不用于最终对比。
- 固定 1k test 使用 `eval_meta.pkl` 中的真实标签，与当前 XGB/LGBM 对照组保持同口径。

## 默认数据源

- 训练缓存：`model_4.19/outputs/baseline419_v2_1000k_fixed1k_external_full_ytdnn_multi_backend_negmix_v2/models/xgb419_cache_train_split_all`
- 固定 1k 测试缓存：`model_4.19/outputs/baseline419_v2_1000k_fixed1k_external_full_ytdnn_multi_backend_negmix_v2/models/xgb419_eval_cache_valid_split_limit1000`

## 分块训练

- 训练特征数组通过 `np.load(..., mmap_mode="r")` 读取，不一次性载入内存。
- `PLEChunkedTrainDataset` 每个 epoch 按 task/session group 打乱，再按 batch 临时构造 union dense feature。
- 默认 `valid_row_limit=50000`，只抽样一部分 cache holdout 做诊断，避免每个 epoch 评估完整 holdout 造成额外内存和耗时压力；如需完整 holdout 可传 `--valid-row-limit 0`。
- `--normalizer-chunk-rows` 控制计算 mean/std 时的分块行数，默认 `32768`。
- 可用 `--no-streaming-train` 回退到旧的 row-reference Dataset，仅建议小样本调试使用。

## Smoke Test

```powershell
& 'E:\Anaconda\envs\torch_gpu\python.exe' .\model_4.19\run_ple_ranker.py --train-row-limit 5000 --valid-row-limit 3000 --eval-session-limit 50 --epochs 1 --output-dir .\model_4.19\outputs\ple419_1000k_smoke_fixedstop_v1 --experiment-name ple419_1000k_smoke_fixedstop_v1
```

## 完整实验

```powershell
& 'E:\Anaconda\envs\torch_gpu\python.exe' .\model_4.19\run_ple_ranker.py
```

## 输出

默认输出目录为 `model_4.19/outputs/ple419_1000k_fixed1k_cache5layer_resnorm_fixedstop_v1/`，包含配置、union feature schema、最佳 checkpoint、训练日志、固定 1k 指标、预测明细和最终报告。
