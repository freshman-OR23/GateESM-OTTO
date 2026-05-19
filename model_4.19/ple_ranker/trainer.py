from __future__ import annotations

from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

from .config import PLEExperimentConfig
from .constants import TASKS, TASK_WEIGHTS
from .data import (
    PLEChunkedTrainDataset,
    PLEMultiChunkedTrainDataset,
    PLETrainDataset,
    build_eval_sessions_from_train_cache,
    build_feature_union_schema,
    compute_feature_normalizer,
    compute_feature_normalizer_multi,
    compute_task_feature_normalizers_multi,
    count_group_rows,
    count_group_rows_multi,
    load_fixed_eval_sessions,
    load_train_caches,
    split_groups,
)
from .metrics import evaluate_sessions, masked_bce_loss, masked_esm2_loss, pairwise_rank_loss, save_prediction_csv
from .model import PLEESM2LiteModel, PLEModel
from .reporting import write_final_report
from .utils import append_csv_row, now_perf, resolve_device, set_seed, stable_config_hash, write_json


def _clean_metrics(metrics: dict[str, Any]) -> dict[str, Any]:
    return {
        key: value
        for key, value in metrics.items()
        if key not in {"predictions", "labels_by_session"}
    }


def _task_weight_tensor(device: torch.device) -> torch.Tensor:
    return torch.tensor([TASK_WEIGHTS[task] for task in TASKS], dtype=torch.float32, device=device)


RankerModel = PLEModel | PLEESM2LiteModel


def _task_input_dims(schema) -> tuple[int, ...]:
    return tuple(len(schema.task_feature_names[task]) for task in TASKS)


def _build_model(config: PLEExperimentConfig, input_dim: int, task_input_dims: tuple[int, ...]) -> RankerModel:
    if config.model_variant == "ple":
        return PLEModel(
            input_dim=input_dim,
            num_tasks=len(TASKS),
            ple_layers=config.ple_layers,
            num_shared_experts=config.num_shared_experts,
            num_task_experts=config.num_task_experts,
            expert_hidden_units=config.expert_hidden_units,
            tower_hidden_units=config.tower_hidden_units,
            dropout=config.dropout,
            use_residual=config.use_residual,
            use_layer_norm=config.use_layer_norm,
            feature_input_mode=config.feature_input_mode,
            task_input_dims=task_input_dims,
            task_adapter_dim=config.task_adapter_dim,
        )
    if config.model_variant == "esm2lite":
        return PLEESM2LiteModel(
            input_dim=input_dim,
            num_tasks=len(TASKS),
            ple_layers=config.ple_layers,
            num_shared_experts=config.num_shared_experts,
            num_task_experts=config.num_task_experts,
            expert_hidden_units=config.expert_hidden_units,
            tower_hidden_units=config.tower_hidden_units,
            dependency_hidden_units=config.dependency_hidden_units,
            dropout=config.dropout,
            use_residual=config.use_residual,
            use_layer_norm=config.use_layer_norm,
            cart_gate_init=config.cart_gate_init,
            order_gate_init=config.order_gate_init,
            order_path_init=config.order_path_init,
            use_sample_gate=config.use_sample_gate,
            sample_gate_hidden_units=config.sample_gate_hidden_units,
            sample_gate_dropout=config.sample_gate_dropout,
            use_richer_gate_input=config.use_richer_gate_input,
            feature_input_mode=config.feature_input_mode,
            task_input_dims=task_input_dims,
            task_adapter_dim=config.task_adapter_dim,
        )
    raise ValueError(f"Unsupported model_variant: {config.model_variant}")


def _warmstart_esm2_from_ple(model: RankerModel, config: PLEExperimentConfig, device: torch.device) -> dict[str, Any] | None:
    if config.model_variant != "esm2lite" or config.warmstart_checkpoint is None:
        return None
    checkpoint = torch.load(config.warmstart_checkpoint, map_location=device, weights_only=False)
    source_state = checkpoint.get("model_state_dict", checkpoint)
    target_state = model.state_dict()
    copied: list[str] = []
    skipped: list[str] = []
    for target_key in target_state:
        source_key = target_key
        if target_key.startswith("towers.") and ".embedding." in target_key:
            source_key = target_key.replace(".embedding.", ".")
        elif target_key.startswith("towers.") and ".logit." in target_key:
            source_key = target_key.replace(".logit.", ".")
        if source_key in source_state and tuple(source_state[source_key].shape) == tuple(target_state[target_key].shape):
            target_state[target_key] = source_state[source_key].detach().clone()
            copied.append(target_key)
        else:
            skipped.append(target_key)
    model.load_state_dict(target_state)
    return {
        "warmstart_checkpoint": str(config.warmstart_checkpoint),
        "copied_param_count": len(copied),
        "skipped_param_count": len(skipped),
        "source_epoch": checkpoint.get("epoch"),
        "source_metric": checkpoint.get("selection_metric_value"),
    }


def _extract_gate_weights(model: RankerModel) -> dict[str, Any] | None:
    if hasattr(model, "gate_weights"):
        return model.gate_weights()
    return None


def _build_optimizer(model: RankerModel, config: PLEExperimentConfig) -> torch.optim.Optimizer:
    base_lr = float(config.learning_rate)
    weight_decay = float(config.weight_decay)
    gate_lr = config.gate_learning_rate
    dependency_lr = config.dependency_learning_rate
    if gate_lr is None and dependency_lr is None:
        return torch.optim.AdamW(model.parameters(), lr=base_lr, weight_decay=weight_decay)

    gate_keys = ("gate_head", "gate_logits", "order_path_logits")
    dependency_keys = (
        "cart_given_click_head",
        "order_given_click_head",
        "order_given_cart_head",
    )
    base_params: list[torch.nn.Parameter] = []
    gate_params: list[torch.nn.Parameter] = []
    dependency_params: list[torch.nn.Parameter] = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if gate_lr is not None and any(key in name for key in gate_keys):
            gate_params.append(param)
        elif dependency_lr is not None and any(key in name for key in dependency_keys):
            dependency_params.append(param)
        else:
            base_params.append(param)

    param_groups: list[dict[str, Any]] = []
    if base_params:
        param_groups.append({"params": base_params, "lr": base_lr})
    if dependency_params:
        param_groups.append({"params": dependency_params, "lr": float(dependency_lr)})
    if gate_params:
        param_groups.append({"params": gate_params, "lr": float(gate_lr)})
    return torch.optim.AdamW(param_groups, lr=base_lr, weight_decay=weight_decay)


def _train_one_epoch(
    model: RankerModel,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    task_weights: torch.Tensor,
    config: PLEExperimentConfig,
) -> float:
    model.train()
    total_loss = 0.0
    total_rows = 0
    for batch in loader:
        x = batch["x"].to(device=device, dtype=torch.float32, non_blocking=True)
        task_ids = batch["task_id"].to(device=device, dtype=torch.long, non_blocking=True)
        labels = batch["label"].to(device=device, dtype=torch.float32, non_blocking=True)
        group_ids = batch.get("group_id")
        if group_ids is not None:
            group_ids = group_ids.to(device=device, dtype=torch.long, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        outputs = model(x, task_ids=task_ids)
        if config.model_variant == "esm2lite":
            loss = masked_esm2_loss(
                outputs,
                task_ids,
                labels,
                task_weights,
                lambda_direct=config.lambda_direct,
                lambda_path=config.lambda_path,
            )
            if float(config.pairwise_rank_beta) > 0.0 and group_ids is not None:
                rank_loss = pairwise_rank_loss(
                    outputs["final_probs"],
                    task_ids,
                    labels,
                    task_weights,
                    group_ids,
                    max_pairs_per_group=config.pairwise_rank_max_pairs_per_group,
                )
                loss = loss + float(config.pairwise_rank_beta) * rank_loss
        else:
            loss = masked_bce_loss(outputs, task_ids, labels, task_weights)
        loss.backward()
        optimizer.step()
        batch_size = int(x.shape[0])
        total_loss += float(loss.detach().cpu()) * batch_size
        total_rows += batch_size
    return total_loss / max(total_rows, 1)


def _save_checkpoint(
    path,
    model: RankerModel,
    config: PLEExperimentConfig,
    schema_payload: dict[str, Any],
    epoch: int,
    selection_metric: float,
    cache_holdout_metrics: dict[str, Any],
    fixed_metrics: dict[str, Any],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "config": config.to_json_dict(),
            "schema": schema_payload,
            "epoch": int(epoch),
            "selection_metric_name": config.selection_metric,
            "selection_metric_value": float(selection_metric),
            "cache_holdout_metrics": _clean_metrics(cache_holdout_metrics),
            "fixed1k_metrics": _clean_metrics(fixed_metrics),
            "gate_weights": _extract_gate_weights(model),
            "warmstart_checkpoint": str(config.warmstart_checkpoint) if config.warmstart_checkpoint is not None else None,
        },
        path,
    )


def run_experiment(config: PLEExperimentConfig) -> dict[str, Any]:
    total_start = now_perf()
    config.ensure_dirs()
    set_seed(config.seed)
    device = resolve_device(config.device)
    config_payload = config.to_json_dict()
    config_hash = stable_config_hash(config_payload)
    write_json(config.config_path, {**config_payload, "config_hash": config_hash})

    data_start = now_perf()
    schema = build_feature_union_schema(config.train_cache_dir)
    write_json(config.feature_schema_path, schema.to_json_dict())
    task_input_dims = _task_input_dims(schema)
    cache_dirs = [config.train_cache_dir, *config.extra_train_cache_dirs]
    cache_bundles = [load_train_caches(cache_dir, schema) for cache_dir in cache_dirs]
    train_group_bundles: list[dict[str, np.ndarray]] = []
    valid_group_bundles: list[dict[str, np.ndarray]] = []
    for caches in cache_bundles:
        train_groups, valid_groups = split_groups(
            caches=caches,
            valid_ratio=config.valid_ratio,
            seed=config.seed,
            train_row_limit=config.train_row_limit,
            valid_row_limit=config.valid_row_limit,
        )
        train_group_bundles.append(train_groups)
        valid_group_bundles.append(valid_groups)
    if config.feature_input_mode == "taskwise":
        if not config.streaming_train:
            raise ValueError("taskwise feature_input_mode requires streaming_train because task raw feature dims differ")
        caches = cache_bundles[0]
        train_groups = train_group_bundles[0]
        valid_groups = valid_group_bundles[0]
        normalizer = compute_task_feature_normalizers_multi(
            cache_bundles,
            train_group_bundles,
            row_chunk_size=config.normalizer_chunk_rows,
        )
        write_json(config.task_feature_stats_path, normalizer.to_json_dict())
    elif len(cache_bundles) == 1:
        caches = cache_bundles[0]
        train_groups = train_group_bundles[0]
        valid_groups = valid_group_bundles[0]
        normalizer = compute_feature_normalizer(
            caches,
            train_groups,
            input_dim=schema.input_dim,
            row_chunk_size=config.normalizer_chunk_rows,
        )
        write_json(config.feature_stats_path, normalizer.to_json_dict())
    else:
        caches = cache_bundles[0]
        train_groups = train_group_bundles[0]
        valid_groups = valid_group_bundles[0]
        normalizer = compute_feature_normalizer_multi(
            cache_bundles,
            train_group_bundles,
            input_dim=schema.input_dim,
            row_chunk_size=config.normalizer_chunk_rows,
        )
        write_json(config.feature_stats_path, normalizer.to_json_dict())
    if config.streaming_train:
        if len(cache_bundles) == 1:
            train_dataset = PLEChunkedTrainDataset(
                caches=caches,
                group_indices=train_groups,
                input_dim=schema.input_dim,
                normalizer=normalizer,
                batch_size=config.batch_size,
                seed=config.seed,
                feature_input_mode=config.feature_input_mode,
                preserve_group_batches=bool(config.preserve_group_batches),
            )
        else:
            train_dataset = PLEMultiChunkedTrainDataset(
                cache_bundles=cache_bundles,
                group_bundles=train_group_bundles,
                input_dim=schema.input_dim,
                normalizer=normalizer,
                batch_size=config.batch_size,
                seed=config.seed,
                feature_input_mode=config.feature_input_mode,
                preserve_group_batches=bool(config.preserve_group_batches),
            )
        loader_batch_size = None
    else:
        # 多 cache 非流式训练会持有大量 row 引用，不建议开启。
        train_dataset = PLETrainDataset(
            caches=caches,
            group_indices=train_groups,
            input_dim=schema.input_dim,
            normalizer=normalizer,
            feature_input_mode=config.feature_input_mode,
        )
        loader_batch_size = int(config.batch_size)
    cache_holdout_sessions = build_eval_sessions_from_train_cache(
        caches,
        valid_groups,
        input_dim=schema.input_dim,
        normalizer=normalizer,
        feature_input_mode=config.feature_input_mode,
    )
    fixed_eval_sessions = load_fixed_eval_sessions(
        eval_cache_dir=config.eval_cache_dir,
        input_dim=schema.input_dim,
        schema=schema,
        normalizer=normalizer,
        feature_input_mode=config.feature_input_mode,
        limit=config.eval_session_limit,
    )
    data_seconds = now_perf() - data_start

    loader = DataLoader(
        train_dataset,
        batch_size=loader_batch_size,
        shuffle=(not config.streaming_train),
        num_workers=int(config.num_workers),
        pin_memory=(device.type == "cuda"),
    )
    model = _build_model(config, schema.input_dim, task_input_dims=task_input_dims).to(device)
    warmstart_info = _warmstart_esm2_from_ple(model, config, device)
    if warmstart_info is not None:
        print(
            "[ple] warmstart "
            f"checkpoint={warmstart_info['warmstart_checkpoint']} "
            f"copied={warmstart_info['copied_param_count']} "
            f"skipped={warmstart_info['skipped_param_count']} "
            f"source_metric={warmstart_info.get('source_metric')}",
            flush=True,
        )
    optimizer = _build_optimizer(model, config)
    task_weights = _task_weight_tensor(device)

    best_metric = -np.inf
    best_epoch = 0
    no_improve = 0
    train_start = now_perf()
    training_fields = [
        "epoch",
        "train_loss",
        "cache_holdout_weighted_recall",
        "cache_holdout_clicks_recall",
        "cache_holdout_carts_recall",
        "cache_holdout_orders_recall",
        "fixed1k_weighted_recall",
        "fixed1k_clicks_recall",
        "fixed1k_carts_recall",
        "fixed1k_orders_recall",
        "epoch_seconds",
        "best_so_far",
    ]
    for epoch in range(1, int(config.epochs) + 1):
        epoch_start = now_perf()
        if hasattr(train_dataset, "set_epoch"):
            train_dataset.set_epoch(epoch)
        train_loss = _train_one_epoch(model, loader, optimizer, device, task_weights, config)
        cache_holdout_metrics = evaluate_sessions(model, cache_holdout_sessions, device=device, topk=config.topk)
        fixed_metrics_epoch = evaluate_sessions(model, fixed_eval_sessions, device=device, topk=config.topk)
        metric = float(fixed_metrics_epoch["weighted_recall"])
        improved = metric > best_metric
        if improved:
            best_metric = metric
            best_epoch = int(epoch)
            no_improve = 0
            _save_checkpoint(
                config.checkpoint_path,
                model,
                config,
                schema.to_json_dict(),
                epoch,
                metric,
                cache_holdout_metrics,
                fixed_metrics_epoch,
            )
        else:
            no_improve += 1

        epoch_seconds = now_perf() - epoch_start
        append_csv_row(
            config.training_log_path,
            training_fields,
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "cache_holdout_weighted_recall": cache_holdout_metrics["weighted_recall"],
                "cache_holdout_clicks_recall": cache_holdout_metrics["clicks_recall"],
                "cache_holdout_carts_recall": cache_holdout_metrics["carts_recall"],
                "cache_holdout_orders_recall": cache_holdout_metrics["orders_recall"],
                "fixed1k_weighted_recall": fixed_metrics_epoch["weighted_recall"],
                "fixed1k_clicks_recall": fixed_metrics_epoch["clicks_recall"],
                "fixed1k_carts_recall": fixed_metrics_epoch["carts_recall"],
                "fixed1k_orders_recall": fixed_metrics_epoch["orders_recall"],
                "epoch_seconds": epoch_seconds,
                "best_so_far": best_metric,
            },
        )
        print(
            "[ple] "
            f"epoch={epoch} "
            f"train_loss={train_loss:.6f} "
            f"fixed1k_weighted={metric:.6f} "
            f"cache_holdout_weighted={cache_holdout_metrics['weighted_recall']:.6f} "
            f"best={best_metric:.6f} "
            f"seconds={epoch_seconds:.2f}",
            flush=True,
        )
        if no_improve >= int(config.patience):
            print(f"[ple] early_stop epoch={epoch} best_epoch={best_epoch}", flush=True)
            break
    train_seconds = now_perf() - train_start

    checkpoint = torch.load(config.checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])

    cache_holdout_eval_start = now_perf()
    cache_holdout_metrics_full = evaluate_sessions(model, cache_holdout_sessions, device=device, topk=config.topk)
    cache_holdout_eval_seconds = now_perf() - cache_holdout_eval_start
    fixed_eval_start = now_perf()
    fixed_metrics_full = evaluate_sessions(model, fixed_eval_sessions, device=device, topk=config.topk)
    fixed_eval_seconds = now_perf() - fixed_eval_start

    cache_holdout_metrics = _clean_metrics(cache_holdout_metrics_full)
    fixed_metrics = _clean_metrics(fixed_metrics_full)
    write_json(config.cache_holdout_metrics_path, cache_holdout_metrics)
    write_json(config.fixed1k_metrics_path, fixed_metrics)
    save_prediction_csv(
        config.fixed1k_predictions_path,
        predictions=fixed_metrics_full["predictions"],
        labels_by_session=fixed_metrics_full["labels_by_session"],
    )

    total_seconds = now_perf() - total_start
    runtime = {
        "device": str(device),
        "data_seconds": data_seconds,
        "train_seconds": train_seconds,
        "cache_holdout_eval_seconds": cache_holdout_eval_seconds,
        "fixed1k_eval_seconds": fixed_eval_seconds,
        "total_seconds": total_seconds,
        "train_rows": count_group_rows_multi(cache_bundles, train_group_bundles) if len(cache_bundles) > 1 else count_group_rows(caches, train_groups),
        "cache_holdout_sessions": len(cache_holdout_sessions),
        "fixed1k_sessions": len(fixed_eval_sessions),
        "fixed1k_sessions_per_sec": len(fixed_eval_sessions) / max(fixed_eval_seconds, 1e-9),
        "streaming_train": bool(config.streaming_train),
        "normalizer_chunk_rows": int(config.normalizer_chunk_rows),
        "warmstart_info": warmstart_info,
        "extra_train_cache_dirs": [str(path.resolve()) for path in config.extra_train_cache_dirs],
    }
    write_json(config.runtime_summary_path, runtime)
    write_final_report(
        path=config.final_report_path,
        config_payload=config_payload,
        cache_holdout_metrics=cache_holdout_metrics,
        fixed_metrics=fixed_metrics,
        runtime=runtime,
        best_epoch=best_epoch,
        gate_weights=_extract_gate_weights(model),
    )
    manifest = {
        "experiment_name": config.experiment_name,
        "config_hash": config_hash,
        "checkpoint_path": str(config.checkpoint_path.resolve()),
        "best_epoch": best_epoch,
        "selection_metric": config.selection_metric,
        "selection_metric_value": best_metric,
        "cache_holdout_metrics_path": str(config.cache_holdout_metrics_path.resolve()),
        "fixed1k_test_metrics_path": str(config.fixed1k_metrics_path.resolve()),
        "fixed1k_weighted_recall": fixed_metrics.get("weighted_recall"),
        "cache_holdout_weighted_recall": cache_holdout_metrics.get("weighted_recall"),
        "gate_weights": _extract_gate_weights(model),
        "warmstart_info": warmstart_info,
        "runtime_summary_path": str(config.runtime_summary_path.resolve()),
        "train_cache_dir": str(config.train_cache_dir.resolve()),
        "extra_train_cache_dirs": [str(path.resolve()) for path in config.extra_train_cache_dirs],
        "eval_cache_dir": str(config.eval_cache_dir.resolve()),
    }
    write_json(config.best_manifest_path, manifest)
    return {
        "manifest": manifest,
        "cache_holdout_metrics": cache_holdout_metrics,
        "fixed_metrics": fixed_metrics,
        "runtime": runtime,
    }
