from __future__ import annotations

from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

from .config import PLEExperimentConfig
from .constants import TASKS, TASK_WEIGHTS
from .data import (
    PLETrainDataset,
    build_eval_sessions_from_train_cache,
    build_feature_union_schema,
    compute_feature_normalizer,
    load_fixed_eval_sessions,
    load_train_caches,
    split_groups,
)
from .metrics import evaluate_sessions, masked_bce_loss, save_prediction_csv
from .model import PLEModel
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


def _train_one_epoch(
    model: PLEModel,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    task_weights: torch.Tensor,
) -> float:
    model.train()
    total_loss = 0.0
    total_rows = 0
    for batch in loader:
        x = batch["x"].to(device=device, dtype=torch.float32, non_blocking=True)
        task_ids = batch["task_id"].to(device=device, dtype=torch.long, non_blocking=True)
        labels = batch["label"].to(device=device, dtype=torch.float32, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        logits = model(x)
        loss = masked_bce_loss(logits, task_ids, labels, task_weights)
        loss.backward()
        optimizer.step()
        batch_size = int(x.shape[0])
        total_loss += float(loss.detach().cpu()) * batch_size
        total_rows += batch_size
    return total_loss / max(total_rows, 1)


def _save_checkpoint(path, model: PLEModel, config: PLEExperimentConfig, schema_payload: dict[str, Any], epoch: int, metrics: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "config": config.to_json_dict(),
            "schema": schema_payload,
            "epoch": int(epoch),
            "metrics": _clean_metrics(metrics),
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
    caches = load_train_caches(config.train_cache_dir, schema)
    train_groups, valid_groups = split_groups(
        caches=caches,
        valid_ratio=config.valid_ratio,
        seed=config.seed,
        train_row_limit=config.train_row_limit,
        valid_row_limit=config.valid_row_limit,
    )
    normalizer = compute_feature_normalizer(caches, train_groups, input_dim=schema.input_dim)
    write_json(config.feature_stats_path, normalizer.to_json_dict())
    train_dataset = PLETrainDataset(caches=caches, group_indices=train_groups, input_dim=schema.input_dim, normalizer=normalizer)
    internal_valid_sessions = build_eval_sessions_from_train_cache(caches, valid_groups, input_dim=schema.input_dim, normalizer=normalizer)
    fixed_eval_sessions = load_fixed_eval_sessions(
        eval_cache_dir=config.eval_cache_dir,
        input_dim=schema.input_dim,
        schema=schema,
        normalizer=normalizer,
        limit=config.eval_session_limit,
    )
    data_seconds = now_perf() - data_start

    loader = DataLoader(
        train_dataset,
        batch_size=int(config.batch_size),
        shuffle=True,
        num_workers=int(config.num_workers),
        pin_memory=(device.type == "cuda"),
    )
    model = PLEModel(
        input_dim=schema.input_dim,
        num_tasks=len(TASKS),
        ple_layers=config.ple_layers,
        num_shared_experts=config.num_shared_experts,
        num_task_experts=config.num_task_experts,
        expert_hidden_units=config.expert_hidden_units,
        tower_hidden_units=config.tower_hidden_units,
        dropout=config.dropout,
        use_residual=config.use_residual,
        use_layer_norm=config.use_layer_norm,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(config.learning_rate), weight_decay=float(config.weight_decay))
    task_weights = _task_weight_tensor(device)

    best_metric = -np.inf
    best_epoch = 0
    no_improve = 0
    train_start = now_perf()
    training_fields = [
        "epoch",
        "train_loss",
        "internal_weighted_recall",
        "internal_clicks_recall",
        "internal_carts_recall",
        "internal_orders_recall",
        "epoch_seconds",
        "best_so_far",
    ]
    for epoch in range(1, int(config.epochs) + 1):
        epoch_start = now_perf()
        train_loss = _train_one_epoch(model, loader, optimizer, device, task_weights)
        internal_metrics = evaluate_sessions(model, internal_valid_sessions, device=device, topk=config.topk)
        metric = float(internal_metrics["weighted_recall"])
        improved = metric > best_metric
        if improved:
            best_metric = metric
            best_epoch = int(epoch)
            no_improve = 0
            _save_checkpoint(config.checkpoint_path, model, config, schema.to_json_dict(), epoch, internal_metrics)
        else:
            no_improve += 1

        epoch_seconds = now_perf() - epoch_start
        append_csv_row(
            config.training_log_path,
            training_fields,
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "internal_weighted_recall": internal_metrics["weighted_recall"],
                "internal_clicks_recall": internal_metrics["clicks_recall"],
                "internal_carts_recall": internal_metrics["carts_recall"],
                "internal_orders_recall": internal_metrics["orders_recall"],
                "epoch_seconds": epoch_seconds,
                "best_so_far": best_metric,
            },
        )
        print(
            "[ple] "
            f"epoch={epoch} "
            f"train_loss={train_loss:.6f} "
            f"internal_weighted={metric:.6f} "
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

    internal_eval_start = now_perf()
    internal_metrics_full = evaluate_sessions(model, internal_valid_sessions, device=device, topk=config.topk)
    internal_eval_seconds = now_perf() - internal_eval_start
    fixed_eval_start = now_perf()
    fixed_metrics_full = evaluate_sessions(model, fixed_eval_sessions, device=device, topk=config.topk)
    fixed_eval_seconds = now_perf() - fixed_eval_start

    internal_metrics = _clean_metrics(internal_metrics_full)
    fixed_metrics = _clean_metrics(fixed_metrics_full)
    write_json(config.internal_valid_metrics_path, internal_metrics)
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
        "internal_eval_seconds": internal_eval_seconds,
        "fixed1k_eval_seconds": fixed_eval_seconds,
        "total_seconds": total_seconds,
        "train_rows": len(train_dataset),
        "internal_valid_sessions": len(internal_valid_sessions),
        "fixed1k_sessions": len(fixed_eval_sessions),
        "fixed1k_sessions_per_sec": len(fixed_eval_sessions) / max(fixed_eval_seconds, 1e-9),
    }
    write_json(config.runtime_summary_path, runtime)
    write_final_report(
        path=config.final_report_path,
        config_payload=config_payload,
        internal_metrics=internal_metrics,
        fixed_metrics=fixed_metrics,
        runtime=runtime,
        best_epoch=best_epoch,
    )
    manifest = {
        "experiment_name": config.experiment_name,
        "config_hash": config_hash,
        "checkpoint_path": str(config.checkpoint_path.resolve()),
        "best_epoch": best_epoch,
        "internal_valid_metrics_path": str(config.internal_valid_metrics_path.resolve()),
        "fixed1k_test_metrics_path": str(config.fixed1k_metrics_path.resolve()),
        "fixed1k_weighted_recall": fixed_metrics.get("weighted_recall"),
        "internal_valid_weighted_recall": internal_metrics.get("weighted_recall"),
        "runtime_summary_path": str(config.runtime_summary_path.resolve()),
        "train_cache_dir": str(config.train_cache_dir.resolve()),
        "eval_cache_dir": str(config.eval_cache_dir.resolve()),
    }
    write_json(config.best_manifest_path, manifest)
    return {
        "manifest": manifest,
        "internal_metrics": internal_metrics,
        "fixed_metrics": fixed_metrics,
        "runtime": runtime,
    }
