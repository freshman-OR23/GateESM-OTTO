from __future__ import annotations

from pathlib import Path
from typing import Any

from .utils import format_seconds


BASELINE_ROWS = [
    ("xgb_binary", 0.46772840365827584),
    ("lgbm_ranker", 0.4776564092718658),
    ("xgb_ranker", 0.4862954063736573),
]


def _metric_value(metrics: dict[str, Any], key: str) -> str:
    value = metrics.get(key)
    if value is None:
        return "N/A"
    if isinstance(value, float):
        return f"{value:.6f}"
    return str(value)


def write_final_report(
    path: Path,
    config_payload: dict[str, Any],
    internal_metrics: dict[str, Any],
    fixed_metrics: dict[str, Any],
    runtime: dict[str, Any],
    best_epoch: int,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines: list[str] = []
    lines.append("# PLE 多任务排序实验报告")
    lines.append("")
    lines.append("## 1. 实验配置")
    lines.append("")
    lines.append(f"- experiment_name: `{config_payload['experiment_name']}`")
    lines.append(f"- train_cache_dir: `{config_payload['train_cache_dir']}`")
    lines.append(f"- eval_cache_dir: `{config_payload['eval_cache_dir']}`")
    lines.append(f"- ple_layers: `{config_payload['ple_layers']}`")
    lines.append(f"- num_shared_experts: `{config_payload['num_shared_experts']}`")
    lines.append(f"- num_task_experts: `{config_payload['num_task_experts']}`")
    lines.append(f"- expert_hidden_units: `{config_payload['expert_hidden_units']}`")
    lines.append(f"- tower_hidden_units: `{config_payload['tower_hidden_units']}`")
    lines.append(f"- dropout: `{config_payload.get('dropout')}`")
    lines.append(f"- use_residual: `{config_payload.get('use_residual')}`")
    lines.append(f"- use_layer_norm: `{config_payload.get('use_layer_norm')}`")
    lines.append(f"- batch_size: `{config_payload['batch_size']}`")
    lines.append(f"- best_epoch: `{best_epoch}`")
    lines.append("")
    lines.append("## 2. 内部验证指标")
    lines.append("")
    lines.append("| 指标 | 数值 |")
    lines.append("| --- | ---: |")
    for key in ["weighted_recall", "clicks_recall", "carts_recall", "orders_recall", "clicks_auc", "carts_auc", "orders_auc", "clicks_logloss", "carts_logloss", "orders_logloss"]:
        lines.append(f"| {key} | {_metric_value(internal_metrics, key)} |")
    lines.append("")
    lines.append("## 3. 固定 1k Test 指标")
    lines.append("")
    lines.append("| 指标 | 数值 |")
    lines.append("| --- | ---: |")
    for key in ["weighted_recall", "clicks_recall", "carts_recall", "orders_recall", "clicks_auc", "carts_auc", "orders_auc", "clicks_logloss", "carts_logloss", "orders_logloss"]:
        lines.append(f"| {key} | {_metric_value(fixed_metrics, key)} |")
    lines.append("")
    lines.append("## 4. 同口径排序器对照")
    lines.append("")
    lines.append("| backend | weighted Recall@20 |")
    lines.append("| --- | ---: |")
    for name, value in BASELINE_ROWS:
        lines.append(f"| {name} | {value:.6f} |")
    lines.append(f"| PLE | {_metric_value(fixed_metrics, 'weighted_recall')} |")
    lines.append("")
    lines.append("## 5. 运行耗时")
    lines.append("")
    lines.append("| 阶段 | 耗时 |")
    lines.append("| --- | ---: |")
    for key in ["data_seconds", "train_seconds", "internal_eval_seconds", "fixed1k_eval_seconds", "total_seconds"]:
        if key in runtime:
            lines.append(f"| {key} | {format_seconds(float(runtime[key]))} |")
    if runtime.get("fixed1k_sessions_per_sec") is not None:
        lines.append(f"| fixed1k_sessions_per_sec | {float(runtime['fixed1k_sessions_per_sec']):.2f} |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
