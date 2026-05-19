from __future__ import annotations

from pathlib import Path
from typing import Any

from .utils import format_seconds


BASELINE_ROWS_20K = [
    ("xgb_binary_20k", 0.46772840365827584),
    ("lgbm_ranker_20k", 0.4776564092718658),
    ("xgb_ranker_20k", 0.4862954063736573),
]

BASELINE_ROWS_1000K = [
    ("xgb_binary_1000k", 0.48590433996578997),
    ("lgbm_ranker_1000k", 0.49152675493138515),
    ("xgb_ranker_1000k", 0.4992689047628104),
]


def _baseline_rows(config_payload: dict[str, Any]) -> list[tuple[str, float]]:
    source_text = f"{config_payload.get('experiment_name', '')} {config_payload.get('train_cache_dir', '')}"
    if "1000k" in source_text or "100w" in source_text:
        return BASELINE_ROWS_1000K
    return BASELINE_ROWS_20K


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
    cache_holdout_metrics: dict[str, Any],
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
    lines.append(f"- selection_metric: `{config_payload.get('selection_metric', 'fixed1k_weighted_recall')}`")
    lines.append(f"- streaming_train: `{config_payload.get('streaming_train')}`")
    lines.append(f"- normalizer_chunk_rows: `{config_payload.get('normalizer_chunk_rows')}`")
    lines.append(f"- ple_layers: `{config_payload['ple_layers']}`")
    lines.append(f"- num_shared_experts: `{config_payload['num_shared_experts']}`")
    lines.append(f"- num_task_experts: `{config_payload['num_task_experts']}`")
    lines.append(f"- expert_hidden_units: `{config_payload['expert_hidden_units']}`")
    lines.append(f"- tower_hidden_units: `{config_payload['tower_hidden_units']}`")
    lines.append(f"- dropout: `{config_payload.get('dropout')}`")
    lines.append(f"- use_residual: `{config_payload.get('use_residual')}`")
    lines.append(f"- use_layer_norm: `{config_payload.get('use_layer_norm')}`")
    lines.append(f"- learning_rate: `{config_payload.get('learning_rate')}`")
    lines.append(f"- patience: `{config_payload.get('patience')}`")
    lines.append(f"- batch_size: `{config_payload['batch_size']}`")
    lines.append(f"- best_epoch: `{best_epoch}`")
    lines.append("")
    lines.append("## 2. Cache Holdout 诊断指标")
    lines.append("")
    lines.append("该指标来自训练缓存内部切分，标签由缓存候选行的 `y=1` 构造，仅用于观察训练缓存分布上的拟合情况，不作为最终选模或与基线对比的口径。")
    lines.append("")
    lines.append("| 指标 | 数值 |")
    lines.append("| --- | ---: |")
    metric_keys = [
        "weighted_recall",
        "clicks_recall",
        "carts_recall",
        "orders_recall",
        "clicks_auc",
        "carts_auc",
        "orders_auc",
        "clicks_logloss",
        "carts_logloss",
        "orders_logloss",
    ]
    for key in metric_keys:
        lines.append(f"| {key} | {_metric_value(cache_holdout_metrics, key)} |")
    lines.append("")
    lines.append("## 3. 固定 1k Test 指标")
    lines.append("")
    lines.append("固定 1k split 使用 `eval_meta.pkl` 中的真实标签，是当前实验保存 best checkpoint 和与 XGB/LGBM 对照的主指标。")
    lines.append("")
    lines.append("| 指标 | 数值 |")
    lines.append("| --- | ---: |")
    for key in metric_keys:
        lines.append(f"| {key} | {_metric_value(fixed_metrics, key)} |")
    lines.append("")
    lines.append("## 4. 同口径排序器对照")
    lines.append("")
    lines.append("| backend | weighted Recall@20 |")
    lines.append("| --- | ---: |")
    for name, value in _baseline_rows(config_payload):
        lines.append(f"| {name} | {value:.6f} |")
    lines.append(f"| PLE | {_metric_value(fixed_metrics, 'weighted_recall')} |")
    lines.append("")
    lines.append("## 5. 运行耗时")
    lines.append("")
    lines.append("| 阶段 | 耗时 |")
    lines.append("| --- | ---: |")
    for key in ["data_seconds", "train_seconds", "cache_holdout_eval_seconds", "fixed1k_eval_seconds", "total_seconds"]:
        if key in runtime and runtime[key] is not None:
            lines.append(f"| {key} | {format_seconds(float(runtime[key]))} |")
    for key in ["train_rows", "cache_holdout_sessions", "fixed1k_sessions", "fixed1k_sessions_per_sec"]:
        if key in runtime and runtime[key] is not None:
            value = runtime[key]
            if isinstance(value, float):
                lines.append(f"| {key} | {value:.2f} |")
            else:
                lines.append(f"| {key} | {value} |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_final_report(
    path: Path,
    config_payload: dict[str, Any],
    cache_holdout_metrics: dict[str, Any],
    fixed_metrics: dict[str, Any],
    runtime: dict[str, Any],
    best_epoch: int,
    gate_weights: dict[str, Any] | None = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    model_variant = config_payload.get("model_variant", "ple")
    model_name = "PLE-ESM2-lite" if model_variant == "esm2lite" else "PLE"
    metric_keys = [
        "weighted_recall",
        "clicks_recall",
        "carts_recall",
        "orders_recall",
        "clicks_auc",
        "carts_auc",
        "orders_auc",
        "clicks_logloss",
        "carts_logloss",
        "orders_logloss",
    ]

    lines: list[str] = [
        "# PLE/ESM2-lite 多任务排序实验报告",
        "",
        "## 1. 实验配置",
        "",
        f"- experiment_name: `{config_payload['experiment_name']}`",
        f"- model_variant: `{model_variant}`",
        f"- train_cache_dir: `{config_payload['train_cache_dir']}`",
        f"- eval_cache_dir: `{config_payload['eval_cache_dir']}`",
        f"- selection_metric: `{config_payload.get('selection_metric', 'fixed1k_weighted_recall')}`",
        f"- streaming_train: `{config_payload.get('streaming_train')}`",
        f"- normalizer_chunk_rows: `{config_payload.get('normalizer_chunk_rows')}`",
        f"- ple_layers: `{config_payload['ple_layers']}`",
        f"- num_shared_experts: `{config_payload['num_shared_experts']}`",
        f"- num_task_experts: `{config_payload['num_task_experts']}`",
        f"- expert_hidden_units: `{config_payload['expert_hidden_units']}`",
        f"- tower_hidden_units: `{config_payload['tower_hidden_units']}`",
    ]
    if model_variant == "esm2lite":
        lines.extend(
            [
                f"- dependency_hidden_units: `{config_payload.get('dependency_hidden_units')}`",
                f"- lambda_direct: `{config_payload.get('lambda_direct')}`",
                f"- lambda_path: `{config_payload.get('lambda_path')}`",
                f"- sample_gate_hidden_units: `{config_payload.get('sample_gate_hidden_units')}`",
                f"- sample_gate_dropout: `{config_payload.get('sample_gate_dropout')}`",
                f"- use_richer_gate_input: `{config_payload.get('use_richer_gate_input')}`",
                f"- pairwise_rank_beta: `{config_payload.get('pairwise_rank_beta')}`",
                f"- pairwise_rank_max_pairs_per_group: `{config_payload.get('pairwise_rank_max_pairs_per_group')}`",
            ]
        )
    lines.extend(
        [
            f"- dropout: `{config_payload.get('dropout')}`",
            f"- use_residual: `{config_payload.get('use_residual')}`",
            f"- use_layer_norm: `{config_payload.get('use_layer_norm')}`",
            f"- learning_rate: `{config_payload.get('learning_rate')}`",
            f"- gate_learning_rate: `{config_payload.get('gate_learning_rate')}`",
            f"- dependency_learning_rate: `{config_payload.get('dependency_learning_rate')}`",
            f"- patience: `{config_payload.get('patience')}`",
            f"- batch_size: `{config_payload['batch_size']}`",
            f"- best_epoch: `{best_epoch}`",
            "",
        ]
    )

    section_no = 2
    if model_variant == "esm2lite":
        lines.extend(
            [
                f"## {section_no}. ESM2-lite 依赖建模",
                "",
                "- `p_click = p_click_direct`",
                "- `p_cart = gate_cart_direct * p_cart_direct + gate_cart_chain * p_click * p_cart_given_click`",
                "- `p_order` 由 direct head 与 click/cart/chain 三条路径融合得到，路径权重通过 softmax gate 学习。",
            ]
        )
        if gate_weights:
            lines.extend(["", "| gate | weights |", "| --- | --- |"])
            for key, value in gate_weights.items():
                lines.append(f"| {key} | `{value}` |")
        lines.append("")
        section_no += 1

    lines.extend(
        [
            f"## {section_no}. Cache Holdout 诊断指标",
            "",
            "该指标来自训练缓存内部切分，标签由缓存候选行的 `y=1` 构造，仅用于观察训练缓存分布上的拟合情况，不作为最终选模或与基线对比的口径。",
            "",
            "| 指标 | 数值 |",
            "| --- | ---: |",
        ]
    )
    for key in metric_keys:
        lines.append(f"| {key} | {_metric_value(cache_holdout_metrics, key)} |")
    section_no += 1

    lines.extend(
        [
            "",
            f"## {section_no}. 固定 1k Test 指标",
            "",
            "固定 1k split 使用 `eval_meta.pkl` 中的真实标签，是当前实验保存 best checkpoint 和与 XGB/LGBM 对照的主指标。",
            "",
            "| 指标 | 数值 |",
            "| --- | ---: |",
        ]
    )
    for key in metric_keys:
        lines.append(f"| {key} | {_metric_value(fixed_metrics, key)} |")
    section_no += 1

    lines.extend(["", f"## {section_no}. 同口径排序器对照", "", "| backend | weighted Recall@20 |", "| --- | ---: |"])
    for name, value in _baseline_rows(config_payload):
        lines.append(f"| {name} | {value:.6f} |")
    lines.append(f"| {model_name} | {_metric_value(fixed_metrics, 'weighted_recall')} |")
    section_no += 1

    lines.extend(["", f"## {section_no}. 运行耗时", "", "| 阶段 | 耗时 |", "| --- | ---: |"])
    for key in ["data_seconds", "train_seconds", "cache_holdout_eval_seconds", "fixed1k_eval_seconds", "total_seconds"]:
        if key in runtime and runtime[key] is not None:
            lines.append(f"| {key} | {format_seconds(float(runtime[key]))} |")
    for key in ["train_rows", "cache_holdout_sessions", "fixed1k_sessions", "fixed1k_sessions_per_sec"]:
        if key in runtime and runtime[key] is not None:
            value = runtime[key]
            if isinstance(value, float):
                lines.append(f"| {key} | {value:.2f} |")
            else:
                lines.append(f"| {key} | {value} |")

    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
