from __future__ import annotations

import argparse
from pathlib import Path

from ple_ranker import PLEExperimentConfig, run_experiment


def _parse_int_list(text: str) -> tuple[int, ...]:
    values: list[int] = []
    for token in str(text).split(","):
        token = token.strip()
        if not token:
            continue
        values.append(int(token))
    if not values:
        raise argparse.ArgumentTypeError("must contain at least one integer")
    return tuple(values)


def _parse_float_list(text: str) -> tuple[float, ...]:
    values: list[float] = []
    for token in str(text).split(","):
        token = token.strip()
        if not token:
            continue
        values.append(float(token))
    if not values:
        raise argparse.ArgumentTypeError("must contain at least one float")
    return tuple(values)


def _parse_path_list(text: str) -> tuple[Path, ...]:
    values: list[Path] = []
    for token in str(text).split(";"):
        token = token.strip()
        if token:
            values.append(Path(token))
    return tuple(values)


def build_parser() -> argparse.ArgumentParser:
    base_dir = Path(__file__).resolve().parent
    source_output = base_dir / "outputs" / "baseline419_v2_20k_fixed1k_external_full_ytdnn_multi_backend_negmix_v2"
    default_experiment = "ple419_20k_fixed1k_esm2lite_v1"
    parser = argparse.ArgumentParser(description="Train and evaluate a 3-task PLE ranker on cached OTTO ranker features.")
    parser.add_argument("--experiment-name", type=str, default=default_experiment)
    parser.add_argument("--train-cache-dir", type=Path, default=source_output / "models" / "xgb419_cache_train_split_all")
    parser.add_argument("--extra-train-cache-dirs", type=_parse_path_list, default=(), help="Semicolon-separated additional train cache dirs appended to the main train cache.")
    parser.add_argument("--eval-cache-dir", type=Path, default=source_output / "models" / "xgb419_eval_cache_valid_split_all")
    parser.add_argument("--output-dir", type=Path, default=base_dir / "outputs" / default_experiment)

    parser.add_argument("--model-variant", type=str, default="esm2lite", choices=["ple", "esm2lite"])
    parser.add_argument("--feature-input-mode", type=str, default="union", choices=["union", "taskwise"])
    parser.add_argument("--task-adapter-dim", type=int, default=256)
    parser.add_argument("--ple-layers", type=int, default=5)
    parser.add_argument("--num-shared-experts", type=int, default=4)
    parser.add_argument("--num-task-experts", type=int, default=2)
    parser.add_argument("--expert-hidden-units", type=_parse_int_list, default=(256, 128))
    parser.add_argument("--tower-hidden-units", type=_parse_int_list, default=(128, 64))
    parser.add_argument("--dependency-hidden-units", type=_parse_int_list, default=(128, 64))
    parser.add_argument("--dropout", type=float, default=0.20)
    parser.add_argument("--disable-residual", action="store_true", help="Disable residual projections inside each CGC block")
    parser.add_argument("--disable-layer-norm", action="store_true", help="Disable LayerNorm inside each CGC block")
    parser.add_argument("--lambda-direct", type=float, default=0.10, help="Auxiliary loss weight for ESM2 direct heads.")
    parser.add_argument("--lambda-path", type=float, default=0.20, help="Auxiliary loss weight for ESM2 path heads.")
    parser.add_argument("--cart-gate-init", type=_parse_float_list, default=(0.1833377, 0.8166623), help="Initial direct/chain weights for carts.")
    parser.add_argument("--order-gate-init", type=_parse_float_list, default=(0.05400385, 0.94599615), help="Initial direct/path weights for orders.")
    parser.add_argument("--order-path-init", type=_parse_float_list, default=(0.0314, 0.1405, 0.8281), help="Initial click/cart/chain path weights for orders.")
    parser.add_argument("--use-sample-gate", action="store_true", help="Use per-row FFN gates instead of global scalar gates for ESM2 fusion.")
    parser.add_argument("--sample-gate-hidden-units", type=_parse_int_list, default=(64,))
    parser.add_argument("--sample-gate-dropout", type=float, default=None, help="Optional dropout used only inside sample gate MLPs. Defaults to --dropout.")
    parser.add_argument("--use-richer-gate-input", action="store_true", help="Use pairwise interaction features for order sample gates.")
    parser.add_argument("--pairwise-rank-beta", type=float, default=0.0, help="Weight for in-batch session/task pairwise ranking loss.")
    parser.add_argument("--pairwise-rank-max-pairs-per-group", type=int, default=64, help="Max positive-negative pairs sampled per in-batch group for rank loss.")
    parser.add_argument("--preserve-group-batches", action="store_true", help="Keep candidates from the same group adjacent inside streamed batches.")
    parser.add_argument("--warmstart-checkpoint", type=Path, default=None, help="Optional PLE checkpoint used to initialize ESM2 backbone and direct towers.")

    parser.add_argument("--valid-ratio", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=8192)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--patience", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--gate-learning-rate", type=float, default=None, help="Optional LR for sample gate parameters.")
    parser.add_argument("--dependency-learning-rate", type=float, default=None, help="Optional LR for dependency head parameters.")
    parser.add_argument("--weight-decay", type=float, default=1e-5)
    parser.add_argument("--num-workers", type=int, default=0)

    parser.add_argument("--train-row-limit", type=int, default=None, help="Optional smoke-test row cap per full training stream.")
    parser.add_argument("--valid-row-limit", type=int, default=50000, help="Cache-holdout diagnostic row cap. Use 0 for full holdout.")
    parser.add_argument("--eval-session-limit", type=int, default=None, help="Optional fixed1k session cap for smoke tests.")
    parser.add_argument("--device", type=str, default="auto", help="auto/cpu/cuda")
    parser.add_argument("--topk", type=int, default=20)
    parser.add_argument("--no-streaming-train", action="store_true", help="Use the older row-reference Dataset instead of chunked streaming.")
    parser.add_argument("--normalizer-chunk-rows", type=int, default=32768, help="Rows per chunk when computing feature mean/std.")
    parser.add_argument(
        "--selection-metric",
        type=str,
        default="fixed1k_weighted_recall",
        choices=["fixed1k_weighted_recall"],
        help="Metric used for checkpoint selection and early stopping.",
    )
    return parser


def parse_args() -> PLEExperimentConfig:
    args = build_parser().parse_args()
    experiment_name = args.experiment_name
    output_dir = args.output_dir.resolve()
    if args.feature_input_mode == "taskwise":
        if experiment_name == "ple419_20k_fixed1k_esm2lite_v1":
            experiment_name = "ple419_20k_fixed1k_taskwise_esm2lite_v1"
        if output_dir.name == "ple419_20k_fixed1k_esm2lite_v1":
            output_dir = output_dir.parent / "ple419_20k_fixed1k_taskwise_esm2lite_v1"
    return PLEExperimentConfig(
        train_cache_dir=args.train_cache_dir.resolve(),
        eval_cache_dir=args.eval_cache_dir.resolve(),
        output_dir=output_dir,
        extra_train_cache_dirs=tuple(path.resolve() for path in args.extra_train_cache_dirs),
        experiment_name=experiment_name,
        model_variant=args.model_variant,
        feature_input_mode=args.feature_input_mode,
        task_adapter_dim=args.task_adapter_dim,
        ple_layers=args.ple_layers,
        num_shared_experts=args.num_shared_experts,
        num_task_experts=args.num_task_experts,
        expert_hidden_units=args.expert_hidden_units,
        tower_hidden_units=args.tower_hidden_units,
        dependency_hidden_units=args.dependency_hidden_units,
        dropout=args.dropout,
        use_residual=not bool(args.disable_residual),
        use_layer_norm=not bool(args.disable_layer_norm),
        lambda_direct=args.lambda_direct,
        lambda_path=args.lambda_path,
        cart_gate_init=args.cart_gate_init,
        order_gate_init=args.order_gate_init,
        order_path_init=args.order_path_init,
        use_sample_gate=bool(args.use_sample_gate),
        sample_gate_hidden_units=args.sample_gate_hidden_units,
        sample_gate_dropout=args.sample_gate_dropout,
        use_richer_gate_input=bool(args.use_richer_gate_input),
        pairwise_rank_beta=args.pairwise_rank_beta,
        pairwise_rank_max_pairs_per_group=args.pairwise_rank_max_pairs_per_group,
        preserve_group_batches=bool(args.preserve_group_batches),
        warmstart_checkpoint=None if args.warmstart_checkpoint is None else args.warmstart_checkpoint.resolve(),
        valid_ratio=args.valid_ratio,
        seed=args.seed,
        batch_size=args.batch_size,
        epochs=args.epochs,
        patience=args.patience,
        learning_rate=args.learning_rate,
        gate_learning_rate=args.gate_learning_rate,
        dependency_learning_rate=args.dependency_learning_rate,
        weight_decay=args.weight_decay,
        num_workers=args.num_workers,
        train_row_limit=args.train_row_limit,
        valid_row_limit=None if args.valid_row_limit == 0 else args.valid_row_limit,
        eval_session_limit=args.eval_session_limit,
        device=args.device,
        topk=args.topk,
        selection_metric=args.selection_metric,
        streaming_train=not bool(args.no_streaming_train),
        normalizer_chunk_rows=args.normalizer_chunk_rows,
    )


def main() -> None:
    result = run_experiment(parse_args())
    fixed = result["fixed_metrics"]
    runtime = result["runtime"]
    print(
        "[ple] done "
        f"fixed1k_weighted={fixed.get('weighted_recall')} "
        f"train_seconds={runtime.get('train_seconds'):.2f} "
        f"total_seconds={runtime.get('total_seconds'):.2f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
