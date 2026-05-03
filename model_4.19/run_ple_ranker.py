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


def build_parser() -> argparse.ArgumentParser:
    base_dir = Path(__file__).resolve().parent
    source_output = base_dir / "outputs" / "baseline419_v2_20k_fixed1k_external_full_ytdnn_multi_backend_negmix_v2"
    parser = argparse.ArgumentParser(description="Train and evaluate a 3-task PLE ranker on cached OTTO ranker features.")
    parser.add_argument("--experiment-name", type=str, default="ple419_20k_fixed1k_cache5layer_resnorm_v1")
    parser.add_argument("--train-cache-dir", type=Path, default=source_output / "models" / "xgb419_cache_train_split_all")
    parser.add_argument("--eval-cache-dir", type=Path, default=source_output / "models" / "xgb419_eval_cache_valid_split_all")
    parser.add_argument("--output-dir", type=Path, default=base_dir / "outputs" / "ple419_20k_fixed1k_cache5layer_resnorm_v1")

    parser.add_argument("--ple-layers", type=int, default=5)
    parser.add_argument("--num-shared-experts", type=int, default=4)
    parser.add_argument("--num-task-experts", type=int, default=2)
    parser.add_argument("--expert-hidden-units", type=_parse_int_list, default=(256, 128))
    parser.add_argument("--tower-hidden-units", type=_parse_int_list, default=(128, 64))
    parser.add_argument("--dropout", type=float, default=0.10)
    parser.add_argument("--disable-residual", action="store_true", help="Disable residual projections inside each CGC block")
    parser.add_argument("--disable-layer-norm", action="store_true", help="Disable LayerNorm inside each CGC block")

    parser.add_argument("--valid-ratio", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=8192)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-5)
    parser.add_argument("--num-workers", type=int, default=0)

    parser.add_argument("--train-row-limit", type=int, default=None, help="Optional smoke-test row cap per full training stream.")
    parser.add_argument("--valid-row-limit", type=int, default=None, help="Optional internal-valid row cap for smoke tests.")
    parser.add_argument("--eval-session-limit", type=int, default=None, help="Optional fixed1k session cap for smoke tests.")
    parser.add_argument("--device", type=str, default="auto", help="auto/cpu/cuda")
    parser.add_argument("--topk", type=int, default=20)
    return parser


def parse_args() -> PLEExperimentConfig:
    args = build_parser().parse_args()
    return PLEExperimentConfig(
        train_cache_dir=args.train_cache_dir.resolve(),
        eval_cache_dir=args.eval_cache_dir.resolve(),
        output_dir=args.output_dir.resolve(),
        experiment_name=args.experiment_name,
        ple_layers=args.ple_layers,
        num_shared_experts=args.num_shared_experts,
        num_task_experts=args.num_task_experts,
        expert_hidden_units=args.expert_hidden_units,
        tower_hidden_units=args.tower_hidden_units,
        dropout=args.dropout,
        use_residual=not bool(args.disable_residual),
        use_layer_norm=not bool(args.disable_layer_norm),
        valid_ratio=args.valid_ratio,
        seed=args.seed,
        batch_size=args.batch_size,
        epochs=args.epochs,
        patience=args.patience,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        num_workers=args.num_workers,
        train_row_limit=args.train_row_limit,
        valid_row_limit=args.valid_row_limit,
        eval_session_limit=args.eval_session_limit,
        device=args.device,
        topk=args.topk,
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
