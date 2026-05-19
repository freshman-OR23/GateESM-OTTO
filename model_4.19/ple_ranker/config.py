from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


@dataclass(slots=True)
class PLEExperimentConfig:
    train_cache_dir: Path
    eval_cache_dir: Path
    output_dir: Path
    extra_train_cache_dirs: tuple[Path, ...] = ()

    experiment_name: str = "ple419_20k_fixed1k_esm2lite_v1"
    model_variant: str = "esm2lite"
    feature_input_mode: str = "union"
    task_adapter_dim: int = 256
    ple_layers: int = 5
    num_shared_experts: int = 4
    num_task_experts: int = 2
    expert_hidden_units: tuple[int, ...] = (256, 128)
    tower_hidden_units: tuple[int, ...] = (128, 64)
    dependency_hidden_units: tuple[int, ...] = (128, 64)
    dropout: float = 0.20
    use_residual: bool = True
    use_layer_norm: bool = True
    lambda_direct: float = 0.10
    lambda_path: float = 0.20
    cart_gate_init: tuple[float, ...] = (0.1833377, 0.8166623)
    order_gate_init: tuple[float, ...] = (0.05400385, 0.94599615)
    order_path_init: tuple[float, ...] = (0.0314, 0.1405, 0.8281)
    use_sample_gate: bool = False
    sample_gate_hidden_units: tuple[int, ...] = (64,)
    sample_gate_dropout: float | None = None
    use_richer_gate_input: bool = False
    pairwise_rank_beta: float = 0.0
    pairwise_rank_max_pairs_per_group: int = 64
    preserve_group_batches: bool = False
    warmstart_checkpoint: Path | None = None

    valid_ratio: float = 0.15
    seed: int = 42
    batch_size: int = 8192
    epochs: int = 20
    patience: int = 4
    learning_rate: float = 3e-4
    gate_learning_rate: float | None = None
    dependency_learning_rate: float | None = None
    weight_decay: float = 1e-5
    num_workers: int = 0

    train_row_limit: int | None = None
    valid_row_limit: int | None = 50000
    eval_session_limit: int | None = None
    device: str = "auto"
    topk: int = 20
    selection_metric: str = "fixed1k_weighted_recall"
    streaming_train: bool = True
    normalizer_chunk_rows: int = 32768

    @property
    def model_dir(self) -> Path:
        return self.output_dir / "models"

    @property
    def eval_dir(self) -> Path:
        return self.output_dir / "eval"

    @property
    def report_dir(self) -> Path:
        return self.output_dir / "reports"

    @property
    def config_path(self) -> Path:
        return self.output_dir / "config.json"

    @property
    def feature_schema_path(self) -> Path:
        return self.output_dir / "feature_union_schema.json"

    @property
    def feature_stats_path(self) -> Path:
        return self.output_dir / "feature_stats.json"

    @property
    def task_feature_stats_path(self) -> Path:
        return self.output_dir / "task_feature_stats.json"

    @property
    def checkpoint_path(self) -> Path:
        return self.model_dir / "best_ple.pt"

    @property
    def training_log_path(self) -> Path:
        return self.report_dir / "training_log.csv"

    @property
    def final_report_path(self) -> Path:
        return self.report_dir / "final_report.md"

    @property
    def cache_holdout_metrics_path(self) -> Path:
        return self.eval_dir / "cache_holdout_metrics.json"

    @property
    def fixed1k_metrics_path(self) -> Path:
        return self.eval_dir / "fixed1k_test_metrics.json"

    @property
    def fixed1k_predictions_path(self) -> Path:
        return self.eval_dir / "fixed1k_predictions.csv"

    @property
    def runtime_summary_path(self) -> Path:
        return self.eval_dir / "runtime_summary.json"

    @property
    def best_manifest_path(self) -> Path:
        return self.output_dir / "best_manifest.json"

    def ensure_dirs(self) -> None:
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.model_dir.mkdir(parents=True, exist_ok=True)
        self.eval_dir.mkdir(parents=True, exist_ok=True)
        self.report_dir.mkdir(parents=True, exist_ok=True)

    def to_json_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        for key in ("train_cache_dir", "eval_cache_dir", "output_dir"):
            payload[key] = str(payload[key])
        payload["extra_train_cache_dirs"] = [str(path) for path in self.extra_train_cache_dirs]
        payload["feature_input_mode"] = self.feature_input_mode
        payload["task_adapter_dim"] = int(self.task_adapter_dim)
        payload["expert_hidden_units"] = list(self.expert_hidden_units)
        payload["tower_hidden_units"] = list(self.tower_hidden_units)
        payload["dependency_hidden_units"] = list(self.dependency_hidden_units)
        payload["cart_gate_init"] = list(self.cart_gate_init)
        payload["order_gate_init"] = list(self.order_gate_init)
        payload["order_path_init"] = list(self.order_path_init)
        payload["sample_gate_hidden_units"] = list(self.sample_gate_hidden_units)
        payload["sample_gate_dropout"] = self.sample_gate_dropout
        payload["use_richer_gate_input"] = bool(self.use_richer_gate_input)
        payload["pairwise_rank_beta"] = float(self.pairwise_rank_beta)
        payload["pairwise_rank_max_pairs_per_group"] = int(self.pairwise_rank_max_pairs_per_group)
        payload["preserve_group_batches"] = bool(self.preserve_group_batches)
        payload["gate_learning_rate"] = self.gate_learning_rate
        payload["dependency_learning_rate"] = self.dependency_learning_rate
        if self.warmstart_checkpoint is not None:
            payload["warmstart_checkpoint"] = str(self.warmstart_checkpoint)
        return payload
