from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


@dataclass(slots=True)
class PLEExperimentConfig:
    train_cache_dir: Path
    eval_cache_dir: Path
    output_dir: Path

    experiment_name: str = "ple419_20k_fixed1k_cache5layer_resnorm_v1"
    ple_layers: int = 5
    num_shared_experts: int = 4
    num_task_experts: int = 2
    expert_hidden_units: tuple[int, ...] = (256, 128)
    tower_hidden_units: tuple[int, ...] = (128, 64)
    dropout: float = 0.10
    use_residual: bool = True
    use_layer_norm: bool = True

    valid_ratio: float = 0.15
    seed: int = 42
    batch_size: int = 8192
    epochs: int = 20
    patience: int = 3
    learning_rate: float = 1e-3
    weight_decay: float = 1e-5
    num_workers: int = 0

    train_row_limit: int | None = None
    valid_row_limit: int | None = None
    eval_session_limit: int | None = None
    device: str = "auto"
    topk: int = 20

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
    def checkpoint_path(self) -> Path:
        return self.model_dir / "best_ple.pt"

    @property
    def training_log_path(self) -> Path:
        return self.report_dir / "training_log.csv"

    @property
    def final_report_path(self) -> Path:
        return self.report_dir / "final_report.md"

    @property
    def internal_valid_metrics_path(self) -> Path:
        return self.eval_dir / "internal_valid_metrics.json"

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
        payload["expert_hidden_units"] = list(self.expert_hidden_units)
        payload["tower_hidden_units"] = list(self.tower_hidden_units)
        return payload
