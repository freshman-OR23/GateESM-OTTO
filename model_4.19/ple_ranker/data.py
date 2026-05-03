from __future__ import annotations

import pickle
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset

from .constants import TASKS, TASK_TO_ID
from .utils import read_json


@dataclass(slots=True)
class TaskCache:
    task: str
    x: np.ndarray
    y: np.ndarray
    group: np.ndarray
    session_ids: np.ndarray
    row_offsets: np.ndarray
    candidate_aids: np.ndarray
    union_indices: np.ndarray


@dataclass(slots=True)
class FeatureUnionSchema:
    union_feature_names: list[str]
    task_feature_names: dict[str, list[str]]
    task_to_union_indices: dict[str, list[int]]
    source_signature_path: str

    @property
    def input_dim(self) -> int:
        return len(self.union_feature_names)

    def to_json_dict(self) -> dict[str, Any]:
        return {
            "input_dim": self.input_dim,
            "union_feature_names": self.union_feature_names,
            "task_feature_names": self.task_feature_names,
            "task_to_union_indices": self.task_to_union_indices,
            "source_signature_path": self.source_signature_path,
        }


@dataclass(slots=True)
class FeatureNormalizer:
    mean: np.ndarray
    std: np.ndarray

    def transform(self, features: np.ndarray) -> np.ndarray:
        return ((features - self.mean) / self.std).astype(np.float32, copy=False)

    def to_json_dict(self) -> dict[str, Any]:
        return {
            "mean": self.mean.astype(float).tolist(),
            "std": self.std.astype(float).tolist(),
        }


def build_feature_union_schema(train_cache_dir: Path) -> FeatureUnionSchema:
    signature_path = train_cache_dir / "signature.json"
    signature = read_json(signature_path)
    task_schema = signature["feature_schema_meta"]["feature_schema"]["task_schema"]
    union_feature_names: list[str] = []
    task_feature_names: dict[str, list[str]] = {}
    for task in TASKS:
        names = list(task_schema[task]["feature_names"])
        task_feature_names[task] = names
        for name in names:
            if name not in union_feature_names:
                union_feature_names.append(name)
    name_to_idx = {name: idx for idx, name in enumerate(union_feature_names)}
    task_to_union_indices = {
        task: [int(name_to_idx[name]) for name in task_feature_names[task]]
        for task in TASKS
    }
    return FeatureUnionSchema(
        union_feature_names=union_feature_names,
        task_feature_names=task_feature_names,
        task_to_union_indices=task_to_union_indices,
        source_signature_path=str(signature_path.resolve()),
    )


def _load_task_cache(train_cache_dir: Path, task: str, schema: FeatureUnionSchema) -> TaskCache:
    array_dir = train_cache_dir / f"{task}_arrays"
    npz_path = train_cache_dir / f"{task}.npz"
    if array_dir.exists():
        x = np.load(array_dir / "x.npy", mmap_mode="r")
        y = np.load(array_dir / "y.npy", mmap_mode="r")
        group = np.load(array_dir / "group.npy", mmap_mode="r")
        session_ids = np.load(array_dir / "session_ids.npy", mmap_mode="r")
        row_offsets = np.load(array_dir / "row_offsets.npy", mmap_mode="r")
        candidate_aids = np.load(array_dir / "candidate_aids.npy", mmap_mode="r")
    elif npz_path.exists():
        payload = np.load(npz_path, mmap_mode="r")
        x = payload["x"]
        y = payload["y"]
        group = payload["group"]
        session_ids = payload["session_ids"]
        row_offsets = payload["row_offsets"]
        candidate_aids = payload["candidate_aids"]
    else:
        raise FileNotFoundError(f"Missing task cache for {task}: {train_cache_dir}")
    return TaskCache(
        task=task,
        x=x,
        y=y,
        group=group,
        session_ids=session_ids,
        row_offsets=row_offsets,
        candidate_aids=candidate_aids,
        union_indices=np.asarray(schema.task_to_union_indices[task], dtype=np.int64),
    )


def load_train_caches(train_cache_dir: Path, schema: FeatureUnionSchema) -> dict[str, TaskCache]:
    return {task: _load_task_cache(train_cache_dir, task, schema) for task in TASKS}


def split_groups(
    caches: dict[str, TaskCache],
    valid_ratio: float,
    seed: int,
    train_row_limit: int | None = None,
    valid_row_limit: int | None = None,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    rng = np.random.default_rng(int(seed))
    train_groups: dict[str, np.ndarray] = {}
    valid_groups: dict[str, np.ndarray] = {}
    for task, cache in caches.items():
        group_count = int(cache.group.shape[0])
        indices = np.arange(group_count, dtype=np.int64)
        rng.shuffle(indices)
        valid_count = max(1, int(round(group_count * float(valid_ratio))))
        valid_idx = np.sort(indices[:valid_count])
        train_idx = np.sort(indices[valid_count:])
        if valid_row_limit is not None:
            selected_valid: list[int] = []
            rows = 0
            for group_idx in valid_idx.tolist():
                start = int(cache.row_offsets[group_idx])
                end = int(cache.row_offsets[group_idx + 1])
                selected_valid.append(int(group_idx))
                rows += end - start
                if rows >= int(valid_row_limit):
                    break
            valid_idx = np.asarray(selected_valid, dtype=np.int64)
        if train_row_limit is not None:
            selected: list[int] = []
            rows = 0
            for group_idx in train_idx.tolist():
                start = int(cache.row_offsets[group_idx])
                end = int(cache.row_offsets[group_idx + 1])
                selected.append(int(group_idx))
                rows += end - start
                if rows >= int(train_row_limit):
                    break
            train_idx = np.asarray(selected, dtype=np.int64)
        train_groups[task] = train_idx
        valid_groups[task] = valid_idx
    return train_groups, valid_groups


def _aligned_rows(cache: TaskCache, row_start: int, row_end: int, input_dim: int) -> np.ndarray:
    features = np.zeros((row_end - row_start, input_dim), dtype=np.float32)
    features[:, cache.union_indices] = np.asarray(cache.x[row_start:row_end], dtype=np.float32)
    return features


def compute_feature_normalizer(
    caches: dict[str, TaskCache],
    group_indices: dict[str, np.ndarray],
    input_dim: int,
) -> FeatureNormalizer:
    total_rows = 0
    feature_sum = np.zeros(input_dim, dtype=np.float64)
    feature_sq_sum = np.zeros(input_dim, dtype=np.float64)
    for task in TASKS:
        cache = caches[task]
        for group_idx in group_indices[task].tolist():
            start = int(cache.row_offsets[group_idx])
            end = int(cache.row_offsets[group_idx + 1])
            features = _aligned_rows(cache, start, end, input_dim).astype(np.float64, copy=False)
            total_rows += int(features.shape[0])
            feature_sum += features.sum(axis=0)
            feature_sq_sum += np.square(features).sum(axis=0)
    mean = feature_sum / max(total_rows, 1)
    var = feature_sq_sum / max(total_rows, 1) - np.square(mean)
    std = np.sqrt(np.maximum(var, 1e-6))
    return FeatureNormalizer(mean=mean.astype(np.float32), std=std.astype(np.float32))


class PLETrainDataset(Dataset):
    def __init__(
        self,
        caches: dict[str, TaskCache],
        group_indices: dict[str, np.ndarray],
        input_dim: int,
        normalizer: FeatureNormalizer,
    ) -> None:
        self.caches = caches
        self.input_dim = int(input_dim)
        self.normalizer = normalizer
        self.row_refs: list[tuple[str, int, int]] = []
        for task in TASKS:
            cache = caches[task]
            for group_idx in group_indices[task].tolist():
                start = int(cache.row_offsets[group_idx])
                end = int(cache.row_offsets[group_idx + 1])
                for row_idx in range(start, end):
                    self.row_refs.append((task, int(row_idx), int(group_idx)))

    def __len__(self) -> int:
        return len(self.row_refs)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        task, row_idx, _ = self.row_refs[idx]
        cache = self.caches[task]
        dense = np.zeros(self.input_dim, dtype=np.float32)
        dense[cache.union_indices] = np.asarray(cache.x[row_idx], dtype=np.float32)
        dense = self.normalizer.transform(dense)
        label = float(cache.y[row_idx])
        return {
            "x": torch.from_numpy(dense),
            "task_id": torch.tensor(TASK_TO_ID[task], dtype=torch.long),
            "label": torch.tensor(label, dtype=torch.float32),
        }


def build_eval_sessions_from_train_cache(
    caches: dict[str, TaskCache],
    group_indices: dict[str, np.ndarray],
    input_dim: int,
    normalizer: FeatureNormalizer,
) -> list[dict[str, Any]]:
    sessions: dict[int, dict[str, Any]] = {}
    for task in TASKS:
        cache = caches[task]
        for group_idx in group_indices[task].tolist():
            session_id = int(cache.session_ids[group_idx])
            start = int(cache.row_offsets[group_idx])
            end = int(cache.row_offsets[group_idx + 1])
            features = np.zeros((end - start, input_dim), dtype=np.float32)
            features[:, cache.union_indices] = np.asarray(cache.x[start:end], dtype=np.float32)
            features = normalizer.transform(features)
            labels = [
                int(aid)
                for aid, value in zip(
                    np.asarray(cache.candidate_aids[start:end], dtype=np.int64).tolist(),
                    np.asarray(cache.y[start:end], dtype=np.float32).tolist(),
                )
                if float(value) > 0.5
            ]
            entry = sessions.setdefault(
                session_id,
                {"session_id": session_id, "task_features": {}, "task_candidate_aids": {}, "labels": {}},
            )
            entry["task_features"][task] = features
            entry["task_candidate_aids"][task] = np.asarray(cache.candidate_aids[start:end], dtype=np.int64)
            entry["labels"][task] = labels
    return [sessions[session_id] for session_id in sorted(sessions)]


def load_fixed_eval_sessions(
    eval_cache_dir: Path,
    input_dim: int,
    schema: FeatureUnionSchema,
    normalizer: FeatureNormalizer,
    limit: int | None = None,
) -> list[dict[str, Any]]:
    # 反序列化 EvalSessionCache 需要原包路径可 import。
    package_root = str(Path(__file__).resolve().parents[1])
    if package_root not in sys.path:
        sys.path.insert(0, package_root)

    payload_path = eval_cache_dir / "eval_meta.pkl"
    if not payload_path.exists():
        raise FileNotFoundError(f"Missing eval cache payload: {payload_path}")
    with payload_path.open("rb") as input_file:
        payload = pickle.load(input_file)
    raw_cache = payload["cache"]
    if limit is not None:
        raw_cache = raw_cache[: int(limit)]

    sessions: list[dict[str, Any]] = []
    for item in raw_cache:
        entry = {"session_id": int(item.session_id), "task_features": {}, "task_candidate_aids": {}, "labels": {}}
        for task in TASKS:
            raw_features = np.asarray(item.task_features[task], dtype=np.float32)
            features = np.zeros((raw_features.shape[0], input_dim), dtype=np.float32)
            features[:, np.asarray(schema.task_to_union_indices[task], dtype=np.int64)] = raw_features
            features = normalizer.transform(features)
            entry["task_features"][task] = features
            entry["task_candidate_aids"][task] = np.asarray(item.task_candidate_aids[task], dtype=np.int64)
            entry["labels"][task] = [int(aid) for aid in item.labels[task]]
        sessions.append(entry)
    return sessions
