from __future__ import annotations

import pickle
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset, IterableDataset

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
            "task_feature_dims": {task: len(names) for task, names in self.task_feature_names.items()},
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


@dataclass(slots=True)
class TaskFeatureNormalizers:
    by_task: dict[str, FeatureNormalizer]

    def transform(self, task: str, features: np.ndarray) -> np.ndarray:
        return self.by_task[task].transform(features)

    def to_json_dict(self) -> dict[str, Any]:
        return {
            "mode": "taskwise",
            "tasks": {
                task: {
                    "input_dim": int(self.by_task[task].mean.shape[0]),
                    **self.by_task[task].to_json_dict(),
                }
                for task in TASKS
            },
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


def _group_row_count(cache: TaskCache, group_idx: int) -> int:
    start = int(cache.row_offsets[int(group_idx)])
    end = int(cache.row_offsets[int(group_idx) + 1])
    return max(end - start, 0)


def count_group_rows(caches: dict[str, TaskCache], group_indices: dict[str, np.ndarray]) -> int:
    total = 0
    for task in TASKS:
        cache = caches[task]
        groups = np.asarray(group_indices[task], dtype=np.int64)
        if groups.size == 0:
            continue
        starts = np.asarray(cache.row_offsets[groups], dtype=np.int64)
        ends = np.asarray(cache.row_offsets[groups + 1], dtype=np.int64)
        total += int(np.sum(ends - starts))
    return total


def count_group_rows_multi(cache_bundles: list[dict[str, TaskCache]], group_bundles: list[dict[str, np.ndarray]]) -> int:
    return sum(count_group_rows(caches, groups) for caches, groups in zip(cache_bundles, group_bundles))


def _iter_group_row_index_chunks(cache: TaskCache, groups: np.ndarray, row_chunk_size: int):
    row_chunk_size = max(int(row_chunk_size), 1)
    current: list[int] = []
    current_rows = 0
    for group_idx in np.asarray(groups, dtype=np.int64).tolist():
        row_count = _group_row_count(cache, int(group_idx))
        if current and current_rows + row_count > row_chunk_size:
            yield np.asarray(current, dtype=np.int64)
            current = []
            current_rows = 0
        current.append(int(group_idx))
        current_rows += row_count
    if current:
        yield np.asarray(current, dtype=np.int64)


def _row_indices_for_groups(cache: TaskCache, groups: np.ndarray) -> np.ndarray:
    row_count = 0
    for group_idx in np.asarray(groups, dtype=np.int64).tolist():
        row_count += _group_row_count(cache, int(group_idx))
    row_indices = np.empty(row_count, dtype=np.int64)
    cursor = 0
    for group_idx in np.asarray(groups, dtype=np.int64).tolist():
        start = int(cache.row_offsets[int(group_idx)])
        end = int(cache.row_offsets[int(group_idx) + 1])
        length = end - start
        if length <= 0:
            continue
        row_indices[cursor : cursor + length] = np.arange(start, end, dtype=np.int64)
        cursor += length
    return row_indices[:cursor]


def compute_feature_normalizer(
    caches: dict[str, TaskCache],
    group_indices: dict[str, np.ndarray],
    input_dim: int,
    row_chunk_size: int = 65536,
) -> FeatureNormalizer:
    total_rows = 0
    feature_sum = np.zeros(input_dim, dtype=np.float64)
    feature_sq_sum = np.zeros(input_dim, dtype=np.float64)
    for task in TASKS:
        cache = caches[task]
        for group_chunk in _iter_group_row_index_chunks(cache, group_indices[task], row_chunk_size=row_chunk_size):
            row_indices = _row_indices_for_groups(cache, group_chunk)
            if row_indices.size == 0:
                continue
            # 这里只对当前 task 的原始特征求和，其他 task 缺失的 union 特征天然按 0 计入。
            features = np.asarray(cache.x[row_indices], dtype=np.float64)
            total_rows += int(features.shape[0])
            feature_sum[cache.union_indices] += features.sum(axis=0)
            feature_sq_sum[cache.union_indices] += np.square(features).sum(axis=0)
    mean = feature_sum / max(total_rows, 1)
    var = feature_sq_sum / max(total_rows, 1) - np.square(mean)
    std = np.sqrt(np.maximum(var, 1e-6))
    return FeatureNormalizer(mean=mean.astype(np.float32), std=std.astype(np.float32))


def compute_feature_normalizer_multi(
    cache_bundles: list[dict[str, TaskCache]],
    group_bundles: list[dict[str, np.ndarray]],
    input_dim: int,
    row_chunk_size: int = 65536,
) -> FeatureNormalizer:
    total_rows = 0
    feature_sum = np.zeros(input_dim, dtype=np.float64)
    feature_sq_sum = np.zeros(input_dim, dtype=np.float64)
    for caches, group_indices in zip(cache_bundles, group_bundles):
        for task in TASKS:
            cache = caches[task]
            for group_chunk in _iter_group_row_index_chunks(cache, group_indices[task], row_chunk_size=row_chunk_size):
                row_indices = _row_indices_for_groups(cache, group_chunk)
                if row_indices.size == 0:
                    continue
                # 多 cache 场景下仍按 union schema 对齐，缺失特征在 dense union 里自然为 0。
                features = np.asarray(cache.x[row_indices], dtype=np.float64)
                total_rows += int(features.shape[0])
                feature_sum[cache.union_indices] += features.sum(axis=0)
                feature_sq_sum[cache.union_indices] += np.square(features).sum(axis=0)
    mean = feature_sum / max(total_rows, 1)
    var = feature_sq_sum / max(total_rows, 1) - np.square(mean)
    std = np.sqrt(np.maximum(var, 1e-6))
    return FeatureNormalizer(mean=mean.astype(np.float32), std=std.astype(np.float32))


def compute_task_feature_normalizers_multi(
    cache_bundles: list[dict[str, TaskCache]],
    group_bundles: list[dict[str, np.ndarray]],
    row_chunk_size: int = 65536,
) -> TaskFeatureNormalizers:
    normalizers: dict[str, FeatureNormalizer] = {}
    for task in TASKS:
        input_dim = int(cache_bundles[0][task].x.shape[1])
        total_rows = 0
        feature_sum = np.zeros(input_dim, dtype=np.float64)
        feature_sq_sum = np.zeros(input_dim, dtype=np.float64)
        for caches, group_indices in zip(cache_bundles, group_bundles):
            cache = caches[task]
            if int(cache.x.shape[1]) != input_dim:
                raise ValueError(
                    f"Task {task} feature dim mismatch across caches: "
                    f"expected {input_dim}, got {int(cache.x.shape[1])}"
                )
            for group_chunk in _iter_group_row_index_chunks(cache, group_indices[task], row_chunk_size=row_chunk_size):
                row_indices = _row_indices_for_groups(cache, group_chunk)
                if row_indices.size == 0:
                    continue
                # taskwise 模式只统计当前任务自己的 raw features，不把其他任务缺失列按 0 混入均值。
                features = np.asarray(cache.x[row_indices], dtype=np.float64)
                total_rows += int(features.shape[0])
                feature_sum += features.sum(axis=0)
                feature_sq_sum += np.square(features).sum(axis=0)
        mean = feature_sum / max(total_rows, 1)
        var = feature_sq_sum / max(total_rows, 1) - np.square(mean)
        std = np.sqrt(np.maximum(var, 1e-6))
        normalizers[task] = FeatureNormalizer(mean=mean.astype(np.float32), std=std.astype(np.float32))
    return TaskFeatureNormalizers(by_task=normalizers)


class PLETrainDataset(Dataset):
    def __init__(
        self,
        caches: dict[str, TaskCache],
        group_indices: dict[str, np.ndarray],
        input_dim: int,
        normalizer: FeatureNormalizer | TaskFeatureNormalizers,
        feature_input_mode: str = "union",
    ) -> None:
        self.caches = caches
        self.input_dim = int(input_dim)
        self.normalizer = normalizer
        self.feature_input_mode = str(feature_input_mode)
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
        task, row_idx, group_idx = self.row_refs[idx]
        cache = self.caches[task]
        if self.feature_input_mode == "taskwise":
            dense = np.asarray(cache.x[row_idx], dtype=np.float32)
            dense = self.normalizer.transform(task, dense)  # type: ignore[union-attr]
        else:
            dense = np.zeros(self.input_dim, dtype=np.float32)
            dense[cache.union_indices] = np.asarray(cache.x[row_idx], dtype=np.float32)
            dense = self.normalizer.transform(dense)  # type: ignore[union-attr]
        label = float(cache.y[row_idx])
        return {
            "x": torch.from_numpy(dense),
            "task_id": torch.tensor(TASK_TO_ID[task], dtype=torch.long),
            "group_id": torch.tensor(int(group_idx), dtype=torch.long),
            "label": torch.tensor(label, dtype=torch.float32),
        }


class PLEChunkedTrainDataset(IterableDataset):
    def __init__(
        self,
        caches: dict[str, TaskCache],
        group_indices: dict[str, np.ndarray],
        input_dim: int,
        normalizer: FeatureNormalizer | TaskFeatureNormalizers,
        batch_size: int,
        seed: int,
        feature_input_mode: str = "union",
        shuffle: bool = True,
        preserve_group_batches: bool = False,
    ) -> None:
        self.caches = caches
        self.group_indices = {task: np.asarray(group_indices[task], dtype=np.int64) for task in TASKS}
        self.input_dim = int(input_dim)
        self.normalizer = normalizer
        self.batch_size = max(int(batch_size), 1)
        self.seed = int(seed)
        self.feature_input_mode = str(feature_input_mode)
        self.shuffle = bool(shuffle)
        self.preserve_group_batches = bool(preserve_group_batches)
        self.epoch = 0
        self.total_rows = count_group_rows(caches, self.group_indices)

    def __len__(self) -> int:
        return int(self.total_rows)

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def _task_order(self, rng: np.random.Generator) -> list[str]:
        tasks = list(TASKS)
        if self.shuffle:
            rng.shuffle(tasks)
        return tasks

    def _build_batch(self, task: str, row_indices: np.ndarray) -> dict[str, torch.Tensor]:
        cache = self.caches[task]
        row_indices = np.asarray(row_indices, dtype=np.int64)
        if self.feature_input_mode == "taskwise":
            features = np.asarray(cache.x[row_indices], dtype=np.float32)
            features = self.normalizer.transform(task, features)  # type: ignore[union-attr]
        else:
            features = np.zeros((row_indices.shape[0], self.input_dim), dtype=np.float32)
            features[:, cache.union_indices] = np.asarray(cache.x[row_indices], dtype=np.float32)
            features = self.normalizer.transform(features)  # type: ignore[union-attr]
        labels = np.asarray(cache.y[row_indices], dtype=np.float32)
        task_ids = np.full(row_indices.shape[0], TASK_TO_ID[task], dtype=np.int64)
        group_ids = np.searchsorted(np.asarray(cache.row_offsets), row_indices, side="right").astype(np.int64) - 1
        return {
            "x": torch.from_numpy(features),
            "task_id": torch.from_numpy(task_ids),
            "group_id": torch.from_numpy(group_ids),
            "label": torch.from_numpy(labels),
        }

    def __iter__(self):
        rng = np.random.default_rng(self.seed + self.epoch)
        for task in self._task_order(rng):
            cache = self.caches[task]
            groups = np.array(self.group_indices[task], copy=True)
            if self.shuffle:
                rng.shuffle(groups)
            for group_chunk in _iter_group_row_index_chunks(cache, groups, row_chunk_size=self.batch_size * 32):
                row_indices = _row_indices_for_groups(cache, group_chunk)
                if row_indices.size == 0:
                    continue
                if self.shuffle and not self.preserve_group_batches:
                    rng.shuffle(row_indices)
                for start in range(0, row_indices.shape[0], self.batch_size):
                    batch_indices = row_indices[start : start + self.batch_size]
                    if batch_indices.size > 0:
                        yield self._build_batch(task, batch_indices)


class PLEMultiChunkedTrainDataset(IterableDataset):
    def __init__(
        self,
        cache_bundles: list[dict[str, TaskCache]],
        group_bundles: list[dict[str, np.ndarray]],
        input_dim: int,
        normalizer: FeatureNormalizer | TaskFeatureNormalizers,
        batch_size: int,
        seed: int,
        feature_input_mode: str = "union",
        shuffle: bool = True,
        preserve_group_batches: bool = False,
    ) -> None:
        self.cache_bundles = cache_bundles
        self.group_bundles = [
            {task: np.asarray(groups[task], dtype=np.int64) for task in TASKS}
            for groups in group_bundles
        ]
        self.input_dim = int(input_dim)
        self.normalizer = normalizer
        self.batch_size = max(int(batch_size), 1)
        self.seed = int(seed)
        self.feature_input_mode = str(feature_input_mode)
        self.shuffle = bool(shuffle)
        self.preserve_group_batches = bool(preserve_group_batches)
        self.epoch = 0
        self.total_rows = count_group_rows_multi(self.cache_bundles, self.group_bundles)

    def __len__(self) -> int:
        return int(self.total_rows)

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def _build_batch(self, cache: TaskCache, task: str, row_indices: np.ndarray) -> dict[str, torch.Tensor]:
        row_indices = np.asarray(row_indices, dtype=np.int64)
        if self.feature_input_mode == "taskwise":
            features = np.asarray(cache.x[row_indices], dtype=np.float32)
            features = self.normalizer.transform(task, features)  # type: ignore[union-attr]
        else:
            features = np.zeros((row_indices.shape[0], self.input_dim), dtype=np.float32)
            features[:, cache.union_indices] = np.asarray(cache.x[row_indices], dtype=np.float32)
            features = self.normalizer.transform(features)  # type: ignore[union-attr]
        labels = np.asarray(cache.y[row_indices], dtype=np.float32)
        task_ids = np.full(row_indices.shape[0], TASK_TO_ID[task], dtype=np.int64)
        group_ids = np.searchsorted(np.asarray(cache.row_offsets), row_indices, side="right").astype(np.int64) - 1
        return {
            "x": torch.from_numpy(features),
            "task_id": torch.from_numpy(task_ids),
            "group_id": torch.from_numpy(group_ids),
            "label": torch.from_numpy(labels),
        }

    def __iter__(self):
        rng = np.random.default_rng(self.seed + self.epoch)
        bundle_indices = np.arange(len(self.cache_bundles), dtype=np.int64)
        if self.shuffle:
            rng.shuffle(bundle_indices)
        for bundle_idx in bundle_indices.tolist():
            caches = self.cache_bundles[int(bundle_idx)]
            group_indices = self.group_bundles[int(bundle_idx)]
            tasks = list(TASKS)
            if self.shuffle:
                rng.shuffle(tasks)
            for task in tasks:
                cache = caches[task]
                groups = np.array(group_indices[task], copy=True)
                if self.shuffle:
                    rng.shuffle(groups)
                for group_chunk in _iter_group_row_index_chunks(cache, groups, row_chunk_size=self.batch_size * 32):
                    row_indices = _row_indices_for_groups(cache, group_chunk)
                    if row_indices.size == 0:
                        continue
                    if self.shuffle and not self.preserve_group_batches:
                        rng.shuffle(row_indices)
                    for start in range(0, row_indices.shape[0], self.batch_size):
                        batch_indices = row_indices[start : start + self.batch_size]
                        if batch_indices.size > 0:
                            yield self._build_batch(cache, task, batch_indices)


def build_eval_sessions_from_train_cache(
    caches: dict[str, TaskCache],
    group_indices: dict[str, np.ndarray],
    input_dim: int,
    normalizer: FeatureNormalizer | TaskFeatureNormalizers,
    feature_input_mode: str = "union",
) -> list[dict[str, Any]]:
    sessions: dict[int, dict[str, Any]] = {}
    for task in TASKS:
        cache = caches[task]
        for group_idx in group_indices[task].tolist():
            session_id = int(cache.session_ids[group_idx])
            start = int(cache.row_offsets[group_idx])
            end = int(cache.row_offsets[group_idx + 1])
            if feature_input_mode == "taskwise":
                features = np.asarray(cache.x[start:end], dtype=np.float32)
                features = normalizer.transform(task, features)  # type: ignore[union-attr]
            else:
                features = np.zeros((end - start, input_dim), dtype=np.float32)
                features[:, cache.union_indices] = np.asarray(cache.x[start:end], dtype=np.float32)
                features = normalizer.transform(features)  # type: ignore[union-attr]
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
    normalizer: FeatureNormalizer | TaskFeatureNormalizers,
    feature_input_mode: str = "union",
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
            if feature_input_mode == "taskwise":
                features = normalizer.transform(task, raw_features)  # type: ignore[union-attr]
            else:
                features = np.zeros((raw_features.shape[0], input_dim), dtype=np.float32)
                features[:, np.asarray(schema.task_to_union_indices[task], dtype=np.int64)] = raw_features
                features = normalizer.transform(features)  # type: ignore[union-attr]
            entry["task_features"][task] = features
            entry["task_candidate_aids"][task] = np.asarray(item.task_candidate_aids[task], dtype=np.int64)
            entry["labels"][task] = [int(aid) for aid in item.labels[task]]
        sessions.append(entry)
    return sessions
