from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import log_loss, roc_auc_score

from .constants import TASKS, TASK_TO_ID, TASK_WEIGHTS


def evaluate_weighted_recall_at_k(
    predictions: dict[int, dict[str, list[int]]],
    labels_by_session: dict[int, dict[str, list[int]]],
    topk: int = 20,
) -> dict[str, Any]:
    numerators = {task: 0.0 for task in TASKS}
    denominators = {task: 0.0 for task in TASKS}
    for session_id, labels in labels_by_session.items():
        session_predictions = predictions.get(int(session_id), {})
        for task in TASKS:
            ground_truth = labels.get(task, [])
            if not ground_truth:
                continue
            predicted = session_predictions.get(task, [])[:topk]
            hits = len(set(int(aid) for aid in ground_truth).intersection(int(aid) for aid in predicted))
            numerators[task] += float(hits)
            denominators[task] += float(min(len(ground_truth), topk))
    per_task = {
        task: numerators[task] / denominators[task] if denominators[task] > 0 else 0.0
        for task in TASKS
    }
    return {
        "topk": int(topk),
        "clicks_recall": per_task["clicks"],
        "carts_recall": per_task["carts"],
        "orders_recall": per_task["orders"],
        "weighted_recall": sum(TASK_WEIGHTS[task] * per_task[task] for task in TASKS),
        "denominators": denominators,
        "numerators": numerators,
    }


def classification_metrics(scores_by_task: dict[str, list[float]], labels_by_task: dict[str, list[float]]) -> dict[str, float | None]:
    result: dict[str, float | None] = {}
    for task in TASKS:
        y_true = np.asarray(labels_by_task.get(task, []), dtype=np.float32)
        y_score = np.asarray(scores_by_task.get(task, []), dtype=np.float32)
        if y_true.size == 0:
            result[f"{task}_auc"] = None
            result[f"{task}_logloss"] = None
            continue
        if len(np.unique(y_true)) < 2:
            result[f"{task}_auc"] = None
        else:
            result[f"{task}_auc"] = float(roc_auc_score(y_true, y_score))
        clipped = np.clip(y_score, 1e-7, 1.0 - 1e-7)
        result[f"{task}_logloss"] = float(log_loss(y_true, clipped, labels=[0.0, 1.0]))
    return result


def model_task_scores(model, batch: torch.Tensor, task: str) -> torch.Tensor:
    task_idx = TASK_TO_ID[task]
    task_ids = torch.full((batch.shape[0],), task_idx, dtype=torch.long, device=batch.device)
    outputs = model(batch, task_ids=task_ids)
    if isinstance(outputs, dict):
        return outputs["final_probs"][:, task_idx]
    return torch.sigmoid(outputs[:, task_idx])


@torch.no_grad()
def evaluate_sessions(
    model,
    sessions: list[dict[str, Any]],
    device: torch.device,
    topk: int = 20,
    batch_rows: int = 65536,
) -> dict[str, Any]:
    model.eval()
    predictions: dict[int, dict[str, list[int]]] = {}
    labels_by_session: dict[int, dict[str, list[int]]] = {}
    scores_by_task: dict[str, list[float]] = {task: [] for task in TASKS}
    labels_flat_by_task: dict[str, list[float]] = {task: [] for task in TASKS}
    empty_candidate_sessions = {task: 0 for task in TASKS}

    for session in sessions:
        session_id = int(session["session_id"])
        predictions[session_id] = {}
        labels_by_session[session_id] = {}
        for task in TASKS:
            features = np.asarray(session["task_features"].get(task, np.empty((0, 0))), dtype=np.float32)
            candidate_aids = np.asarray(session["task_candidate_aids"].get(task, []), dtype=np.int64)
            labels = [int(aid) for aid in session["labels"].get(task, [])]
            labels_by_session[session_id][task] = labels
            if features.shape[0] == 0:
                predictions[session_id][task] = []
                empty_candidate_sessions[task] += 1
                continue

            scores: list[np.ndarray] = []
            for start in range(0, features.shape[0], int(batch_rows)):
                batch = torch.from_numpy(features[start : start + int(batch_rows)]).to(device=device, dtype=torch.float32)
                scores.append(model_task_scores(model, batch, task).detach().cpu().numpy())
            task_scores = np.concatenate(scores, axis=0)
            order = np.argsort(-task_scores)
            predictions[session_id][task] = [int(aid) for aid in candidate_aids[order].tolist()]

            label_set = set(labels)
            labels_flat = [1.0 if int(aid) in label_set else 0.0 for aid in candidate_aids.tolist()]
            scores_by_task[task].extend(float(value) for value in task_scores.tolist())
            labels_flat_by_task[task].extend(labels_flat)

    recall = evaluate_weighted_recall_at_k(predictions, labels_by_session, topk=topk)
    cls = classification_metrics(scores_by_task, labels_flat_by_task)
    return {
        **recall,
        **cls,
        "empty_candidate_sessions": empty_candidate_sessions,
        "session_count": len(sessions),
        "predictions": predictions,
        "labels_by_session": labels_by_session,
    }


def masked_bce_loss(logits: torch.Tensor, task_ids: torch.Tensor, labels: torch.Tensor, task_weights: torch.Tensor) -> torch.Tensor:
    row_idx = torch.arange(logits.shape[0], device=logits.device)
    selected_logits = logits[row_idx, task_ids]
    losses = F.binary_cross_entropy_with_logits(selected_logits, labels, reduction="none")
    weights = task_weights[task_ids]
    return torch.mean(losses * weights)


def _masked_probability_bce(probs: torch.Tensor, task_ids: torch.Tensor, labels: torch.Tensor, task_weights: torch.Tensor) -> torch.Tensor:
    row_idx = torch.arange(probs.shape[0], device=probs.device)
    selected_probs = torch.clamp(probs[row_idx, task_ids], 1e-7, 1.0 - 1e-7)
    losses = F.binary_cross_entropy(selected_probs, labels, reduction="none")
    weights = task_weights[task_ids]
    return torch.mean(losses * weights)


def masked_esm2_loss(
    outputs: dict[str, Any],
    task_ids: torch.Tensor,
    labels: torch.Tensor,
    task_weights: torch.Tensor,
    lambda_direct: float = 0.1,
    lambda_path: float = 0.2,
) -> torch.Tensor:
    # 主损失使用最终融合概率；辅助损失分别约束 direct head 和 path head，降低依赖链路塌缩风险。
    main_loss = _masked_probability_bce(outputs["final_probs"], task_ids, labels, task_weights)
    direct_loss = _masked_probability_bce(outputs["direct_probs"], task_ids, labels, task_weights)
    path_loss = _masked_probability_bce(outputs["path_probs"], task_ids, labels, task_weights)
    return main_loss + float(lambda_direct) * direct_loss + float(lambda_path) * path_loss


def pairwise_rank_loss(
    probs: torch.Tensor,
    task_ids: torch.Tensor,
    labels: torch.Tensor,
    task_weights: torch.Tensor,
    group_ids: torch.Tensor,
    max_pairs_per_group: int = 64,
) -> torch.Tensor:
    row_idx = torch.arange(probs.shape[0], device=probs.device)
    scores = torch.clamp(probs[row_idx, task_ids], 1e-7, 1.0 - 1e-7)
    logits = torch.logit(scores)
    losses: list[torch.Tensor] = []
    max_pairs = max(int(max_pairs_per_group), 1)
    for group_id in torch.unique(group_ids.detach()):
        group_mask = group_ids == group_id
        pos_idx = torch.nonzero(group_mask & (labels > 0.5), as_tuple=False).flatten()
        neg_idx = torch.nonzero(group_mask & (labels <= 0.5), as_tuple=False).flatten()
        if pos_idx.numel() == 0 or neg_idx.numel() == 0:
            continue
        if pos_idx.numel() * neg_idx.numel() > max_pairs:
            pos_idx = pos_idx[: min(pos_idx.numel(), max_pairs)]
            neg_keep = max(1, max_pairs // max(int(pos_idx.numel()), 1))
            neg_idx = neg_idx[: min(neg_idx.numel(), neg_keep)]
        diffs = logits[pos_idx].unsqueeze(1) - logits[neg_idx].unsqueeze(0)
        task_weight = task_weights[task_ids[pos_idx[0]]]
        losses.append(F.softplus(-diffs).mean() * task_weight)
    if not losses:
        return probs.sum() * 0.0
    return torch.stack(losses).mean()


def save_prediction_csv(path: Path, predictions: dict[int, dict[str, list[int]]], labels_by_session: dict[int, dict[str, list[int]]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as output_file:
        writer = csv.writer(output_file)
        writer.writerow([
            "session",
            "task",
            "ground_truth",
            "top5_prediction",
            "top20_prediction",
            "top100_prediction",
            "top5_hit",
            "top20_hit",
            "top100_hit",
        ])
        for session_id in sorted(labels_by_session):
            for task in TASKS:
                ground_truth = labels_by_session[session_id].get(task, [])
                predicted = predictions.get(session_id, {}).get(task, [])
                gt_set = set(int(aid) for aid in ground_truth)
                top5 = predicted[:5]
                top20 = predicted[:20]
                top100 = predicted[:100]
                writer.writerow([
                    int(session_id),
                    task,
                    " ".join(str(aid) for aid in ground_truth),
                    " ".join(str(aid) for aid in top5),
                    " ".join(str(aid) for aid in top20),
                    " ".join(str(aid) for aid in top100),
                    int(bool(gt_set.intersection(top5))),
                    int(bool(gt_set.intersection(top20))),
                    int(bool(gt_set.intersection(top100))),
                ])
