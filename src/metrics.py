"""Shared numerical functions and classification evaluation metrics."""

from __future__ import annotations

import numpy as np


def softmax(logits: np.ndarray, axis: int = -1) -> np.ndarray:
    shifted = logits - np.max(logits, axis=axis, keepdims=True)
    exp_vals = np.exp(shifted)
    return exp_vals / np.sum(exp_vals, axis=axis, keepdims=True)


def cross_entropy_loss(probs: np.ndarray, targets: np.ndarray, eps: float = 1e-12) -> float:
    n = targets.shape[0]
    p_target = np.clip(probs[np.arange(n), targets], eps, 1.0)
    return float(-np.mean(np.log(p_target)))


def evaluate_predictions(probs: np.ndarray, targets: np.ndarray) -> dict[str, float]:
    loss = cross_entropy_loss(probs, targets)
    preds = np.argmax(probs, axis=-1)
    acc = float(np.mean(preds == targets))
    top2_idx = np.argpartition(probs, -2, axis=-1)[:, -2:]
    top2_acc = float(np.mean(np.any(top2_idx == targets[:, None], axis=-1)))
    return {
        "loss": loss,
        "accuracy": acc,
        "top2_acc": top2_acc,
    }


def confusion_matrix(preds: np.ndarray, targets: np.ndarray, num_classes: int) -> np.ndarray:
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    np.add.at(cm, (targets, preds), 1)
    return cm
