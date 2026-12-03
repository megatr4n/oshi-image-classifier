"""Model 1: Linear Softmax Classifier (Logistic Regression) on raw pixels."""

from __future__ import annotations

import numpy as np

from src.metrics import evaluate_predictions, softmax
from src.optim import AdamW, cosine_lr


class LinearImageClassifier:
    """Single-layer linear classifier on flattened RGB pixels."""

    def __init__(self, input_dim: int = 28 * 28 * 3, num_classes: int = 8, seed: int = 42) -> None:
        self.name = "1. Linear Softmax (Базова)"
        self.input_dim = input_dim
        self.num_classes = num_classes
        rng = np.random.default_rng(seed)
        self.params: dict[str, np.ndarray] = {
            "W": rng.normal(0.0, 0.01, size=(input_dim, num_classes)),
            "b": np.zeros(num_classes, dtype=np.float64),
        }

    def num_parameters(self) -> int:
        return int(sum(p.size for p in self.params.values()))

    def forward(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        x_flat = (X.reshape(X.shape[0], -1) - 0.5) * 2.0
        logits = x_flat @ self.params["W"] + self.params["b"]
        return logits, x_flat

    def loss_and_grads(self, X: np.ndarray, y: np.ndarray) -> tuple[float, dict[str, np.ndarray]]:
        B = X.shape[0]
        logits, x_flat = self.forward(X)
        probs = softmax(logits, axis=-1)
        p_target = np.clip(probs[np.arange(B), y], 1e-12, 1.0)
        loss = float(-np.mean(np.log(p_target)))

        d_logits = probs.copy()
        d_logits[np.arange(B), y] -= 1.0
        d_logits /= float(B)

        grads = {
            "W": x_flat.T @ d_logits,
            "b": np.sum(d_logits, axis=0),
        }
        return loss, grads

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray,
        y_val: np.ndarray,
        epochs: int = 25,
        batch_size: int = 64,
        lr: float = 4e-3,
        weight_decay: float = 2e-2,
        seed: int = 42,
    ) -> dict[str, list[float]]:
        rng = np.random.default_rng(seed)
        n = X_train.shape[0]
        steps_per_epoch = max(1, (n + batch_size - 1) // batch_size)
        total_steps = epochs * steps_per_epoch

        opt = AdamW(self.params, lr=lr, weight_decay=weight_decay)
        history: dict[str, list[float]] = {
            "epochs": [],
            "train_loss": [],
            "val_loss": [],
            "val_acc": [],
        }

        best_val_acc = -1.0
        best_params = {k: v.copy() for k, v in self.params.items()}
        step = 0

        for epoch in range(1, epochs + 1):
            perm = rng.permutation(n)
            loss_sum = 0.0
            batches = 0
            for start in range(0, n, batch_size):
                idx = perm[start : start + batch_size]
                step += 1
                loss, grads = self.loss_and_grads(X_train[idx], y_train[idx])
                loss_sum += loss
                batches += 1
                cur_lr = cosine_lr(step, total_steps, max_lr=lr, min_lr=lr * 0.1)
                opt.step(grads, lr_override=cur_lr)

            val_eval = self.evaluate(X_val, y_val)
            history["epochs"].append(epoch)
            history["train_loss"].append(loss_sum / batches)
            history["val_loss"].append(val_eval["loss"])
            history["val_acc"].append(val_eval["accuracy"])

            if val_eval["accuracy"] > best_val_acc:
                best_val_acc = val_eval["accuracy"]
                best_params = {k: v.copy() for k, v in self.params.items()}

        for k, v in best_params.items():
            self.params[k] = v
        return history

    def predict_probs(self, X: np.ndarray) -> np.ndarray:
        logits, _ = self.forward(X)
        return softmax(logits, axis=-1)

    def evaluate(self, X: np.ndarray, y: np.ndarray) -> dict[str, float]:
        return evaluate_predictions(self.predict_probs(X), y)
