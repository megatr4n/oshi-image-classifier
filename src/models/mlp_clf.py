"""Model 2: Multi-Layer Perceptron (MLP) Neural Network Image Classifier."""

from __future__ import annotations

import math
import numpy as np

from src.metrics import evaluate_predictions, softmax
from src.optim import AdamW, cosine_lr


class MLPImageClassifier:
    """Two-hidden-layer MLP with ReLU and Dropout on flattened RGB pixels."""

    def __init__(
        self,
        input_dim: int = 28 * 28 * 3,
        h1_dim: int = 128,
        h2_dim: int = 64,
        num_classes: int = 8,
        dropout: float = 0.15,
        seed: int = 42,
    ) -> None:
        self.name = "2. Neural MLP (Повнозв'язна)"
        self.dropout = dropout
        rng = np.random.default_rng(seed)

        self.params: dict[str, np.ndarray] = {
            "W1": rng.normal(0.0, math.sqrt(2.0 / input_dim), size=(input_dim, h1_dim)),
            "b1": np.zeros(h1_dim, dtype=np.float64),
            "W2": rng.normal(0.0, math.sqrt(2.0 / h1_dim), size=(h1_dim, h2_dim)),
            "b2": np.zeros(h2_dim, dtype=np.float64),
            "W3": rng.normal(0.0, math.sqrt(1.0 / h2_dim), size=(h2_dim, num_classes)),
            "b3": np.zeros(num_classes, dtype=np.float64),
        }

    def num_parameters(self) -> int:
        return int(sum(p.size for p in self.params.values()))

    def forward(
        self,
        X: np.ndarray,
        training: bool = False,
        rng: np.random.Generator | None = None,
    ) -> tuple[np.ndarray, dict]:
        x_flat = (X.reshape(X.shape[0], -1) - 0.5) * 2.0

        z1 = x_flat @ self.params["W1"] + self.params["b1"]
        a1 = np.maximum(0.0, z1)
        m1 = None
        if training and self.dropout > 0.0 and rng is not None:
            keep = 1.0 - self.dropout
            m1 = (rng.random(a1.shape) < keep).astype(np.float64) / keep
            a1 = a1 * m1

        z2 = a1 @ self.params["W2"] + self.params["b2"]
        a2 = np.maximum(0.0, z2)
        m2 = None
        if training and self.dropout > 0.0 and rng is not None:
            keep = 1.0 - self.dropout
            m2 = (rng.random(a2.shape) < keep).astype(np.float64) / keep
            a2 = a2 * m2

        logits = a2 @ self.params["W3"] + self.params["b3"]
        cache = {"x_flat": x_flat, "z1": z1, "a1": a1, "m1": m1, "z2": z2, "a2": a2, "m2": m2}
        return logits, cache

    def loss_and_grads(
        self,
        X: np.ndarray,
        y: np.ndarray,
        training: bool = True,
        rng: np.random.Generator | None = None,
    ) -> tuple[float, dict[str, np.ndarray]]:
        B = X.shape[0]
        logits, cache = self.forward(X, training=training, rng=rng)
        probs = softmax(logits, axis=-1)
        p_target = np.clip(probs[np.arange(B), y], 1e-12, 1.0)
        loss = float(-np.mean(np.log(p_target)))

        d_logits = probs.copy()
        d_logits[np.arange(B), y] -= 1.0
        d_logits /= float(B)

        dW3 = cache["a2"].T @ d_logits
        db3 = np.sum(d_logits, axis=0)
        da2 = d_logits @ self.params["W3"].T
        if cache["m2"] is not None:
            da2 = da2 * cache["m2"]
        dz2 = da2 * (cache["z2"] > 0.0)

        dW2 = cache["a1"].T @ dz2
        db2 = np.sum(dz2, axis=0)
        da1 = dz2 @ self.params["W2"].T
        if cache["m1"] is not None:
            da1 = da1 * cache["m1"]
        dz1 = da1 * (cache["z1"] > 0.0)

        dW1 = cache["x_flat"].T @ dz1
        db1 = np.sum(dz1, axis=0)

        grads = {"W1": dW1, "b1": db1, "W2": dW2, "b2": db2, "W3": dW3, "b3": db3}
        return loss, grads

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray,
        y_val: np.ndarray,
        epochs: int = 25,
        batch_size: int = 64,
        lr: float = 2.5e-3,
        weight_decay: float = 5e-3,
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
                loss, grads = self.loss_and_grads(X_train[idx], y_train[idx], training=True, rng=rng)
                loss_sum += loss
                batches += 1
                cur_lr = cosine_lr(step, total_steps, max_lr=lr, min_lr=lr * 0.08, warmup_steps=30)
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
        logits, _ = self.forward(X, training=False)
        return softmax(logits, axis=-1)

    def evaluate(self, X: np.ndarray, y: np.ndarray) -> dict[str, float]:
        return evaluate_predictions(self.predict_probs(X), y)
