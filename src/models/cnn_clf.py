"""Model 3: Convolutional Neural Network (CNN) with Conv2D + ReLU + MaxPool2x2 in NumPy."""

from __future__ import annotations

import math
import numpy as np

from src.metrics import evaluate_predictions, softmax
from src.optim import AdamW, cosine_lr


def _conv2d_forward(
    x: np.ndarray, W: np.ndarray, b: np.ndarray
) -> tuple[np.ndarray, tuple[tuple[int, ...], np.ndarray, np.ndarray]]:
    """Valid 2D convolution on NHWC tensor x (B, H, W, C_in) with W (K, K, C_in, C_out)."""
    B, H, W_in, C_in = x.shape
    K, _, _, C_out = W.shape
    H_out = H - K + 1
    W_out = W_in - K + 1

    windows = np.lib.stride_tricks.sliding_window_view(x, (K, K), axis=(1, 2))
    # windows shape: (B, H_out, W_out, C_in, K, K) -> (B*H_out*W_out, K*K*C_in)
    x_col = np.ascontiguousarray(windows.transpose(0, 1, 2, 4, 5, 3)).reshape(
        B * H_out * W_out, K * K * C_in
    )
    W_col = W.reshape(K * K * C_in, C_out)
    out = (x_col @ W_col + b).reshape(B, H_out, W_out, C_out)
    return out, (x.shape, x_col, W)


def _conv2d_backward(
    d_out: np.ndarray, cache: tuple[tuple[int, ...], np.ndarray, np.ndarray]
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    x_shape, x_col, W = cache
    B, H_out, W_out, C_out = d_out.shape
    K, _, C_in, _ = W.shape

    d_out_flat = d_out.reshape(B * H_out * W_out, C_out)
    dW = (x_col.T @ d_out_flat).reshape(W.shape)
    db = np.sum(d_out_flat, axis=0)

    W_col = W.reshape(K * K * C_in, C_out)
    dx_col = (d_out_flat @ W_col.T).reshape(B, H_out, W_out, K, K, C_in)

    dx = np.zeros(x_shape, dtype=np.float64)
    for kh in range(K):
        for kw in range(K):
            dx[:, kh : kh + H_out, kw : kw + W_out, :] += dx_col[:, :, :, kh, kw, :]
    return dx, dW, db


def _maxpool2x2_forward(x: np.ndarray) -> tuple[np.ndarray, tuple[tuple[int, ...], np.ndarray, int, int]]:
    B, H, W_in, C = x.shape
    H_p = H // 2
    W_p = W_in // 2
    H_c = H_p * 2
    W_c = W_p * 2

    x_crop = x[:, :H_c, :W_c, :]
    patches = (
        x_crop.reshape(B, H_p, 2, W_p, 2, C)
        .transpose(0, 1, 3, 5, 2, 4)
        .reshape(B, H_p, W_p, C, 4)
    )
    argmax = np.argmax(patches, axis=-1)
    out = np.max(patches, axis=-1)
    return out, (x.shape, argmax, H_c, W_c)


def _maxpool2x2_backward(
    d_out: np.ndarray, cache: tuple[tuple[int, ...], np.ndarray, int, int]
) -> np.ndarray:
    x_shape, argmax, H_c, W_c = cache
    B, H_p, W_p, C = d_out.shape
    dx_patches = np.zeros((B, H_p, W_p, C, 4), dtype=np.float64)
    np.put_along_axis(dx_patches, argmax[..., None], d_out[..., None], axis=-1)

    dx_crop = (
        dx_patches.reshape(B, H_p, W_p, C, 2, 2)
        .transpose(0, 1, 4, 2, 5, 3)
        .reshape(B, H_c, W_c, C)
    )
    dx = np.zeros(x_shape, dtype=np.float64)
    dx[:, :H_c, :W_c, :] = dx_crop
    return dx


class CNNImageClassifier:
    """2-block Convolutional Neural Network for 28x28 RGB image classification."""

    def __init__(self, num_classes: int = 8, dropout: float = 0.10, seed: int = 42) -> None:
        self.name = "3. CNN (Згорткова мережа)"
        self.num_classes = num_classes
        self.dropout = dropout
        rng = np.random.default_rng(seed)

        # Input: (28, 28, 3) -> Conv1(3x3, 12) -> (26,26,12) -> Pool -> (13,13,12)
        # -> Conv2(3x3, 24) -> (11,11,24) -> Pool -> (5,5,24) = 600 -> Dense(64) -> Dense(8)
        c1_in = 3 * 3 * 3
        c2_in = 3 * 3 * 12
        flat_dim = 5 * 5 * 24

        self.params: dict[str, np.ndarray] = {
            "Wc1": rng.normal(0.0, math.sqrt(2.0 / c1_in), size=(3, 3, 3, 12)),
            "bc1": np.zeros(12, dtype=np.float64),
            "Wc2": rng.normal(0.0, math.sqrt(2.0 / c2_in), size=(3, 3, 12, 24)),
            "bc2": np.zeros(24, dtype=np.float64),
            "W_fc1": rng.normal(0.0, math.sqrt(2.0 / flat_dim), size=(flat_dim, 64)),
            "b_fc1": np.zeros(64, dtype=np.float64),
            "W_fc2": rng.normal(0.0, math.sqrt(1.0 / 64), size=(64, num_classes)),
            "b_fc2": np.zeros(num_classes, dtype=np.float64),
        }

    def num_parameters(self) -> int:
        return int(sum(p.size for p in self.params.values()))

    def forward(
        self,
        X: np.ndarray,
        training: bool = False,
        rng: np.random.Generator | None = None,
    ) -> tuple[np.ndarray, dict]:
        x_norm = (X - 0.5) * 2.0

        c1, c1_cache = _conv2d_forward(x_norm, self.params["Wc1"], self.params["bc1"])
        a1 = np.maximum(0.0, c1)
        p1, p1_cache = _maxpool2x2_forward(a1)

        c2, c2_cache = _conv2d_forward(p1, self.params["Wc2"], self.params["bc2"])
        a2 = np.maximum(0.0, c2)
        p2, p2_cache = _maxpool2x2_forward(a2)

        flat = p2.reshape(X.shape[0], -1)
        fc1_z = flat @ self.params["W_fc1"] + self.params["b_fc1"]
        fc1_a = np.maximum(0.0, fc1_z)

        drop_mask = None
        if training and self.dropout > 0.0 and rng is not None:
            keep = 1.0 - self.dropout
            drop_mask = (rng.random(fc1_a.shape) < keep).astype(np.float64) / keep
            fc1_a = fc1_a * drop_mask

        logits = fc1_a @ self.params["W_fc2"] + self.params["b_fc2"]
        cache = {
            "c1": c1,
            "a1": a1,
            "c1_cache": c1_cache,
            "p1_cache": p1_cache,
            "c2": c2,
            "c2_cache": c2_cache,
            "p2_shape": p2.shape,
            "p2_cache": p2_cache,
            "flat": flat,
            "fc1_z": fc1_z,
            "fc1_a": fc1_a,
            "drop_mask": drop_mask,
        }
        return logits, cache

    def get_conv1_activations(self, x_single: np.ndarray) -> np.ndarray:
        """Return Conv1+ReLU activation maps (26, 26, 12) for a single image (28, 28, 3)."""
        _, cache = self.forward(x_single[None, ...], training=False)
        return cache["a1"][0]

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

        dW_fc2 = cache["fc1_a"].T @ d_logits
        db_fc2 = np.sum(d_logits, axis=0)
        dfc1_a = d_logits @ self.params["W_fc2"].T
        if cache["drop_mask"] is not None:
            dfc1_a = dfc1_a * cache["drop_mask"]
        dfc1_z = dfc1_a * (cache["fc1_z"] > 0.0)

        dW_fc1 = cache["flat"].T @ dfc1_z
        db_fc1 = np.sum(dfc1_z, axis=0)
        dflat = dfc1_z @ self.params["W_fc1"].T
        dp2 = dflat.reshape(cache["p2_shape"])

        da2 = _maxpool2x2_backward(dp2, cache["p2_cache"])
        dc2 = da2 * (cache["c2"] > 0.0)
        dp1, dWc2, dbc2 = _conv2d_backward(dc2, cache["c2_cache"])

        da1 = _maxpool2x2_backward(dp1, cache["p1_cache"])
        dc1 = da1 * (cache["c1"] > 0.0)
        _, dWc1, dbc1 = _conv2d_backward(dc1, cache["c1_cache"])

        grads = {
            "Wc1": dWc1,
            "bc1": dbc1,
            "Wc2": dWc2,
            "bc2": dbc2,
            "W_fc1": dW_fc1,
            "b_fc1": db_fc1,
            "W_fc2": dW_fc2,
            "b_fc2": db_fc2,
        }
        return loss, grads

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray,
        y_val: np.ndarray,
        epochs: int = 18,
        batch_size: int = 64,
        lr: float = 3.5e-3,
        weight_decay: float = 1e-3,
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

            print(
                f"  [CNN] epoch {epoch:>2}/{epochs} | "
                f"train_loss={history['train_loss'][-1]:.4f} | "
                f"val_loss={val_eval['loss']:.4f} | val_acc={val_eval['accuracy']*100:.2f}%",
                flush=True,
            )

        for k, v in best_params.items():
            self.params[k] = v
        return history

    def predict_probs(self, X: np.ndarray, batch_size: int = 128) -> np.ndarray:
        probs_list = []
        for start in range(0, X.shape[0], batch_size):
            logits, _ = self.forward(X[start : start + batch_size], training=False)
            probs_list.append(softmax(logits, axis=-1))
        return np.vstack(probs_list)

    def evaluate(self, X: np.ndarray, y: np.ndarray) -> dict[str, float]:
        return evaluate_predictions(self.predict_probs(X), y)
