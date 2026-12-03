"""Finite-difference gradient verification for Linear, MLP, and CNN image classifiers."""

from __future__ import annotations

import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.models.linear_clf import LinearImageClassifier
from src.models.mlp_clf import MLPImageClassifier
from src.models.cnn_clf import CNNImageClassifier


def check_gradients(model, X: np.ndarray, y: np.ndarray, tol: float = 1e-5, **kwargs) -> None:
    rng = np.random.default_rng(7)
    _, grads = model.loss_and_grads(X, y, **kwargs)
    eps = 1e-6

    for name, param in model.params.items():
        grad = grads[name]
        assert grad.shape == param.shape, f"Shape mismatch for {name}"
        flat_p = param.reshape(-1)
        flat_g = grad.reshape(-1)
        indices = rng.choice(flat_p.size, size=min(8, flat_p.size), replace=False)
        for idx in indices:
            orig = flat_p[idx]
            flat_p[idx] = orig + eps
            lp, _ = model.loss_and_grads(X, y, **kwargs)
            flat_p[idx] = orig - eps
            lm, _ = model.loss_and_grads(X, y, **kwargs)
            flat_p[idx] = orig

            num_g = (lp - lm) / (2.0 * eps)
            ana_g = flat_g[idx]
            rel_err = abs(num_g - ana_g) / max(1.0, abs(num_g), abs(ana_g))
            assert rel_err < tol, (
                f"Grad check failed for {model.name} {name}[{idx}]: "
                f"num={num_g:.6e}, ana={ana_g:.6e}, rel_err={rel_err:.2e}"
            )


def main() -> None:
    rng = np.random.default_rng(11)
    X = rng.uniform(0.0, 1.0, size=(3, 28, 28, 3))
    y = np.array([0, 3, 7], dtype=np.int64)

    m1 = LinearImageClassifier(num_classes=8, seed=1)
    check_gradients(m1, X, y)
    print("PASS: Linear Softmax analytical gradients verified.")

    m2 = MLPImageClassifier(num_classes=8, dropout=0.0, seed=1)
    check_gradients(m2, X, y, training=False)
    print("PASS: MLP analytical gradients verified.")

    m3 = CNNImageClassifier(num_classes=8, dropout=0.0, seed=1)
    check_gradients(m3, X, y, training=False)
    print("PASS: CNN (Conv2D + MaxPool2x2 + Dense) analytical gradients verified.")


if __name__ == "__main__":
    main()
