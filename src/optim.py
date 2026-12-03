"""Shared AdamW optimizer and cosine LR schedule in NumPy."""

from __future__ import annotations

import math
import numpy as np


class AdamW:
    def __init__(
        self,
        params: dict[str, np.ndarray],
        lr: float = 3e-3,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 1e-3,
    ) -> None:
        self.params = params
        self.lr = lr
        self.beta1, self.beta2 = betas
        self.eps = eps
        self.weight_decay = weight_decay
        self.t = 0
        self.m = {k: np.zeros_like(v) for k, v in params.items()}
        self.v = {k: np.zeros_like(v) for k, v in params.items()}

    def step(
        self,
        grads: dict[str, np.ndarray],
        lr_override: float | None = None,
        clip_norm: float | None = 2.0,
    ) -> None:
        self.t += 1
        lr = self.lr if lr_override is None else lr_override

        if clip_norm is not None and clip_norm > 0:
            total_sq = sum(float(np.sum(g * g)) for g in grads.values())
            total_norm = math.sqrt(total_sq)
            if total_norm > clip_norm:
                scale = clip_norm / (total_norm + 1e-12)
                grads = {k: g * scale for k, g in grads.items()}

        b1, b2 = self.beta1, self.beta2
        bc1 = 1.0 - b1**self.t
        bc2 = 1.0 - b2**self.t

        for name, param in self.params.items():
            g = grads[name]
            if self.weight_decay > 0.0 and param.ndim >= 2:
                param -= lr * self.weight_decay * param
            self.m[name] = b1 * self.m[name] + (1.0 - b1) * g
            self.v[name] = b2 * self.v[name] + (1.0 - b2) * (g * g)
            m_hat = self.m[name] / bc1
            v_hat = self.v[name] / bc2
            param -= lr * m_hat / (np.sqrt(v_hat) + self.eps)


def cosine_lr(step: int, total_steps: int, max_lr: float, min_lr: float, warmup_steps: int = 0) -> float:
    if warmup_steps > 0 and step <= warmup_steps:
        return max_lr * (step / warmup_steps)
    if step >= total_steps:
        return min_lr
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    return min_lr + 0.5 * (max_lr - min_lr) * (1.0 + math.cos(math.pi * progress))
