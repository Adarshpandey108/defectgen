"""Real-vs-synthetic classifier test: can a small classifier tell the two apart?

Balanced sets (held-out real crops vs the same number of random synthetic crops), L2
logistic regression on Inception features, leave-one-out accuracy, repeated over several random
synthetic subsets. ~50% = indistinguishable; ~100% = obviously fake. Plain numpy (tested).
"""

from __future__ import annotations

import numpy as np


def standardize(train: np.ndarray, test: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mu, sd = train.mean(axis=0), train.std(axis=0) + 1e-6
    return (train - mu) / sd, (test - mu) / sd


def fit_logreg(
    x: np.ndarray, y: np.ndarray, l2: float = 1.0, steps: int = 300, lr: float = 0.1
) -> tuple[np.ndarray, float]:
    """Plain gradient-descent logistic regression (y in {0, 1})."""
    w, b = np.zeros(x.shape[1]), 0.0
    n = len(y)
    for _ in range(steps):
        p = 1 / (1 + np.exp(-np.clip(x @ w + b, -30, 30)))
        g = p - y
        w -= lr * (x.T @ g / n + l2 * w / n)
        b -= lr * float(g.mean())
    return w, b


def loo_accuracy(real: np.ndarray, fake: np.ndarray, l2: float = 1.0) -> float:
    """Leave-one-out accuracy of real (label 1) vs fake (label 0)."""
    x = np.concatenate([real, fake])
    y = np.concatenate([np.ones(len(real)), np.zeros(len(fake))])
    correct = 0
    for i in range(len(x)):
        keep = np.arange(len(x)) != i
        xtr, xte = standardize(x[keep], x[i : i + 1])
        w, b = fit_logreg(xtr, y[keep], l2)
        correct += int((float((xte @ w)[0] + b) > 0) == bool(y[i]))
    return correct / len(x)


def realfake_accuracy(
    real: np.ndarray, fake: np.ndarray, repeats: int, seed: int, l2: float = 1.0
) -> tuple[float, float]:
    """(mean, std) LOO accuracy over `repeats` random balanced subsets (n = smaller side)."""
    n = min(len(real), len(fake))
    if n < 2:
        raise ValueError(f"need >= 2 samples per side, got real={len(real)} fake={len(fake)}")
    rng = np.random.default_rng(seed)
    accs = [
        loo_accuracy(
            real[rng.choice(len(real), n, replace=False)],
            fake[rng.choice(len(fake), n, replace=False)],
            l2,
        )
        for _ in range(repeats)
    ]
    return float(np.mean(accs)), float(np.std(accs))
