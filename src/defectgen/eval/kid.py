"""Kernel Inception Distance (KID) between real and synthetic defect crops.

KID is an unbiased MMD with a cubic polynomial kernel on Inception features. Unlike FID it is
unbiased for small sample sizes, which matters here (9 held-out real defects per type).
The maths is plain numpy (tested); only feature extraction needs torch.
"""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np

INCEPTION_SIZE = 299


def polynomial_kernel(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """k(x, y) = (x . y / d + 1) ^ 3, the standard KID kernel."""
    return (x @ y.T / x.shape[1] + 1.0) ** 3


def mmd2_unbiased(x: np.ndarray, y: np.ndarray) -> float:
    m = len(x)
    kxx, kyy, kxy = polynomial_kernel(x, x), polynomial_kernel(y, y), polynomial_kernel(x, y)
    off = m * (m - 1)
    return float(
        (kxx.sum() - np.trace(kxx)) / off + (kyy.sum() - np.trace(kyy)) / off - 2 * kxy.mean()
    )


def kid(
    real: np.ndarray, fake: np.ndarray, subset_size: int, n_subsets: int, seed: int
) -> tuple[float, float]:
    """(mean, std) of the unbiased MMD^2 over random equal-size subsets. Lower is better."""
    m = min(subset_size, len(real), len(fake))
    if m < 2:
        raise ValueError(f"KID needs >= 2 samples per side, got real={len(real)} fake={len(fake)}")
    rng = np.random.default_rng(seed)
    values = [
        mmd2_unbiased(
            real[rng.choice(len(real), m, replace=False)],
            fake[rng.choice(len(fake), m, replace=False)],
        )
        for _ in range(n_subsets)
    ]
    return float(np.mean(values)), float(np.std(values))


def inception_features(images: list[np.ndarray], device: Any, batch_size: int = 32) -> np.ndarray:
    """2048-d pool features of the standard FID/KID Inception network (BGR uint8 inputs)."""
    import torch
    from torchmetrics.image.fid import NoTrainInceptionV3

    net = NoTrainInceptionV3(name="inception-v3-compat", features_list=["2048"]).to(device)
    net.eval()
    feats = []
    for i in range(0, len(images), batch_size):
        chunk = [
            cv2.resize(
                cv2.cvtColor(im, cv2.COLOR_BGR2RGB),
                (INCEPTION_SIZE, INCEPTION_SIZE),
                interpolation=cv2.INTER_AREA,
            )
            for im in images[i : i + batch_size]
        ]
        x = torch.from_numpy(np.stack(chunk)).permute(0, 3, 1, 2).contiguous().to(device)
        with torch.no_grad():
            out = net(x)
        out = out[0] if isinstance(out, tuple | list) else out
        feats.append(out.reshape(len(chunk), -1).double().cpu().numpy())
    return np.concatenate(feats)
