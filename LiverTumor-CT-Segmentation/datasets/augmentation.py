"""Deterministic 2D data augmentation for CT slices (numpy + OpenCV)."""
from __future__ import annotations

import cv2
import numpy as np


def augment_slice(image: np.ndarray, mask: np.ndarray, boundary: np.ndarray, rng: np.random.Generator, cfg: dict):
    """Apply geometry and intensity augmentations consistently to image/mask/boundary.

    image: float32 (H, W) in [0, 1]
    mask: int64 (H, W) with values 0/1/2
    boundary: float32 (H, W) in [0, 1]
    """
    a = cfg.get("augmentation", {})
    if not a.get("enabled", True):
        return image, mask, boundary

    # Geometric transforms (label-preserving)
    if rng.random() < a.get("hflip", 0.5):
        image, mask, boundary = image[:, ::-1].copy(), mask[:, ::-1].copy(), boundary[:, ::-1].copy()
    if rng.random() < a.get("vflip", 0.5):
        image, mask, boundary = image[::-1, :].copy(), mask[::-1, :].copy(), boundary[::-1, :].copy()
    if rng.random() < a.get("rot90", 0.5):
        k = int(rng.integers(1, 4))
        image = np.rot90(image, k).copy()
        mask = np.rot90(mask, k).copy()
        boundary = np.rot90(boundary, k).copy()

    # Intensity transforms (image only)
    if rng.random() < 0.5:
        b = float(rng.uniform(-a.get("brightness", 0.1), a.get("brightness", 0.1)))
        image = np.clip(image + b, 0.0, 1.0)
    if rng.random() < 0.5:
        c = float(rng.uniform(1.0 - a.get("contrast", 0.1), 1.0 + a.get("contrast", 0.1)))
        image = np.clip((image - 0.5) * c + 0.5, 0.0, 1.0)
    noise_std = a.get("noise_std", 0.02)
    if noise_std > 0 and rng.random() < 0.3:
        image = np.clip(image + rng.normal(0.0, noise_std * rng.uniform(0.3, 1.0), image.shape).astype(np.float32), 0, 1)
    if rng.random() < a.get("blur_prob", 0.1):
        image = cv2.GaussianBlur(image.astype(np.float32), (0, 0), sigmaX=float(rng.uniform(0.5, 1.2)))
    return image.astype(np.float32), mask.astype(np.int64), boundary.astype(np.float32)


def perturb_slice(image: np.ndarray, kind: str, cfg: dict, rng: np.random.Generator) -> np.ndarray:
    """Fixed, reproducible perturbations for robustness evaluation (no tuning on test set)."""
    r = cfg.get("robustness", {})
    x = image.astype(np.float32)
    if kind == "original":
        return x
    if kind == "gaussian_noise":
        return np.clip(x + rng.normal(0.0, float(r.get("noise_std", 0.03)), x.shape).astype(np.float32), 0, 1)
    if kind == "contrast":
        s = float(r.get("contrast_scale", 0.80))
        return np.clip((x - 0.5) * s + 0.5, 0, 1)
    if kind == "blur":
        sigma = float(r.get("blur_sigma", 1.0))
        return cv2.GaussianBlur(x, (0, 0), sigmaX=sigma).astype(np.float32)
    raise ValueError(f"Unknown perturbation: {kind}")
