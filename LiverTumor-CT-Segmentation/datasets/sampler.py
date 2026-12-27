"""Tumor-aware batch sampler for severe class imbalance.

Each epoch draws `num_samples` slice indices: a fraction `pos_fraction` from
tumor-positive slices (uniformly across patients) and the remainder from all slices.
Indices are shuffled and yielded as batches of `batch_size` (PyTorch batch_sampler protocol).
"""
from __future__ import annotations

import numpy as np
from torch.utils.data import Sampler


class LesionAwareSampler(Sampler):
    def __init__(self, index_pool: list[dict], num_samples: int, batch_size: int,
                 pos_fraction: float = 0.5, seed: int = 0):
        self.index_pool = index_pool
        self.num_samples = int(num_samples)
        self.batch_size = int(batch_size)
        self.pos_fraction = float(pos_fraction)
        self.seed = int(seed)
        self.epoch = 0
        self.pos_indices = np.array([i for i, e in enumerate(index_pool) if e["has_tumor"]], dtype=np.int64)
        self.all_indices = np.arange(len(index_pool), dtype=np.int64)
        if len(self.pos_indices) == 0:
            raise RuntimeError("No tumor-positive slices in training pool")

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __iter__(self):
        rng = np.random.default_rng(self.seed + self.epoch * 9973)
        n_pos = int(round(self.num_samples * self.pos_fraction))
        n_rand = self.num_samples - n_pos
        pos = rng.choice(self.pos_indices, size=n_pos, replace=True)
        rand = rng.choice(self.all_indices, size=n_rand, replace=True)
        idx = np.concatenate([pos, rand])
        rng.shuffle(idx)
        n_batches = self.num_samples // self.batch_size
        for b in range(n_batches):
            yield idx[b * self.batch_size : (b + 1) * self.batch_size].tolist()

    def __len__(self) -> int:
        return self.num_samples // self.batch_size
