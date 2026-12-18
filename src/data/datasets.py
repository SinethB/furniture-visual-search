"""PyTorch datasets and the P x K batch sampler used for metric learning."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageOps
from torch.utils.data import Dataset, Sampler

from src.data.augment import AugmentConfig, QueryAugmenter


class CatalogueImageDataset(Dataset):
    """Returns (pixel tensor, product label). Optionally applies query-style augmentation."""

    def __init__(self, catalogue: pd.DataFrame, data_root: str | Path, preprocess, p_query_aug: float = 0.5,
                 augment: AugmentConfig | None = None, seed: int = 0):
        self.df = catalogue.reset_index(drop=True)
        self.root = Path(data_root)
        self.preprocess = preprocess
        self.p_query_aug = p_query_aug
        self.augmenter = QueryAugmenter(augment)
        self.seed = seed
        self.product_ids = sorted(self.df["product_id"].unique())
        pid_to_label = {pid: i for i, pid in enumerate(self.product_ids)}
        self.labels = self.df["product_id"].map(pid_to_label).to_numpy()
        self._epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self._epoch = epoch

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int):
        # Per-item RNG so augmentations differ across epochs and workers but stay reproducible.
        rng = np.random.default_rng([self.seed, self._epoch, idx, torch.randint(0, 2**31, ()).item()])
        img = Image.open(self.root / self.df.at[idx, "image_path"]).convert("RGB")
        if rng.random() < 0.5:
            img = ImageOps.mirror(img)
        if rng.random() < self.p_query_aug:
            img = self.augmenter(img, rng)
        return self.preprocess(img), int(self.labels[idx])


class PKSampler(Sampler[list[int]]):
    """Yields batches of P products x K images so every anchor has in-batch positives.

    Products with fewer than K images are sampled with replacement.
    """

    def __init__(self, labels: np.ndarray, p: int, k: int, steps: int | None = None, seed: int = 0):
        self.p, self.k = p, k
        self.by_label: dict[int, np.ndarray] = {}
        for i, lab in enumerate(labels):
            self.by_label.setdefault(int(lab), []).append(i)
        self.by_label = {k_: np.array(v) for k_, v in self.by_label.items()}
        self.label_list = np.array(list(self.by_label))
        if len(self.label_list) < p:
            raise ValueError(f"Need at least P={p} products, have {len(self.label_list)}")
        self.steps = steps or max(1, len(self.label_list) // p)
        self.seed = seed
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __len__(self) -> int:
        return self.steps

    def __iter__(self):
        rng = np.random.default_rng([self.seed, self.epoch])
        order = rng.permutation(self.label_list)
        for step in range(self.steps):
            start = (step * self.p) % len(order)
            labels = order[start : start + self.p]
            if len(labels) < self.p:
                labels = np.concatenate([labels, rng.choice(order, self.p - len(labels), replace=False)])
            batch = []
            for lab in labels:
                pool = self.by_label[int(lab)]
                batch.extend(rng.choice(pool, self.k, replace=len(pool) < self.k).tolist())
            yield batch
