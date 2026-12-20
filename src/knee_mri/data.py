"""Torch dataset and dataloaders over the preprocessed study cache."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

from knee_mri.labels import LABELS, NUM_LABELS
from knee_mri.preprocess import cache_path, load_prepared


class KneeStudyDataset(Dataset):
    """One item = one study = ``(C, S, H, W)`` uint8 stack plus its labels."""

    def __init__(
        self,
        cache_dir: str | Path,
        index: pd.DataFrame,
        train: bool = False,
        intensity_jitter: float = 0.10,
        noise_sigma: float = 0.02,
        hflip: float = 0.0,
        seed: int = 0,
    ) -> None:
        self.cache_dir = Path(cache_dir)
        self.index = index.reset_index(drop=True)
        self.train = train
        self.intensity_jitter = intensity_jitter
        self.noise_sigma = noise_sigma
        self.hflip = hflip
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return len(self.index)

    def __getitem__(self, item: int) -> dict[str, torch.Tensor | str]:
        row = self.index.iloc[item]
        study_id = str(row["study_id"])
        payload = load_prepared(cache_path(self.cache_dir, study_id))
        image = payload["vol"].astype(np.float32) / 255.0
        present = payload["present"].astype(np.float32)
        mask = payload["mask"].astype(np.float32)
        has_mask = bool(payload["has_mask"])

        if self.train:
            image = self._augment(image)

        labels = np.array([float(row[label]) for label in LABELS], dtype=np.float32)
        return {
            "image": torch.from_numpy(np.ascontiguousarray(image)),
            "seq_mask": torch.from_numpy(present),
            "labels": torch.from_numpy(labels),
            "slice_labels": torch.from_numpy(np.ascontiguousarray(mask)),
            "has_slice_labels": torch.tensor(float(has_mask)),
            "study_id": study_id,
        }

    def _augment(self, image: np.ndarray) -> np.ndarray:
        """Photometric augmentation only by default.

        Horizontal flips are supported but disabled by default: flipping a knee
        swaps medial and lateral, which silently corrupts side-specific labels
        such as MCL/LCL and medial/lateral meniscus tears.
        """
        rng = self.rng
        if self.hflip > 0 and rng.random() < self.hflip:
            image = image[:, :, :, ::-1]

        if self.intensity_jitter > 0:
            gamma = np.exp(rng.normal(0.0, self.intensity_jitter))
            gain = np.exp(rng.normal(0.0, self.intensity_jitter))
            image = np.clip(image**gamma * gain, 0.0, 1.0)

        if self.noise_sigma > 0:
            image = image + rng.normal(0.0, self.noise_sigma, size=image.shape).astype(np.float32)
            image = np.clip(image, 0.0, 1.0)

        return image.astype(np.float32)


def split_index(index: pd.DataFrame, split: str | None) -> pd.DataFrame:
    if split is None or split == "all":
        return index.reset_index(drop=True)
    if "split" not in index.columns:
        raise ValueError("cache index has no 'split' column")
    subset = index[index["split"] == split]
    if subset.empty:
        raise ValueError(f"split '{split}' is empty; available: {sorted(index['split'].unique())}")
    return subset.reset_index(drop=True)


def make_loader(
    dataset: KneeStudyDataset,
    batch_size: int,
    shuffle: bool,
    num_workers: int = 0,
) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        drop_last=False,
        pin_memory=False,
    )


def label_matrix(index: pd.DataFrame) -> np.ndarray:
    return index[list(LABELS)].to_numpy(dtype=np.float32)


def positive_weights(index: pd.DataFrame, clip: float = 20.0) -> np.ndarray:
    """``negatives / positives`` per label, clipped, for BCE ``pos_weight``."""
    positives = index[list(LABELS)].to_numpy(dtype=np.float64).sum(axis=0)
    total = float(len(index))
    negatives = total - positives
    weights = negatives / np.clip(positives, 1.0, None)
    return np.clip(weights, 1.0, clip).astype(np.float32)


def dataset_summary(index: pd.DataFrame) -> dict[str, object]:
    counts = index[list(LABELS)].sum().astype(int).to_dict()
    return {
        "num_studies": int(len(index)),
        "num_labels": NUM_LABELS,
        "positives": counts,
        "splits": index["split"].value_counts().to_dict() if "split" in index.columns else {},
    }
