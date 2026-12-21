"""Torch dataset and dataloaders over the preprocessed study cache."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from knee_mri.device import configure_sharing_strategy, fit_loader_to_shm, loader_kwargs
from knee_mri.labels import LABELS, NUM_LABELS
from knee_mri.preprocess import cache_path, load_prepared
from knee_mri.utils import get_logger

LOGGER = get_logger(__name__)
_SHM_WARNINGS: set[tuple[int, int, int, int]] = set()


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
        rotation: float = 0.0,
        scale: float = 0.0,
        translate: float = 0.0,
        slice_dropout: float = 0.0,
        seq_dropout: float = 0.0,
        seed: int = 0,
        mmap: bool = False,
    ) -> None:
        self.cache_dir = Path(cache_dir)
        self.index = index.reset_index(drop=True)
        self.train = train
        self.intensity_jitter = intensity_jitter
        self.noise_sigma = noise_sigma
        self.hflip = hflip
        self.rotation = rotation
        self.scale = scale
        self.translate = translate
        self.slice_dropout = slice_dropout
        self.seq_dropout = seq_dropout
        self.mmap = mmap
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return len(self.index)

    def __getitem__(self, item: int) -> dict[str, torch.Tensor | str]:
        row = self.index.iloc[item]
        study_id = str(row["study_id"])
        payload = load_prepared(cache_path(self.cache_dir, study_id), mmap=self.mmap)
        image = payload["vol"].astype(np.float32) / 255.0
        present = payload["present"].astype(np.float32)
        mask = payload["mask"].astype(np.float32)
        has_mask = bool(payload["has_mask"])

        if self.train:
            image, present = self._augment(image, present)

        labels = np.array([float(row[label]) for label in LABELS], dtype=np.float32)
        return {
            "image": torch.from_numpy(np.ascontiguousarray(image)),
            "seq_mask": torch.from_numpy(present),
            "labels": torch.from_numpy(labels),
            "slice_labels": torch.from_numpy(np.ascontiguousarray(mask)),
            "has_slice_labels": torch.tensor(float(has_mask)),
            "study_id": study_id,
        }

    def _augment(self, image: np.ndarray, present: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Geometric, photometric and masking augmentation for training only.

        Horizontal flips are supported but disabled by default: flipping a knee
        swaps medial and lateral, which silently corrupts side-specific labels
        such as MCL/LCL and medial/lateral meniscus tears.
        """
        rng = self.rng
        if self.hflip > 0 and rng.random() < self.hflip:
            image = image[:, :, :, ::-1]

        if self.rotation > 0 or self.scale > 0 or self.translate > 0:
            image = self._affine(image)

        if self.intensity_jitter > 0:
            gamma = np.exp(rng.normal(0.0, self.intensity_jitter))
            gain = np.exp(rng.normal(0.0, self.intensity_jitter))
            image = np.clip(image**gamma * gain, 0.0, 1.0)

        if self.noise_sigma > 0:
            image = image + rng.normal(0.0, self.noise_sigma, size=image.shape).astype(np.float32)
            image = np.clip(image, 0.0, 1.0)

        # Masking comes last so dropped regions stay exactly zero rather than
        # picking up the noise that was just added.
        if self.seq_dropout > 0:
            available = np.flatnonzero(present > 0)
            if len(available) > 1 and rng.random() < self.seq_dropout:
                channel = int(rng.choice(available))
                present = present.copy()
                present[channel] = 0.0

        if self.slice_dropout > 0 and rng.random() < self.slice_dropout:
            slices = image.shape[1]
            width = max(1, int(round(slices * rng.uniform(0.1, 0.3))))
            start = int(rng.integers(0, max(1, slices - width + 1)))
            image[:, start : start + width] = 0.0

        image = image * present[:, None, None, None]
        return image.astype(np.float32), present

    def _affine(self, image: np.ndarray) -> np.ndarray:
        """One random rotation / scale / translation shared by every slice."""
        rng = self.rng
        angle = math.radians(rng.uniform(-self.rotation, self.rotation)) if self.rotation else 0.0
        zoom = 1.0 + rng.uniform(-self.scale, self.scale) if self.scale else 1.0
        shift = rng.uniform(-self.translate, self.translate, size=2) if self.translate else np.zeros(2)

        cos, sin = math.cos(angle) * zoom, math.sin(angle) * zoom
        theta = torch.tensor(
            [[cos, -sin, float(shift[0])], [sin, cos, float(shift[1])]], dtype=torch.float32
        )
        channels, slices, height, width = image.shape
        flat = torch.from_numpy(image).reshape(channels * slices, 1, height, width)
        grid = F.affine_grid(theta[None].expand(channels * slices, 2, 3), flat.shape, align_corners=False)
        warped = F.grid_sample(flat, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
        return warped.reshape(channels, slices, height, width).numpy()


def split_index(index: pd.DataFrame, split: str | None) -> pd.DataFrame:
    if split is None or split == "all":
        return index.reset_index(drop=True)
    if "split" not in index.columns:
        raise ValueError("cache index has no 'split' column")
    subset = index[index["split"] == split]
    if subset.empty:
        raise ValueError(f"split '{split}' is empty; available: {sorted(index['split'].unique())}")
    return subset.reset_index(drop=True)


def _sample_bytes(dataset: KneeStudyDataset) -> int:
    """Float32 bytes of one study's volume, the unit ``/dev/shm`` is spent in."""
    try:
        return int(dataset[0]["image"].numel() * 4)
    except (IndexError, KeyError, RuntimeError):
        return 0


def make_loader(
    dataset: KneeStudyDataset,
    batch_size: int,
    shuffle: bool,
    num_workers: int = 0,
    device: torch.device | str | None = None,
    prefetch_factor: int = 2,
    sampler=None,
    drop_last: bool = False,
) -> DataLoader:
    """Build a loader with pinned memory and worker prefetch where they help."""
    device = torch.device(device or "cpu")
    kwargs = loader_kwargs(device, num_workers, prefetch_factor)
    if kwargs["num_workers"] > 0:
        configure_sharing_strategy()
        workers, prefetch = fit_loader_to_shm(
            _sample_bytes(dataset), batch_size, kwargs["num_workers"], kwargs["prefetch_factor"]
        )
        if workers != kwargs["num_workers"] or prefetch != kwargs["prefetch_factor"]:
            key = (batch_size, kwargs["num_workers"], workers, prefetch)
            if key not in _SHM_WARNINGS:
                _SHM_WARNINGS.add(key)
                LOGGER.warning(
                    "/dev/shm too small for %d workers at prefetch %d: using %d workers, "
                    "prefetch %d",
                    kwargs["num_workers"],
                    kwargs["prefetch_factor"],
                    workers,
                    prefetch,
                )
        if workers > 0:
            kwargs["num_workers"] = workers
            kwargs["prefetch_factor"] = prefetch
        else:
            LOGGER.warning("/dev/shm too small for worker processes: loading in the main process")
            kwargs = {"num_workers": 0, "pin_memory": device.type == "cuda"}
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle and sampler is None,
        sampler=sampler,
        drop_last=drop_last,
        **kwargs,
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
