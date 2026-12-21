"""Intensity normalisation, resampling and the preprocessed study cache.

Training a slice-based model reads the same study many times, so the pipeline
preprocesses once and stores compact ``uint8`` tensors on disk:

    cache/<study_id>.npz
        vol      (C, S, H, W) uint8   # C sequences, S sampled slices
        present  (C,)         uint8   # 1 if the sequence exists for the study
        mask     (C, S, L)    uint8   # optional per-slice labels (synthetic data)
        has_mask ()           uint8
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from knee_mri.io import Study, attach_labels, discover_study_dirs, load_manifest, load_study
from knee_mri.labels import LABELS, NUM_LABELS, SEQUENCE_KEYS
from knee_mri.utils import ensure_dir, get_logger, write_json

LOGGER = get_logger(__name__)

CACHE_META = "cache_meta.json"


@dataclass
class PreparedStudy:
    """A study resampled onto the model grid."""

    study_id: str
    volume: np.ndarray  # (C, S, H, W) uint8
    present: np.ndarray  # (C,) uint8
    mask: np.ndarray  # (C, S, L) uint8
    labels: np.ndarray | None = None


def normalize_volume(volume: np.ndarray, low: float = 0.5, high: float = 99.5) -> np.ndarray:
    """Robust percentile normalisation to ``[0, 1]``.

    MRI intensities have no absolute meaning, so every volume is clipped at
    robust percentiles before scaling. Constant volumes map to zeros.
    """
    volume = np.asarray(volume, dtype=np.float32)
    finite = volume[np.isfinite(volume)]
    if finite.size == 0:
        return np.zeros_like(volume, dtype=np.float32)
    lo = float(np.percentile(finite, low))
    hi = float(np.percentile(finite, high))
    if hi - lo < 1e-6:
        return np.zeros_like(volume, dtype=np.float32)
    volume = np.nan_to_num(volume, nan=lo, posinf=hi, neginf=lo)
    return np.clip((volume - lo) / (hi - lo), 0.0, 1.0).astype(np.float32)


def resize_volume(volume: np.ndarray, size: int) -> np.ndarray:
    """Bilinearly resample every slice of a ``(D, H, W)`` volume to ``size x size``."""
    tensor = torch.from_numpy(np.ascontiguousarray(volume, dtype=np.float32))[:, None]
    resized = F.interpolate(tensor, size=(size, size), mode="bilinear", align_corners=False)
    return resized[:, 0].numpy()


def slice_indices(num_available: int, num_wanted: int) -> np.ndarray:
    """Evenly spaced slice indices; repeats edge slices when the stack is short."""
    if num_available <= 0:
        raise ValueError("volume has no slices")
    indices = np.linspace(0, num_available - 1, num_wanted).round().astype(int)
    return np.clip(indices, 0, num_available - 1)


def prepare_study(study: Study, image_size: int, num_slices: int) -> PreparedStudy:
    """Normalise, resample and slice-sample one study."""
    channels, present, masks = [], [], []
    for key in SEQUENCE_KEYS:
        volume = study.series.get(key)
        if volume is None:
            channels.append(np.zeros((num_slices, image_size, image_size), dtype=np.float32))
            present.append(0)
            masks.append(np.zeros((num_slices, NUM_LABELS), dtype=np.uint8))
            continue
        volume = resize_volume(normalize_volume(volume), image_size)
        indices = slice_indices(volume.shape[0], num_slices)
        channels.append(volume[indices])
        present.append(1)

        slice_mask = study.slice_masks.get(key)
        if slice_mask is not None:
            slice_mask = np.asarray(slice_mask)
            indices_mask = np.clip(indices, 0, slice_mask.shape[0] - 1)
            masks.append(slice_mask[indices_mask].astype(np.uint8))
        else:
            masks.append(np.zeros((num_slices, NUM_LABELS), dtype=np.uint8))

    volume = np.stack(channels, axis=0)  # (C, S, H, W)
    return PreparedStudy(
        study_id=study.study_id,
        volume=np.round(volume * 255.0).astype(np.uint8),
        present=np.asarray(present, dtype=np.uint8),
        mask=np.stack(masks, axis=0),
        labels=study.labels,
    )


def cache_path(cache_dir: str | Path, study_id: str) -> Path:
    return Path(cache_dir) / f"{study_id}.npz"


def save_prepared(
    prepared: PreparedStudy, cache_dir: str | Path, compress: bool = True
) -> Path:
    """Write one study.

    ``compress=False`` stores the volume as a plain ``.npy`` next to a small
    metadata archive. That costs disk but lets the volume be memory-mapped and
    skips inflate on every read, which is what large caches want.
    """
    path = cache_path(cache_dir, prepared.study_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    meta = {
        "present": prepared.present,
        "mask": prepared.mask,
        "has_mask": np.uint8(prepared.mask.any()),
    }
    if compress:
        np.savez_compressed(path, vol=prepared.volume, **meta)
        return path
    np.save(volume_path(cache_dir, prepared.study_id), prepared.volume)
    np.savez_compressed(path, **meta)
    return path


def volume_path(cache_dir: str | Path, study_id: str) -> Path:
    return Path(cache_dir) / f"{study_id}.npy"


def load_prepared(path: str | Path, mmap: bool = False) -> dict[str, np.ndarray]:
    """Read a cached study, whichever layout it was written with.

    ``mmap=True`` memory-maps the volume when the cache stores it uncompressed,
    so worker processes share pages instead of each copying the study.
    """
    path = Path(path)
    with np.load(path) as archive:
        payload = {key: archive[key] for key in archive.files}
    flat = path.with_suffix(".npy")
    if flat.exists():
        payload["vol"] = np.load(flat, mmap_mode="r") if mmap else np.load(flat)
    elif mmap:
        payload["vol"] = payload["vol"]
    return payload


def _prepare_one(
    study_dir: str,
    study_id: str,
    cache_dir: str,
    image_size: int,
    num_slices: int,
    label_row: dict | None,
    compress: bool = True,
) -> str:
    """Worker body: convert a single study. Module level so it can be pickled."""
    study = load_study(Path(study_dir), study_id=study_id)
    if label_row is not None:
        attach_labels(study, label_row)
    prepared = prepare_study(study, image_size=image_size, num_slices=num_slices)
    save_prepared(prepared, cache_dir, compress=compress)
    return study_id


def build_cache(
    root: str | Path,
    cache_dir: str | Path,
    image_size: int,
    num_slices: int,
    overwrite: bool = False,
    limit: int | None = None,
    workers: int = 0,
    compress: bool = True,
) -> pd.DataFrame:
    """Preprocess every study under ``root`` into ``cache_dir``.

    Studies already cached are skipped unless ``overwrite`` is set, so a large
    DICOM conversion can be interrupted and restarted. ``workers > 1`` spreads
    decoding across processes, which is where the time goes on real data.

    Returns the index of cached studies joined with labels and splits.
    """
    root = Path(root)
    cache_dir = ensure_dir(cache_dir)
    labels, splits = load_manifest(root)
    label_rows = labels.set_index("study_id")
    study_dirs = discover_study_dirs(root)
    if limit is not None:
        study_dirs = study_dirs[:limit]

    started = time.time()
    rows = []
    pending = [
        study_dir
        for study_dir in study_dirs
        if overwrite or not cache_path(cache_dir, study_dir.name).exists()
    ]
    rows.extend(
        {"study_id": study_dir.name, "cached": True}
        for study_dir in study_dirs
        if study_dir not in pending
    )

    def label_row_for(study_id: str) -> dict | None:
        if study_id in label_rows.index:
            return label_rows.loc[study_id].to_dict()
        return None

    if workers and workers > 1 and len(pending) > 1:
        from concurrent.futures import ProcessPoolExecutor, as_completed

        LOGGER.info("preparing %d studies with %d workers", len(pending), workers)
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futures = {
                pool.submit(
                    _prepare_one,
                    str(study_dir),
                    study_dir.name,
                    str(cache_dir),
                    image_size,
                    num_slices,
                    label_row_for(study_dir.name),
                    compress,
                ): study_dir.name
                for study_dir in pending
            }
            for i, future in enumerate(as_completed(futures), start=1):
                rows.append({"study_id": future.result(), "cached": False})
                if i % 25 == 0 or i == len(pending):
                    elapsed = time.time() - started
                    LOGGER.info(
                        "prepared %d/%d studies (%.1f/min)", i, len(pending), 60.0 * i / max(elapsed, 1e-6)
                    )
    else:
        for i, study_dir in enumerate(pending, start=1):
            _prepare_one(
                str(study_dir),
                study_dir.name,
                str(cache_dir),
                image_size,
                num_slices,
                label_row_for(study_dir.name),
                compress,
            )
            rows.append({"study_id": study_dir.name, "cached": False})
            if i % 25 == 0 or i == len(pending):
                elapsed = time.time() - started
                LOGGER.info(
                    "prepared %d/%d studies (%.1f/min)", i, len(pending), 60.0 * i / max(elapsed, 1e-6)
                )

    index = pd.DataFrame(rows).sort_values("study_id").reset_index(drop=True)
    index = index.merge(labels, on="study_id", how="left")
    if splits is not None:
        index = index.merge(splits, on="study_id", how="left")
        index["split"] = index["split"].fillna("train")
    else:
        index["split"] = "train"
    index = index.drop(columns=["cached"])

    write_json(
        Path(cache_dir) / CACHE_META,
        {
            "image_size": int(image_size),
            "num_slices": int(num_slices),
            "sequences": list(SEQUENCE_KEYS),
            "num_labels": NUM_LABELS,
            "num_studies": int(len(index)),
            "seconds": round(time.time() - started, 2),
            "root": str(root),
        },
    )
    index.to_csv(Path(cache_dir) / "index.csv", index=False)
    LOGGER.info("cache ready: %d studies in %.1fs -> %s", len(index), time.time() - started, cache_dir)
    return index


def read_cache_meta(cache_dir: str | Path) -> dict[str, object]:
    import json

    meta_path = Path(cache_dir) / CACHE_META
    if not meta_path.exists():
        return {}
    with open(meta_path) as handle:
        return json.load(handle)


def load_cache_index(cache_dir: str | Path) -> pd.DataFrame:
    index_path = Path(cache_dir) / "index.csv"
    if not index_path.exists():
        raise FileNotFoundError(f"missing cache index: {index_path}; run `knee-mri prepare` first")
    index = pd.read_csv(index_path)
    index["study_id"] = index["study_id"].astype(str)
    missing = [label for label in LABELS if label not in index.columns]
    if missing:
        raise ValueError(f"{index_path}: missing label columns {missing}")
    return index
