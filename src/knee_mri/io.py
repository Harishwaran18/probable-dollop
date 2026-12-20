"""Reading knee MRI studies from NIfTI volumes or raw DICOM directories.

Canonical on-disk layout used everywhere in this project::

    <root>/
      studies/
        <study_id>/
          sag_pd_fs.nii.gz     # or .npy, or a DICOM directory named sag_pd_fs/
          cor_pd_fs.nii.gz
          ax_t2_fs.nii.gz
          masks.npz            # optional, keys = sequence, values (D, L) uint8
      labels.csv               # study_id + one column per finding (0/1)
      splits.csv               # study_id, split (train|val|test)

Volumes are always handled in memory as ``(D, H, W)`` float32 arrays where
``D`` is the slice axis.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from knee_mri.labels import LABELS, SEQUENCE_KEYS, SEQUENCES
from knee_mri.utils import get_logger

LOGGER = get_logger(__name__)

VOLUME_SUFFIXES = (".nii.gz", ".nii", ".npy")
DICOM_SUFFIXES = (".dcm", ".dicom", ".ima", "")


@dataclass
class Study:
    """One knee MRI examination."""

    study_id: str
    series: dict[str, np.ndarray]
    labels: np.ndarray | None = None
    slice_masks: dict[str, np.ndarray] = field(default_factory=dict)

    @property
    def num_slices(self) -> dict[str, int]:
        return {key: int(vol.shape[0]) for key, vol in self.series.items()}


# --------------------------------------------------------------------------- NIfTI / NumPy


def read_nifti(path: str | Path) -> np.ndarray:
    """Read a NIfTI volume as a ``(D, H, W)`` float32 array."""
    import nibabel as nib

    image = nib.load(str(path))
    array = np.asanyarray(image.dataobj, dtype=np.float32)
    if array.ndim == 2:
        array = array[:, :, None]
    if array.ndim != 3:
        raise ValueError(f"{path}: expected a 3-D volume, got shape {array.shape}")
    return np.ascontiguousarray(np.transpose(array, (2, 0, 1)))


def write_nifti(path: str | Path, volume: np.ndarray) -> None:
    """Write a ``(D, H, W)`` volume to ``path`` as NIfTI."""
    import nibabel as nib

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = np.ascontiguousarray(np.transpose(volume, (1, 2, 0)))
    nib.save(nib.Nifti1Image(data, np.eye(4)), str(path))


def read_volume(path: str | Path) -> np.ndarray:
    """Read a volume from ``.npy``, ``.nii`` or ``.nii.gz``."""
    path = Path(path)
    volume = np.load(path) if path.name.endswith(".npy") else read_nifti(path)
    return np.ascontiguousarray(volume.astype(np.float32))


# --------------------------------------------------------------------------- studies


def _series_path(study_dir: Path, key: str) -> Path | None:
    for suffix in VOLUME_SUFFIXES:
        candidate = study_dir / f"{key}{suffix}"
        if candidate.exists():
            return candidate
    candidate = study_dir / key
    if candidate.is_dir():
        return candidate
    return None


def load_study(study_dir: str | Path, study_id: str | None = None) -> Study:
    """Load every available sequence for one study directory."""
    study_dir = Path(study_dir)
    if not study_dir.is_dir():
        raise FileNotFoundError(f"study directory not found: {study_dir}")
    study_id = study_id or study_dir.name

    series: dict[str, np.ndarray] = {}
    for key in SEQUENCE_KEYS:
        path = _series_path(study_dir, key)
        if path is None:
            continue
        if path.is_dir():
            series[key] = read_dicom_series(path)
        else:
            series[key] = read_volume(path)
    if not series:
        raise FileNotFoundError(
            f"{study_dir}: no sequence found, expected one of {list(SEQUENCE_KEYS)}"
        )

    masks: dict[str, np.ndarray] = {}
    mask_path = study_dir / "masks.npz"
    if mask_path.exists():
        with np.load(mask_path) as archive:
            masks = {key: archive[key].astype(np.uint8) for key in archive.files}

    return Study(study_id=study_id, series=series, slice_masks=masks)


def discover_study_dirs(root: str | Path) -> list[Path]:
    """Return study directories below ``root`` (``root/studies`` is accepted too)."""
    root = Path(root)
    studies = root / "studies"
    base = studies if studies.is_dir() else root
    if not base.is_dir():
        raise FileNotFoundError(f"no studies found under {root}")
    dirs = [p for p in sorted(base.iterdir()) if p.is_dir() and not p.name.startswith(".")]
    if not dirs:
        raise FileNotFoundError(f"no study sub-directories under {base}")
    return dirs


def load_manifest(root: str | Path) -> tuple[pd.DataFrame, pd.DataFrame | None]:
    """Load ``labels.csv`` and (optionally) ``splits.csv`` from a dataset root."""
    root = Path(root)
    labels_path = root / "labels.csv"
    if not labels_path.exists():
        raise FileNotFoundError(f"missing labels file: {labels_path}")
    labels = pd.read_csv(labels_path)
    missing = [label for label in LABELS if label not in labels.columns]
    if "study_id" not in labels.columns or missing:
        raise ValueError(f"{labels_path}: expected 'study_id' and {list(LABELS)}; missing={missing}")
    labels["study_id"] = labels["study_id"].astype(str)
    for label in LABELS:
        labels[label] = labels[label].astype(int)

    splits = None
    splits_path = root / "splits.csv"
    if splits_path.exists():
        splits = pd.read_csv(splits_path)
        splits["study_id"] = splits["study_id"].astype(str)
        if "split" not in splits.columns:
            raise ValueError(f"{splits_path}: expected a 'split' column")
    return labels, splits


def attach_labels(study: Study, row: pd.Series) -> Study:
    study.labels = np.array([int(row[label]) for label in LABELS], dtype=np.float32)
    return study


# --------------------------------------------------------------------------- DICOM


_PLANE_PATTERNS = {
    "sagittal": re.compile(r"\b(sag|sagittal)\b", re.IGNORECASE),
    "coronal": re.compile(r"\b(cor|coronal)\b", re.IGNORECASE),
    "axial": re.compile(r"\b(ax|axi|axial|tra|transverse)\b", re.IGNORECASE),
}
_FLUID_PATTERN = re.compile(r"(t2|tir|stir|pdw|pd_fs|fs|fatsat|fat-sat|fl2d)", re.IGNORECASE)


def classify_series(description: str, orientation: np.ndarray | None = None) -> str | None:
    """Map a DICOM series description to one of the canonical sequence keys.

    Best effort: descriptions vary wildly between scanners, so callers should
    always log the mapping and check it on a handful of studies.
    """
    text = description or ""
    plane = next((name for name, pattern in _PLANE_PATTERNS.items() if pattern.search(text)), None)
    if plane is None and orientation is not None and orientation.size >= 6:
        row, col = orientation[:3], orientation[3:6]
        normal = np.cross(row, col)
        dominant = int(np.argmax(np.abs(normal)))
        plane = {0: "sagittal", 1: "coronal", 2: "axial"}[dominant]
    if plane == "sagittal":
        return "sag_pd_fs"
    if plane == "coronal":
        return "cor_pd_fs"
    if plane == "axial":
        return "ax_t2_fs"
    return None


def _iter_dicom_files(directory: Path) -> list[Path]:
    return sorted(p for p in directory.rglob("*") if p.is_file() and p.suffix.lower() in DICOM_SUFFIXES)


def read_dicom_series(directory: str | Path) -> np.ndarray:
    """Stack a DICOM series into a ``(D, H, W)`` volume sorted along the slice normal."""
    import pydicom

    directory = Path(directory)
    slices: list[tuple[float, np.ndarray]] = []
    reference_shape: tuple[int, int] | None = None

    for path in _iter_dicom_files(directory):
        try:
            dataset = pydicom.dcmread(str(path), force=True)
            pixels = dataset.pixel_array.astype(np.float32)
        except Exception:  # not a readable image, or no pixel data
            continue
        if pixels.ndim != 2:
            continue
        if reference_shape is None:
            reference_shape = pixels.shape
        elif pixels.shape != reference_shape:
            LOGGER.warning("%s: inconsistent slice shape %s, skipped", path.name, pixels.shape)
            continue

        slope = float(getattr(dataset, "RescaleSlope", 1.0) or 1.0)
        intercept = float(getattr(dataset, "RescaleIntercept", 0.0) or 0.0)
        pixels = pixels * slope + intercept

        position = getattr(dataset, "ImagePositionPatient", None)
        orientation = getattr(dataset, "ImageOrientationPatient", None)
        if position is not None and orientation is not None:
            orientation = np.asarray(orientation, dtype=np.float64)
            normal = np.cross(orientation[:3], orientation[3:6])
            depth = float(np.dot(np.asarray(position, dtype=np.float64), normal))
        else:
            depth = float(getattr(dataset, "InstanceNumber", len(slices)))
        slices.append((depth, pixels))

    if not slices:
        raise ValueError(f"{directory}: no readable DICOM slices")
    slices.sort(key=lambda item: item[0])
    return np.ascontiguousarray(np.stack([pixels for _, pixels in slices], axis=0))


def convert_dicom_dataset(
    dicom_root: str | Path,
    out_dir: str | Path,
    labels_csv: str | Path | None = None,
    max_studies: int | None = None,
) -> pd.DataFrame:
    """Convert a tree of DICOM files into the canonical NIfTI layout.

    The input may be either ``<root>/<study>/<series>/<*.dcm>`` (the Kaggle
    layout) or a flat directory of DICOM files grouped by
    ``StudyInstanceUID``/``SeriesInstanceUID``. One series is kept per
    canonical sequence key: the one with the most slices.
    """
    import pydicom

    dicom_root = Path(dicom_root)
    out_dir = Path(out_dir)
    studies_dir = out_dir / "studies"
    studies_dir.mkdir(parents=True, exist_ok=True)

    grouped: dict[str, dict[str, list[Path]]] = {}
    for path in _iter_dicom_files(dicom_root):
        try:
            header = pydicom.dcmread(
                str(path), stop_before_pixels=True, force=True, specific_tags=[
                    "StudyInstanceUID", "SeriesInstanceUID", "SeriesDescription",
                    "ImageOrientationPatient", "Modality",
                ]
            )
        except Exception:
            continue
        if str(getattr(header, "Modality", "")) != "MR":
            continue
        study_uid = str(getattr(header, "StudyInstanceUID", "")) or path.parent.name
        series_uid = str(getattr(header, "SeriesInstanceUID", "")) or path.parent.name
        grouped.setdefault(study_uid, {}).setdefault(series_uid, []).append(path)

    rows = []
    for index, (study_uid, series_map) in enumerate(sorted(grouped.items())):
        if max_studies is not None and index >= max_studies:
            break
        study_dir = studies_dir / study_uid
        study_dir.mkdir(parents=True, exist_ok=True)
        best: dict[str, tuple[int, Path]] = {}
        for paths in series_map.values():
            try:
                header = pydicom.dcmread(str(paths[0]), stop_before_pixels=True, force=True)
            except Exception:
                continue
            orientation = getattr(header, "ImageOrientationPatient", None)
            orientation = np.asarray(orientation, dtype=np.float64) if orientation else None
            key = classify_series(str(getattr(header, "SeriesDescription", "")), orientation)
            if key is None:
                continue
            if key not in best or len(paths) > best[key][0]:
                best[key] = (len(paths), paths[0].parent)

        written = []
        for key, (_, series_dir) in best.items():
            try:
                volume = read_dicom_series(series_dir)
            except Exception as error:  # pragma: no cover - depends on scanner data
                LOGGER.warning("%s: could not read %s (%s)", study_uid, key, error)
                continue
            write_nifti(study_dir / f"{key}.nii.gz", volume)
            written.append(key)
        if written:
            LOGGER.info("%s -> %s", study_uid, written)
            rows.append({"study_id": study_uid, "series": ";".join(written)})

    manifest = pd.DataFrame(rows)
    manifest.to_csv(out_dir / "converted_series.csv", index=False)

    if labels_csv is not None:
        labels = pd.read_csv(labels_csv)
        labels["study_id"] = labels["study_id"].astype(str)
        labels = labels[labels["study_id"].isin(manifest.get("study_id", []))]
        labels.to_csv(out_dir / "labels.csv", index=False)
    return manifest


def series_summary(study: Study) -> dict[str, dict[str, object]]:
    """Describe shape, intensity range and slice count for each sequence."""
    summary: dict[str, dict[str, object]] = {}
    for key, volume in study.series.items():
        summary[key] = {
            "shape": list(volume.shape),
            "min": float(np.min(volume)),
            "max": float(np.max(volume)),
            "mean": float(np.mean(volume)),
        }
    summary["missing"] = [key for key in SEQUENCE_KEYS if key not in study.series]
    summary["known_sequences"] = [s.key for s in SEQUENCES]
    return summary
