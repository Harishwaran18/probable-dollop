"""Synthetic knee MRI generator.

The real competition data is gated behind Kaggle rules, so this module builds
*phantom* studies that mimic the structure of the task: three fluid-sensitive
sequences per study, twelve findings, and findings that are only visible on the
sequence where a radiologist would look for them.

The phantoms are deliberately simple (ellipses, bands and Gaussian lesions).
They are **not** a substitute for real data and must never be used to make
clinical claims. Their purpose is to make the repository runnable end to end,
to unit-test the pipeline, and to demonstrate that the model learns
sequence-specific evidence rather than memorising one global pattern.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter

from knee_mri.io import write_nifti
from knee_mri.labels import FINDINGS, LABELS, NUM_LABELS, SEQUENCE_KEYS
from knee_mri.utils import ensure_dir, get_logger, write_json

LOGGER = get_logger(__name__)

#: Baseline prevalence of each finding in the phantom population.
PREVALENCE = {
    "acl_tear": 0.22,
    "mcl_injury": 0.18,
    "lcl_injury": 0.14,
    "medial_meniscus_tear": 0.32,
    "lateral_meniscus_tear": 0.24,
    "cartilage_defect": 0.30,
    "bone_marrow_edema": 0.28,
    "fracture": 0.16,
    "joint_effusion": 0.38,
    "bakers_cyst": 0.20,
    "patellar_tendinopathy": 0.18,
    "osteoarthritis": 0.30,
}

#: Conditional couplings that a radiologist would expect (label -> (label, probability)).
COUPLINGS = {
    "acl_tear": [("joint_effusion", 0.85)],
    "fracture": [("bone_marrow_edema", 0.90), ("joint_effusion", 0.55)],
    "osteoarthritis": [("joint_effusion", 0.60), ("cartilage_defect", 0.55)],
    "medial_meniscus_tear": [("cartilage_defect", 0.40)],
}


@dataclass
class SynthConfig:
    num_studies: int = 200
    num_slices: int = 20
    size: int = 96
    seed: int = 0
    train_frac: float = 0.70
    val_frac: float = 0.15
    noise: float = 0.035
    preview: int = 4


def _sigmoid(x: np.ndarray, k: float = 14.0) -> np.ndarray:
    return 0.5 * (1.0 + np.tanh(0.5 * k * x))


def _ellipsoid(u, v, cu, cv, ru, rv, scale=1.0, k: float = 14.0) -> np.ndarray:
    radius = np.sqrt(((u - cu) / (ru * scale)) ** 2 + ((v - cv) / (rv * scale)) ** 2)
    return _sigmoid(1.0 - radius, k)


def _grid(shape: tuple[int, int, int]):
    depth, height, width = shape
    t = np.linspace(0.0, 1.0, depth)[:, None, None]
    v = np.linspace(1.0, -1.0, height)[None, :, None]
    u = np.linspace(-1.0, 1.0, width)[None, None, :]
    return t, u, v


def _depth_scale(t: np.ndarray) -> np.ndarray:
    """Shrink structures towards the first/last slice so stacks look volumetric."""
    return np.sqrt(np.clip(1.0 - ((t - 0.5) / 0.82) ** 2, 0.08, 1.0))


MARROW = 0.46
CORTEX = 0.78
CARTILAGE = 0.82
FLUID = 0.88


def _add_bone(volume, u, v, s, outer, inner) -> np.ndarray:
    """Fill an elliptical bone with marrow and paint a cortical rim."""
    bone = _ellipsoid(u, v, *outer, s)
    volume = volume * (1 - bone) + MARROW * bone
    rim = np.clip(bone - _ellipsoid(u, v, *inner, s), 0, 1)
    return volume * (1 - rim) + CORTEX * rim


def _base_phantom(plane: str, shape: tuple[int, int, int]) -> np.ndarray:
    """Soft-tissue / bone / cartilage template for one plane."""
    t, u, v = _grid(shape)
    s = _depth_scale(t)

    volume = 0.22 + 0.06 * _ellipsoid(u, v, 0.0, 0.05, 1.0, 1.0, s)
    volume += 0.05 * _ellipsoid(u, v, 0.0, 0.0, 0.95, 0.95, s) * (
        1 - _ellipsoid(u, v, 0.0, 0.0, 0.85, 0.85, s)
    )

    if plane == "sagittal":
        volume = _add_bone(volume, u, v, s, (0.10, -0.34, 0.52, 0.42), (0.10, -0.34, 0.47, 0.37))
        volume = _add_bone(volume, u, v, s, (0.02, 0.46, 0.46, 0.34), (0.02, 0.46, 0.41, 0.29))
        volume = _add_bone(volume, u, v, s, (-0.60, -0.12, 0.17, 0.26), (-0.60, -0.12, 0.12, 0.21))

        joint = _sigmoid(0.045 - np.abs(v + 0.02), 60) * _ellipsoid(u, v, 0.02, 0.02, 0.62, 0.55, s)
        volume = volume * (1 - 0.75 * joint) + FLUID * 0.75 * joint

        meniscus = _sigmoid(0.055 - np.abs(v + 0.02), 30) * (
            _sigmoid(np.abs(u) - 0.16, 14) * _sigmoid(0.50 - np.abs(u), 14)
        )
        volume = volume * (1 - 0.85 * meniscus) + 0.14 * 0.85 * meniscus

        tendon = _sigmoid(0.035 - np.abs(u + 0.62), 80) * _sigmoid(v + 0.05, 8) * _sigmoid(0.62 - v, 8)
        volume = volume * (1 - 0.8 * tendon) + 0.12 * 0.8 * tendon

        quad = _sigmoid(0.04 - np.abs(u + 0.52), 80) * _sigmoid(-0.30 - v, 10)
        volume = volume * (1 - 0.6 * quad) + 0.16 * 0.6 * quad

    elif plane == "coronal":
        volume = _add_bone(volume, u, v, s, (-0.26, -0.30, 0.30, 0.38), (-0.26, -0.30, 0.25, 0.33))
        volume = _add_bone(volume, u, v, s, (0.26, -0.30, 0.30, 0.38), (0.26, -0.30, 0.25, 0.33))
        volume = _add_bone(volume, u, v, s, (0.0, 0.44, 0.52, 0.32), (0.0, 0.44, 0.47, 0.27))

        joint = _sigmoid(0.05 - np.abs(v + 0.01), 55) * _sigmoid(0.62 - np.abs(u), 20)
        volume = volume * (1 - 0.7 * joint) + FLUID * 0.7 * joint

        meniscus = _sigmoid(0.06 - np.abs(v + 0.01), 28) * (
            _sigmoid(np.abs(u) - 0.10, 12) * _sigmoid(0.58 - np.abs(u), 12)
        )
        volume = volume * (1 - 0.8 * meniscus) + 0.14 * 0.8 * meniscus

        mcl = _sigmoid(0.035 - np.abs(u + 0.78), 80) * _sigmoid(0.40 - np.abs(v + 0.05), 6)
        lcl = _sigmoid(0.035 - np.abs(u - 0.78), 80) * _sigmoid(0.40 - np.abs(v + 0.05), 6)
        for ligament in (mcl, lcl):
            volume = volume * (1 - 0.8 * ligament) + 0.13 * 0.8 * ligament

    else:  # axial
        condyle_l = _ellipsoid(u, v, -0.30, -0.05, 0.32, 0.34, s)
        condyle_m = _ellipsoid(u, v, 0.30, -0.05, 0.32, 0.34, s)
        volume = _add_bone(volume, u, v, s, (-0.30, -0.05, 0.32, 0.34), (-0.30, -0.05, 0.27, 0.29))
        volume = _add_bone(volume, u, v, s, (0.30, -0.05, 0.32, 0.34), (0.30, -0.05, 0.27, 0.29))
        volume = _add_bone(volume, u, v, s, (0.0, -0.62, 0.30, 0.16), (0.0, -0.62, 0.25, 0.11))

        pool = _ellipsoid(u, v, 0.0, 0.10, 0.46, 0.34, s) * _sigmoid(-v - 0.05, 4)
        volume = volume * (1 - 0.6 * pool) + FLUID * 0.6 * pool

        chondral = np.clip(_ellipsoid(u, v, -0.30, -0.05, 0.34, 0.36, s) - condyle_l, 0, 1)
        chondral += np.clip(_ellipsoid(u, v, 0.30, -0.05, 0.34, 0.36, s) - condyle_m, 0, 1)
        volume = volume * (1 - chondral) + CARTILAGE * chondral

    return np.clip(volume, 0.0, 1.0)


def _blob(shape, center, sigma, amplitude: float) -> np.ndarray:
    """Anisotropic 3-D Gaussian used as an ill-defined lesion."""
    depth, height, width = shape
    t, u, v = _grid(shape)
    d = (t - center[0]) / sigma[0]
    y = (v - center[1]) / sigma[1]
    x = (u - center[2]) / sigma[2]
    return amplitude * np.exp(-0.5 * (d ** 2 + y ** 2 + x ** 2))


def _band(shape, axis: str, position: float, thickness: float, amplitude: float) -> np.ndarray:
    """Thin slab, used for fracture lines and cartilage loss."""
    t, u, v = _grid(shape)
    coord = {"d": t, "v": v, "u": u}[axis]
    return amplitude * _sigmoid((thickness - np.abs(coord - position)) / max(thickness, 1e-3) * 6)


def _inject(
    volume: np.ndarray, label: str, rng: np.random.Generator, plane: str
) -> tuple[np.ndarray, np.ndarray]:
    """Add the imaging signature of ``label``; return (volume, slice mask)."""
    shape = volume.shape
    jitter = rng.uniform(-0.05, 0.05, size=3)
    scale = rng.uniform(0.75, 1.3)

    def lesion(center, sigma, amplitude):
        return _blob(shape, np.asarray(center) + jitter, np.asarray(sigma) * scale, amplitude)

    signal = np.zeros(shape, dtype=np.float32)
    dark = False

    if label == "acl_tear":
        signal += lesion((0.50, 0.05, 0.00), (0.13, 0.07, 0.05), 0.34)
        signal += _band(shape, "u", 0.0 + jitter[2], 0.03, 0.10) * _ellipsoid(
            *_grid(shape)[1:], 0.0, 0.02, 0.30, 0.20, 1.0
        )
    elif label == "mcl_injury":
        signal += lesion((0.50, 0.00, -0.76), (0.16, 0.20, 0.06), 0.32)
    elif label == "lcl_injury":
        signal += lesion((0.50, 0.00, 0.76), (0.16, 0.20, 0.06), 0.32)
    elif label == "medial_meniscus_tear":
        side = -0.30 if plane == "coronal" else -0.34
        signal += lesion((0.52, 0.00, side), (0.12, 0.05, 0.09), 0.36)
    elif label == "lateral_meniscus_tear":
        side = 0.30 if plane == "coronal" else 0.34
        signal += lesion((0.52, 0.00, side), (0.12, 0.05, 0.09), 0.36)
    elif label == "cartilage_defect":
        signal += lesion((0.50, 0.02, -0.18), (0.14, 0.04, 0.07), 0.30)
        dark = True
    elif label == "bone_marrow_edema":
        signal += lesion((0.38, -0.28, 0.12), (0.22, 0.16, 0.14), 0.30)
    elif label == "fracture":
        signal += _band(shape, "v", -0.12 + jitter[1], 0.025, 0.20) * _ellipsoid(
            *_grid(shape)[1:], 0.05, -0.10, 0.52, 0.40, 1.0
        )
        signal += lesion((0.42, -0.16, 0.05), (0.20, 0.12, 0.10), 0.26)
        dark = True
    elif label == "joint_effusion":
        if plane == "axial":
            signal += lesion((0.50, 0.10, 0.00), (0.26, 0.20, 0.24), 0.42)
        else:
            signal += lesion((0.30, 0.32, 0.02), (0.24, 0.16, 0.18), 0.40)
    elif label == "bakers_cyst":
        signal += lesion((0.52, 0.62, -0.30), (0.14, 0.10, 0.10), 0.44)
    elif label == "patellar_tendinopathy":
        signal += lesion((0.55, 0.10, -0.60), (0.18, 0.16, 0.05), 0.32)
    elif label == "osteoarthritis":
        signal += lesion((0.50, 0.02, 0.20), (0.20, 0.05, 0.14), 0.20)
        signal += lesion((0.52, 0.10, -0.44), (0.12, 0.08, 0.08), 0.16)
        signal += lesion((0.55, 0.02, 0.44), (0.12, 0.08, 0.08), 0.16)
        dark = True

    volume = np.clip(volume - signal if dark else volume + signal, 0.0, 1.0)
    mask = (signal > 0.35 * float(signal.max() + 1e-6)).astype(np.uint8)
    return volume, mask


def _sample_labels(rng: np.random.Generator) -> np.ndarray:
    labels = np.zeros(NUM_LABELS, dtype=np.int64)
    for index, label in enumerate(LABELS):
        labels[index] = int(rng.random() < PREVALENCE[label])
    for source, targets in COUPLINGS.items():
        if labels[LABELS.index(source)] == 0:
            continue
        for target, probability in targets:
            if rng.random() < probability:
                labels[LABELS.index(target)] = 1
    if labels.sum() == 0 and rng.random() < 0.7:  # keep a few truly normal studies
        labels[rng.integers(0, NUM_LABELS)] = 1
    return labels


def _render_sequence(
    plane: str, labels: np.ndarray, rng: np.random.Generator, shape, noise: float
) -> tuple[np.ndarray, np.ndarray]:
    volume = _base_phantom(plane, shape)
    masks = np.zeros((shape[0], NUM_LABELS), dtype=np.uint8)
    for index, finding in enumerate(FINDINGS):
        if labels[index] == 0:
            continue
        sequence_key = SEQUENCE_KEYS[0] if plane == "sagittal" else (
            SEQUENCE_KEYS[1] if plane == "coronal" else SEQUENCE_KEYS[2]
        )
        if sequence_key not in finding.sequences:
            continue
        volume, mask = _inject(volume, finding.key, rng, plane)
        masks[:, index] = mask.any(axis=(1, 2)).astype(np.uint8)

    bias = 1.0 + 0.18 * gaussian_filter(rng.normal(size=shape), sigma=6.0)
    volume = np.clip(volume * bias, 0.0, 1.0)
    volume = volume + rng.normal(scale=noise, size=shape)
    volume = np.abs(volume + 1j * rng.normal(scale=noise * 0.6, size=shape))  # Rician-like
    return np.clip(volume, 0.0, 1.5).astype(np.float32), masks


def generate_dataset(out_dir: str | Path, config: SynthConfig | None = None) -> pd.DataFrame:
    """Write a complete synthetic dataset (studies, labels, splits, masks)."""
    config = config or SynthConfig()
    out_dir = Path(out_dir)
    studies_dir = ensure_dir(out_dir / "studies")
    rng = np.random.default_rng(config.seed)
    shape = (config.num_slices, config.size, config.size)

    rows = []
    for index in range(config.num_studies):
        study_id = f"synth_{index:04d}"
        study_dir = ensure_dir(studies_dir / study_id)
        labels = _sample_labels(rng)
        masks = {}
        for plane, key in zip(("sagittal", "coronal", "axial"), SEQUENCE_KEYS, strict=True):
            volume, sequence_masks = _render_sequence(plane, labels, rng, shape, config.noise)
            # store as int16, the way a scanner would hand us the data
            write_nifti(study_dir / f"{key}.nii.gz", np.round(volume * 1000).astype(np.int16))
            masks[key] = sequence_masks
        np.savez_compressed(study_dir / "masks.npz", **masks)
        rows.append({"study_id": study_id, **dict(zip(LABELS, labels.tolist(), strict=True))})
        if (index + 1) % 50 == 0:
            LOGGER.info("generated %d/%d studies", index + 1, config.num_studies)

    labels_frame = pd.DataFrame(rows)
    labels_frame.to_csv(out_dir / "labels.csv", index=False)

    order = rng.permutation(len(labels_frame))
    num_train = int(round(config.train_frac * len(order)))
    num_val = int(round(config.val_frac * len(order)))
    split = np.array(["train"] * len(order), dtype=object)
    split[order[num_train:num_train + num_val]] = "val"
    split[order[num_train + num_val:]] = "test"
    pd.DataFrame({"study_id": labels_frame["study_id"], "split": split}).to_csv(
        out_dir / "splits.csv", index=False
    )

    write_json(
        out_dir / "dataset.json",
        {
            "kind": "synthetic",
            "num_studies": config.num_studies,
            "shape": list(shape),
            "sequences": list(SEQUENCE_KEYS),
            "labels": list(LABELS),
            "prevalence": labels_frame[list(LABELS)].mean().round(3).to_dict(),
            "warning": "Phantom data for pipeline validation only - not clinical data.",
        },
    )
    LOGGER.info("synthetic dataset written to %s", out_dir)
    return labels_frame


def save_preview(dataset_dir: str | Path, out_path: str | Path, num_studies: int = 4) -> Path:
    """Save a PNG contact sheet of the phantoms (used in the README)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from knee_mri.io import load_study

    dataset_dir = Path(dataset_dir)
    studies = sorted((dataset_dir / "studies").iterdir())[:num_studies]
    figure, axes = plt.subplots(len(studies), len(SEQUENCE_KEYS), figsize=(3.0 * len(SEQUENCE_KEYS), 2.6 * len(studies)))
    axes = np.atleast_2d(axes)
    for row, study_dir in enumerate(studies):
        study = load_study(study_dir)
        for column, key in enumerate(SEQUENCE_KEYS):
            axis = axes[row, column]
            axis.axis("off")
            if key in study.series:
                volume = study.series[key]
                axis.imshow(volume[volume.shape[0] // 2], cmap="gray")
            if row == 0:
                axis.set_title(key.replace("_", " "))
        axes[row, 0].set_ylabel(study.study_id, fontsize=8)
    figure.tight_layout()
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(out_path, dpi=110, bbox_inches="tight")
    plt.close(figure)
    return out_path
