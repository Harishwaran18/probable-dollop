"""Inference: load a checkpoint and score raw studies or a prepared cache."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch

from knee_mri.data import KneeStudyDataset, make_loader
from knee_mri.io import discover_study_dirs, load_study
from knee_mri.labels import LABELS, NUM_LABELS, SEQUENCE_KEYS
from knee_mri.models import build_model
from knee_mri.preprocess import PreparedStudy, prepare_study
from knee_mri.utils import get_logger

LOGGER = get_logger(__name__)


def load_model(path: str | Path, device: str | torch.device = "cpu") -> tuple[torch.nn.Module, dict]:
    """Rebuild the network described by a checkpoint and load its weights."""
    device = torch.device(device)
    checkpoint = torch.load(Path(path), map_location=device, weights_only=False)
    kwargs = dict(checkpoint.get("model_kwargs") or {})
    model = build_model(
        width=int(kwargs.get("width", 32)),
        dropout=float(kwargs.get("dropout", 0.2)),
        sequence_embedding=bool(kwargs.get("sequence_embedding", True)),
        backbone=str(kwargs.get("backbone", "scratch")),
    )
    model.load_state_dict(checkpoint["model_state"])
    model.to(device).eval()
    return model, checkpoint


def _batch_prepared(prepared: list[PreparedStudy]) -> tuple[torch.Tensor, torch.Tensor]:
    images = np.stack([item.volume for item in prepared]).astype(np.float32) / 255.0
    present = np.stack([item.present for item in prepared]).astype(np.float32)
    return torch.from_numpy(images), torch.from_numpy(present)


@torch.no_grad()
def predict_studies(
    model: torch.nn.Module,
    prepared: list[PreparedStudy],
    device: str | torch.device = "cpu",
    batch_size: int = 8,
) -> dict[str, object]:
    """Score already-preprocessed studies."""
    device = torch.device(device)
    model.eval()
    probabilities, attentions = [], []
    for start in range(0, len(prepared), batch_size):
        chunk = prepared[start : start + batch_size]
        images, present = _batch_prepared(chunk)
        outputs = model(images.to(device), present.to(device))
        probabilities.append(torch.sigmoid(outputs["logits"]).cpu().numpy())
        attentions.append(outputs["attention"].cpu().numpy())
    return {
        "study_ids": [item.study_id for item in prepared],
        "probabilities": np.concatenate(probabilities) if probabilities else np.zeros((0, NUM_LABELS)),
        "attention": np.concatenate(attentions) if attentions else np.zeros((0, len(SEQUENCE_KEYS), 0)),
    }


def predict_dirs(
    model: torch.nn.Module,
    study_dirs: list[Path],
    image_size: int,
    num_slices: int,
    device: str | torch.device = "cpu",
    batch_size: int = 8,
) -> dict[str, object]:
    """Load raw study directories, preprocess them and score them."""
    prepared = []
    for study_dir in study_dirs:
        study = load_study(study_dir)
        prepared.append(prepare_study(study, image_size=image_size, num_slices=num_slices))
    return predict_studies(model, prepared, device=device, batch_size=batch_size)


TTA_GAMMAS = (1.0, 0.85, 1.15, 1.30)


def tta_views(image: torch.Tensor, tta: int = 1) -> list[torch.Tensor]:
    """Deterministic intensity views used for test-time augmentation.

    Gamma changes mimic the scanner-to-scanner contrast variation that a model
    trained on one site has to survive. No geometric views: they would move
    anatomy relative to labels that are already only loosely localised.
    """
    tta = max(1, min(int(tta), len(TTA_GAMMAS)))
    return [image if gamma == 1.0 else image.clamp(0.0, 1.0) ** gamma for gamma in TTA_GAMMAS[:tta]]


def predict_cache(
    model: torch.nn.Module,
    cache_dir: str | Path,
    split: str | None = "test",
    batch_size: int = 8,
    device: str | torch.device = "cpu",
    tta: int = 1,
) -> dict[str, object]:
    """Score every study of a prepared cache split, optionally with TTA."""
    from knee_mri.data import split_index
    from knee_mri.preprocess import load_cache_index

    index = split_index(load_cache_index(cache_dir), split)
    return predict_index(
        model, cache_dir, index, batch_size=batch_size, device=device, tta=tta
    )


def predict_index(
    model: torch.nn.Module,
    cache_dir: str | Path,
    index: pd.DataFrame,
    batch_size: int = 8,
    device: str | torch.device = "cpu",
    tta: int = 1,
) -> dict[str, object]:
    """Score an arbitrary set of cached studies (used by cross-validation)."""
    device = torch.device(device)
    dataset = KneeStudyDataset(cache_dir, index, train=False)
    loader = make_loader(dataset, batch_size, shuffle=False, device=device)
    model.eval()

    probabilities, attentions, study_ids = [], [], []
    with torch.no_grad():
        for batch in loader:
            image = batch["image"].to(device, non_blocking=True)
            seq_mask = batch["seq_mask"].to(device, non_blocking=True)
            views = tta_views(image, tta)
            averaged = None
            for view in views:
                outputs = model(view, seq_mask)
                probability = torch.sigmoid(outputs["logits"])
                averaged = probability if averaged is None else averaged + probability
                if view is views[0]:
                    attentions.append(outputs["attention"].cpu().numpy())
            probabilities.append((averaged / len(views)).cpu().numpy())
            study_ids.extend(list(batch["study_id"]))
    return {
        "study_ids": study_ids,
        "probabilities": np.concatenate(probabilities) if probabilities else np.zeros((0, NUM_LABELS)),
        "attention": np.concatenate(attentions) if attentions else np.zeros((0, len(SEQUENCE_KEYS), 0)),
        "index": index,
        "tta": int(tta),
    }


def probabilities_frame(study_ids: list[str], probabilities: np.ndarray) -> pd.DataFrame:
    frame = pd.DataFrame(probabilities, columns=list(LABELS))
    frame.insert(0, "study_id", study_ids)
    return frame


def findings_for_study(
    probabilities: np.ndarray,
    thresholds: dict[str, float] | None = None,
    labels: tuple[str, ...] = LABELS,
) -> list[dict[str, object]]:
    """Turn one probability vector into a ranked, human-readable finding list."""
    from knee_mri.labels import display_name

    rows = []
    for index, label in enumerate(labels):
        probability = float(probabilities[index])
        threshold = float((thresholds or {}).get(label, 0.5))
        rows.append(
            {
                "label": label,
                "name": display_name(label),
                "probability": probability,
                "threshold": threshold,
                "positive": probability >= threshold,
            }
        )
    return sorted(rows, key=lambda row: -row["probability"])


def resolve_input(path: str | Path) -> list[Path]:
    """Accept a study directory, a dataset root, or a directory of studies."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)
    if any((path / f"{key}{suffix}").exists() for key in SEQUENCE_KEYS for suffix in (".nii.gz", ".nii", ".npy")):
        return [path]
    if any((path / key).is_dir() for key in SEQUENCE_KEYS):
        return [path]
    return discover_study_dirs(path)
