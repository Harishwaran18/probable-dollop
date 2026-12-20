"""Competition-ready submission writers and validators."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from knee_mri.labels import LABELS


def submission_frame(
    study_ids: list[str],
    probabilities: np.ndarray,
    labels: tuple[str, ...] = LABELS,
    wide: bool = False,
    thresholds: dict[str, float] | None = None,
) -> pd.DataFrame:
    """Build a submission table.

    ``wide=False`` (default) emits the long ``row_id, probability`` format used
    by Kaggle multi-label competitions; ``wide=True`` emits one column per
    finding, which is friendlier for downstream tooling. With ``thresholds``
    the wide format also carries the binarised decision.
    """
    probabilities = np.asarray(probabilities, dtype=float)
    if probabilities.shape != (len(study_ids), len(labels)):
        raise ValueError(
            f"expected probabilities of shape {(len(study_ids), len(labels))}, got {probabilities.shape}"
        )

    if wide:
        frame = pd.DataFrame(probabilities, columns=list(labels))
        frame.insert(0, "study_id", study_ids)
        if thresholds:
            for label in labels:
                frame[f"{label}_positive"] = (
                    frame[label].to_numpy() >= float(thresholds.get(label, 0.5))
                ).astype(int)
        return frame

    rows = []
    for study_id, scores in zip(study_ids, probabilities, strict=True):
        for label, score in zip(labels, scores, strict=True):
            rows.append({"row_id": f"{study_id}_{label}", "probability": float(np.clip(score, 0.0, 1.0))})
    return pd.DataFrame(rows)


def write_submission(
    study_ids: list[str],
    probabilities: np.ndarray,
    path: str | Path,
    labels: tuple[str, ...] = LABELS,
    wide: bool = False,
    thresholds: dict[str, float] | None = None,
) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    frame = submission_frame(study_ids, probabilities, labels, wide=wide, thresholds=thresholds)
    frame.to_csv(path, index=False, float_format="%.6f")
    return path


def validate_submission(
    path: str | Path,
    expected_studies: list[str] | None = None,
    labels: tuple[str, ...] = LABELS,
) -> dict[str, object]:
    """Check the structural contract of a submission file."""
    frame = pd.read_csv(path)
    problems: list[str] = []

    if "row_id" in frame.columns:
        if "probability" not in frame.columns:
            problems.append("missing 'probability' column")
        else:
            values = frame["probability"].to_numpy(dtype=float)
            if not np.isfinite(values).all():
                problems.append("non-finite probabilities")
            if values.min() < 0 or values.max() > 1:
                problems.append("probabilities outside [0, 1]")
            if frame["row_id"].duplicated().any():
                problems.append("duplicate row_id values")
        if expected_studies is not None:
            expected = {f"{study}_{label}" for study in expected_studies for label in labels}
            missing = expected - set(frame["row_id"])
            extra = set(frame["row_id"]) - expected
            if missing:
                problems.append(f"{len(missing)} missing row_id values")
            if extra:
                problems.append(f"{len(extra)} unexpected row_id values")
    elif "study_id" in frame.columns:
        missing = [label for label in labels if label not in frame.columns]
        if missing:
            problems.append(f"missing label columns: {missing}")
        if expected_studies is not None and set(expected_studies) != set(frame["study_id"]):
            problems.append("study_id set does not match the expected studies")
    else:
        problems.append("expected either 'row_id' or 'study_id' columns")

    return {
        "path": str(path),
        "rows": int(len(frame)),
        "columns": list(frame.columns),
        "valid": not problems,
        "problems": problems,
    }
