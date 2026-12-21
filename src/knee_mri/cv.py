"""Cross-validation: K folds, out-of-fold thresholds, ensembled submission.

A single train/val split gives a noisy validation AUC and thresholds that are
tuned on the same data used for early stopping. K-fold fixes both: every study
is scored exactly once by a model that never saw it, thresholds are tuned on
those out-of-fold predictions, and the test predictions are averaged over all
fold models.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

from knee_mri.config import Config
from knee_mri.data import label_matrix
from knee_mri.device import resolve_device
from knee_mri.infer import load_model, predict_cache, predict_index
from knee_mri.labels import LABELS
from knee_mri.metrics import evaluate, format_report
from knee_mri.preprocess import load_cache_index
from knee_mri.stratify import iterative_stratification
from knee_mri.submission import validate_submission, write_submission
from knee_mri.train import train
from knee_mri.utils import ensure_dir, get_logger, write_json

LOGGER = get_logger(__name__)


def fold_indices(index: pd.DataFrame, folds: int, seed: int) -> list[tuple[np.ndarray, np.ndarray]]:
    """K-fold over studies, stratified per finding when labels are available.

    Rare findings are the reason this exists: with uniform shuffling a label
    seen 15 times can land twice in one fold and never in another, which makes
    the per-fold AUC and the out-of-fold thresholds unstable.
    """
    folds = max(2, int(folds))
    if folds > len(index):
        raise ValueError(f"cannot make {folds} folds from {len(index)} studies")

    if set(LABELS).issubset(index.columns):
        matrix = index[list(LABELS)].to_numpy(dtype=int)
        folds_out = []
        for val_rows in iterative_stratification(matrix, folds, seed=seed):
            mask = np.ones(len(index), dtype=bool)
            mask[val_rows] = False
            folds_out.append((np.flatnonzero(mask), val_rows))
        return folds_out

    splitter = KFold(n_splits=folds, shuffle=True, random_state=seed)
    return [(train_rows, val_rows) for train_rows, val_rows in splitter.split(np.arange(len(index)))]


def _oof_frame(study_ids: list[str], probabilities: np.ndarray) -> pd.DataFrame:
    frame = pd.DataFrame(probabilities, columns=list(LABELS))
    frame.insert(0, "study_id", study_ids)
    return frame


def cross_validate(
    config: Config,
    folds: int = 5,
    out_dir: str | Path | None = None,
    tta: int | None = None,
    predict_test: bool = True,
) -> dict[str, object]:
    """Train ``folds`` models, tune thresholds out-of-fold, write a submission."""
    out_dir = ensure_dir(out_dir or config.train.out_dir)
    device = resolve_device(config.train.device)
    index = load_cache_index(config.data.cache_dir)

    # Cross-validate on every labelled study that is not the held-out test split.
    if "split" in index.columns and (index["split"] == "test").any():
        pool = index[index["split"] != "test"].reset_index(drop=True)
    else:
        pool = index.reset_index(drop=True)
    LOGGER.info("cross-validation on %d studies, %d folds", len(pool), folds)

    folds = max(2, int(folds))
    splits = fold_indices(pool, folds, config.seed)
    tta = int(tta if tta is not None else config.train.tta)

    oof_ids: list[str] = []
    oof_probabilities = np.zeros((len(pool), len(LABELS)), dtype=float)
    fold_reports: list[dict[str, object]] = []
    checkpoints: list[str] = []

    for fold, (train_rows, val_rows) in enumerate(splits):
        fold_dir = Path(out_dir) / f"fold{fold}"
        LOGGER.info(
            "fold %d/%d | train=%d val=%d", fold + 1, folds, len(train_rows), len(val_rows)
        )
        fold_config = config.override(train__out_dir=str(fold_dir))
        result = train(
            fold_config,
            train_index=pool.iloc[train_rows],
            val_index=pool.iloc[val_rows],
            index=index,
            report_splits=(),
        )
        checkpoint = str(result["checkpoint"])
        checkpoints.append(checkpoint)

        model, _ = load_model(checkpoint, device=device)
        prediction = predict_index(
            model, config.data.cache_dir, pool.iloc[val_rows], tta=tta, device=device
        )
        oof_probabilities[val_rows] = prediction["probabilities"]
        oof_ids.extend(prediction["study_ids"])

        report = evaluate(label_matrix(pool.iloc[val_rows]), prediction["probabilities"])
        report["fold"] = fold
        fold_reports.append(
            {
                "fold": fold,
                "macro_auc": float(report["macro_auc"]),
                "macro_f1": float(report["macro_f1"]),
                "mean_average_precision": float(report["mean_average_precision"]),
                "checkpoint": checkpoint,
            }
        )
        LOGGER.info(
            "fold %d | macro AUC %.4f | macro F1 %.4f", fold, report["macro_auc"], report["macro_f1"]
        )

    # Predictions were written at their pool positions, so they already line up
    # with `pool` - sorting here would silently pair probabilities with the
    # wrong labels and push the OOF AUC towards chance.
    expected = set(pool["study_id"].astype(str))
    if set(oof_ids) != expected:
        raise RuntimeError("out-of-fold predictions do not cover the study pool exactly")
    oof_study_ids = list(pool["study_id"].astype(str))

    oof_report = evaluate(label_matrix(pool), oof_probabilities)
    oof_report["split"] = "oof"
    LOGGER.info("\n%s", format_report(oof_report))

    thresholds = dict(oof_report["thresholds"])
    write_json(Path(out_dir) / "thresholds.json", {"thresholds": thresholds, "tta": tta})
    write_json(Path(out_dir) / "oof_metrics.json", oof_report)
    _oof_frame(oof_study_ids, oof_probabilities).to_csv(
        Path(out_dir) / "oof_predictions.csv", index=False, float_format="%.6f"
    )

    summary: dict[str, object] = {
        "folds": folds,
        "oof_macro_auc": float(oof_report["macro_auc"]),
        "oof_macro_f1": float(oof_report["macro_f1"]),
        "oof_mean_average_precision": float(oof_report["mean_average_precision"]),
        "fold_reports": fold_reports,
        "checkpoints": checkpoints,
        "tta": tta,
    }

    if predict_test:
        test_probabilities, test_ids = _ensemble_test_predictions(
            checkpoints, config, tta=tta, out_dir=Path(out_dir)
        )
        if test_ids:
            submission_path = write_submission(
                test_ids, test_probabilities, Path(out_dir) / "submission.csv"
            )
            validation = validate_submission(submission_path, expected_studies=test_ids)
            summary["submission"] = str(submission_path)
            summary["submission_rows"] = validation["rows"]
            summary["submission_valid"] = validation["valid"]
            LOGGER.info("submission: %s (%d rows)", submission_path, validation["rows"])

    write_json(Path(out_dir) / "cv_summary.json", summary)
    return summary


def _ensemble_test_predictions(
    checkpoints: list[str],
    config: Config,
    tta: int,
    out_dir: Path,
) -> tuple[np.ndarray, list[str]]:
    """Average the fold models over the held-out test split."""
    device = resolve_device(config.train.device)
    total: np.ndarray | None = None
    study_ids: list[str] = []
    used = 0
    for checkpoint in checkpoints:
        model, _ = load_model(checkpoint, device=device)
        try:
            prediction = predict_cache(
                model, config.data.cache_dir, split="test", tta=tta, device=device
            )
        except ValueError:
            LOGGER.warning("no test split in the cache - skipping ensemble submission")
            return np.zeros((0, len(LABELS))), []
        if total is None:
            total = prediction["probabilities"].copy()
            study_ids = list(prediction["study_ids"])
        else:
            total += prediction["probabilities"]
        used += 1
        np.save(out_dir / f"test_probs_{Path(checkpoint).parent.name}.npy", prediction["probabilities"])
    if total is None or used == 0:
        return np.zeros((0, len(LABELS))), []
    return total / used, study_ids
