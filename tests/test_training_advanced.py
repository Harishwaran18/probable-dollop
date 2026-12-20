"""Augmentation, TTA and cross-validation plumbing."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import torch

from knee_mri.config import Config
from knee_mri.cv import cross_validate, fold_indices
from knee_mri.data import KneeStudyDataset
from knee_mri.infer import predict_index, tta_views
from knee_mri.preprocess import load_cache_index

REPO_ROOT = __import__("pathlib").Path(__file__).resolve().parents[1]


def test_folds_are_disjoint_and_cover_every_study():
    index = pd.DataFrame({"study_id": [f"s{i}" for i in range(23)]})
    splits = fold_indices(index, 5, seed=7)
    assert len(splits) == 5
    val_rows = np.concatenate([val for _, val in splits])
    assert len(val_rows) == len(index)
    assert len(np.unique(val_rows)) == len(index)
    for train_rows, val_rows in splits:
        assert not set(train_rows) & set(val_rows)
        assert len(train_rows) + len(val_rows) == len(index)


def test_too_many_folds_is_an_error():
    index = pd.DataFrame({"study_id": ["a", "b"]})
    with pytest.raises(ValueError, match="cannot make 5 folds"):
        fold_indices(index, 5, seed=0)


def test_sequence_dropout_masks_the_sequence_it_empties(tmp_path, tiny_dataset):
    index = load_cache_index(tiny_dataset["cache"]).head(4)
    dataset = KneeStudyDataset(
        tiny_dataset["cache"], index, train=True, seq_dropout=1.0, seed=5, intensity_jitter=0.0
    )
    for item in range(len(dataset)):
        sample = dataset[item]
        present = sample["seq_mask"].numpy()
        assert present.sum() == 2, "exactly one of three sequences should be dropped"
        for channel, flag in enumerate(present):
            if flag == 0:
                assert np.allclose(sample["image"][channel].numpy(), 0.0)


def test_slice_dropout_zeroes_a_contiguous_band(tiny_dataset):
    index = load_cache_index(tiny_dataset["cache"]).head(2)
    dataset = KneeStudyDataset(
        tiny_dataset["cache"],
        index,
        train=True,
        slice_dropout=1.0,
        seed=2,
        intensity_jitter=0.0,
        noise_sigma=0.0,
    )
    sample = dataset[0]["image"].numpy()
    per_slice = np.abs(sample).sum(axis=(0, 2, 3))
    assert (per_slice == 0).sum() >= 1
    assert (per_slice > 0).sum() >= 1


def test_affine_augmentation_preserves_shape_and_range(tiny_dataset):
    index = load_cache_index(tiny_dataset["cache"]).head(2)
    dataset = KneeStudyDataset(
        tiny_dataset["cache"],
        index,
        train=True,
        rotation=20.0,
        scale=0.2,
        translate=0.1,
        seed=4,
        noise_sigma=0.0,
    )
    sample = dataset[0]["image"].numpy()
    assert sample.shape == (3, 10, 40, 40)
    assert sample.min() >= 0.0 and sample.max() <= 1.0


def test_tta_views_are_deterministic_and_clamped():
    image = torch.rand(2, 3, 4, 16, 16)
    views = tta_views(image, 4)
    assert len(views) == 4
    assert torch.equal(views[0], image)
    assert len(tta_views(image, 99)) == 4
    for view in views:
        assert view.min() >= 0.0 and view.max() <= 1.0


def test_predict_index_with_tta_keeps_shapes(tiny_checkpoint, tiny_dataset):
    from knee_mri.infer import load_model

    model, _ = load_model(tiny_checkpoint)
    index = load_cache_index(tiny_dataset["cache"]).head(3)
    plain = predict_index(model, tiny_dataset["cache"], index, tta=1)
    augmented = predict_index(model, tiny_dataset["cache"], index, tta=3)
    assert plain["probabilities"].shape == augmented["probabilities"].shape == (3, 12)
    assert np.all((augmented["probabilities"] >= 0) & (augmented["probabilities"] <= 1))
    assert augmented["tta"] == 3


def test_cross_validation_writes_oof_metrics_and_submission(tiny_dataset, tmp_path):
    config = Config.load(REPO_ROOT / "configs" / "quick.yaml")
    config = config.override(
        data__cache_dir=str(tiny_dataset["cache"]),
        data__rotation=0.0,
        data__slice_dropout=0.0,
        data__seq_dropout=0.0,
        model__width=8,
        train__epochs=1,
        train__batch_size=4,
        train__warmup_epochs=0,
        train__tta=2,
    )
    config.seed = 3
    summary = cross_validate(config, folds=2, out_dir=tmp_path / "cv")

    assert summary["folds"] == 2
    assert len(summary["checkpoints"]) == 2
    assert 0.0 <= summary["oof_macro_auc"] <= 1.0
    for name in ("oof_metrics.json", "thresholds.json", "cv_summary.json", "oof_predictions.csv"):
        assert (tmp_path / "cv" / name).exists()
    assert summary["submission_valid"] is True
    from knee_mri.data import split_index

    test_index = split_index(load_cache_index(tiny_dataset["cache"]), "test")
    assert summary["submission_rows"] == len(test_index) * 12  # one row per finding per study

    # Regression: OOF probabilities must stay paired with their own labels.
    from knee_mri.metrics import evaluate

    label_index = load_cache_index(tiny_dataset["cache"]).set_index("study_id")
    oof = pd.read_csv(tmp_path / "cv" / "oof_predictions.csv")
    truth = label_index.loc[oof["study_id"]][list(oof.columns[1:])].to_numpy()
    recomputed = evaluate(truth, oof[list(oof.columns[1:])].to_numpy())
    # CSV rounding to 6 decimals shifts the AUC slightly; misaligned rows shift it a lot.
    assert np.isclose(
        recomputed["macro_auc"], summary["oof_macro_auc"], atol=1e-2, equal_nan=True
    )
