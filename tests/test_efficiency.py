"""Tests for the efficiency stack: EMA, CUDA flags, mmap cache, ONNX export."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from torch import nn

from knee_mri.data import KneeStudyDataset, split_index
from knee_mri.ema import ModelEMA
from knee_mri.export import (
    checkpoint_shapes,
    export_onnx,
    export_torchscript,
    torchscript_available,
    verify_onnx,
)
from knee_mri.nvidia import configure_cuda, cuda_flags
from knee_mri.preprocess import load_cache_index, load_prepared


def _linear() -> nn.Module:
    torch.manual_seed(0)
    return nn.Sequential(nn.Linear(4, 4), nn.ReLU(), nn.Linear(4, 1))


def test_ema_tracks_a_constant_model():
    model = _linear()
    ema = ModelEMA(model, decay=0.9, warmup_steps=0)
    for _ in range(50):
        ema.update(model)
    shadow = ema.module.state_dict()
    current = model.state_dict()
    for key, averaged in shadow.items():
        assert torch.allclose(averaged, current[key], atol=1e-6)


def test_ema_lags_a_moving_model():
    model = _linear()
    ema = ModelEMA(model, decay=0.9, warmup_steps=0)
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.add_(1.0)
    ema.update(model)
    shadow = ema.module.state_dict()
    current = model.state_dict()
    # shadow = 0.9 * old + 0.1 * new, so it trails the new weights by 0.9 of the step
    distance = [(shadow[key] - current[key]).abs().max().item() for key in shadow]
    assert max(distance) == pytest.approx(0.9, abs=1e-6)


def test_ema_warmup_starts_close_to_the_model():
    model = _linear()
    ema = ModelEMA(model, decay=0.9999, warmup_steps=200)
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.add_(2.0)
    ema.update(model)
    # the warmup decay is 2/11, not 0.9999, so the shadow follows the jump
    first = (ema.module[0].weight - model[0].weight).abs().max().item()
    assert first == pytest.approx(2.0 * 2.0 / 11.0, abs=1e-5)


def test_ema_state_dict_roundtrip():
    model = _linear()
    ema = ModelEMA(model, decay=0.5, warmup_steps=0)
    ema.update(model)
    saved = ema.state_dict()
    clone = ModelEMA(_linear(), decay=0.5, warmup_steps=0)
    clone.load_state_dict(saved)
    for key, right in ema.module.state_dict().items():
        assert torch.equal(clone.module.state_dict()[key], right)


def test_ema_rejects_invalid_decay():
    with pytest.raises(ValueError):
        ModelEMA(_linear(), decay=0.0)


def test_configure_cuda_is_a_noop_on_cpu():
    flags = configure_cuda(torch.device("cpu"), tf32=True)
    assert flags["cuda"] is False
    assert flags["tf32"] is False
    assert set(cuda_flags()) >= {"tf32", "cudnn_benchmark", "cuda_available"}


def test_mmap_and_copy_loads_agree(tiny_dataset):
    cache = tiny_dataset["cache"]
    index = split_index(load_cache_index(cache), "train").head(2)
    copied = KneeStudyDataset(cache, index, train=False, mmap=False)
    mapped = KneeStudyDataset(cache, index, train=False, mmap=True)
    for i in range(len(index)):
        left, right = copied[i], mapped[i]
        assert torch.equal(left["image"], right["image"])
        assert torch.equal(left["seq_mask"], right["seq_mask"])


def test_flat_cache_is_mmap_able(tiny_dataset, tmp_path):
    from knee_mri.preprocess import build_cache, cache_path

    flat = build_cache(
        tiny_dataset["data"],
        tmp_path / "flat",
        image_size=40,
        num_slices=10,
        compress=False,
    )
    study_id = str(flat.iloc[0]["study_id"])
    path = cache_path(tmp_path / "flat", study_id)
    assert path.with_suffix(".npy").exists()

    mapped = load_prepared(path, mmap=True)
    copied = load_prepared(path, mmap=False)
    assert isinstance(mapped["vol"], np.memmap)
    assert np.array_equal(mapped["vol"], copied["vol"])
    assert np.array_equal(mapped["present"], copied["present"])


def test_compressed_cache_still_reads_with_mmap_flag(tiny_dataset):
    from knee_mri.preprocess import cache_path

    cache = tiny_dataset["cache"]
    study_id = str(load_cache_index(cache).iloc[0]["study_id"])
    payload = load_prepared(cache_path(cache, study_id), mmap=True)
    assert payload["vol"].shape[0] == 3
    assert not isinstance(payload["vol"], np.memmap)


def test_export_onnx_matches_pytorch(tiny_checkpoint, tmp_path):
    pytest.importorskip("onnxruntime")
    out = export_onnx(tiny_checkpoint, tmp_path / "model.onnx")
    assert out.exists() and out.stat().st_size > 0
    diff = verify_onnx(out, tiny_checkpoint)
    assert diff["max_abs_diff"] < 1e-4
    assert diff["max_prob_diff"] < 1e-4


def test_export_torchscript_roundtrip(tiny_checkpoint, tmp_path):
    if not torchscript_available():
        pytest.skip("this torch build ships no TorchScript tracer")
    image_size, num_slices = checkpoint_shapes(tiny_checkpoint)
    out = export_torchscript(tiny_checkpoint, tmp_path / "model.pt")
    scripted = torch.jit.load(str(out))
    image = torch.zeros(2, 3, num_slices, image_size, image_size)
    mask = torch.ones(2, 3)
    logits, attention = scripted(image, mask)
    assert logits.shape == (2, 12)
    assert attention.shape == (2, 3, num_slices)


def test_checkpoint_shapes_reads_the_training_config(tiny_checkpoint):
    # conftest builds the tiny cache at 40 px with 10 slices
    assert checkpoint_shapes(tiny_checkpoint) == (40, 10)


def test_train_with_ema_records_both_scores(tiny_dataset, tmp_path):
    from pathlib import Path

    from knee_mri.config import Config
    from knee_mri.train import train

    repo_root = Path(__file__).resolve().parents[1]
    config = Config.load(repo_root / "configs" / "quick.yaml").override(
        data__cache_dir=str(tiny_dataset["cache"]),
        data__image_size=40,
        data__num_slices=10,
        model__width=8,
        train__out_dir=str(tmp_path / "ema"),
        train__epochs=1,
        train__batch_size=4,
        train__warmup_epochs=0,
        train__ema_decay=0.9,
        train__device="cpu",
    )
    result = train(config)
    checkpoint = torch.load(result["checkpoint"], map_location="cpu", weights_only=False)
    assert checkpoint["ema_state"] is not None
    assert checkpoint["weights"] in {"raw", "ema"}
    entry = result["history"][0]
    assert entry["val_macro_auc_ema"] is not None
    assert entry["val_macro_auc"] == max(entry["val_macro_auc_raw"], entry["val_macro_auc_ema"])


def test_iterative_stratification_covers_rare_labels():
    from knee_mri.stratify import iterative_stratification

    rng = np.random.default_rng(0)
    labels = (rng.random((200, 5)) < np.array([0.5, 0.3, 0.1, 0.05, 0.02])).astype(int)
    folds = iterative_stratification(labels, 5, seed=3)
    assert len(folds) == 5
    covered = np.concatenate(folds)
    assert sorted(covered.tolist()) == list(range(200))  # partition, no overlap
    for column in range(labels.shape[1]):
        positives = labels[:, column].sum()
        if positives >= 5:
            per_fold = [labels[fold, column].sum() for fold in folds]
            assert min(per_fold) >= 1, (column, per_fold)
    sizes = [len(fold) for fold in folds]
    assert max(sizes) - min(sizes) <= 2


def test_stratified_folds_beat_uniform_on_rare_labels():
    from sklearn.model_selection import KFold

    from knee_mri.stratify import iterative_stratification

    labels = np.zeros((120, 1), dtype=int)
    labels[:8, 0] = 1  # 8 positives, 5 folds
    stratified = iterative_stratification(labels, 5, seed=1)
    counts = [int(labels[fold, 0].sum()) for fold in stratified]
    assert min(counts) >= 1

    uniform_counts = []
    for _train, val_rows in KFold(n_splits=5, shuffle=True, random_state=1).split(labels):
        uniform_counts.append(int(labels[val_rows, 0].sum()))
    assert max(counts) - min(counts) <= max(uniform_counts) - min(uniform_counts)


def test_fit_loader_to_shm_leaves_a_roomy_host_alone():
    from knee_mri.device import fit_loader_to_shm

    assert fit_loader_to_shm(614_400, 8, 2, 2, free_bytes=8 * 1024**3) == (2, 2)


def test_fit_loader_to_shm_trims_prefetch_first():
    from knee_mri.device import fit_loader_to_shm

    # 614 KB per study, batch 8, 2 workers: prefetch 2 overflows a 64 MB tmpfs
    workers, prefetch = fit_loader_to_shm(614_400, 8, 2, 2, free_bytes=64 * 1024**2)
    assert (workers, prefetch) in {(2, 1), (1, 1), (0, 1)}


def test_fit_loader_to_shm_gives_up_workers_when_hopeless():
    from knee_mri.device import fit_loader_to_shm

    # 7 MB per study (192 px, 16 slices) cannot be shared through 64 MB
    assert fit_loader_to_shm(7_077_888, 8, 4, 2, free_bytes=64 * 1024**2) == (0, 1)


def test_fit_loader_to_shm_keeps_serial_loaders_serial():
    from knee_mri.device import fit_loader_to_shm

    assert fit_loader_to_shm(7_077_888, 8, 0, 2, free_bytes=64 * 1024**2) == (0, 2)
