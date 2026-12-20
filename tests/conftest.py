"""Shared fixtures: one tiny phantom dataset and one trained checkpoint."""

from __future__ import annotations

from pathlib import Path

import pytest

from knee_mri.config import Config
from knee_mri.preprocess import build_cache
from knee_mri.synthetic import SynthConfig, generate_dataset
from knee_mri.train import train

REPO_ROOT = Path(__file__).resolve().parents[1]
IMAGE_SIZE = 40
NUM_SLICES = 10


@pytest.fixture(scope="session")
def tiny_dataset(tmp_path_factory) -> dict[str, object]:
    root = tmp_path_factory.mktemp("tiny")
    data_dir = root / "synthetic"
    cache_dir = root / "cache"
    generate_dataset(
        data_dir, SynthConfig(num_studies=10, num_slices=12, size=48, seed=3, preview=0)
    )
    index = build_cache(data_dir, cache_dir, image_size=IMAGE_SIZE, num_slices=NUM_SLICES)
    return {"root": root, "data": data_dir, "cache": cache_dir, "index": index}


@pytest.fixture(scope="session")
def tiny_checkpoint(tiny_dataset, tmp_path_factory) -> str:
    out_dir = tmp_path_factory.mktemp("run")
    config = Config.load(REPO_ROOT / "configs" / "quick.yaml")
    config = config.override(
        data__cache_dir=str(tiny_dataset["cache"]),
        data__image_size=IMAGE_SIZE,
        data__num_slices=NUM_SLICES,
        model__width=8,
        train__out_dir=str(out_dir),
        train__epochs=1,
        train__batch_size=4,
        train__warmup_epochs=0,
    )
    config.seed = 11
    result = train(config)
    return str(result["checkpoint"])
