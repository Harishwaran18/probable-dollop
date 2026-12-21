"""Throughput benchmark used to size a run before committing to it.

``knee-mri bench`` answers the only question that matters on a new box: how
many studies per second can this configuration actually push through a
forward/backward pass, and does it fit in memory.
"""

from __future__ import annotations

import itertools
import time
from pathlib import Path

import torch

from knee_mri.config import Config
from knee_mri.data import KneeStudyDataset, make_loader, split_index
from knee_mri.device import amp_policy, channels_last_ok, describe, resolve_device
from knee_mri.losses import build_loss, study_loss
from knee_mri.models import build_model
from knee_mri.nvidia import configure_cuda
from knee_mri.preprocess import build_cache, load_cache_index
from knee_mri.synthetic import SynthConfig, generate_dataset
from knee_mri.utils import ensure_dir, get_logger, set_seed

LOGGER = get_logger(__name__)


def ensure_bench_cache(
    workdir: str | Path,
    studies: int = 32,
    image_size: int = 64,
    num_slices: int = 16,
    seed: int = 0,
) -> Path:
    """Create (once) a small phantom cache to time the model on."""
    workdir = Path(workdir)
    data_dir = workdir / "data"
    cache_dir = workdir / "cache"
    if not (data_dir / "labels.csv").exists():
        generate_dataset(data_dir, SynthConfig(num_studies=studies, seed=seed, preview=0))
    build_cache(data_dir, cache_dir, image_size=image_size, num_slices=num_slices)
    return cache_dir


def benchmark(
    config: Config,
    cache_dir: str | Path | None = None,
    steps: int = 6,
    warmup: int = 2,
    workdir: str | Path = "artifacts/bench",
) -> dict[str, object]:
    """Time ``warmup + steps`` training steps and report studies per second."""
    set_seed(config.seed)
    device = resolve_device(config.train.device)
    cuda_flags = configure_cuda(
        device,
        tf32=config.train.tf32,
        cudnn_benchmark=config.train.cudnn_benchmark,
        deterministic=config.train.deterministic,
    )
    policy = amp_policy(device, config.train.amp, config.train.amp_dtype)

    if cache_dir is None:
        cache_dir = ensure_bench_cache(
            workdir,
            studies=32,
            image_size=config.data.image_size,
            num_slices=config.data.num_slices,
        )
    cache_dir = Path(cache_dir)
    ensure_dir(cache_dir)

    index = load_cache_index(cache_dir)
    subset = split_index(index, "train")
    dataset = KneeStudyDataset(
        cache_dir,
        subset,
        train=config.data.augment,
        seed=config.seed,
        mmap=config.data.mmap,
    )
    loader = make_loader(
        dataset,
        config.train.batch_size,
        shuffle=True,
        num_workers=config.data.num_workers,
        device=device,
        prefetch_factor=config.data.prefetch_factor,
    )

    model = build_model(
        width=config.model.width,
        dropout=config.model.dropout,
        sequence_embedding=config.model.sequence_embedding,
        backbone=config.model.backbone,
        pretrained=config.model.pretrained,
    ).to(device)
    if config.train.channels_last and channels_last_ok(device):
        model.to_channels_last(True)
    if config.train.compile and hasattr(torch, "compile"):
        model = torch.compile(model)

    criterion = build_loss(config.train.loss)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.train.lr)
    scaler = torch.amp.GradScaler("cuda", enabled=policy.needs_scaler)

    batches = itertools.cycle(loader)
    timings: list[tuple[float, int]] = []
    for step in range(warmup + steps):
        batch = next(batches)
        batch = {
            key: value.to(device) if torch.is_tensor(value) else value
            for key, value in batch.items()
        }
        started = time.perf_counter()
        with policy.autocast(device):
            outputs = model(batch["image"], batch["seq_mask"])
            loss, _ = study_loss(outputs, batch, criterion, aux_weight=config.train.aux_slice_weight)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad(set_to_none=True)
        if device.type == "cuda":
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - started
        if step >= warmup:
            timings.append((elapsed, int(batch["image"].shape[0])))

    total_seconds = sum(seconds for seconds, _ in timings) or 1e-6
    total_studies = sum(count for _, count in timings)
    peak = 0.0
    if device.type == "cuda":
        peak = torch.cuda.max_memory_allocated(device) / 1024**3

    result = {
        **describe(device),
        "backbone": config.model.backbone,
        "batch_size": config.train.batch_size,
        "precision": str(policy.dtype).replace("torch.", "") if policy.enabled else "fp32",
        "channels_last": bool(getattr(model, "channels_last", False)),
        "mmap": bool(config.data.mmap),
        "cuda": cuda_flags,
        "steps": len(timings),
        "seconds_per_step": round(total_seconds / max(1, len(timings)), 4),
        "studies_per_second": round(total_studies / total_seconds, 2),
        "peak_memory_gb": round(peak, 2),
        "train_studies": int(len(subset)),
    }
    result["epoch_seconds"] = round(len(subset) / max(result["studies_per_second"], 1e-6), 3)
    return result
