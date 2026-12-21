"""Device policy, benchmark, resume and DDP behaviour."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from knee_mri.bench import benchmark
from knee_mri.config import Config
from knee_mri.device import (
    amp_policy,
    channels_last_ok,
    configure_sharing_strategy,
    describe,
    loader_kwargs,
    resolve_device,
    resolve_workers,
    suggest_batch_size,
)
from knee_mri.distributed import broadcast_bool, init_distributed
from knee_mri.models import build_model
from knee_mri.train import _unwrap, train

REPO_ROOT = Path(__file__).resolve().parents[1]
IMAGE_SIZE = 40
NUM_SLICES = 10


def test_resolve_device_explicit_cpu():
    assert resolve_device("cpu").type == "cpu"


def test_resolve_device_auto_matches_hardware():
    device = resolve_device(None)
    if torch.cuda.is_available():
        assert device.type == "cuda"
    else:
        assert device.type in ("cpu", "mps")


def test_resolve_device_rejects_missing_cuda():
    if torch.cuda.is_available():
        pytest.skip("CUDA present")
    with pytest.raises(RuntimeError, match="CUDA is not available"):
        resolve_device("cuda")


def test_resolve_device_reads_environment(monkeypatch):
    monkeypatch.setenv("KNEE_MRI_DEVICE", "cpu")
    assert resolve_device(None).type == "cpu"


def test_amp_policy_is_fp32_off_cuda():
    policy = amp_policy(torch.device("cpu"), True, "auto")
    assert not policy.enabled
    assert not policy.needs_scaler


def test_amp_policy_respects_fp32_request():
    policy = amp_policy(torch.device("cpu"), True, "fp32")
    assert not policy.enabled


def test_amp_policy_bf16_needs_no_scaler_on_cuda():
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    policy = amp_policy(torch.device("cuda"), True, "bf16")
    assert policy.enabled and policy.dtype == torch.bfloat16
    assert not policy.needs_scaler


def test_amp_policy_fp16_uses_scaler_on_cuda():
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    policy = amp_policy(torch.device("cuda"), True, "fp16")
    assert policy.needs_scaler


def test_loader_kwargs_do_not_pin_on_cpu():
    kwargs = loader_kwargs(torch.device("cpu"), 2)
    assert kwargs["pin_memory"] is False
    assert kwargs["num_workers"] == 2
    assert kwargs["persistent_workers"] is True
    assert kwargs["prefetch_factor"] == 2


def test_loader_kwargs_pin_on_cuda():
    kwargs = loader_kwargs(torch.device("cuda"), 4, prefetch_factor=4)
    assert kwargs["pin_memory"] is True
    assert kwargs["prefetch_factor"] == 4


def test_loader_kwargs_without_workers_skips_prefetch():
    kwargs = loader_kwargs(torch.device("cpu"), 0)
    assert "prefetch_factor" not in kwargs
    assert "persistent_workers" not in kwargs


def test_resolve_workers_minus_one_uses_cores():
    assert resolve_workers(-1) == max(1, os.cpu_count() or 2)
    assert resolve_workers(0) == 0
    assert resolve_workers(None) == 0


def test_channels_last_only_on_cuda():
    assert channels_last_ok(torch.device("cpu")) is False


def test_suggest_batch_size_on_cpu():
    assert suggest_batch_size(torch.device("cpu"), 64, 16, "scratch") == 16


def test_describe_reports_device_and_torch():
    info = describe(torch.device("cpu"))
    assert info["device"] == "cpu"
    assert "torch" in info


def test_sharing_strategy_env_override(monkeypatch):
    monkeypatch.setenv("KNEE_MRI_SHARING_STRATEGY", "file_descriptor")
    assert configure_sharing_strategy() == "file_descriptor"
    assert torch.multiprocessing.get_sharing_strategy() == "file_descriptor"


def test_sharing_strategy_falls_back_on_small_shm():
    if not Path("/dev/shm").exists():
        pytest.skip("/dev/shm unavailable")
    stats = os.statvfs("/dev/shm")
    free_gb = stats.f_bavail * stats.f_frsize / 1024**3
    if free_gb >= 1.0:
        pytest.skip("shared memory is large enough")
    assert configure_sharing_strategy() == "file_system"
    torch.multiprocessing.set_sharing_strategy("file_descriptor")


def test_make_loader_resolves_workers(tiny_dataset):
    from knee_mri.data import KneeStudyDataset, make_loader

    dataset = KneeStudyDataset(tiny_dataset["cache"], tiny_dataset["index"], train=False)
    loader = make_loader(dataset, 2, shuffle=False, num_workers=0, device="cpu")
    assert loader.num_workers == 0
    assert loader.pin_memory is False
    batch = next(iter(loader))
    assert batch["image"].ndim == 5


def test_model_channels_last_roundtrip():
    model = build_model(backbone="scratch", width=8)
    assert model.channels_last is False
    model.to_channels_last(True)
    assert model.channels_last is True
    out = model(torch.randn(1, 3, 2, 32, 32), torch.ones(1, 3))
    assert out["logits"].shape == (1, 12)
    model.to_channels_last(False)
    assert model.channels_last is False


def test_unwrap_is_identity_for_plain_modules():
    model = build_model(backbone="scratch", width=8)
    assert _unwrap(model) is model


def test_distributed_disabled_by_default():
    context = init_distributed(False, torch.device("cpu"))
    assert context.enabled is False
    assert context.is_main is True
    assert broadcast_bool(True, context) is True


def test_distributed_requires_torchrun():
    if int(os.environ.get("WORLD_SIZE", "1")) > 1:
        pytest.skip("running under torchrun")
    with pytest.raises(RuntimeError, match="torchrun"):
        init_distributed(True, torch.device("cpu"))


def test_benchmark_reports_throughput(tiny_dataset):
    config = Config.load(REPO_ROOT / "configs" / "quick.yaml").override(
        data__cache_dir=str(tiny_dataset["cache"]),
        data__image_size=IMAGE_SIZE,
        data__num_slices=NUM_SLICES,
        model__width=8,
        train__device="cpu",
        train__batch_size=4,
    )
    result = benchmark(config, cache_dir=tiny_dataset["cache"], steps=1, warmup=0)
    assert result["studies_per_second"] > 0
    assert result["epoch_seconds"] > 0
    assert result["precision"] == "fp32"
    assert result["device"] == "cpu"


def test_train_saves_last_checkpoint_and_resumes(tiny_dataset, tmp_path):
    out_dir = tmp_path / "run"
    config = Config.load(REPO_ROOT / "configs" / "quick.yaml").override(
        data__cache_dir=str(tiny_dataset["cache"]),
        data__image_size=IMAGE_SIZE,
        data__num_slices=NUM_SLICES,
        model__width=8,
        train__out_dir=str(out_dir),
        train__epochs=1,
        train__batch_size=4,
        train__warmup_epochs=0,
        train__device="cpu",
        train__save_every=1,
    )
    config.seed = 5
    first = train(config)
    assert (out_dir / "last.pt").exists()
    assert len(first["history"]) == 1

    resumed = config.override(train__epochs=2, train__resume=True)
    second = train(resumed)
    epochs = [entry["epoch"] for entry in second["history"]]
    assert epochs == [1, 2]

    run = json.loads((out_dir / "run.json").read_text())
    assert run["device"] == "cpu"
    assert run["precision" if "precision" in run else "amp"] in ("fp32", "fp32")
    assert run["distributed"] is False


@pytest.mark.skipif(not torch.distributed.is_gloo_available(), reason="gloo unavailable")
def test_two_rank_ddp_training_completes(tiny_dataset, tmp_path):
    out_dir = tmp_path / "ddp"
    command = [
        sys.executable,
        "-m",
        "torch.distributed.run",
        "--standalone",
        "--nproc_per_node=2",
        "--module",
        "knee_mri",
        "train",
        "--config",
        "configs/quick.yaml",
        "--cache",
        str(tiny_dataset["cache"]),
        "--out",
        str(out_dir),
        "--epochs",
        "1",
        "--batch-size",
        "4",
        "--workers",
        "0",
        "--distributed",
    ]
    completed = subprocess.run(
        command,
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert completed.returncode == 0, completed.stderr[-3000:]
    run = json.loads((out_dir / "run.json").read_text())
    assert run["distributed"] is True
    assert run["world_size"] == 2
    assert (out_dir / "best.pt").exists()
