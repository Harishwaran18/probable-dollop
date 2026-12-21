"""Device selection, mixed-precision policy and loader tuning.

Every training, inference and cross-validation entry point funnels through this
module so that ``--device cuda:1``, ``KNEE_MRI_DEVICE=mps`` and an ``auto``
default all behave the same way, and so that a CUDA box gets pinned memory,
worker prefetch and bf16 where the card supports it.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

import torch

AUTO = "auto"
_DEVICE_ENV = "KNEE_MRI_DEVICE"


def resolve_device(spec: str | None = None) -> torch.device:
    """Pick a device from an explicit spec, the environment, or the hardware."""
    spec = (spec or os.environ.get(_DEVICE_ENV) or AUTO).strip()
    if spec in ("", AUTO):
        if torch.cuda.is_available():
            return torch.device("cuda")
        if _mps_available():
            return torch.device("mps")
        return torch.device("cpu")

    device = torch.device(spec)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            f"device '{spec}' requested but CUDA is not available; "
            "install a CUDA build of torch or pass --device cpu"
        )
    if device.type == "mps" and not _mps_available():
        raise RuntimeError("device 'mps' requested but the Metal backend is unavailable")
    if (
        device.type == "cuda"
        and device.index is not None
        and device.index >= torch.cuda.device_count()
    ):
        raise RuntimeError(
            f"cuda:{device.index} requested but only {torch.cuda.device_count()} device(s) visible"
        )
    return device


def _mps_available() -> bool:
    backend = getattr(torch.backends, "mps", None)
    return bool(backend is not None and backend.is_available())


@dataclass(frozen=True)
class AmpPolicy:
    """Resolved autocast settings plus whether a gradient scaler is needed."""

    enabled: bool
    dtype: torch.dtype | None = None

    @property
    def needs_scaler(self) -> bool:
        return self.enabled and self.dtype == torch.float16

    def autocast(self, device: torch.device):
        return torch.autocast(device_type=device.type, dtype=self.dtype, enabled=self.enabled)


def amp_policy(device: torch.device, enabled: bool, dtype: str = AUTO) -> AmpPolicy:
    """Resolve ``train.amp`` / ``train.amp_dtype`` for this device.

    bf16 needs no gradient scaler and has the same range as fp32, so it wins
    wherever the card supports it (Ampere and newer). Older cards fall back to
    fp16 with a scaler. CPU and MPS stay in fp32: autocast there is either a
    slowdown or unsupported.
    """
    if not enabled or device.type != "cuda":
        return AmpPolicy(False, None)
    requested = (dtype or AUTO).lower()
    if requested == "fp32":
        return AmpPolicy(False, None)
    if requested == "bf16":
        return AmpPolicy(True, torch.bfloat16)
    if requested == "fp16":
        return AmpPolicy(True, torch.float16)
    if torch.cuda.is_bf16_supported():
        return AmpPolicy(True, torch.bfloat16)
    return AmpPolicy(True, torch.float16)


def resolve_workers(num_workers: int | None) -> int:
    """``-1`` means one worker per core, which is what large caches want."""
    if num_workers is None:
        return 0
    if num_workers < 0:
        return max(1, (os.cpu_count() or 2))
    return int(num_workers)


def loader_kwargs(
    device: torch.device,
    num_workers: int = 0,
    prefetch_factor: int = 2,
) -> dict[str, object]:
    """DataLoader options that only make sense when they are supported."""
    workers = resolve_workers(num_workers)
    kwargs: dict[str, object] = {
        "num_workers": workers,
        "pin_memory": device.type == "cuda",
    }
    if workers > 0:
        kwargs["persistent_workers"] = True
        kwargs["prefetch_factor"] = max(1, int(prefetch_factor))
    return kwargs


def configure_sharing_strategy(min_shm_gb: float = 1.0) -> str | None:
    """Switch off shared-memory tensors when ``/dev/shm`` is too small.

    Containers default to a 64 MB tmpfs, which a batch of MRI volumes fills
    immediately. The file-system strategy is slower but works anywhere.
    ``KNEE_MRI_SHARING_STRATEGY`` overrides the detection.
    """
    forced = os.environ.get("KNEE_MRI_SHARING_STRATEGY")
    if forced:
        torch.multiprocessing.set_sharing_strategy(forced)
        return forced
    try:
        stats = os.statvfs("/dev/shm")
    except OSError:
        return None
    free_gb = stats.f_bavail * stats.f_frsize / 1024**3
    if free_gb < min_shm_gb:
        torch.multiprocessing.set_sharing_strategy("file_system")
        return "file_system"
    return None


def free_shm_bytes() -> int | None:
    try:
        stats = os.statvfs("/dev/shm")
    except OSError:
        return None
    return stats.f_bavail * stats.f_frsize


def fit_loader_to_shm(
    sample_bytes: int,
    batch_size: int,
    num_workers: int,
    prefetch_factor: int,
    free_bytes: int | None = None,
    budget: float = 0.5,
    safety: float = 3.0,
) -> tuple[int, int]:
    """Shrink the loader until its shared buffers fit in ``/dev/shm``.

    Workers hand batches to the parent through ``/dev/shm``; a 64 MB tmpfs
    (the Docker default) overflows on the second or third batch of MRI volumes
    and the run dies mid-epoch. ``safety`` covers the parent's copy and the
    objects torch keeps alive until the batch is consumed.
    """
    if num_workers <= 0:
        return 0, max(1, int(prefetch_factor))
    free = free_shm_bytes() if free_bytes is None else free_bytes
    if not free:
        return num_workers, max(1, int(prefetch_factor))

    limit = free * budget
    workers, prefetch = int(num_workers), max(1, int(prefetch_factor))

    def needed(w: int, p: int) -> float:
        return w * p * batch_size * sample_bytes * safety

    while needed(workers, prefetch) > limit:
        if prefetch > 1:
            prefetch -= 1
        elif workers > 1:
            workers -= 1
        else:
            return 0, 1
    return workers, prefetch


def channels_last_ok(device: torch.device) -> bool:
    """NHWC layouts pay off on tensor cores; on CPU they are noise."""
    return device.type == "cuda"


def describe(device: torch.device) -> dict[str, object]:
    """Hardware facts used by ``knee-mri doctor`` and the run manifest."""
    info: dict[str, object] = {
        "device": str(device),
        "torch": torch.__version__,
        "threads": torch.get_num_threads(),
    }
    if device.type == "cuda":
        index = device.index if device.index is not None else torch.cuda.current_device()
        props = torch.cuda.get_device_properties(index)
        info.update(
            {
                "gpu": props.name,
                "vram_gb": round(props.total_memory / 1024**3, 1),
                "capability": f"{props.major}.{props.minor}",
                "bf16": bool(torch.cuda.is_bf16_supported()),
                "device_count": torch.cuda.device_count(),
            }
        )
    elif device.type == "mps":
        info["gpu"] = "Apple Metal"
    else:
        info["gpu"] = None
    return info


def suggest_batch_size(device: torch.device, image_size: int, num_slices: int, backbone: str) -> int:
    """A starting batch size that will not OOM on the first step.

    Deliberately conservative: the attention head keeps ``(B, C, S, F)``
    features alive for the backward pass, so memory grows with slices as well
    as pixels.
    """
    if device.type != "cuda":
        return 16
    index = device.index if device.index is not None else torch.cuda.current_device()
    vram = torch.cuda.get_device_properties(index).total_memory / 1024**3
    per_study_mb = (image_size / 64.0) ** 2 * (num_slices / 16.0) * 6.0
    if backbone not in ("scratch", "", None):
        per_study_mb *= 6.0
    budget = vram * 1024 * 0.45
    return max(2, min(64, int(budget // max(per_study_mb, 1.0))))
