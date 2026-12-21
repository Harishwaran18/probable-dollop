"""NVIDIA-specific backend tuning.

PyTorch already ships the CUDA kernels; what it does not do by default is turn
on the settings that make them fast. This module flips those on, in one place,
so training, benchmarking and inference all agree:

* cuDNN autotuning (``benchmark=True``) picks the fastest convolution algorithm
  for the shapes actually used. It is a one-off cost per new shape.
* TF32 lets Ampere and newer tensor cores take fp32 matmuls in 19 bits of
  mantissa. On a CNN this is typically a 1.5-2x step-time win with no measurable
  AUC change; ``train.tf32: false`` restores bit-exact fp32.
* ``deterministic=True`` trades speed for reproducibility.

Everything degrades to a no-op off CUDA, so the CPU path is untouched.
"""

from __future__ import annotations

import contextlib

import torch


def configure_cuda(
    device: torch.device,
    tf32: bool = True,
    cudnn_benchmark: bool = True,
    deterministic: bool = False,
) -> dict[str, object]:
    """Apply the CUDA backend settings and return them for the run manifest."""
    flags: dict[str, object] = {
        "cuda": device.type == "cuda",
        "tf32": False,
        "cudnn_benchmark": False,
        "deterministic": bool(deterministic),
    }
    if device.type != "cuda":
        return flags

    torch.backends.cudnn.benchmark = bool(cudnn_benchmark)
    torch.backends.cudnn.deterministic = bool(deterministic)
    torch.backends.cuda.matmul.allow_tf32 = bool(tf32)
    torch.backends.cudnn.allow_tf32 = bool(tf32)
    _set_fp32_precision(tf32)

    flags.update(
        {
            "tf32": bool(torch.backends.cuda.matmul.allow_tf32),
            "cudnn_benchmark": bool(torch.backends.cudnn.benchmark),
            "cudnn_version": torch.backends.cudnn.version(),
            "cuda_version": torch.version.cuda,
        }
    )
    return flags


def _set_fp32_precision(tf32: bool) -> None:
    """Newer torch versions expose fp32 precision as a string per backend."""
    precision = "tf32" if tf32 else "ieee"
    for holder, attribute in (
        (getattr(torch.backends, "cuda", None), "matmul"),
        (getattr(torch.backends, "cudnn", None), "conv"),
    ):
        backend = getattr(holder, attribute, None)
        if backend is not None and hasattr(backend, "fp32_precision"):
            with contextlib.suppress(RuntimeError, ValueError):  # version specific
                backend.fp32_precision = precision


def cuda_flags() -> dict[str, object]:
    """Current state of the settings, for ``knee-mri doctor`` and ``run.json``."""
    matmul = getattr(getattr(torch.backends, "cuda", None), "matmul", None)
    return {
        "tf32": bool(getattr(matmul, "allow_tf32", False)),
        "cudnn_benchmark": bool(torch.backends.cudnn.benchmark),
        "cudnn_deterministic": bool(torch.backends.cudnn.deterministic),
        "cudnn_version": torch.backends.cudnn.version(),
        "cuda_version": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(),
    }
