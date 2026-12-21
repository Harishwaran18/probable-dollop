"""Export a trained checkpoint to ONNX and TorchScript.

ONNX is the bridge to the rest of the GPU toolchain: TensorRT builds an engine
from it, and ``tf2onnx`` (in reverse) is what would let TensorFlow consume the
same graph. Nothing here needs a GPU - the graph is traced on CPU and can be
built into an engine later with ``trtexec``.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch import nn

from knee_mri.infer import load_model
from knee_mri.utils import get_logger

LOGGER = get_logger(__name__)


class _GraphModule(nn.Module):
    """Return tensors in a fixed order so the exported graph has stable names."""

    def __init__(self, model: nn.Module) -> None:
        super().__init__()
        self.model = model

    def forward(self, image: torch.Tensor, seq_mask: torch.Tensor):
        outputs = self.model(image, seq_mask)
        return outputs["logits"], outputs["attention"]


def _shapes(checkpoint: dict, image_size: int | None, num_slices: int | None):
    """Shapes the model was trained on, which the cache decides, not the config."""
    recorded = checkpoint.get("data_shape")
    if recorded and len(recorded) == 4:
        default_slices, default_size = int(recorded[1]), int(recorded[2])
    else:
        data = (checkpoint.get("config") or {}).get("data", {})
        default_slices = int(data.get("num_slices", 16))
        default_size = int(data.get("image_size", 64))
    return int(image_size or default_size), int(num_slices or default_slices)


def checkpoint_shapes(
    checkpoint_path: str | Path, image_size: int | None = None, num_slices: int | None = None
) -> tuple[int, int]:
    """Image size and slice count a checkpoint was trained at."""
    payload = torch.load(Path(checkpoint_path), map_location="cpu", weights_only=False)
    return _shapes(payload, image_size, num_slices)


def export_onnx(
    checkpoint_path: str | Path,
    out_path: str | Path,
    opset: int = 17,
    image_size: int | None = None,
    num_slices: int | None = None,
    device: str = "cpu",
) -> Path:
    """Trace the model to ONNX with a dynamic batch dimension."""
    model, checkpoint = load_model(checkpoint_path, device=device)
    image_size, num_slices = _shapes(checkpoint, image_size, num_slices)
    wrapper = _GraphModule(model).eval()
    image = torch.zeros(1, 3, num_slices, image_size, image_size)
    seq_mask = torch.ones(1, 3)

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    kwargs = {
        "opset_version": opset,
        "input_names": ["image", "seq_mask"],
        "output_names": ["logits", "attention"],
        "dynamic_axes": {
            "image": {0: "batch"},
            "seq_mask": {0: "batch"},
            "logits": {0: "batch"},
            "attention": {0: "batch"},
        },
    }
    try:
        torch.onnx.export(wrapper, (image, seq_mask), str(out_path), dynamo=False, **kwargs)
    except TypeError:  # torch < 2.6 has no `dynamo` switch
        torch.onnx.export(wrapper, (image, seq_mask), str(out_path), **kwargs)
    LOGGER.info(
        "exported ONNX (%d px, %d slices) -> %s", image_size, num_slices, out_path
    )
    return out_path


def _tracer():
    """Some slim torch builds ship ``torch.jit`` without a usable tracer."""
    for name in ("trace", "_trace"):
        candidate = getattr(torch.jit, name, None)
        if callable(candidate):
            return candidate
    return None


def torchscript_available() -> bool:
    return _tracer() is not None


def _trace(module: nn.Module, example: tuple[torch.Tensor, ...]):
    tracer = _tracer()
    if tracer is None:
        raise RuntimeError("this torch build has no TorchScript tracer; export ONNX instead")
    return tracer(module, example)


def export_torchscript(
    checkpoint_path: str | Path,
    out_path: str | Path,
    image_size: int | None = None,
    num_slices: int | None = None,
    device: str = "cpu",
) -> Path:
    """Script the model for deployment without the Python model code."""
    model, checkpoint = load_model(checkpoint_path, device=device)
    image_size, num_slices = _shapes(checkpoint, image_size, num_slices)
    wrapper = _GraphModule(model).eval()
    example = (torch.zeros(1, 3, num_slices, image_size, image_size), torch.ones(1, 3))
    scripted = _trace(wrapper, example)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    scripted.save(str(out_path))
    LOGGER.info("exported TorchScript -> %s", out_path)
    return out_path


def verify_onnx(
    onnx_path: str | Path,
    checkpoint_path: str | Path,
    image_size: int | None = None,
    num_slices: int | None = None,
) -> dict[str, float]:
    """Compare ONNX Runtime against PyTorch on random input.

    Returns the max absolute difference in the logits and the probability
    spread; anything below ~1e-4 is float noise, not a broken graph.
    """
    import onnxruntime as ort

    model, checkpoint = load_model(checkpoint_path, device="cpu")
    image_size, num_slices = _shapes(checkpoint, image_size, num_slices)
    image = torch.rand(2, 3, num_slices, image_size, image_size)
    seq_mask = torch.ones(2, 3)

    with torch.no_grad():
        reference = model(image, seq_mask)["logits"].numpy()

    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    logits = session.run(
        ["logits"],
        {"image": image.numpy(), "seq_mask": seq_mask.numpy()},
    )[0]
    return {
        "max_abs_diff": float(np.max(np.abs(reference - logits))),
        "max_prob_diff": float(
            np.max(np.abs(1.0 / (1.0 + np.exp(-reference)) - 1.0 / (1.0 + np.exp(-logits))))
        ),
    }


def tensorrt_command(
    onnx_path: str | Path,
    engine_path: str | Path | None = None,
    num_slices: int = 16,
    image_size: int = 192,
    max_batch: int = 32,
) -> str:
    """The ``trtexec`` invocation that turns the ONNX graph into an engine."""
    engine_path = Path(engine_path or str(onnx_path).replace(".onnx", ".engine"))
    shape = f"3x{num_slices}x{image_size}"
    return (
        f"trtexec --onnx={onnx_path} --saveEngine={engine_path} --fp16 "
        f"--minShapes=image:1x{shape},seq_mask:1x3 "
        f"--optShapes=image:8x{shape},seq_mask:8x3 "
        f"--maxShapes=image:{max_batch}x{shape},seq_mask:{max_batch}x3"
    )
