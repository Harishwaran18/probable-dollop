"""Explainability: attention over slices and Grad-CAM on a single frame.

Attention MIL gives a study-level explanation for free (which slices the model
read). Grad-CAM on the slice head adds a spatial explanation (where inside the
slice). Both are visualisation aids for debugging and demos - they are not
validated localisation and must not be read as lesion segmentation.
"""

from __future__ import annotations

import base64
import io
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from knee_mri.labels import display_name  # noqa: E402


def figure_to_base64(figure, dpi: int = 120) -> str:
    buffer = io.BytesIO()
    figure.savefig(buffer, format="png", dpi=dpi, bbox_inches="tight", facecolor=figure.get_facecolor())
    plt.close(figure)
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def attention_figure(
    volume: np.ndarray,
    attention: np.ndarray,
    title: str,
    max_slices: int = 6,
) -> plt.Figure:
    """Show the most attended slices of one sequence, with their weights."""
    volume = np.asarray(volume)
    attention = np.asarray(attention, dtype=float).reshape(-1)
    order = np.argsort(-attention)[:max_slices]
    order = order[np.argsort(order)]  # keep anatomical order

    figure, axes = plt.subplots(
        2,
        len(order),
        figsize=(1.55 * len(order) + 0.4, 3.4),
        gridspec_kw={"height_ratios": [6, 1.4]},
    )
    axes = np.atleast_2d(axes)
    weights = attention[order]
    peak = float(weights.max()) if weights.size else 1.0
    for column, slice_index in enumerate(order):
        axis = axes[0, column]
        axis.imshow(volume[slice_index], cmap="gray")
        axis.set_xticks([])
        axis.set_yticks([])
        weight = float(attention[slice_index])
        colour = plt.cm.inferno(0.15 + 0.85 * (weight / peak if peak > 0 else 0.0))
        for spine in axis.spines.values():
            spine.set_edgecolor(colour)
            spine.set_linewidth(2.5)
        axis.set_title(f"#{slice_index}\n{weight:.2f}", fontsize=8, color="0.25")

        bar = axes[1, column]
        bar.bar([0], [weight], color=colour, width=0.8)
        bar.set_ylim(0, peak * 1.15 if peak > 0 else 1.0)
        bar.set_xticks([])
        bar.set_yticks([])
        for spine in bar.spines.values():
            spine.set_visible(False)

    figure.suptitle(title, fontsize=11, x=0.02, ha="left")
    figure.tight_layout(rect=(0, 0, 1, 0.93))
    return figure


def save_attention_strips(
    series: dict[str, np.ndarray],
    attention: np.ndarray,
    out_dir: str | Path,
    max_slices: int = 6,
) -> dict[str, Path]:
    """Save one attention figure per present sequence."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = {}
    for index, key in enumerate(series):
        if key not in series:
            continue
        figure = attention_figure(series[key], attention[index], title=key.replace("_", " "))
        path = out_dir / f"{key}_attention.png"
        figure.savefig(path, dpi=110, bbox_inches="tight")
        plt.close(figure)
        paths[key] = path
    return paths


def gradcam(
    model: torch.nn.Module,
    image: torch.Tensor,
    label_index: int,
    seq_index: int,
    slice_index: int,
) -> np.ndarray:
    """Grad-CAM heat map for one label / sequence / slice, shape ``(H, W)``."""
    frame = image[0, seq_index, slice_index][None, None] if image.dim() == 5 else image[None, None]

    store: dict[str, torch.Tensor] = {}
    layer = model.gradcam_target_layer()

    def forward_hook(_module, _inputs, output):
        store["activation"] = output
        output.register_hook(lambda grad: store.__setitem__("gradient", grad))

    handle = layer.register_forward_hook(forward_hook)
    try:
        model.zero_grad(set_to_none=True)
        features = model.encoder(frame)
        logit = model.slice_head(features)[0, label_index]
        logit.backward()
    finally:
        handle.remove()

    activation = store["activation"][0]
    gradient = store["gradient"][0]
    weights = gradient.mean(dim=(1, 2), keepdim=True)
    cam = torch.relu((weights * activation).sum(dim=0))
    cam = cam / (cam.max() + 1e-8)
    cam = torch.nn.functional.interpolate(
        cam[None, None], size=frame.shape[-2:], mode="bilinear", align_corners=False
    )[0, 0]
    return cam.detach().cpu().numpy()


def gradcam_figure(
    volume: np.ndarray,
    heatmap: np.ndarray,
    slice_index: int,
    label: str,
    title: str | None = None,
) -> plt.Figure:
    """Overlay a Grad-CAM heat map on one slice."""
    figure, axes = plt.subplots(1, 3, figsize=(8.4, 3.0))
    image = np.asarray(volume)[slice_index]
    axes[0].imshow(image, cmap="gray")
    axes[0].set_title("slice", fontsize=9)
    axes[1].imshow(heatmap, cmap="inferno")
    axes[1].set_title("Grad-CAM", fontsize=9)
    axes[2].imshow(image, cmap="gray")
    axes[2].imshow(heatmap, cmap="inferno", alpha=0.45)
    axes[2].set_title(f"overlay: {display_name(label)}", fontsize=9)
    for axis in axes:
        axis.set_xticks([])
        axis.set_yticks([])
    figure.suptitle(title or "", fontsize=10, x=0.02, ha="left")
    figure.tight_layout(rect=(0, 0, 1, 0.92))
    return figure
