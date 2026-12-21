"""Slice encoder with attention-based multiple-instance learning.

A knee MRI study is a bag of slices. Instead of resampling everything into a
single dense 3-D grid (expensive, and it throws away in-plane detail), the model
scores every slice with a shared 2-D CNN, then pools the slices with learned
attention. That gives three useful properties:

* variable slice counts and missing sequences are handled natively,
* the attention weights are a free, slice-level explanation,
* the same backbone transfers to any plane (sagittal / coronal / axial).
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from knee_mri.labels import NUM_LABELS, NUM_SEQUENCES


class ConvBlock(nn.Module):
    """3x3 convolution + batch norm + ReLU with a projection shortcut."""

    def __init__(self, in_channels: int, out_channels: int, stride: int = 1) -> None:
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, 3, stride, 1, bias=False)
        self.norm = nn.BatchNorm2d(out_channels)
        if stride == 1 and in_channels == out_channels:
            self.shortcut: nn.Module | None = None
        else:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1, stride, bias=False),
                nn.BatchNorm2d(out_channels),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.norm(self.conv(x))
        if self.shortcut is not None:
            out = out + self.shortcut(x)
        return F.relu(out, inplace=True)


class SliceEncoder(nn.Module):
    """Small residual CNN: ``(N, 1, H, W)`` -> ``(N, F)``."""

    def __init__(self, width: int = 32) -> None:
        super().__init__()
        w = width
        self.stem = ConvBlock(1, w, stride=2)
        self.blocks = nn.Sequential(
            ConvBlock(w, w),
            ConvBlock(w, 2 * w, stride=2),
            ConvBlock(2 * w, 2 * w),
            ConvBlock(2 * w, 4 * w, stride=2),
            ConvBlock(4 * w, 4 * w),
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.out_dim = 4 * w

    @property
    def target_layer(self) -> nn.Module:
        """Last convolutional block, used for Grad-CAM visualisations."""
        return self.blocks[-1].conv

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.blocks(self.stem(x))
        return torch.flatten(self.pool(x), 1)


TORCHVISION_BACKBONES = (
    "resnet18",
    "resnet34",
    "resnet50",
    "efficientnet_b0",
    "convnext_tiny",
    "densenet121",
)


def _first_conv(model: nn.Module) -> tuple[nn.Module, str, nn.Conv2d] | None:
    for parent in model.modules():
        for name, child in parent.named_children():
            if isinstance(child, nn.Conv2d):
                return parent, name, child
    return None


class TorchvisionEncoder(nn.Module):
    """ImageNet (or random) torchvision backbone adapted to single-channel MRI.

    Pretrained weights expect three channels, so the first convolution is
    rebuilt with one input channel holding the mean of the RGB kernels. The
    classifier head is dropped and the encoder returns pooled features, which is
    all the MIL layer above needs.
    """

    def __init__(self, name: str, pretrained: bool = False) -> None:
        super().__init__()
        import torchvision.models as tvm

        if name not in TORCHVISION_BACKBONES:
            raise ValueError(f"unknown backbone '{name}'; choose from {TORCHVISION_BACKBONES}")
        builder = getattr(tvm, name)
        try:
            net = builder(weights="DEFAULT" if pretrained else None)
        except (TypeError, ValueError):  # older torchvision, or no weights offline
            net = builder(pretrained=pretrained)

        for attribute in ("fc", "classifier", "heads"):
            head = getattr(net, attribute, None)
            if isinstance(head, nn.Module) and not isinstance(head, nn.Identity):
                setattr(net, attribute, nn.Identity())

        found = _first_conv(net)
        if found is None:
            raise ValueError(f"backbone '{name}' has no convolution to adapt")
        parent, attribute, conv = found
        single = nn.Conv2d(
            1,
            conv.out_channels,
            conv.kernel_size,
            conv.stride,
            conv.padding,
            dilation=conv.dilation,
            groups=conv.groups,
            bias=conv.bias is not None,
        )
        with torch.no_grad():
            single.weight.copy_(conv.weight.mean(dim=1, keepdim=True))
            if conv.bias is not None:
                single.bias.copy_(conv.bias)
        setattr(parent, attribute, single)

        self.net = net
        self.out_dim = self._probe()
        # A list, not an attribute: assigning a Module as an attribute would
        # register it a second time and duplicate its weights in the state dict.
        self._target_layer = [self._find_target_layer()]

    @property
    def target_layer(self) -> nn.Module:
        return self._target_layer[0]

    def _probe(self) -> int:
        was_training = self.net.training
        self.net.eval()
        with torch.no_grad():
            features = self.net(torch.zeros(1, 1, 224, 224))
        self.net.train(was_training)
        if features.dim() > 2:
            features = features.mean(dim=(2, 3))
        return int(features.shape[1])

    def _find_target_layer(self) -> nn.Module:
        """Deepest layer that still returns a spatial map - the Grad-CAM target."""
        target: list[nn.Module] = []
        handles = []

        def hook(module, inputs, output) -> None:
            if torch.is_tensor(output) and output.dim() == 4 and min(output.shape[-2:]) >= 4:
                target.append(module)

        for module in self.net.modules():
            if not list(module.children()):
                handles.append(module.register_forward_hook(hook))
        was_training = self.net.training
        self.net.eval()
        with torch.no_grad():
            self.net(torch.zeros(1, 1, 224, 224))
        self.net.train(was_training)
        for handle in handles:
            handle.remove()
        return target[-1] if target else self.net

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.net(x)
        if features.dim() > 2:
            features = features.mean(dim=(2, 3))
        return features


class KneeMRINet(nn.Module):
    """Multi-label study classifier with attention MIL over slices."""

    def __init__(
        self,
        num_labels: int = NUM_LABELS,
        num_sequences: int = NUM_SEQUENCES,
        width: int = 32,
        dropout: float = 0.2,
        sequence_embedding: bool = True,
        backbone: str = "scratch",
        pretrained: bool = False,
    ) -> None:
        super().__init__()
        self.backbone = backbone
        self.encoder: nn.Module = (
            SliceEncoder(width)
            if backbone in ("scratch", "", None)
            else TorchvisionEncoder(backbone, pretrained=pretrained)
        )
        feat = self.encoder.out_dim
        self.num_sequences = num_sequences
        self.sequence_embedding = (
            nn.Parameter(torch.zeros(num_sequences, feat)) if sequence_embedding else None
        )
        hidden = max(feat // 2, 16)
        self.attention = nn.Sequential(nn.Linear(feat, hidden), nn.Tanh(), nn.Linear(hidden, 1))
        self.dropout = nn.Dropout(dropout)
        # Keep sequences separate in the study vector: a finding that is only
        # visible on one plane would otherwise be averaged away by the others.
        self.study_head = nn.Linear(2 * feat * num_sequences, num_labels)
        self.slice_head = nn.Linear(feat, num_labels)
        self.channels_last = False

    def to_channels_last(self, enabled: bool = True) -> KneeMRINet:
        """Run the conv stack in NHWC, which uses tensor cores on modern GPUs."""
        self.channels_last = bool(enabled)
        if self.channels_last:
            self.to(memory_format=torch.channels_last)
        return self

    def forward(self, image: torch.Tensor, seq_mask: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
        """``image``: ``(B, C, S, H, W)``; ``seq_mask``: ``(B, C)`` with 1 = present."""
        batch, channels, slices, height, width = image.shape
        if seq_mask is None:
            seq_mask = torch.ones(batch, channels, device=image.device)

        frames = image.reshape(batch * channels * slices, 1, height, width)
        if self.channels_last:
            frames = frames.contiguous(memory_format=torch.channels_last)
        features = self.encoder(frames).reshape(batch, channels, slices, -1)
        if self.sequence_embedding is not None:
            features = features + self.sequence_embedding[:channels][None, :, None, :]

        scores = self.attention(features).squeeze(-1)  # (B, C, S)
        available = seq_mask.to(torch.bool)[:, :, None]  # (B, C, 1)
        scores = scores.masked_fill(~available.expand_as(scores), -1e4)
        attention = torch.softmax(scores, dim=-1) * available

        pooled = torch.einsum("bcs,bcsf->bcf", attention, features)  # (B, C, F)
        mean_pooled = (features * available.unsqueeze(-1)).sum(dim=2) / float(slices)  # (B, C, F)

        study_features = torch.cat([pooled, mean_pooled], dim=2).flatten(1)
        logits = self.study_head(self.dropout(study_features))
        slice_logits = self.slice_head(self.dropout(features))
        return {
            "logits": logits,
            "slice_logits": slice_logits,
            "attention": attention.detach(),
        }

    def gradcam_target_layer(self) -> nn.Module:
        """Last convolutional block, used for Grad-CAM visualisations."""
        return self.encoder.target_layer

    def set_encoder_trainable(self, trainable: bool) -> None:
        """Freeze or unfreeze the slice encoder (BatchNorm follows the flag)."""
        for parameter in self.encoder.parameters():
            parameter.requires_grad = trainable
        self.encoder.train(trainable)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def build_model(
    width: int = 32,
    dropout: float = 0.2,
    sequence_embedding: bool = True,
    backbone: str = "scratch",
    pretrained: bool = False,
) -> KneeMRINet:
    return KneeMRINet(
        num_labels=NUM_LABELS,
        num_sequences=NUM_SEQUENCES,
        width=width,
        dropout=dropout,
        sequence_embedding=sequence_embedding,
        backbone=backbone,
        pretrained=pretrained,
    )
