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

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.blocks(self.stem(x))
        return torch.flatten(self.pool(x), 1)


class KneeMRINet(nn.Module):
    """Multi-label study classifier with attention MIL over slices."""

    def __init__(
        self,
        num_labels: int = NUM_LABELS,
        num_sequences: int = NUM_SEQUENCES,
        width: int = 32,
        dropout: float = 0.2,
        sequence_embedding: bool = True,
    ) -> None:
        super().__init__()
        self.encoder = SliceEncoder(width)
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

    def forward(self, image: torch.Tensor, seq_mask: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
        """``image``: ``(B, C, S, H, W)``; ``seq_mask``: ``(B, C)`` with 1 = present."""
        batch, channels, slices, height, width = image.shape
        if seq_mask is None:
            seq_mask = torch.ones(batch, channels, device=image.device)

        frames = image.reshape(batch * channels * slices, 1, height, width)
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
        return self.encoder.blocks[-1].conv


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def build_model(width: int = 32, dropout: float = 0.2, sequence_embedding: bool = True) -> KneeMRINet:
    return KneeMRINet(
        num_labels=NUM_LABELS,
        num_sequences=NUM_SEQUENCES,
        width=width,
        dropout=dropout,
        sequence_embedding=sequence_embedding,
    )
