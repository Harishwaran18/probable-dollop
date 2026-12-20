"""Loss functions for multi-label classification with heavy class imbalance."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

EPS = 1e-8


class AsymmetricLoss(nn.Module):
    """Asymmetric loss for multi-label classification (Ben-Baruch et al., 2020).

    Positive and negative terms are decayed with different focal exponents and
    easy negatives are additionally clipped, which stabilises training when most
    labels are negative for most studies - exactly the situation in a knee MRI
    screening task.
    """

    def __init__(
        self,
        gamma_neg: float = 4.0,
        gamma_pos: float = 0.0,
        clip: float = 0.05,
        eps: float = EPS,
    ) -> None:
        super().__init__()
        self.gamma_neg = gamma_neg
        self.gamma_pos = gamma_pos
        self.clip = clip
        self.eps = eps

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        probabilities = torch.sigmoid(logits)
        positives = probabilities
        negatives = 1.0 - probabilities
        if self.clip > 0:
            negatives = (negatives + self.clip).clamp(max=1.0)

        log_pos = torch.log(positives.clamp(min=self.eps))
        log_neg = torch.log(negatives.clamp(min=self.eps))
        loss = targets * log_pos + (1.0 - targets) * log_neg

        pt = positives * targets + negatives * (1.0 - targets)
        gamma = self.gamma_pos * targets + self.gamma_neg * (1.0 - targets)
        loss = loss * torch.pow(1.0 - pt, gamma)
        return -loss.mean()


class WeightedBCE(nn.Module):
    """Plain BCE with logits, optionally re-weighted by inverse prevalence."""

    def __init__(self, pos_weight: torch.Tensor | None = None) -> None:
        super().__init__()
        if pos_weight is not None:
            self.register_buffer("pos_weight", pos_weight)
        else:
            self.pos_weight = None

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        return F.binary_cross_entropy_with_logits(logits, targets, pos_weight=self.pos_weight)


def build_loss(name: str, pos_weight: torch.Tensor | None = None, **kwargs) -> nn.Module:
    """Factory used by the trainer."""
    name = (name or "asymmetric").lower()
    if name in {"asymmetric", "asl"}:
        return AsymmetricLoss(
            gamma_neg=float(kwargs.get("gamma_neg", 4.0)),
            gamma_pos=float(kwargs.get("gamma_pos", 0.0)),
            clip=float(kwargs.get("clip", 0.05)),
        )
    if name in {"bce", "weighted_bce"}:
        return WeightedBCE(pos_weight)
    raise ValueError(f"unknown loss: {name}")


def study_loss(
    outputs: dict[str, torch.Tensor],
    batch: dict[str, torch.Tensor],
    criterion: nn.Module,
    aux_weight: float = 0.0,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Combine the study-level loss with optional slice-level deep supervision."""
    labels = batch["labels"]
    loss = criterion(outputs["logits"], labels)
    parts = {"study": float(loss.detach())}

    if aux_weight > 0 and "has_slice_labels" in batch:
        available = batch["has_slice_labels"] > 0
        if bool(available.any()):
            slice_logits = outputs["slice_logits"][available]
            slice_targets = batch["slice_labels"][available]
            aux = criterion(slice_logits, slice_targets)
            loss = loss + aux_weight * aux
            parts["slice"] = float(aux.detach())

    return loss, parts
