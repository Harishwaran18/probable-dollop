"""Exponential moving average of model weights.

Averaging the weights over the last few thousand steps is the cheapest accuracy
gain available: it costs one extra copy of the model in memory and a fused
in-place update per step, and it removes most of the step-to-step noise that a
single checkpoint inherits from the last batch it saw.

The decay warms up (``min(decay, (1+n)/(10+n))``) so that early training, where
the weights move fast, is not held back by a long memory.
"""

from __future__ import annotations

import copy

import torch
from torch import nn


class ModelEMA:
    """Keep a shadow copy of ``model`` and average it in place each step."""

    def __init__(self, model: nn.Module, decay: float = 0.999, warmup_steps: int = 200) -> None:
        if not 0.0 < decay <= 1.0:
            raise ValueError("ema decay must be in (0, 1]")
        self.decay = float(decay)
        self.warmup_steps = max(0, int(warmup_steps))
        self.updates = 0
        self.module = copy.deepcopy(model).eval()
        for parameter in self.module.parameters():
            parameter.requires_grad_(False)

    @property
    def enabled(self) -> bool:
        return self.decay > 0.0

    def _decay(self) -> float:
        if self.warmup_steps == 0:
            return self.decay
        return min(self.decay, (1.0 + self.updates) / (10.0 + self.updates))

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        self.updates += 1
        decay = self._decay()
        shadow = self.module.state_dict()
        current = model.state_dict()
        for key, averaged in shadow.items():
            value = current[key]
            if averaged.dtype.is_floating_point:
                averaged.mul_(decay).add_(value.detach(), alpha=1.0 - decay)
            else:
                averaged.copy_(value)

    def state_dict(self) -> dict[str, torch.Tensor]:
        return {key: value.detach().clone() for key, value in self.module.state_dict().items()}

    def load_state_dict(self, state: dict[str, torch.Tensor]) -> None:
        self.module.load_state_dict(state)
