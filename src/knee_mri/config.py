"""Typed configuration objects backed by YAML files."""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass
class DataConfig:
    root: str = "data/synthetic"
    cache_dir: str = "data/cache"
    image_size: int = 64
    num_slices: int = 16
    num_workers: int = 0
    prefetch_factor: int = 2
    mmap: bool = False
    augment: bool = True
    hflip: float = 0.0
    intensity_jitter: float = 0.10
    noise_sigma: float = 0.02
    rotation: float = 0.0
    scale: float = 0.0
    translate: float = 0.0
    slice_dropout: float = 0.0
    seq_dropout: float = 0.0


@dataclass
class ModelConfig:
    width: int = 32
    dropout: float = 0.2
    sequence_embedding: bool = True
    backbone: str = "scratch"
    pretrained: bool = False
    freeze_epochs: int = 0


@dataclass
class TrainConfig:
    epochs: int = 12
    batch_size: int = 16
    lr: float = 2e-3
    weight_decay: float = 1e-4
    warmup_epochs: int = 1
    pos_weight: bool = True
    loss: str = "asymmetric"
    asl_gamma_neg: float = 4.0
    asl_gamma_pos: float = 0.0
    asl_clip: float = 0.05
    aux_slice_weight: float = 0.25
    grad_clip: float = 5.0
    early_stop_patience: int = 6
    out_dir: str = "runs/default"
    device: str = "auto"
    amp: bool = True
    amp_dtype: str = "auto"
    channels_last: bool = True
    compile: bool = False
    tf32: bool = True
    cudnn_benchmark: bool = True
    deterministic: bool = False
    ema_decay: float = 0.999
    accum_steps: int = 1
    tta: int = 1
    distributed: bool = False
    resume: bool = False
    save_every: int = 1


@dataclass
class Config:
    seed: int = 1337
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=TrainConfig)

    # ------------------------------------------------------------------ io
    @classmethod
    def from_dict(cls, payload: dict[str, Any] | None) -> Config:
        payload = dict(payload or {})
        kwargs: dict[str, Any] = {}
        if "seed" in payload:
            kwargs["seed"] = int(payload["seed"])
        for name, sub_cls in (
            ("data", DataConfig),
            ("model", ModelConfig),
            ("train", TrainConfig),
        ):
            section = payload.get(name) or {}
            allowed = {f.name for f in dataclasses.fields(sub_cls)}
            unknown = set(section) - allowed
            if unknown:
                raise ValueError(f"unknown keys in '{name}' section: {sorted(unknown)}")
            kwargs[name] = sub_cls(**section)
        return cls(**kwargs)

    @classmethod
    def load(cls, path: str | Path | None) -> Config:
        if path is None:
            return cls()
        with open(path) as handle:
            return cls.from_dict(yaml.safe_load(handle))

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as handle:
            yaml.safe_dump(self.to_dict(), handle, sort_keys=False)

    def override(self, **sections: Any) -> Config:
        """Return a copy with ``section__field`` style overrides applied."""
        payload = self.to_dict()
        for dotted, value in sections.items():
            if value is None:
                continue
            section, _, field_name = dotted.partition("__")
            if field_name:
                payload.setdefault(section, {})[field_name] = value
            else:
                payload[section] = value
        return Config.from_dict(payload)
