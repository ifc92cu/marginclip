from __future__ import annotations

import math
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any

from omegaconf import OmegaConf

from .alignment import VARIANTS


@dataclass(frozen=True)
class Fitting:
    epochs: int
    warmup_updates: int
    encoder_lr: float
    head_lr: float
    batch_specimens: int
    accumulation: int
    world_size: int
    patience: int
    temperature: float
    l2: float
    weight_decay: float
    seed: int
    precision: str
    chunk: int
    evaluation_split: str
    fit_epochs: int
    tuning_fraction: float
    variant: str

    def __post_init__(self) -> None:
        positive = (
            self.epochs,
            self.batch_specimens,
            self.accumulation,
            self.world_size,
            self.patience,
            self.chunk,
            self.fit_epochs,
        )
        if any(type(value) is not int or value < 1 for value in positive):
            raise ValueError("Epoch, batch and device counts must be positive integers")
        if self.batch_specimens % self.world_size:
            raise ValueError("Global specimen batch must divide evenly across devices")
        if self.warmup_updates < 0 or self.seed < 0:
            raise ValueError("Warmup length and seed must be nonnegative")
        if not all(math.isfinite(v) and v > 0 for v in (self.encoder_lr, self.head_lr, self.temperature)):
            raise ValueError("Positive finite learning rates and temperature required")
        if min(self.weight_decay, self.l2) < 0:
            raise ValueError("Regularisation strength must be nonnegative")
        if self.precision not in {"float32", "bfloat16"}:
            raise ValueError("Unsupported precision")
        if self.variant not in VARIANTS:
            raise ValueError("Unrecognised ablation")
        if self.evaluation_split not in {"tuning", "internal"}:
            raise ValueError("Early stopping requires tuning or the specified internal holdout")
        if not 0 < self.tuning_fraction < 1:
            raise ValueError("Invalid development tuning fraction")

    @property
    def local_batch(self) -> int:
        return self.batch_specimens // self.world_size

    @property
    def effective_batch(self) -> int:
        return self.batch_specimens * self.accumulation

    def stages(self) -> tuple[str, ...]:
        if self.variant in {"image", "report", "late", "frozen"}:
            return ("margin",)
        return ("alignment", "margin")

    @classmethod
    def read(cls, path: Path, overrides: list[str]) -> Fitting:
        raw = OmegaConf.load(path)
        merged = OmegaConf.merge(raw, OmegaConf.from_dotlist(overrides))
        values: Any = OmegaConf.to_container(merged, resolve=True)
        if not isinstance(values, dict) or set(values) != {field.name for field in fields(cls)}:
            raise ValueError("Fitting configuration has missing or unknown fields")
        return cls(**values)
