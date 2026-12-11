from __future__ import annotations

import hashlib
import os
import random
import tempfile
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.optim import Optimizer
from torch.optim.lr_scheduler import LRScheduler


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed % 2**32)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def rng_state() -> dict[str, Any]:
    legacy: Any = np.random.get_state()
    algorithm, vector, position, gaussian, cached = legacy
    return {
        "python": random.getstate(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
        "numpy": [algorithm, vector.tolist(), position, gaussian, cached],
    }


def restore_rng(state: Mapping[str, Any]) -> None:
    random.setstate(state["python"])
    torch.set_rng_state(state["torch"].cpu())
    if state["cuda"]:
        torch.cuda.set_rng_state_all([item.cpu() for item in state["cuda"]])
    algorithm, vector, position, gaussian, cached = state["numpy"]
    np.random.set_state((algorithm, np.asarray(vector, dtype=np.uint32), position, gaussian, cached))


def file_digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def atomic_save(value: dict[str, Any], target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as handle:
        temporary = Path(handle.name)
    try:
        with temporary.open("wb") as output:
            torch.save(value, output)
            output.flush()
            os.fsync(output.fileno())
        os.replace(temporary, target)
    finally:
        temporary.unlink(missing_ok=True)


def capture(
    model: nn.Module,
    optimizer: Optimizer,
    schedule: LRScheduler,
    epoch: int,
    seed: int,
    stage: str,
    settings: Mapping[str, Any],
    digest: str,
    best: float,
    stale: int,
    rank_states: list[dict[str, Any]],
) -> dict[str, Any]:
    return {
        "version": 1,
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "schedule": schedule.state_dict(),
        "completed_epochs": epoch,
        "seed": seed,
        "stage": stage,
        "settings": dict(settings),
        "cohort_digest": digest,
        "best_metric": best,
        "stale_epochs": stale,
        "rng": rank_states,
    }


def load_run(
    source: Path,
    model: nn.Module,
    optimizer: Optimizer,
    schedule: LRScheduler,
    rank: int,
    digest: str,
    settings: Mapping[str, Any],
    stage: str,
) -> tuple[int, float, int]:
    state = torch.load(source, map_location="cpu", weights_only=True)
    if state["version"] != 1 or state["stage"] != stage:
        raise ValueError("Snapshot stage or format mismatch")
    if state["cohort_digest"] != digest or state["settings"] != dict(settings):
        raise ValueError("Cohort or fitting settings changed since snapshot")
    if not 0 <= rank < len(state["rng"]):
        raise ValueError("No random generator state for this rank")
    model.load_state_dict(state["model"], strict=True)
    optimizer.load_state_dict(state["optimizer"])
    schedule.load_state_dict(state["schedule"])
    restore_rng(state["rng"][rank])
    return int(state["completed_epochs"]), float(state["best_metric"]), int(state["stale_epochs"])
