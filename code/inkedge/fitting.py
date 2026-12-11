from __future__ import annotations

import math
import os
from collections.abc import Iterator, Sequence
from contextlib import contextmanager, nullcontext
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist
from torch import nn
from torch.nn.parallel import DistributedDataParallel
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader, DistributedSampler

from .alignment import Alignment, MarginCLIP
from .bags import Batch, CorePairs, collate
from .discrimination import auc
from .objective import training_loss
from .protocol import Fitting
from .state import atomic_save, capture, load_run, rng_state


@dataclass(frozen=True)
class Workers:
    world: int
    rank: int
    device: torch.device


@contextmanager
def process_group(expected: int) -> Iterator[Workers]:
    world = int(os.environ.get("WORLD_SIZE", "1"))
    if world != expected:
        raise ValueError("Requested process count differs from training configuration")
    local = int(os.environ.get("LOCAL_RANK", "0"))
    cuda = torch.cuda.is_available()
    device = torch.device("cuda", local) if cuda else torch.device("cpu")
    if cuda:
        torch.cuda.set_device(device)
    if world > 1:
        dist.init_process_group("nccl" if cuda else "gloo")
    try:
        yield Workers(world, dist.get_rank() if world > 1 else 0, device)
    finally:
        if world > 1:
            dist.destroy_process_group()


def optimizer_for(model: MarginCLIP, settings: Fitting, stage: str) -> AdamW:
    for module in (model.image_map, model.text_map, model.key, model.query, model.risk):
        module.requires_grad_(False)
    if stage == "alignment":
        model.risk.requires_grad_(True)
        model.image_map.requires_grad_(True)
        model.text_map.requires_grad_(True)
    elif stage == "margin":
        model.risk.requires_grad_(True)
        if model.variant in {"late", "report", "image"}:
            model.image_map.requires_grad_(model.variant != "report")
            model.text_map.requires_grad_(model.variant != "image")
        else:
            model.vision.requires_grad_(False)
            if model.variant not in {"no_attention", "frozen"}:
                model.key.requires_grad_(True)
                model.query.requires_grad_(True)
    else:
        raise ValueError("Unrecognised optimisation stage")
    if model.variant == "report":
        model.vision.requires_grad_(False)
    visual: list[nn.Parameter] = []
    head: list[nn.Parameter] = []
    for name, parameter in model.named_parameters():
        if parameter.requires_grad:
            (visual if name.startswith("vision.") else head).append(parameter)
    groups = []
    if visual:
        groups.append({"params": visual, "lr": settings.encoder_lr})
    if head:
        groups.append({"params": head, "lr": settings.head_lr})
    return AdamW(groups, weight_decay=settings.weight_decay)


def rate_schedule(optimizer: AdamW, total: int, warmup: int) -> LambdaLR:
    if total < 1 or warmup < 0:
        raise ValueError("Invalid update budget")

    def multiplier(index: int) -> float:
        if warmup and index < warmup:
            return (index + 1) / warmup
        progress = min(1, (index - warmup) / max(1, total - warmup))
        return (1 + math.cos(math.pi * progress)) / 2

    return LambdaLR(optimizer, multiplier)


def batch_loader(
    dataset: CorePairs, settings: Fitting, workers: Workers
) -> tuple[DataLoader[Any], DistributedSampler[Any]]:
    sampler: DistributedSampler[Any] = DistributedSampler(
        dataset,
        num_replicas=workers.world,
        rank=workers.rank,
        shuffle=True,
        seed=settings.seed,
        drop_last=True,
    )
    loader = DataLoader(
        dataset,
        batch_size=settings.local_batch,
        sampler=sampler,
        drop_last=True,
        num_workers=0,
        collate_fn=collate,
    )
    if not len(loader):
        raise ValueError("Development partition smaller than global specimen batch")
    return loader, sampler


@dataclass(frozen=True)
class EpochStats:
    mean_loss: float
    examples: int
    updates: int


def train_epoch(
    wrapped: nn.Module,
    model: MarginCLIP,
    batches: Sequence[Batch] | DataLoader[Any],
    optimizer: AdamW,
    schedule: LambdaLR,
    workers: Workers,
    settings: Fitting,
    stage: str,
    prevalence: float,
) -> EpochStats:
    model.train()
    optimizer.zero_grad(set_to_none=True)
    total = torch.zeros(2, device=workers.device, dtype=torch.float64)
    updates = 0
    length = len(batches)
    if length < 1:
        raise ValueError("Empty training epoch")
    for index, host in enumerate(batches):
        batch = host.to(workers.device)
        group_start = index // settings.accumulation * settings.accumulation
        group_size = min(settings.accumulation, length - group_start)
        boundary = index + 1 - group_start == group_size
        sync = (
            wrapped.no_sync()
            if isinstance(wrapped, DistributedDataParallel) and not boundary
            else nullcontext()
        )
        with sync:
            with torch.autocast(
                workers.device.type, dtype=torch.bfloat16, enabled=settings.precision == "bfloat16"
            ):
                output: Alignment = wrapped(batch)
                terms = training_loss(
                    model, output, batch.labels, prevalence, stage, settings.l2, settings.temperature
                )
                loss = terms.total / group_size
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite training loss")
            torch.autograd.backward(loss)
        if boundary:
            optimizer.step()
            schedule.step()
            optimizer.zero_grad(set_to_none=True)
            updates += 1
        size = len(batch.cases)
        total[0] += terms.total.detach().double() * size
        total[1] += size
    if workers.world > 1:
        dist.all_reduce(total)
    return EpochStats(float((total[0] / total[1]).item()), int(total[1].item()), updates)


@torch.no_grad()
def validate(model: MarginCLIP, dataset: CorePairs, workers: Workers, batch_size: int) -> float:
    model.eval()
    samples = torch.utils.data.Subset(dataset, range(workers.rank, len(dataset), workers.world))
    loader = DataLoader(samples, batch_size=batch_size, collate_fn=collate)
    observations: list[tuple[int, float]] = []
    for host in loader:
        batch = host.to(workers.device)
        output = model(batch)
        observations.extend(zip(batch.labels.long().tolist(), output.logits.float().tolist(), strict=True))
    if workers.world > 1:
        parts: list[Any] = [None] * workers.world
        dist.all_gather_object(parts, observations)
        observations = [pair for part in parts for pair in part]
    return auc([pair[0] for pair in observations], [pair[1] for pair in observations])


def fit_stage(
    model: MarginCLIP,
    training: CorePairs,
    stopping: CorePairs,
    settings: Fitting,
    workers: Workers,
    stage: str,
    directory: Path,
    manifest_digest: str,
    resume: bool,
) -> list[EpochStats]:
    model.to(workers.device)
    optimizer = optimizer_for(model, settings, stage)
    loader, sampler = batch_loader(training, settings, workers)
    epochs = settings.epochs if stage == "alignment" or len(settings.stages()) == 1 else settings.fit_epochs
    schedule = rate_schedule(
        optimizer, epochs * math.ceil(len(loader) / settings.accumulation), settings.warmup_updates
    )
    wrapped: nn.Module = model
    if workers.world > 1:
        device_ids = [workers.device.index] if workers.device.type == "cuda" else None
        wrapped = DistributedDataParallel(model, device_ids=device_ids, find_unused_parameters=True)
    snapshots = directory / stage
    latest = snapshots / "last.pt"
    best_path = snapshots / "selected.pt"
    start, best, stale = 0, -math.inf, 0
    if resume and latest.exists():
        start, best, stale = load_run(
            latest, model, optimizer, schedule, workers.rank, manifest_digest, asdict(settings), stage
        )
    elif latest.exists() or best_path.exists():
        raise FileExistsError("Fitting directory already contains this stage")
    prevalence = sum(row.label for row in training.rows) / len(training)
    history = []
    for epoch in range(start, epochs):
        if stale >= settings.patience:
            break
        sampler.set_epoch(epoch)
        stats = train_epoch(wrapped, model, loader, optimizer, schedule, workers, settings, stage, prevalence)
        metric = validate(model, stopping, workers, settings.local_batch)
        improved = metric > best
        stale = 0 if improved else stale + 1
        best = max(best, metric)
        states: list[Any] = [rng_state()]
        if workers.world > 1:
            states = [None] * workers.world
            dist.all_gather_object(states, rng_state())
        if workers.rank == 0:
            state = capture(
                model,
                optimizer,
                schedule,
                epoch + 1,
                settings.seed,
                stage,
                asdict(settings),
                manifest_digest,
                best,
                stale,
                states,
            )
            if improved:
                atomic_save(state, best_path)
            atomic_save(state, latest)
        if workers.world > 1:
            dist.barrier()
        history.append(stats)
    selected = torch.load(best_path, weights_only=True, map_location="cpu")
    model.load_state_dict(selected["model"], strict=True)
    return history
