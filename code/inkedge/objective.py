from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import cast

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import Tensor

from .alignment import Alignment, MarginCLIP


def global_sentences(sentences: Tensor, present: Tensor) -> tuple[Tensor, Tensor, int]:
    if not dist.is_initialized():
        return sentences, present, 0
    from torch.distributed.nn.functional import all_gather

    count = dist.get_world_size()
    masks = [torch.zeros_like(present) for _ in range(count)]
    dist.all_gather(masks, present.contiguous())
    gather = cast(Callable[[Tensor], tuple[Tensor, ...]], all_gather)
    blocks = gather(sentences.contiguous())
    return torch.cat(blocks), torch.cat(masks), dist.get_rank() * len(sentences)


def contrastive(
    images: Tensor,
    sentences: Tensor,
    present: Tensor,
    temperature: float = 0.07,
    single: bool = False,
    cap: int = 12,
) -> Tensor:
    if not 0 < temperature or cap < 1:
        raise ValueError("Invalid contrastive objective parameters")
    pool, allowed, start = global_sentences(sentences, present)
    all_present = allowed.flatten()
    active = present.any(dim=1)
    logits = images.float() @ pool.flatten(0, 1).float().T / temperature
    active_count = active.sum().detach().clone()
    world_size = 1
    if dist.is_initialized():
        dist.all_reduce(active_count)
        world_size = dist.get_world_size()
    if not active.any():
        return logits.sum() * 0
    denominator = torch.logsumexp(logits[active].masked_fill(~all_present, -torch.inf), dim=1)
    owners = torch.arange(len(images), device=images.device) + start
    positions = owners[:, None] * present.size(1) + torch.arange(present.size(1), device=images.device)
    scores = logits.gather(1, positions)
    maximum = 1 if single else cap
    if (present.sum(1) > maximum).any():
        order = torch.rand_like(scores).masked_fill(~present, 2).argsort(dim=1).argsort(dim=1)
        positives = present & (order < maximum)
    else:
        positives = present
    numerator = (scores * positives).sum(1) / positives.sum(1).clamp_min(1)
    return (denominator - numerator[active]).sum() * world_size / active_count.clamp_min(1)


@dataclass
class Terms:
    total: Tensor
    alignment: Tensor
    classification: Tensor
    penalty: Tensor


def training_loss(
    model: MarginCLIP,
    output: Alignment,
    labels: Tensor,
    prevalence: float,
    stage: str,
    l2: float = 1e-4,
    temperature: float = 0.07,
) -> Terms:
    if not 0 < prevalence < 1 or l2 < 0:
        raise ValueError("Training requires positive and negative margins")
    if stage not in {"alignment", "margin"}:
        raise ValueError("Unknown fitting stage")
    weight = torch.where(labels.bool(), 0.5 / prevalence, 0.5 / (1 - prevalence))
    classification = F.binary_cross_entropy_with_logits(output.logits, labels, weight=weight)
    penalty = l2 * model.risk.weight.square().sum()
    zero = output.logits.new_zeros(())
    if stage == "alignment":
        if model.variant in {"late", "image", "report", "frozen"}:
            raise ValueError("Supervised comparators do not use alignment pretraining")
        alignment = contrastive(
            output.images, output.sentences, output.present, temperature, single=model.variant == "single"
        )
        probe = model.risk(output.joint.detach()).flatten()
        diagnostic = F.binary_cross_entropy_with_logits(probe, labels, weight=weight)
        return Terms(alignment + diagnostic + penalty, alignment, diagnostic, penalty)
    return Terms(classification + penalty, zero, classification, penalty)
