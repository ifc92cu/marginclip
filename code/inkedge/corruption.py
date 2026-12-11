from __future__ import annotations

from dataclasses import replace

import torch
from torch import Tensor

from .bags import Batch, Tokenizer


def drop_slots(present: Tensor, fraction: float, generator: torch.Generator) -> Tensor:
    if not 0 <= fraction <= 1 or present.ndim != 2 or present.dtype != torch.bool:
        raise ValueError("Invalid report deletion experiment")
    observed = present.cpu()
    draws = torch.rand(observed.shape, generator=generator)
    ranks = draws.masked_fill(~observed, 2).argsort(-1).argsort(-1)
    remove = torch.floor(observed.sum(-1) * fraction + 0.5).long()
    return (observed & (ranks >= remove[:, None])).to(present.device)


def permute_sentences(batch: Batch, generator: torch.Generator) -> Batch:
    tokens = batch.tokens.clone()
    attention = batch.attention.clone()
    for index, present in enumerate(batch.present):
        slots = present.nonzero().flatten()
        order = torch.randperm(len(slots), generator=generator).to(slots.device)
        tokens[index, slots] = batch.tokens[index, slots[order]]
        attention[index, slots] = batch.attention[index, slots[order]]
    return replace(batch, tokens=tokens, attention=attention)


def corrupt_report(batch: Batch, condition: str, tokenizer: Tokenizer, generator: torch.Generator) -> Batch:
    if condition == "intact":
        return batch
    if condition in {"drop_quarter", "drop_half", "absent"}:
        fraction = {"drop_quarter": 0.25, "drop_half": 0.50, "absent": 1.0}[condition]
        return replace(batch, present=drop_slots(batch.present, fraction, generator))
    if condition == "permuted":
        return permute_sentences(batch, generator)
    if condition == "generic":
        words = torch.tensor(tokenizer.encode("Core biopsy finding."), device=batch.tokens.device)
        generic = words.expand(*batch.present.shape, -1).clone()
        return replace(batch, tokens=generic, attention=torch.ones_like(generic, dtype=torch.bool))
    raise ValueError("Unknown report corruption experiment")
