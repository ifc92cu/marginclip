from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .attributes import INVENTORY
from .bags import Batch

VARIANTS = frozenset(
    {"aligned", "single", "shuffled", "image", "report", "late", "no_attention", "resnet", "frozen"}
)


def unit(value: Tensor) -> Tensor:
    return F.normalize(value, dim=-1)


class Projection(nn.Module):
    def __init__(self, width: int, shared: int) -> None:
        super().__init__()
        self.adapt = nn.Linear(width, shared)
        self.output = nn.Linear(shared, shared)

    def forward(self, features: Tensor) -> Tensor:
        return unit(self.output(F.gelu(self.adapt(features))))


def mean_present(values: Tensor, present: Tensor) -> Tensor:
    weights = present.to(values.dtype)
    return (values * weights.unsqueeze(-1)).sum(1) / weights.sum(1, keepdim=True).clamp_min(1)


def masked_distribution(scores: Tensor, present: Tensor) -> Tensor:
    safe = scores.masked_fill(~present, torch.finfo(scores.dtype).min)
    weights = torch.softmax(safe, dim=-1) * present
    return weights / weights.sum(-1, keepdim=True).clamp_min(torch.finfo(weights.dtype).tiny)


@dataclass
class Alignment:
    logits: Tensor
    images: Tensor
    sentences: Tensor
    present: Tensor
    similarities: Tensor
    selected: Tensor
    joint: Tensor


class MarginCLIP(nn.Module):
    eligible: Tensor

    def __init__(
        self,
        vision: nn.Module,
        language: nn.Module,
        image_width: int,
        text_width: int,
        shared: int = 512,
        variant: str = "aligned",
        chunk: int = 32,
    ) -> None:
        super().__init__()
        if variant not in VARIANTS or shared < 2 or chunk < 1:
            raise ValueError("Invalid alignment configuration")
        self.variant = variant
        self.shared = shared
        self.vision = vision
        self.language = language.requires_grad_(False)
        self.image_map = nn.Identity() if variant in {"frozen", "report"} else Projection(image_width, shared)
        self.text_map = nn.Identity() if variant in {"image", "frozen"} else Projection(text_width, shared)
        region_attention = variant not in {"image", "report", "late", "no_attention", "frozen"}
        self.query = nn.Linear(shared, shared, bias=False) if region_attention else nn.Identity()
        self.key = nn.Linear(shared, shared, bias=False) if region_attention else nn.Identity()
        width = image_width if variant == "frozen" else shared
        self.risk = nn.Linear(width if variant in {"image", "report", "frozen"} else shared * 2, 1)
        self.chunk = chunk
        self.register_buffer("eligible", torch.tensor([item.attribution for item in INVENTORY]))
        if variant == "frozen":
            self.vision.requires_grad_(False)

    def patch_features(self, pixels: Tensor) -> Tensor:
        projected = [self.image_map(self.vision(part)) for part in torch.split(pixels, self.chunk)]
        return torch.cat(projected)

    def report_features(self, batch: Batch) -> Tensor:
        self.language.eval()
        tokens = batch.tokens.flatten(0, 1)
        attention = batch.attention.flatten(0, 1)
        with torch.no_grad():
            sentences = self.language(tokens, attention)
        features: Tensor = self.text_map(sentences)
        return features.reshape(*batch.present.shape, -1)

    def region(self, tiles: Tensor, distances: Tensor) -> Tensor:
        band = distances <= 5
        if band.any():
            return unit(tiles[band].mean(0))
        width = tiles.shape[-1]
        first_pass = F.linear(tiles, self.risk.weight[:, :width]).flatten()
        count = max(1, math.ceil(0.02 * len(tiles)))
        indices = torch.topk(first_pass, count).indices
        return unit(tiles.index_select(0, indices).mean(0))

    def compare(self, tiles: Tensor, sentences: Tensor, distances: Tensor) -> Tensor:
        weights = torch.softmax(
            self.query(sentences) @ self.key(tiles).T / math.sqrt(tiles.shape[-1]), dim=-1
        )
        attended = unit(weights @ tiles)
        return attended @ self.region(tiles, distances)

    def forward(self, batch: Batch, present_override: Tensor | None = None) -> Alignment:
        present = batch.present if present_override is None else present_override
        if present.shape != batch.present.shape or (present & ~batch.present).any():
            raise ValueError("Invalid attribute mask")
        shape = (len(batch.cases), present.size(1), self.shared)
        texts = (
            batch.pixels.new_zeros(shape)
            if self.variant in {"image", "frozen"}
            else self.report_features(batch)
        )
        patches = None if self.variant == "report" else self.patch_features(batch.pixels)
        if self.variant == "shuffled" and self.training:
            if len(texts) < 2:
                raise ValueError("Shuffled pairing needs multiple specimens per batch")
            offset = int(torch.randint(1, len(texts), ()).item())
            texts = texts.roll(offset, 0)
            present = present.roll(offset, 0)
        images = []
        affinities = []
        for index, _ in enumerate(batch.cases):
            if patches is None:
                images.append(texts.new_zeros(self.shared))
                affinities.append(texts.new_zeros(present.size(1)))
                continue
            selector = batch.owner == index
            bag = patches[selector]
            if not len(bag):
                raise ValueError("Empty index block")
            images.append(bag.mean(0) if self.variant == "frozen" else unit(bag.mean(0)))
            if self.variant in {"image", "late", "no_attention", "frozen"}:
                affinities.append(texts.new_zeros(present.size(1)))
            else:
                affinities.append(self.compare(bag, texts[index], batch.distances[selector]))
        images_tensor = torch.stack(images)
        scores = torch.stack(affinities)
        if self.variant in {"late", "report", "no_attention"}:
            joint_text = mean_present(texts, present)
        else:
            weights = masked_distribution(scores, present)
            joint_text = (texts * weights.unsqueeze(-1)).sum(1)
        if self.variant in {"frozen", "image"}:
            joint = images_tensor
        elif self.variant == "report":
            joint = joint_text
        else:
            joint = torch.cat([images_tensor, joint_text], dim=-1)
        logits = self.risk(joint).flatten()
        available = present & self.eligible
        masked = scores.masked_fill(~available, -torch.inf)
        highest = masked.max(-1, keepdim=True).values
        tied = available & (masked >= highest - 1e-6)
        selected = tied.long().argmax(-1)
        selected = torch.where(available.any(-1), selected, -1)
        if self.variant in {"image", "report", "late", "no_attention", "frozen"}:
            selected = torch.full_like(selected, -1)
        return Alignment(logits, images_tensor, texts, present, scores, selected, joint)
