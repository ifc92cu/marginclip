from __future__ import annotations

import os
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np
import torch
from numpy.typing import NDArray
from torch import Tensor
from torch.utils.data import Dataset
from torchvision.transforms import functional as vf

from .attributes import INVENTORY
from .cohorts import Specimen
from .histology import Patch, Slide, StainBasis


class Tokenizer(Protocol):
    def encode(self, sentence: str) -> list[int]: ...


def store_bag(
    path: Path, slide: Slide, tiles: Sequence[Patch], basis: StainBasis, distances: NDArray[np.float64]
) -> None:
    if not tiles or distances.shape != (len(tiles),):
        raise ValueError("Tile and region counts differ or are empty")
    if np.any(np.isnan(distances)) or np.any(distances < 0):
        raise ValueError("Invalid region distances")
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        name = Path(tmp.name)
    try:
        pixels = np.stack([basis.normalize(slide.read(p.x, p.y, p.width)) for p in tiles])
        with name.open("wb") as stream:
            np.savez(stream, pixels=pixels, edge_mm=distances, centres=[p.centre() for p in tiles])
        os.replace(name, path)
    finally:
        name.unlink(missing_ok=True)


def read_bag(path: Path) -> tuple[Tensor, Tensor]:
    with np.load(path, allow_pickle=False) as data:
        pixels = data["pixels"]
        distances = data["edge_mm"]
        centres = data["centres"]
    if pixels.ndim != 4 or pixels.shape[-1] != 3 or pixels.dtype != np.uint8:
        raise ValueError("Tile archive must contain RGB patches")
    n, h, w, _ = pixels.shape
    if h != w or n < 1 or h < 2:
        raise ValueError("Invalid patch shape")
    if distances.shape != (n,) or centres.shape != (n, 2) or not np.isfinite(centres).all():
        raise ValueError("Invalid patch geometry")
    if np.isnan(distances).any() or (distances < 0).any():
        raise ValueError("Margin distances must be nonnegative or positive infinity")
    return torch.from_numpy(pixels).permute(0, 3, 1, 2), torch.as_tensor(distances, dtype=torch.float)


def normalize_rgb(pixels: Tensor) -> Tensor:
    normalized: Tensor = vf.normalize(pixels, [0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    return normalized


def augment(pixels: Tensor) -> Tensor:
    if torch.rand(()) < 0.5:
        pixels = pixels.flip((-1,))
    turns = int(torch.randint(4, ()).item())
    pixels = pixels.rot90(turns, (-2, -1))
    optical = -pixels.clamp_min(1 / 255).log()
    stain = torch.empty(1, 3, 1, 1).uniform_(0.9, 1.1)
    pixels = (-optical * stain).exp()
    if torch.rand(()) < 0.25:
        sigma = float(torch.empty(()).uniform_(0.2, 1.2))
        pixels = vf.gaussian_blur(pixels, [3, 3], [sigma, sigma])
    return pixels


@dataclass
class Bag:
    case: str
    pixels: Tensor
    distances: Tensor
    words: list[list[int]]
    present: Tensor
    label: int


class CorePairs(Dataset[Bag]):
    def __init__(
        self,
        rows: Sequence[Specimen],
        tokenizer: Tokenizer | None,
        training: bool,
        patch_size: int = 224,
        image_required: bool = True,
    ) -> None:
        self.rows = tuple(rows)
        self.tokenizer = tokenizer
        self.training = training
        self.patch_size = patch_size
        self.image_required = image_required

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> Bag:
        row = self.rows[index]
        if not self.image_required:
            words = self.words(row)
            return Bag(
                row.case,
                torch.empty(0, 3, self.patch_size, self.patch_size),
                torch.empty(0),
                words,
                torch.tensor(row.attributes.present()),
                row.label,
            )
        pixels, distances = read_bag(row.tiles)
        if pixels.shape[-1] != self.patch_size:
            raise ValueError("Extraction and encoder patch sizes differ")
        pixels = pixels.float().div_(255)
        if self.training:
            pixels = augment(pixels)
        pixels = normalize_rgb(pixels)
        words = self.words(row)
        return Bag(row.case, pixels, distances, words, torch.tensor(row.attributes.present()), row.label)

    def words(self, row: Specimen) -> list[list[int]]:
        if self.tokenizer is None:
            return [[0] for _ in INVENTORY]
        return [self.tokenizer.encode(text) for text in row.attributes.sentences()]


@dataclass
class Batch:
    cases: tuple[str, ...]
    pixels: Tensor
    owner: Tensor
    distances: Tensor
    tokens: Tensor
    attention: Tensor
    present: Tensor
    labels: Tensor

    def to(self, device: torch.device) -> Batch:
        return Batch(
            self.cases,
            self.pixels.to(device),
            self.owner.to(device),
            self.distances.to(device),
            self.tokens.to(device),
            self.attention.to(device),
            self.present.to(device),
            self.labels.to(device),
        )


def collate(bags: Sequence[Bag]) -> Batch:
    if not bags:
        raise ValueError("No specimens to batch")
    width = max(len(sentence) for bag in bags for sentence in bag.words)
    tokens = torch.zeros(len(bags), len(INVENTORY), width, dtype=torch.long)
    attention = torch.zeros_like(tokens, dtype=torch.bool)
    for row, bag in enumerate(bags):
        if len(bag.words) != len(INVENTORY):
            raise ValueError("Every report must retain its attribute slots")
        for col, sentence in enumerate(bag.words):
            if not sentence:
                raise ValueError("Empty token sequence")
            tokens[row, col, : len(sentence)] = torch.tensor(sentence)
            attention[row, col, : len(sentence)] = True
    lengths = torch.tensor([len(bag.pixels) for bag in bags])
    owner = torch.repeat_interleave(torch.arange(len(bags)), lengths)
    return Batch(
        tuple(bag.case for bag in bags),
        torch.cat([b.pixels for b in bags]),
        owner,
        torch.cat([b.distances for b in bags]),
        tokens,
        attention,
        torch.stack([b.present for b in bags]),
        torch.tensor([b.label for b in bags], dtype=torch.float),
    )
