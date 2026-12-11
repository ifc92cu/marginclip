from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, Self

import numpy as np
from numpy.typing import NDArray
from PIL import Image
from scipy import ndimage

RGB = NDArray[np.uint8]
Mask = NDArray[np.bool_]


class Slide(Protocol):
    @property
    def dimensions(self) -> tuple[int, int]: ...
    def thumbnail(self, size: tuple[int, int]) -> RGB: ...
    def read(self, x: int, y: int, width: int) -> RGB: ...


class WholeSlide:
    def __init__(self, path: Path) -> None:
        import openslide

        self.handle = openslide.OpenSlide(str(path))
        self.dimensions = self.handle.dimensions

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc: object) -> None:
        self.handle.close()

    def thumbnail(self, size: tuple[int, int]) -> RGB:
        image = self.handle.get_thumbnail(size).convert("RGB")
        return np.asarray(image.resize(size, Image.Resampling.BOX))

    def read(self, x: int, y: int, width: int) -> RGB:
        image = self.handle.read_region((x, y), 0, (width, width)).convert("RGB")
        return np.asarray(image)


class RasterSlide:
    def __init__(self, image: Image.Image) -> None:
        self.image = image.convert("RGB")
        self.dimensions = self.image.size

    def thumbnail(self, size: tuple[int, int]) -> RGB:
        return np.asarray(self.image.resize(size, Image.Resampling.BOX))

    def read(self, x: int, y: int, width: int) -> RGB:
        return np.asarray(self.image.crop((x, y, x + width, y + width)))


def saturation(rgb: RGB) -> NDArray[np.float64]:
    if rgb.ndim != 3 or rgb.shape[-1] != 3 or rgb.dtype != np.uint8:
        raise ValueError("An eight-bit RGB image is required")
    maxima = rgb.max(axis=2).astype(float)
    minima = rgb.min(axis=2)
    return np.asarray(
        np.divide(maxima - minima, maxima, out=np.zeros_like(maxima), where=maxima > 0), dtype=np.float64
    )


def otsu(values: NDArray[np.float64]) -> float:
    counts, edges = np.histogram(values, bins=256, range=(0, 1))
    centres = (edges[1:] + edges[:-1]) / 2
    total = counts.sum()
    if total == 0:
        raise ValueError("Empty saturation field")
    left = np.cumsum(counts)
    right = total - left
    first = np.cumsum(counts * centres)
    numerator = (first[-1] * left - first * total) ** 2
    valid = (left > 0) & (right > 0)
    if not valid.any():
        return float(values.min())
    criterion = np.divide(numerator, left * right, out=np.full(256, -np.inf), where=valid)
    return float(edges[int(criterion.argmax()) + 1])


def tissue_mask(thumbnail: RGB, mpp: float, downsample: int = 16, erosion: int = 20) -> Mask:
    if mpp <= 0 or downsample < 1 or erosion < 0:
        raise ValueError("Invalid tissue mask geometry")
    channel = saturation(thumbnail)
    binary = channel > otsu(channel)
    closed = ndimage.binary_closing(binary, structure=np.ones((7, 7), dtype=bool))
    components, count = ndimage.label(closed)
    if count == 0:
        return np.zeros_like(closed)
    area = np.bincount(components.ravel()) * (mpp * downsample / 1000) ** 2
    keep = area >= 0.2
    keep[0] = False
    tissue = keep[components]
    if erosion:
        tissue = ndimage.binary_erosion(tissue, iterations=erosion)
    return np.asarray(tissue, dtype=np.bool_)


def focus_measure(image: RGB) -> float:
    grayscale = np.asarray(Image.fromarray(image).convert("L"), dtype=float)
    return float(ndimage.laplace(grayscale).var())


@dataclass(frozen=True)
class Patch:
    x: int
    y: int
    width: int
    saturation: float
    focus: float

    def centre(self) -> tuple[float, float]:
        return self.x + self.width / 2, self.y + self.width / 2


@dataclass(frozen=True)
class Selection:
    patches: tuple[Patch, ...]
    candidates: int
    low_focus_fraction: float
    fold_fraction: float
    exclusion: str | None


def grid(mask: Mask, dimensions: tuple[int, int], width: int, fraction: float) -> Iterator[tuple[int, int]]:
    if width < 2 or not 0 < fraction <= 1:
        raise ValueError("Invalid extraction grid")
    height, columns = mask.shape
    slide_w, slide_h = dimensions
    integral = np.pad(mask.astype(np.int64).cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    for y in range(0, slide_h - width + 1, width // 2):
        top = y * height // slide_h
        bottom = min(height, ((y + width) * height + slide_h - 1) // slide_h)
        for x in range(0, slide_w - width + 1, width // 2):
            left = x * columns // slide_w
            right = min(columns, ((x + width) * columns + slide_w - 1) // slide_w)
            area = (
                integral[bottom, right] - integral[bottom, left] - integral[top, right] + integral[top, left]
            )
            if area >= fraction * (bottom - top) * (right - left):
                yield x, y


def select_tiles(
    slide: Slide,
    mask: Mask,
    focus_reference: NDArray[np.float64],
    fold_fraction: float,
    width: int = 224,
    mask_fraction: float = 1,
) -> Selection:
    if len(focus_reference) == 0 or not np.isfinite(focus_reference).all() or (focus_reference < 0).any():
        raise ValueError("Focus reference must contain measured development-slide values")
    if not 0 <= fold_fraction <= 1:
        raise ValueError("Tissue-fold area fraction must be in [0, 1]")
    candidates = []
    for x, y in grid(mask, slide.dimensions, width, mask_fraction):
        rgb = slide.read(x, y, width)
        candidates.append(Patch(x, y, width, float(saturation(rgb).mean()), focus_measure(rgb)))
    if not candidates:
        return Selection((), 0, 0, fold_fraction, "no_tissue_grid")
    focus = np.array([tile.focus for tile in candidates])
    lower = float(np.quantile(focus, 0.1))
    failed = float(np.mean(focus < np.quantile(focus_reference, 0.05)))
    reason = None
    if failed > 0.15:
        reason = "focus"
    elif fold_fraction > 0.25:
        reason = "fold"
    patches = tuple(p for p in candidates if 0.04 <= p.saturation <= 0.62 and p.focus >= lower)
    if not patches and reason is None:
        reason = "empty_after_filter"
    return Selection(patches if reason is None else (), len(candidates), failed, fold_fraction, reason)


@dataclass(frozen=True)
class StainBasis:
    vectors: NDArray[np.float64]
    scale: NDArray[np.float64]

    @classmethod
    def fit(cls, thumbnail: RGB) -> StainBasis:
        optical = -np.log((thumbnail.reshape(-1, 3).astype(float) + 1) / 256)
        tissue = optical[np.min(optical, axis=1) > 0.15]
        if len(tissue) < 3:
            raise ValueError("Slide has insufficient stained tissue")
        _, eigenvectors = np.linalg.eigh(np.cov(tissue.T))
        basis = eigenvectors[:, -2:]
        if basis[:, 1].sum() < 0:
            basis[:, 1] *= -1
        projected = tissue @ basis
        angles = np.arctan2(projected[:, 0], projected[:, 1])
        low, high = np.quantile(angles, [0.01, 0.99])
        vectors = basis @ np.array([[np.sin(low), np.sin(high)], [np.cos(low), np.cos(high)]])
        vectors = vectors[:, np.argsort(-vectors[0])]
        if np.linalg.matrix_rank(vectors) < 2:
            raise ValueError("Degenerate stain basis")
        density = np.maximum(np.linalg.lstsq(vectors, tissue.T, rcond=None)[0], 0)
        scale = np.quantile(density, 0.99, axis=1)
        if np.any(scale < 1e-6):
            raise ValueError("Unresolved stain channel")
        return cls(vectors, scale)

    def normalize(self, image: RGB) -> RGB:
        optical = -np.log((image.reshape(-1, 3).astype(float) + 1) / 256)
        concentrations = np.maximum(np.linalg.lstsq(self.vectors, optical.T, rcond=None)[0], 0)
        reference = np.array([[0.65, 0.07], [0.70, 0.99], [0.29, 0.11]])
        scaled = concentrations * (np.array([1.97, 1.03]) / self.scale)[:, None]
        transmitted = np.exp(-(reference @ scaled).T)
        return np.asarray(np.clip(256 * transmitted - 1, 0, 255).reshape(image.shape), dtype=np.uint8)
