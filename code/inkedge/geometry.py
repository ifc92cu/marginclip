from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

FloatArray = NDArray[np.float64]


def points(values: ArrayLike, minimum: int = 1) -> FloatArray:
    array = np.asarray(values, dtype=np.float64)
    if array.ndim != 2 or array.shape[1] != 2 or len(array) < minimum:
        raise ValueError("Expected planar coordinate pairs")
    if not np.isfinite(array).all():
        raise ValueError("Coordinates must be finite")
    return array


def homogeneous(coordinates: FloatArray) -> FloatArray:
    return np.column_stack((coordinates, np.ones(len(coordinates))))


@dataclass(frozen=True)
class Registration:
    matrix: FloatArray
    rms_pixels: float
    condition: float

    def transform(self, coordinates: ArrayLike) -> FloatArray:
        return homogeneous(points(coordinates)) @ self.matrix

    def inverse(self, coordinates: ArrayLike) -> FloatArray:
        linear = self.matrix[:2]
        shifted = points(coordinates) - self.matrix[2]
        return np.linalg.solve(linear.T, shifted.T).T


def fit_outline(source: ArrayLike, target: ArrayLike, tolerance: float) -> Registration | None:
    src = points(source, 3)
    dst = points(target, 3)
    if src.shape != dst.shape:
        raise ValueError("Outline landmarks must correspond")
    if not np.isfinite(tolerance) or tolerance <= 0:
        raise ValueError("Landmark tolerance must be positive")
    centroid = src.mean(axis=0)
    spread = src.std(axis=0)
    if np.any(spread <= np.finfo(float).eps):
        return None
    system = homogeneous((src - centroid) / spread)
    matrix, _, rank, singular = np.linalg.lstsq(system, dst, rcond=None)
    if rank != 3 or singular[-1] / singular[0] < 1e-8:
        return None
    linear = matrix[:2] / spread[:, None]
    if np.linalg.matrix_rank(linear) < 2:
        return None
    affine = np.vstack([linear, matrix[2] - centroid @ linear])
    residual = homogeneous(src) @ affine - dst
    error = float(np.sqrt(np.mean(np.sum(residual**2, axis=1))))
    if error > tolerance:
        return None
    return Registration(affine, error, float(singular[0] / singular[-1]))


def edge_distances(centres: ArrayLike, ink_curve: ArrayLike, microns_per_pixel: float) -> FloatArray:
    locations = points(centres)
    edge = points(ink_curve, 2)
    if microns_per_pixel <= 0 or not np.isfinite(microns_per_pixel):
        raise ValueError("Invalid physical pixel scale")
    segments = np.diff(edge, axis=0)
    squared = np.einsum("ij,ij->i", segments, segments)
    keep = squared > 0
    if not keep.any():
        raise ValueError("Inked boundary has zero length")
    start = edge[:-1][keep]
    directions = segments[keep]
    distances = np.full(len(locations), np.inf)
    for offset, vector, length in zip(start, directions, squared[keep], strict=True):
        relative = locations - offset
        fraction = np.clip(relative @ vector / length, 0, 1)
        difference = relative - fraction[:, None] * vector
        distances = np.minimum(distances, np.einsum("ij,ij->i", difference, difference))
    return np.asarray(np.sqrt(distances) * microns_per_pixel / 1000, dtype=np.float64)


def registered_distances(
    centres: ArrayLike,
    outline_radio: ArrayLike,
    outline_slide: ArrayLike,
    ink_radio: ArrayLike,
    mpp: float,
    tolerance: float,
) -> FloatArray:
    registration = fit_outline(outline_radio, outline_slide, tolerance)
    locations = points(centres)
    if registration is None:
        return np.full(len(locations), np.inf)
    return edge_distances(locations, registration.transform(ink_radio), mpp)
