from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike
from scipy.optimize import minimize
from scipy.special import expit

from .discrimination import Floats, both_classes, numeric, paired, probabilities, safe_ratio


@dataclass(frozen=True)
class Bin:
    size: int
    events: int
    mean_prediction: float
    fraction_positive: float
    minimum: float
    maximum: float


def equal_mass(outcomes: ArrayLike, risks: ArrayLike, count: int = 10) -> list[Bin]:
    labels, values = paired(outcomes, probabilities(risks))
    if count < 1:
        raise ValueError("Positive bin count required")
    order = np.argsort(values, kind="stable")
    bins = []
    for segment in np.array_split(order, min(count, len(order))):
        scores = values[segment]
        events = int(labels[segment].sum())
        size = len(segment)
        bins.append(
            Bin(size, events, float(scores.mean()), events / size, float(scores.min()), float(scores.max()))
        )
    return bins


def expected_error(bins: list[Bin]) -> float:
    total = sum(item.size for item in bins)
    if not total:
        raise ValueError("Calibration bins are empty")
    return sum(item.size * abs(item.mean_prediction - item.fraction_positive) for item in bins) / total


@dataclass(frozen=True)
class Brier:
    raw: float
    reliability: float
    resolution: float
    uncertainty: float
    grouping_residual: float


def brier_terms(outcomes: ArrayLike, risks: ArrayLike, count: int = 10) -> Brier:
    labels, values = paired(outcomes, probabilities(risks))
    bins = equal_mass(labels, values, count)
    raw = float(np.mean((values - labels) ** 2))
    prevalence = float(labels.mean())
    uncertainty = prevalence * (1 - prevalence)
    resolution = sum(b.size * (b.fraction_positive - prevalence) ** 2 for b in bins) / len(labels)
    reliability = sum(b.size * (b.fraction_positive - b.mean_prediction) ** 2 for b in bins) / len(labels)
    return Brier(raw, reliability, resolution, uncertainty, raw - reliability + resolution - uncertainty)


def log_odds(risks: ArrayLike, epsilon: float = 1e-7) -> Floats:
    if not 0 < epsilon < 0.5:
        raise ValueError("Invalid boundary clipping")
    scores = np.clip(probabilities(risks), epsilon, 1 - epsilon)
    return np.log(scores) - np.log1p(-scores)


@dataclass(frozen=True)
class Recalibration:
    intercept: float
    slope: float

    def apply(self, risks: ArrayLike) -> Floats:
        return np.asarray(expit(self.intercept + self.slope * log_odds(risks)), dtype=np.float64)


def fit_calibration(outcomes: ArrayLike, risks: ArrayLike) -> Recalibration:
    labels, logits = paired(outcomes, log_odds(risks))
    both_classes(labels)
    positive, negative = logits[labels == 1], logits[labels == 0]
    if positive.min() >= negative.max() or negative.min() >= positive.max():
        raise ValueError("Slope is unidentifiable under constant scores or separation")
    design = np.column_stack([np.ones(len(labels)), logits])

    def objective(coef: Floats) -> tuple[float, Floats]:
        linear = design @ coef
        loss = np.logaddexp(0, linear) - labels * linear
        grad = design.T @ (expit(linear) - labels) / len(labels)
        return float(loss.mean()), grad

    result = minimize(objective, np.array([0.0, 1.0]), method="BFGS", jac=True, options={"gtol": 1e-8})
    if not result.success and np.linalg.norm(result.jac) > 1e-6:
        raise ValueError("Logistic recalibration failed to converge")
    return Recalibration(float(result.x[0]), float(result.x[1]))


def observed_expected(outcomes: ArrayLike, risks: ArrayLike) -> float | None:
    labels, scores = paired(outcomes, probabilities(risks))
    return safe_ratio(float(labels.sum()), float(scores.sum()))


def total_variation(reference: ArrayLike, current: ArrayLike, edges: ArrayLike) -> float:
    ref = probabilities(reference)
    window = probabilities(current)
    boundaries = numeric(edges)
    if len(boundaries) < 2 or boundaries[0] != 0 or boundaries[-1] != 1 or np.any(np.diff(boundaries) <= 0):
        raise ValueError("Fixed bins must partition the entire risk scale")
    first = np.histogram(ref, bins=boundaries)[0] / len(ref)
    second = np.histogram(window, bins=boundaries)[0] / len(window)
    return float(np.abs(first - second).sum() / 2)
