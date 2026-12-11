from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike
from scipy.special import logsumexp

from .discrimination import Floats, numeric


@dataclass(frozen=True)
class NoisePair:
    image_variance: float
    text_variance: float
    covariance: float

    def __post_init__(self) -> None:
        values = np.array([self.image_variance, self.text_variance, self.covariance])
        if not np.isfinite(values).all() or min(values[:2]) < 0:
            raise ValueError("Invalid modality noise moments")
        if self.covariance**2 > self.image_variance * self.text_variance + 1e-12:
            raise ValueError("Noise covariance is not positive semidefinite")

    def sum_variance(self) -> float:
        return self.image_variance + self.text_variance + 2 * self.covariance

    def mixture(self, image_weight: float) -> float:
        if not 0 <= image_weight <= 1:
            raise ValueError("Mixture requires convex weights")
        text_weight = 1 - image_weight
        return (
            image_weight**2 * self.image_variance
            + text_weight**2 * self.text_variance
            + 2 * image_weight * text_weight * self.covariance
        )

    def best_weight(self) -> float:
        difference_variance = self.image_variance + self.text_variance - 2 * self.covariance
        if difference_variance <= 0:
            return 1.0
        return float(np.clip((self.text_variance - self.covariance) / difference_variance, 0, 1))

    def gain(self) -> float:
        return min(self.image_variance, self.text_variance) - self.mixture(self.best_weight())


def predictor_shift(head_norm: float, lipschitz: float, displacement: float) -> float:
    factors = np.asarray([head_norm, lipschitz, displacement])
    if not np.isfinite(factors).all() or np.any(factors < 0):
        raise ValueError("Nonnegative finite norms and displacement required")
    return float(np.prod(factors))


def benefit_bound(variation: float, prevalence: float, risk_threshold: float) -> float:
    if not 0 <= variation <= 1 or not 0 <= prevalence <= 1 or not 0 < risk_threshold < 1:
        raise ValueError("Invalid probability in drift bound")
    return variation * (prevalence + (1 - prevalence) * risk_threshold / (1 - risk_threshold))


def distribution(values: ArrayLike) -> Floats:
    array = numeric(values)
    if np.any(array <= 0) or not np.isclose(array.sum(), 1):
        raise ValueError("Positive finite distribution with unit mass required")
    return array


def density_ratio(conditional: ArrayLike, marginal: ArrayLike) -> Floats:
    p = distribution(conditional)
    q = distribution(marginal)
    if p.shape != q.shape:
        raise ValueError("Distributions have unequal supports")
    return np.log(p) - np.log(q)


def population_loss(scores: ArrayLike, conditional: ArrayLike, marginal: ArrayLike) -> float:
    s = numeric(scores)
    p, q = distribution(conditional), distribution(marginal)
    if p.shape != q.shape or s.shape != p.shape:
        raise ValueError("Scores and masses must share a support")
    return float(logsumexp(s + np.log(q)) - p @ s)
