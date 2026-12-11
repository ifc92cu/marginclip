from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.stats import norm, rankdata

Floats = NDArray[np.float64]
Ints = NDArray[np.int64]


def numeric(values: ArrayLike) -> Floats:
    array = np.asarray(values, dtype=np.float64)
    if array.ndim != 1 or not array.size or not np.isfinite(array).all():
        raise ValueError("A nonempty finite vector is required")
    return array


def probabilities(values: ArrayLike) -> Floats:
    array = numeric(values)
    if np.any((array < 0) | (array > 1)):
        raise ValueError("Risk must lie between zero and one")
    return array


def binary(values: ArrayLike) -> Ints:
    labels = numeric(values)
    if not np.isin(labels, [0, 1]).all():
        raise ValueError("Binary outcomes required")
    return labels.astype(np.int64)


def paired(outcomes: ArrayLike, scores: ArrayLike) -> tuple[Ints, Floats]:
    labels = binary(outcomes)
    values = numeric(scores)
    if len(labels) != len(values):
        raise ValueError("Outcome and score counts differ")
    return labels, values


def both_classes(labels: Ints) -> tuple[int, int]:
    positives = int(labels.sum())
    negatives = len(labels) - positives
    if not positives or not negatives:
        raise ValueError("Discrimination requires both margin states")
    return positives, negatives


def auc(outcomes: ArrayLike, scores: ArrayLike) -> float:
    labels, values = paired(outcomes, scores)
    positives, negatives = both_classes(labels)
    ranks = rankdata(values)
    wins = ranks[labels == 1].sum() - positives * (positives + 1) / 2
    return float(wins / (positives * negatives))


@dataclass(frozen=True)
class Curve:
    thresholds: Floats
    tp: Ints
    fp: Ints
    positives: int
    negatives: int

    def sensitivity(self) -> Floats:
        return self.tp / self.positives

    def false_positive_rate(self) -> Floats:
        return self.fp / self.negatives

    def precision(self) -> Floats:
        calls = self.tp + self.fp
        return np.asarray(
            np.divide(self.tp, calls, out=np.ones(len(calls)), where=calls > 0), dtype=np.float64
        )

    def average_precision(self) -> float:
        return float(np.diff(self.sensitivity()) @ self.precision()[1:])


def rank_curve(outcomes: ArrayLike, scores: ArrayLike) -> Curve:
    labels, values = paired(outcomes, scores)
    positives, negatives = both_classes(labels)
    order = np.argsort(-values, kind="stable")
    sorted_values = values[order]
    ends = np.r_[np.nonzero(np.diff(sorted_values))[0], len(values) - 1]
    tp = np.cumsum(labels[order])[ends]
    fp = ends + 1 - tp
    return Curve(np.r_[np.inf, sorted_values[ends]], np.r_[0, tp], np.r_[0, fp], positives, negatives)


@dataclass(frozen=True)
class Difference:
    first: float
    second: float
    delta: float
    standard_error: float
    low: float
    high: float
    pvalue: float


def placements(positive_scores: Floats, negative_scores: Floats) -> tuple[Floats, Floats]:
    neg = np.sort(negative_scores)
    pos = np.sort(positive_scores)
    wins = np.searchsorted(neg, positive_scores, side="left")
    nonloss = np.searchsorted(neg, positive_scores, side="right")
    first = (wins + nonloss) / (2 * len(neg))
    fewer = np.searchsorted(pos, negative_scores, side="left")
    at_most = np.searchsorted(pos, negative_scores, side="right")
    second = 1 - (fewer + at_most) / (2 * len(pos))
    return first, second


def paired_delong(
    outcomes: ArrayLike, first: ArrayLike, second: ArrayLike, confidence: float = 0.95
) -> Difference:
    labels, left = paired(outcomes, first)
    _, right = paired(labels, second)
    npos, nneg = both_classes(labels)
    if min(npos, nneg) < 2 or not 0 < confidence < 1:
        raise ValueError("DeLong requires two observations per class and a valid confidence level")
    pos = labels == 1
    lp, ln = placements(left[pos], left[~pos])
    rp, rn = placements(right[pos], right[~pos])
    x, y = float(lp.mean()), float(rp.mean())
    delta = x - y
    variance = float(np.var(lp - rp, ddof=1) / npos + np.var(ln - rn, ddof=1) / nneg)
    error = math.sqrt(variance)
    half = float(norm.ppf((1 + confidence) / 2)) * error
    if error:
        pvalue = float(2 * norm.sf(abs(delta) / error))
    else:
        pvalue = float(delta == 0)
    return Difference(x, y, delta, error, delta - half, delta + half, pvalue)


def safe_ratio(numerator: float, denominator: float) -> float | None:
    return numerator / denominator if denominator else None


@dataclass(frozen=True)
class Counts:
    true_alert: int
    false_alert: int
    cleared: int
    missed: int

    def __post_init__(self) -> None:
        if min(self.true_alert, self.false_alert, self.cleared, self.missed) < 0 or self.size < 1:
            raise ValueError("Invalid alert counts")

    @property
    def size(self) -> int:
        return self.true_alert + self.false_alert + self.cleared + self.missed

    @property
    def alerts(self) -> int:
        return self.true_alert + self.false_alert

    @property
    def events(self) -> int:
        return self.true_alert + self.missed

    def operating_point(self) -> dict[str, float | None]:
        sensitivity = safe_ratio(self.true_alert, self.events)
        specificity = safe_ratio(self.cleared, self.size - self.events)
        if sensitivity is None or specificity is None:
            lr_positive = lr_negative = None
        else:
            lr_positive = safe_ratio(sensitivity, 1 - specificity)
            lr_negative = safe_ratio(1 - sensitivity, specificity)
        return {
            "sensitivity": sensitivity,
            "specificity": specificity,
            "ppv": safe_ratio(self.true_alert, self.alerts),
            "npv": safe_ratio(self.cleared, self.size - self.alerts),
            "prevalence": self.events / self.size,
            "alerts_per_100": 100 * self.alerts / self.size,
            "positive_likelihood_ratio": lr_positive,
            "negative_likelihood_ratio": lr_negative,
        }


def counts_at(outcomes: ArrayLike, risks: ArrayLike, threshold: float) -> Counts:
    labels, scores = paired(outcomes, probabilities(risks))
    if not 0 <= threshold <= 1:
        raise ValueError("Invalid threshold")
    positive = labels.astype(bool)
    alerts = scores >= threshold
    return Counts(
        int(np.sum(alerts & positive)),
        int(np.sum(alerts & ~positive)),
        int(np.sum(~alerts & ~positive)),
        int(np.sum(~alerts & positive)),
    )


def development_threshold(
    outcomes: ArrayLike, risks: ArrayLike, candidates: ArrayLike, minimum: float = 0.90
) -> float:
    labels, scores = paired(outcomes, probabilities(risks))
    both_classes(labels)
    if not 0 < minimum <= 1:
        raise ValueError("Invalid sensitivity requirement")
    positives = np.sort(scores[labels == 1])
    grid = np.unique(probabilities(candidates))
    sensitivity = 1 - np.searchsorted(positives, grid, side="left") / len(positives)
    feasible = grid[sensitivity >= minimum]
    if not len(feasible):
        raise ValueError("Development grid has no eligible threshold")
    return float(feasible.min())


def decision_curve(outcomes: ArrayLike, risks: ArrayLike, thresholds: ArrayLike) -> list[dict[str, float]]:
    labels, scores = paired(outcomes, probabilities(risks))
    grid = probabilities(thresholds)
    if np.any(grid == 1):
        raise ValueError("Decision-curve odds are undefined at one")
    prevalence = float(labels.mean())
    output = []
    for threshold in grid:
        counts = counts_at(labels, scores, float(threshold))
        odds = float(threshold / (1 - threshold))
        model = (counts.true_alert - counts.false_alert * odds) / counts.size
        all_cases = prevalence - (1 - prevalence) * odds
        output.append(
            {"threshold": float(threshold), "model": model, "treat_all": all_cases, "treat_none": 0.0}
        )
    return output
