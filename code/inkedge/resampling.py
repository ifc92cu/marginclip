from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike

from .discrimination import Floats, Ints, auc, binary, paired


@dataclass(frozen=True)
class Interval:
    estimate: float
    lower: float
    upper: float
    requested: int
    valid: int


class ClusterDesign:
    def __init__(self, outcomes: ArrayLike, patients: Sequence[str], sites: Sequence[str]) -> None:
        self.outcomes = binary(outcomes)
        if len(patients) != len(self.outcomes) or len(sites) != len(patients):
            raise ValueError("Unaligned cluster identifiers")
        patient_rows: dict[str, list[int]] = defaultdict(list)
        patient_sites: dict[str, str] = {}
        for i, (patient, site) in enumerate(zip(patients, sites, strict=True)):
            if not patient or not site:
                raise ValueError("Missing patient or site")
            if patient_sites.setdefault(patient, site) != site:
                raise ValueError("Patient belongs to multiple sites")
            patient_rows[patient].append(i)
        self.groups: dict[str, dict[int, list[Ints]]] = {}
        for patient, indices in patient_rows.items():
            sample = np.asarray(indices, dtype=np.int64)
            status = int(self.outcomes[sample].max())
            buckets = self.groups.setdefault(patient_sites[patient], {})
            buckets.setdefault(status, []).append(sample)

    def draw(self, rng: np.random.Generator, resample_sites: bool = False) -> Ints:
        names = sorted(self.groups)
        selected = rng.choice(names, size=len(names), replace=True) if resample_sites else names
        indices: list[Ints] = []
        for site in selected:
            for clusters in self.groups[site].values():
                draws = rng.integers(0, len(clusters), size=len(clusters))
                indices.extend(clusters[j] for j in draws)
        return np.concatenate(indices)

    def draws(self, repetitions: int, seed: int, resample_sites: bool = False) -> Iterator[Ints]:
        if repetitions < 2:
            raise ValueError("At least two replicates are required")
        rng = np.random.default_rng(seed)
        for _ in range(repetitions):
            yield self.draw(rng, resample_sites)

    def interval(
        self,
        statistic: Callable[[Ints], float],
        repetitions: int = 2000,
        seed: int = 17,
        confidence: float = 0.95,
        resample_sites: bool = False,
    ) -> Interval:
        if not 0 < confidence < 1:
            raise ValueError("Confidence level must be in (0, 1)")
        estimate = statistic(np.arange(len(self.outcomes)))
        values = []
        for indices in self.draws(repetitions, seed, resample_sites):
            try:
                value = statistic(indices)
            except ValueError:
                continue
            if np.isfinite(value):
                values.append(value)
        if len(values) < 2:
            raise ValueError("Insufficient estimable bootstrap replicates")
        alpha = (1 - confidence) / 2
        lower, upper = np.quantile(values, [alpha, 1 - alpha])
        return Interval(estimate, float(lower), float(upper), repetitions, len(values))

    def discrimination(self, risks: ArrayLike, repetitions: int = 2000, seed: int = 17) -> Interval:
        labels, scores = paired(self.outcomes, risks)
        return self.interval(lambda idx: auc(labels[idx], scores[idx]), repetitions, seed)

    def difference(
        self, first: ArrayLike, second: ArrayLike, repetitions: int = 2000, seed: int = 17
    ) -> Interval:
        labels, left = paired(self.outcomes, first)
        _, right = paired(labels, second)

        def statistic(idx: Ints) -> float:
            return auc(labels[idx], left[idx]) - auc(labels[idx], right[idx])

        return self.interval(statistic, repetitions, seed)


def matched_site_difference(
    reference: ClusterDesign,
    prospective: ClusterDesign,
    reference_scores: Floats,
    prospective_scores: Floats,
    repetitions: int,
    seed: int,
) -> Interval:
    sites = sorted(prospective.groups)
    if set(sites) != set(reference.groups):
        raise ValueError("Preselect matching retrospective sites")
    _, left = paired(reference.outcomes, reference_scores)
    _, right = paired(prospective.outcomes, prospective_scores)
    if repetitions < 2:
        raise ValueError("At least two replicates required")
    rng = np.random.default_rng(seed)
    observed = auc(prospective.outcomes, right) - auc(reference.outcomes, left)
    differences = []
    for _ in range(repetitions):
        sampled = rng.choice(sites, len(sites), replace=True)
        estimates = []
        for design, scores in ((reference, left), (prospective, right)):
            selected: list[Ints] = []
            for site in sampled:
                for group in design.groups[site].values():
                    selected.extend(group[j] for j in rng.integers(len(group), size=len(group)))
            indices = np.concatenate(selected)
            if len(np.unique(design.outcomes[indices])) < 2:
                break
            estimates.append(auc(design.outcomes[indices], scores[indices]))
        if len(estimates) == 2:
            differences.append(estimates[1] - estimates[0])
    if len(differences) < 2:
        raise ValueError("Insufficient estimable paired-site draws")
    low, high = np.quantile(differences, [0.025, 0.975])
    return Interval(observed, float(low), float(high), repetitions, len(differences))
