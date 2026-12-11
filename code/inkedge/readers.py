from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from itertools import combinations

import numpy as np
from numpy.typing import ArrayLike

from .discrimination import auc, binary, counts_at

MODES = ("unaided", "image", "aligned")


@dataclass(frozen=True)
class Session:
    reader: str
    mode: str
    day: int
    cases: tuple[str, ...]


def enrich(cases: Sequence[str], truth: ArrayLike, per_class: int, seed: int) -> tuple[str, ...]:
    labels = binary(truth)
    if len(cases) != len(labels) or len(set(cases)) != len(cases):
        raise ValueError("Reader frame requires one row per specimen")
    if per_class < 1 or min(np.bincount(labels, minlength=2)) < per_class:
        raise ValueError("Insufficient specimens for enrichment")
    rng = np.random.default_rng(seed)
    selected = np.concatenate(
        [rng.choice(np.flatnonzero(labels == outcome), per_class, replace=False) for outcome in (0, 1)]
    )
    rng.shuffle(selected)
    return tuple(cases[index] for index in selected)


def schedule(readers: Sequence[str], cases: Sequence[str], seed: int) -> list[Session]:
    if not readers or len(readers) % 3 or len(set(readers)) != len(readers):
        raise ValueError("Balanced assignments need unique readers in multiples of three")
    if len(cases) < 3 or len(set(cases)) != len(cases):
        raise ValueError("At least three distinct specimens are required")
    rng = np.random.default_rng(seed)
    assignment = rng.permutation(len(readers))
    output = []
    for index, reader_index in enumerate(assignment):
        previous: set[tuple[str, ...]] = set()
        for period in range(3):
            order = tuple(str(value) for value in rng.permutation(cases))
            while order in previous:
                order = order[1:] + order[:1]
            previous.add(order)
            mode = MODES[(index + period) % len(MODES)]
            output.append(Session(readers[reader_index], mode, period * 28, order))
    return output


def kappa(first: ArrayLike, second: ArrayLike) -> float | None:
    a, b = binary(first), binary(second)
    if a.shape != b.shape:
        raise ValueError("Reader calls must be paired")
    observed = float(np.mean(a == b))
    marginal_a = float(np.mean(a))
    marginal_b = float(np.mean(b))
    expected = marginal_a * marginal_b + (1 - marginal_a) * (1 - marginal_b)
    return (observed - expected) / (1 - expected) if expected < 1 else None


@dataclass(frozen=True)
class Read:
    reader: str
    case: str
    mode: str
    risk: float
    call: int
    seconds: float

    def __post_init__(self) -> None:
        if self.mode not in MODES or self.call not in (0, 1) or not 0 <= self.risk <= 1:
            raise ValueError("Invalid reader mode, call or confidence")
        if self.seconds <= 0 or not np.isfinite(self.seconds):
            raise ValueError("Invalid reading time")


class ReaderPanel:
    def __init__(self, truth: Mapping[str, int], reads: Sequence[Read]) -> None:
        self.truth = dict(truth)
        binary(list(self.truth.values()))
        self.arms: dict[tuple[str, str], dict[str, Read]] = defaultdict(dict)
        for item in reads:
            group = self.arms[item.reader, item.mode]
            if item.case in group or item.case not in self.truth:
                raise ValueError("Duplicate or unlinked reader call")
            group[item.case] = item
        self.readers = sorted({reader for reader, _ in self.arms})
        if not self.readers:
            raise ValueError("Empty reader panel")
        self.cases = sorted(self.truth)
        for reader in self.readers:
            for mode in MODES:
                if self.arms[reader, mode].keys() != self.truth.keys():
                    raise ValueError("Incomplete crossed reading design")

    def arbitration(self) -> dict[str, int]:
        disagreements: Counter[str] = Counter()
        for group in self.arms.values():
            for case, read in group.items():
                if read.call != self.truth[case]:
                    disagreements[case] += 1
        return dict(disagreements)

    def by_reader(self) -> list[dict[str, object]]:
        rows = []
        labels = [self.truth[case] for case in self.cases]
        for (reader, mode), group in sorted(self.arms.items()):
            values = [group[case] for case in self.cases]
            calls = [item.call for item in values]
            metrics = counts_at(labels, calls, 0.5).operating_point()
            rows.append(
                {
                    "reader": reader,
                    "mode": mode,
                    "auc": auc(labels, [item.risk for item in values]),
                    "mean_minutes": float(np.mean([item.seconds for item in values])) / 60,
                    "sensitivity": metrics["sensitivity"],
                    "specificity": metrics["specificity"],
                    "agreement_with_reference": kappa(calls, labels),
                }
            )
        return rows

    def interreader(self, mode: str) -> list[tuple[str, str, float | None]]:
        if mode not in MODES:
            raise ValueError("Unknown reading mode")
        comparisons = []
        for a, b in combinations(self.readers, 2):
            left = [self.arms[a, mode][case].call for case in self.cases]
            right = [self.arms[b, mode][case].call for case in self.cases]
            comparisons.append((a, b, kappa(left, right)))
        return comparisons

    def paired_effect(self, first: str, second: str) -> dict[str, float]:
        if first not in MODES or second not in MODES or first == second:
            raise ValueError("Specify two different reading modes")
        truth = [self.truth[case] for case in self.cases]
        effects = []
        time_differences: list[float] = []
        for reader in self.readers:
            left = self.arms[reader, first]
            right = self.arms[reader, second]
            effects.append(
                auc(truth, [left[c].risk for c in self.cases])
                - auc(truth, [right[c].risk for c in self.cases])
            )
            time_differences.extend(left[c].seconds - right[c].seconds for c in self.cases)
        return {
            "mean_within_reader_auc_delta": float(np.mean(effects)),
            "median_paired_seconds_delta": float(np.median(time_differences)),
        }
