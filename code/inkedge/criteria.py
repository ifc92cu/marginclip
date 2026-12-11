from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Literal

import numpy as np


@dataclass(frozen=True)
class Criterion:
    name: str
    relation: Literal["at_least", "greater", "at_most"]
    limit: float

    def assess(self, value: float | None) -> Decision:
        if value is None:
            return Decision(self.name, None, self.limit, self.relation, None)
        if not np.isfinite(value):
            raise ValueError("Indeterminate estimates must be recorded as missing")
        if self.relation == "at_least":
            met = value >= self.limit
        elif self.relation == "at_most":
            met = value <= self.limit
        else:
            met = value > self.limit
        return Decision(self.name, value, self.limit, self.relation, met)


@dataclass(frozen=True)
class Decision:
    name: str
    observed: float | None
    limit: float
    relation: str
    met: bool | None


CRITERIA = (
    Criterion("internal_auc_delta", "at_least", -0.020),
    Criterion("external_auc_delta", "at_least", -0.020),
    Criterion("external_auc", "at_least", 0.85),
    Criterion("external_auc_lower_95", "greater", 0.80),
    Criterion("prospective_minus_matched_auc", "at_least", -0.05),
    Criterion("calibration_error", "at_most", 0.040),
    Criterion("weakest_site_auc", "at_least", 0.830),
    Criterion("internal_sensitivity", "at_least", 0.900),
    Criterion("prospective_sensitivity", "at_least", 0.900),
    Criterion("alerts_per_100", "at_most", 40),
    Criterion("coverage", "at_least", 0.85),
    Criterion("median_attribute_precision", "at_least", 0.75),
    Criterion("intended_decision_change", "at_least", 0.20),
)


def assess_estimates(values: Mapping[str, float | None]) -> list[Decision]:
    known = {item.name for item in CRITERIA}
    if not values.keys() <= known:
        raise ValueError("Unexpected success criterion")
    for name, value in values.items():
        if value is None:
            continue
        if name == "alerts_per_100":
            if not 0 <= value <= 100:
                raise ValueError("Alert burden is expressed per hundred operations")
        elif "delta" in name or "minus" in name:
            if not -1 <= value <= 1:
                raise ValueError("Invalid discrimination difference")
        elif not 0 <= value <= 1:
            raise ValueError("Invalid outcome proportion")
    return [item.assess(values.get(item.name)) for item in CRITERIA]
