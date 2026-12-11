from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from scipy.stats import beta

from .discrimination import safe_ratio


@dataclass(frozen=True)
class Proportion:
    numerator: int
    denominator: int
    estimate: float | None
    lower: float | None
    upper: float | None


def binomial_interval(events: int, observations: int, confidence: float = 0.95) -> Proportion:
    if not 0 <= events <= observations or not 0 < confidence < 1:
        raise ValueError("Invalid event count or coverage probability")
    if observations == 0:
        return Proportion(events, observations, None, None, None)
    tail = (1 - confidence) / 2
    lower = float(beta.ppf(tail, events, observations - events + 1)) if events else 0.0
    upper = float(beta.ppf(1 - tail, events + 1, observations - events)) if events < observations else 1.0
    return Proportion(events, observations, events / observations, lower, upper)


@dataclass(frozen=True)
class HistologyEndpoint:
    invasive_ink: bool | None
    dcis_ink: bool | None
    nearest_mm: float | None

    def __post_init__(self) -> None:
        if any(type(value) not in {bool, type(None)} for value in (self.invasive_ink, self.dcis_ink)):
            raise ValueError("Ink-on-tumour observations require histological calls")
        if self.nearest_mm is not None:
            if not np.isfinite(self.nearest_mm) or self.nearest_mm < 0:
                raise ValueError("Measured clearance must be nonnegative")
            if self.positive() is True and self.nearest_mm > 0:
                raise ValueError("Involved edge has zero clearance")
            if self.positive() is False and self.nearest_mm == 0:
                raise ValueError("Zero clearance conflicts with recorded clear margin")

    def positive(self) -> bool | None:
        if self.invasive_ink or self.dcis_ink:
            return True
        if self.invasive_ink is None or self.dcis_ink is None:
            return None
        return False

    def close(self) -> bool | None:
        if self.positive() or self.nearest_mm is None:
            return False if self.positive() else None
        return 0 < self.nearest_mm <= 2


@dataclass(frozen=True)
class FollowUp:
    case: str
    observed_days: int
    reexcision_day: int | None
    residual_at_reexcision: bool | None
    local_recurrence_day: int | None
    distant_recurrence_day: int | None

    def __post_init__(self) -> None:
        if self.observed_days < 0:
            raise ValueError("Negative follow-up duration")
        for day in (self.reexcision_day, self.local_recurrence_day, self.distant_recurrence_day):
            if day is not None and not 0 <= day <= self.observed_days:
                raise ValueError("Outcome falls outside available follow-up")
        if self.reexcision_day is None and self.residual_at_reexcision is not None:
            raise ValueError("Residual disease requires a re-excision specimen")

    def observed_at(self, event: int | None, horizon: int) -> bool | None:
        if horizon < 1:
            raise ValueError("Follow-up horizon must be positive")
        if event is not None and event <= horizon:
            return True
        if self.observed_days >= horizon:
            return False
        return None


def observed_proportion(observations: Sequence[bool | None]) -> Proportion:
    known = [x for x in observations if x is not None]
    return binomial_interval(sum(known), len(known))


def followup_report(rows: Sequence[FollowUp]) -> dict[str, Proportion]:
    if not rows or len({r.case for r in rows}) != len(rows):
        raise ValueError("Expected unique specimen follow-up records")
    operated = [r for r in rows if r.reexcision_day is not None and r.reexcision_day <= 365]
    return {
        "reexcision_90d": observed_proportion([r.observed_at(r.reexcision_day, 90) for r in rows]),
        "reexcision_12mo": observed_proportion([r.observed_at(r.reexcision_day, 365) for r in rows]),
        "residual_at_reexcision": observed_proportion([r.residual_at_reexcision for r in operated]),
        "local_24mo": observed_proportion([r.observed_at(r.local_recurrence_day, 730) for r in rows]),
        "distant_24mo": observed_proportion([r.observed_at(r.distant_recurrence_day, 730) for r in rows]),
    }


@dataclass(frozen=True)
class WorkflowTimes:
    case: str
    radiograph: float | None
    stain_complete: float | None
    scan_complete: float
    score_complete: float
    acknowledged: float | None
    review_complete: float
    plan_documented: float | None

    def __post_init__(self) -> None:
        times = [
            self.radiograph,
            self.stain_complete,
            self.scan_complete,
            self.score_complete,
            self.acknowledged,
        ]
        observed = [v for v in times if v is not None]
        if not np.isfinite(observed).all() or any(a > b for a, b in zip(observed, observed[1:])):
            raise ValueError("Workflow clocks are nonfinite or out of order")
        if not np.isfinite(self.review_complete):
            raise ValueError("Invalid end of frozen review")
        if self.plan_documented is not None:
            if not np.isfinite(self.plan_documented) or self.plan_documented < self.score_complete:
                raise ValueError("Invalid post-score plan time")

    def intervals(self) -> dict[str, float | None]:
        radiograph = self.radiograph
        ack = self.acknowledged
        plan = self.plan_documented
        return {
            "stain_after_radiograph": (
                self.stain_complete - radiograph
                if radiograph is not None and self.stain_complete is not None
                else None
            ),
            "scan_after_radiograph": self.scan_complete - radiograph if radiograph is not None else None,
            "score_after_radiograph": self.score_complete - radiograph if radiograph is not None else None,
            "score_after_scan": self.score_complete - self.scan_complete,
            "minutes_available_before_closure": self.review_complete - self.score_complete,
            "acknowledgement_after_score": ack - self.score_complete if ack is not None else None,
            "plan_after_score": plan - self.score_complete if plan is not None else None,
        }


@dataclass(frozen=True)
class TimeSummary:
    present: int
    missing: int
    median: float | None
    lower_quartile: float | None
    upper_quartile: float | None


def timing_report(rows: Sequence[WorkflowTimes]) -> dict[str, TimeSummary]:
    if not rows or len({r.case for r in rows}) != len(rows):
        raise ValueError("Unaligned or empty timing series")
    observations = [r.intervals() for r in rows]
    result = {}
    for measure in observations[0]:
        valid = [value for row in observations if (value := row[measure]) is not None]
        if valid:
            low, median, upper = np.quantile(valid, [0.25, 0.5, 0.75])
            result[measure] = TimeSummary(
                len(valid), len(rows) - len(valid), float(median), float(low), float(upper)
            )
        else:
            result[measure] = TimeSummary(0, len(rows), None, None, None)
    return result


@dataclass(frozen=True)
class Miss:
    case: str
    margin_type: str
    frozen_blocks: int
    radiograph: str
    root_cause: str

    def __post_init__(self) -> None:
        if self.margin_type not in {"invasive", "dcis", "mixed"} or self.frozen_blocks < 1:
            raise ValueError("Unknown final margin type or invalid block count")
        if self.radiograph not in {"positive", "negative", "unavailable"}:
            raise ValueError("Invalid radiograph designation")
        if self.root_cause not in {"sampling", "registration", "incomplete_report", "low_contrast", "other"}:
            raise ValueError("Unrecognised adjudicated root cause")


def reconcile_misses(missed_cases: Sequence[str], register: Sequence[Miss]) -> dict[str, object]:
    keys = {row.case for row in register}
    if keys != set(missed_cases) or len(keys) != len(register) or len(set(missed_cases)) != len(missed_cases):
        raise ValueError("Miss register does not reconcile with the frozen decision rule")
    return {
        "misses": len(keys),
        "by_cause": dict(Counter(row.root_cause for row in register)),
        "by_margin": dict(Counter(row.margin_type for row in register)),
        "one_block_fraction": safe_ratio(sum(row.frozen_blocks == 1 for row in register), len(keys)),
        "negative_radiograph_fraction": safe_ratio(
            sum(row.radiograph == "negative" for row in register), len(keys)
        ),
    }
