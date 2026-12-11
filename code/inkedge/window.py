from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from .calibration import fit_calibration, total_variation
from .discrimination import auc, counts_at, safe_ratio

ACTIONS = frozenset({"shave", "extra_block", "unchanged"})


def adjudicate(first: str, second: str, third: str | None) -> str:
    if first not in ACTIONS or second not in ACTIONS:
        raise ValueError("Unknown adjudication")
    if first == second:
        return first
    if third not in ACTIONS or third is None:
        raise ValueError("Discordant votes require an independent resolution")
    return third


@dataclass(frozen=True)
class Operation:
    case: str
    site: str
    day: int
    label: int
    risk: float | None
    unavailable: str | None
    under_review: bool
    frozen_positive: bool
    acknowledgement_min: float | None
    false_reading_min: float | None
    action: str | None

    def __post_init__(self) -> None:
        if self.site not in {"A", "C", "G"} or self.day < 0 or self.label not in (0, 1):
            raise ValueError("Invalid silent-window record")
        if self.risk is None:
            if self.unavailable not in {"no_block", "focus", "fold"}:
                raise ValueError("Unscored operation requires exclusion reason")
        elif not 0 <= self.risk <= 1 or self.unavailable is not None:
            raise ValueError("Invalid scored operation")
        for minutes in (self.acknowledgement_min, self.false_reading_min):
            if minutes is not None and (not np.isfinite(minutes) or minutes < 0):
                raise ValueError("Invalid observed duration")
        if self.action is not None and self.action not in ACTIONS:
            raise ValueError("Invalid adjudicated action")


@dataclass(frozen=True)
class Tariffs:
    reexcision: float = 9800
    shave: float = 1150
    reading_minute: float = 2.10
    clearance: float = 0.70

    def __post_init__(self) -> None:
        if not np.isfinite([self.reexcision, self.shave, self.reading_minute]).all():
            raise ValueError("Tariffs must be finite")
        if min(self.reexcision, self.shave, self.reading_minute) < 0 or not 0 <= self.clearance <= 1:
            raise ValueError("Invalid economic parameters")


@dataclass(frozen=True)
class EconomicEstimate:
    operations: int
    false_reading_minutes: float
    shaves: float
    avoidable_reexcisions: float
    gross_saving: float
    shave_cost: float
    reading_cost: float
    net_saving: float


def economic_model(
    operations: int,
    alert_fraction: float,
    ppv: float,
    endorsed: float,
    minutes_per_false: float,
    tariff: Tariffs,
) -> EconomicEstimate:
    rates = (alert_fraction, ppv, endorsed)
    if operations < 1 or not all(0 <= rate <= 1 for rate in rates):
        raise ValueError("Invalid service volume or economic rate")
    if not np.isfinite(minutes_per_false) or minutes_per_false < 0:
        raise ValueError("Invalid time per false alert")
    alerts = operations * alert_fraction
    shaves = alerts * endorsed
    avoided = shaves * ppv * tariff.clearance
    minutes = alerts * (1 - ppv) * minutes_per_false
    gross = avoided * tariff.reexcision
    operating = shaves * tariff.shave
    reading = minutes * tariff.reading_minute
    return EconomicEstimate(
        operations, minutes, shaves, avoided, gross, operating, reading, gross - operating - reading
    )


class WindowAudit:
    def __init__(self, rows: Sequence[Operation], threshold: float) -> None:
        if len({row.case for row in rows}) != len(rows) or not rows:
            raise ValueError("One record per eligible operation is required")
        if not 0 < threshold < 1:
            raise ValueError("Invalid frozen threshold")
        self.rows = tuple(sorted(rows, key=lambda row: row.day))
        self.threshold = threshold
        self.scored = tuple(row for row in self.rows if row.risk is not None)
        self.alerts = tuple(row for row in self.scored if row.risk is not None and row.risk >= threshold)
        self.false = tuple(row for row in self.alerts if not row.label)
        self.misses = tuple(
            row for row in self.scored if row.label and row.risk is not None and row.risk < threshold
        )
        for row in self.rows:
            alert = row.risk is not None and row.risk >= threshold
            if not alert and (row.action is not None or row.acknowledgement_min is not None):
                raise ValueError("Adjudication and acknowledgement require an alert")
            if row.false_reading_min is not None and (not alert or row.label):
                raise ValueError("Additional reading cost is recorded for false alerts")

    def burden(self) -> dict[str, object]:
        n = len(self.scored)
        actions = Counter(row.action for row in self.alerts if row.action is not None)
        delayed = [row.acknowledgement_min for row in self.alerts if row.acknowledgement_min is not None]
        return {
            "eligible": len(self.rows),
            "scored": n,
            "coverage": n / len(self.rows),
            "exclusions": dict(Counter(row.unavailable for row in self.rows if row.risk is None)),
            "alerts": len(self.alerts),
            "per_100_scored": safe_ratio(100 * len(self.alerts), n),
            "already_under_review": sum(row.under_review for row in self.alerts),
            "false_alerts": len(self.false),
            "missed": len(self.misses),
            "missed_but_frozen_positive": sum(row.frozen_positive for row in self.misses),
            "adjudicated": sum(actions.values()),
            "actions": dict(actions),
            "acknowledged": len(delayed),
            "median_acknowledgement": float(np.median(delayed)) if delayed else None,
        }

    def cost(self, operations: int, tariffs: Tariffs) -> EconomicEstimate:
        if not self.false or any(row.false_reading_min is None for row in self.false):
            raise ValueError("Complete false-alert reading times required")
        if any(row.action is None for row in self.alerts):
            raise ValueError("Adjudicate all alerts before costing")
        ppv = 1 - len(self.false) / len(self.alerts)
        endorsement = sum(row.action == "shave" for row in self.alerts) / len(self.alerts)
        minutes = float(np.mean([row.false_reading_min for row in self.false]))
        return economic_model(
            operations, len(self.alerts) / len(self.scored), ppv, endorsement, minutes, tariffs
        )

    def weekly_excess(self, limit: float = 0.40) -> list[int]:
        by_week: dict[int, list[bool]] = defaultdict(list)
        for row in self.scored:
            if row.risk is not None:
                by_week[row.day // 7].append(row.risk >= self.threshold)
        excess = {week for week, alerts in by_week.items() if np.mean(alerts) > limit}
        return sorted(week for week in excess if week - 1 in excess)

    def rolling(self, width: int = 100) -> list[dict[str, object]]:
        if width < 2:
            raise ValueError("At least two operations per rolling window")
        results: list[dict[str, object]] = []
        for end in range(width, len(self.scored) + 1):
            period = self.scored[end - width : end]
            labels = [row.label for row in period]
            risks = [row.risk for row in period if row.risk is not None]
            area = auc(labels, risks) if len(set(labels)) == 2 else None
            try:
                slope = fit_calibration(labels, risks).slope
            except ValueError:
                slope = None
            results.append(
                {
                    "last_case": period[-1].case,
                    "auc": area,
                    "slope": slope,
                    "auc_below_floor": None if area is None else area < 0.85,
                    "slope_outside_band": None if slope is None else not 0.8 <= slope <= 1.2,
                }
            )
        return results

    def drift(self, references: Mapping[str, Sequence[float]], edges: Sequence[float]) -> dict[str, float]:
        grouped: dict[str, list[float]] = defaultdict(list)
        for row in self.scored:
            if row.risk is not None:
                grouped[row.site].append(row.risk)
        if not grouped.keys() <= references.keys() or not grouped:
            raise ValueError("Site-matched retrospective scores required")
        return {site: total_variation(references[site], current, edges) for site, current in grouped.items()}

    def confusion(self) -> dict[str, float | None]:
        return counts_at(
            [r.label for r in self.scored],
            [r.risk for r in self.scored if r.risk is not None],
            self.threshold,
        ).operating_point()
