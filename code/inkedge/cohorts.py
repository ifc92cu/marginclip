from __future__ import annotations

import hashlib
import json
import re
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .attributes import AttributeSet


def relative_file(directory: Path, name: str) -> Path:
    item = Path(name)
    if item.is_absolute() or ".." in item.parts or not item.parts:
        raise ValueError("A relative resource name is required")
    result = (directory / item).resolve()
    if not result.is_relative_to(directory.resolve()):
        raise ValueError("Resource escapes cohort directory")
    return result


def coded(value: object) -> str:
    if not isinstance(value, str) or re.fullmatch(r"[A-Za-z0-9_-]{1,48}", value) is None:
        raise ValueError("Expected a de-identified study code")
    return value


def integer(value: object, minimum: int = 0) -> int:
    if type(value) is not int or value < minimum:
        raise ValueError("Invalid integer field")
    return value


@dataclass(frozen=True)
class Specimen:
    case: str
    cluster: str
    site: str
    month: int
    prospective: bool
    label: int
    tiles: Path
    attributes: AttributeSet

    @classmethod
    def from_record(cls, row: Mapping[str, Any], base: Path) -> Specimen:
        keys = {
            "case",
            "cluster",
            "site",
            "month",
            "prospective",
            "ink_on_tumour",
            "tiles",
            "core_attributes",
        }
        if set(row) != keys:
            raise ValueError("Unexpected or missing specimen fields")
        site = row["site"]
        if site not in tuple("ABCDEFGH"):
            raise ValueError("Site must be one of A through H")
        prospect = row["prospective"]
        if type(prospect) is not bool or (prospect and site not in "ACG"):
            raise ValueError("Invalid silent-window assignment")
        label = integer(row["ink_on_tumour"])
        if label > 1:
            raise ValueError("Ink-on-tumour endpoint must be binary")
        return cls(
            coded(row["case"]),
            coded(row["cluster"]),
            site,
            integer(row["month"]),
            prospect,
            label,
            relative_file(base, row["tiles"]),
            AttributeSet.from_fields(row["core_attributes"]),
        )


def read_records(path: Path) -> list[Specimen]:
    rows = []
    seen = set()
    sources = set()
    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            try:
                row = Specimen.from_record(json.loads(line), path.parent)
            except (ValueError, TypeError, KeyError, AttributeError):
                raise ValueError(f"Invalid specimen at row {line_number}") from None
            if row.case in seen or row.tiles in sources:
                raise ValueError(f"Repeated specimen or index block at row {line_number}")
            seen.add(row.case)
            sources.add(row.tiles)
            rows.append(row)
    if not rows:
        raise ValueError("Empty cohort")
    return rows


@dataclass(frozen=True)
class Accrual:
    last_development_month: int
    tuning_fraction: float
    seed: int

    def __post_init__(self) -> None:
        if self.last_development_month < 18 or not 0 < self.tuning_fraction < 1:
            raise ValueError("Invalid accrual boundary or tuning fraction")

    def partition(self, row: Specimen) -> str:
        if row.prospective:
            return "silent"
        if row.site in "GH":
            return "external"
        if row.month > self.last_development_month:
            raise ValueError("Retrospective operation after development accrual closed")
        if row.month > self.last_development_month - 18:
            return "internal"
        key = f"{self.seed}/{row.cluster}".encode()
        bucket = int.from_bytes(hashlib.sha256(key).digest()[:8], "big") / 2**64
        return "tuning" if bucket < self.tuning_fraction else "training"


def partitions(rows: Iterable[Specimen], accrual: Accrual) -> dict[str, list[Specimen]]:
    groups: dict[str, list[Specimen]] = defaultdict(list)
    clusters: dict[str, str] = {}
    for row in rows:
        group = accrual.partition(row)
        previous = clusters.setdefault(row.cluster, group)
        if previous != group:
            raise ValueError("Patient cluster crosses a study boundary")
        groups[group].append(row)
    return dict(groups)


def cohort_composition(rows: Sequence[Specimen]) -> dict[str, Any]:
    if not rows:
        raise ValueError("Composition requires a nonempty cohort")
    site_rows = Counter(row.site for row in rows)
    missing = Counter(
        slot for row in rows for slot, value in enumerate(row.attributes.values) if value is None
    )
    return {
        "specimens": len(rows),
        "patients": len({row.cluster for row in rows}),
        "positive_margins": sum(row.label for row in rows),
        "specimens_by_site": dict(site_rows),
        "any_attribute_missing": sum(not all(row.attributes.present()) for row in rows),
        "missing_by_slot": dict(sorted(missing.items())),
    }
