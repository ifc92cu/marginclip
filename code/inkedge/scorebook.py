from __future__ import annotations

import csv
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import norm

from .attributes import INVENTORY
from .calibration import brier_terms, equal_mass, expected_error, fit_calibration, observed_expected
from .cohorts import coded
from .discrimination import auc, counts_at, decision_curve, paired_delong, rank_curve
from .resampling import ClusterDesign

SUBGROUPS = (
    "dcis_predominant",
    "invasive_only",
    "eic_present",
    "neoadjuvant",
    "dense",
    "radiograph",
    "no_radiograph",
)


def membership(row: Mapping[str, str]) -> tuple[str, ...]:
    flags = []
    fields = {
        "dcis_predominant": "dcis_predominant",
        "invasive_only": "invasive_only",
        "eic_present": "eic_present",
        "neoadjuvant": "neoadjuvant",
    }
    for group, field in fields.items():
        if row.get(field, "") not in {"0", "1", ""}:
            raise ValueError("Subgroup indicators must be recorded, absent, or unknown")
        if row.get(field) == "1":
            flags.append(group)
    if {"invasive_only", "dcis_predominant"}.issubset(flags):
        raise ValueError("Incompatible pathology subgroups")
    density = row.get("density", "")
    if density not in {"a", "b", "c", "d", ""}:
        raise ValueError("Invalid mammographic density")
    if density in {"c", "d"}:
        flags.append("dense")
    radiograph = row.get("radiograph", "")
    if radiograph not in {"0", "1", ""}:
        raise ValueError("Invalid radiograph status")
    if radiograph:
        flags.append("radiograph" if radiograph == "1" else "no_radiograph")
    return tuple(flags)


@dataclass(frozen=True)
class Scored:
    case: str
    patient: str
    site: str
    label: int
    risk: float
    comparator: float
    groups: tuple[str, ...]
    aligned_threshold: float | None = None
    image_threshold: float | None = None
    known_groups: tuple[str, ...] = SUBGROUPS

    def __post_init__(self) -> None:
        for threshold in (self.aligned_threshold, self.image_threshold):
            if threshold is not None and not 0 <= threshold <= 1:
                raise ValueError("Operating threshold outside risk scale")
        if self.label not in (0, 1) or not 0 <= self.risk <= 1 or not 0 <= self.comparator <= 1:
            raise ValueError("Invalid margin label or model score")
        if self.site not in tuple("ABCDEFGH") or not set(self.groups) <= set(SUBGROUPS):
            raise ValueError("Unknown site or subgroup")


def read_scores(path: Path) -> list[Scored]:
    required = {"case", "cluster", "site", "ink_on_tumour", "risk", "image_only"}
    optional = {
        "aligned_threshold",
        "image_threshold",
        "dcis_predominant",
        "invasive_only",
        "eic_present",
        "neoadjuvant",
        "density",
        "radiograph",
    }
    results = []
    seen = set()
    with path.open(newline="") as stream:
        rows = csv.DictReader(stream)
        keys = set(rows.fieldnames or ())
        if not required <= keys <= required | optional:
            raise ValueError("Invalid column inventory in paired score table")
        for line, row in enumerate(rows, 2):
            try:
                item = Scored(
                    coded(row["case"]),
                    coded(row["cluster"]),
                    row["site"],
                    int(row["ink_on_tumour"]),
                    float(row["risk"]),
                    float(row["image_only"]),
                    membership(row),
                    float(row["aligned_threshold"]) if row.get("aligned_threshold") else None,
                    float(row["image_threshold"]) if row.get("image_threshold") else None,
                    tuple(
                        group
                        for group in SUBGROUPS
                        if row.get({"no_radiograph": "radiograph", "dense": "density"}.get(group, group), "")
                        != ""
                    ),
                )
            except (ValueError, TypeError):
                raise ValueError(f"Invalid score table row {line}") from None
            if item.case in seen:
                raise ValueError("Specimen repeated in paired score table")
            seen.add(item.case)
            results.append(item)
    if not results:
        raise ValueError("Empty paired score table")
    return results


def model_profile(
    rows: Sequence[Scored], comparator: bool, threshold: float, repetitions: int, seed: int
) -> dict[str, Any]:
    labels = [row.label for row in rows]
    risks = [row.comparator if comparator else row.risk for row in rows]
    design = ClusterDesign(labels, [row.patient for row in rows], [row.site for row in rows])
    bins = equal_mass(labels, risks)
    curve = rank_curve(labels, risks)
    try:
        fit = asdict(fit_calibration(labels, risks))
    except ValueError:
        fit = None
    slope_interval = None
    if fit is not None:
        y = np.array(labels)
        p = np.array(risks)
        try:
            slope_interval = asdict(
                design.interval(lambda ix: fit_calibration(y[ix], p[ix]).slope, repetitions, seed)
            )
        except ValueError:
            slope_interval = None
    return {
        "slope_interval": slope_interval,
        "size": len(rows),
        "events": sum(labels),
        "auc": asdict(design.discrimination(risks, repetitions, seed)),
        "average_precision": curve.average_precision(),
        "calibration": fit,
        "equal_mass_bins": [asdict(b) for b in bins],
        "ece": expected_error(bins),
        "brier": asdict(brier_terms(labels, risks)),
        "observed_expected": observed_expected(labels, risks),
        "operating_point": counts_at(labels, risks, threshold).operating_point(),
        "decision_curve": decision_curve(labels, risks, [0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4]),
    }


def sites_report(rows: Sequence[Scored]) -> dict[str, Any]:
    grouped: dict[str, list[Scored]] = defaultdict(list)
    for row in rows:
        grouped[row.site].append(row)
    sites = {}
    for site, members in sorted(grouped.items()):
        labels = [row.label for row in members]
        risks = [row.risk for row in members]
        comparable = len(set(labels)) == 2
        try:
            fitted = fit_calibration(labels, risks)
        except ValueError:
            fitted = None
        sites[site] = {
            "size": len(members),
            "events": sum(labels),
            "auc": auc(labels, risks) if comparable else None,
            "image_auc": auc(labels, [r.comparator for r in members]) if comparable else None,
            "slope": fitted.slope if fitted else None,
            "ece": expected_error(equal_mass(labels, risks)),
            "observed_expected": observed_expected(labels, risks),
        }
    valid = [float(s["auc"]) for s in sites.values() if s["auc"] is not None]
    return {
        "sites": sites,
        "evaluable_sites": len(valid),
        "weakest": min(valid) if valid else None,
        "spread": max(valid) - min(valid) if valid else None,
    }


def subgroup_panel(rows: Sequence[Scored], repetitions: int, seed: int) -> list[dict[str, Any]]:
    labels = np.array([row.label for row in rows])
    aligned = np.array([row.risk for row in rows])
    image = np.array([row.comparator for row in rows])
    design = ClusterDesign(labels, [row.patient for row in rows], [row.site for row in rows])
    output = []
    for group in SUBGROUPS:
        included = np.array([group in row.groups for row in rows])
        known = np.array([group in row.known_groups for row in rows])
        outside_group = known & ~included
        size = int(included.sum())
        result: dict[str, Any] = {
            "group": group,
            "unknown": int((~known).sum()),
            "size": size,
            "events": int(labels[included].sum()),
            "auc_delta": None,
            "interaction_delta": None,
            "interaction_p_adjusted": None,
        }
        if len(np.unique(labels[included])) == 2:
            result["auc_delta"] = auc(labels[included], aligned[included]) - auc(
                labels[included], image[included]
            )
        if result["auc_delta"] is not None and len(np.unique(labels[outside_group])) == 2:

            def interaction(indices: np.ndarray) -> float:
                members = indices[included[indices]]
                others = indices[outside_group[indices]]
                inside = auc(labels[members], aligned[members]) - auc(labels[members], image[members])
                outside = auc(labels[others], aligned[others]) - auc(labels[others], image[others])
                return inside - outside

            delta = interaction(np.arange(len(rows)))
            values = []
            for indices in design.draws(repetitions, seed):
                try:
                    values.append(interaction(indices))
                except ValueError:
                    continue
            result["interaction_delta"] = delta
            result["valid_bootstraps"] = len(values)
            if len(values) > 1:
                standard_error = float(np.std(values, ddof=1))
                if standard_error > 0:
                    result["interaction_p_adjusted"] = min(
                        1, float(2 * norm.sf(abs(delta) / standard_error)) * len(SUBGROUPS)
                    )
        output.append(result)
    return output


def compare_models(
    rows: Sequence[Scored], threshold: float | None, repetitions: int = 2000, seed: int = 17
) -> dict[str, Any]:
    labels = [row.label for row in rows]
    aligned = [row.risk for row in rows]
    image = [row.comparator for row in rows]
    design = ClusterDesign(labels, [row.patient for row in rows], [row.site for row in rows])

    def operating_cutoffs(values: set[float | None]) -> float:
        if threshold is not None:
            return threshold
        if len(values) != 1 or None in values:
            raise ValueError("Paired scores require one development threshold per model")
        return float(next(v for v in values if v is not None))

    aligned_cut = operating_cutoffs({r.aligned_threshold for r in rows})
    image_cut = operating_cutoffs({r.image_threshold for r in rows})
    return {
        "marginclip": model_profile(rows, False, aligned_cut, repetitions, seed),
        "image_only": model_profile(rows, True, image_cut, repetitions, seed),
        "operating_thresholds": {"marginclip": aligned_cut, "image_only": image_cut},
        "auc_difference": asdict(design.difference(aligned, image, repetitions, seed)),
        "paired_delong": asdict(paired_delong(labels, aligned, image)),
        "site_stability": sites_report(rows),
        "subgroups": subgroup_panel(rows, repetitions, seed),
    }


def retrieval_precision(ranked: Sequence[str | None], correct: Sequence[set[str]]) -> dict[str, Any]:
    if len(ranked) != len(correct):
        raise ValueError("Retrieval and independent abstractions must align")
    names = {item.field for item in INVENTORY}
    denominator: Counter[str] = Counter()
    hits: Counter[str] = Counter()
    for choice, expected in zip(ranked, correct, strict=True):
        if not expected <= names or (choice is not None and choice not in names):
            raise ValueError("Unknown attribute in retrieval assessment")
        if choice is not None:
            denominator[choice] += 1
            hits[choice] += int(choice in expected)
    estimates = {name: hits[name] / size for name, size in sorted(denominator.items())}
    return {
        "p_at_one": estimates,
        "retrieved": dict(denominator),
        "unattributed": sum(x is None for x in ranked),
        "median_attribute_precision": float(np.median(list(estimates.values()))) if estimates else None,
    }


def threshold_grid(rows: Sequence[Scored], thresholds: Sequence[float]) -> list[dict[str, Any]]:
    labels = [row.label for row in rows]
    risks = [row.risk for row in rows]
    return [
        {"threshold": threshold, **counts_at(labels, risks, threshold).operating_point()}
        for threshold in thresholds
    ]
