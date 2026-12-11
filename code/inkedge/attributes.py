from __future__ import annotations

import re
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Attribute:
    field: str
    title: str
    kind: str
    aliases: tuple[str, ...]
    attribution: bool


INVENTORY = (
    Attribute("type", "Histological type", "type", ("histological type", "histologic type", "subtype"), True),
    Attribute(
        "grade", "Nottingham grade", "grade", ("nottingham grade", "histological grade", "grade"), True
    ),
    Attribute("dcis", "Ductal carcinoma in situ", "binary", ("dcis", "ductal carcinoma in situ"), True),
    Attribute(
        "extent",
        "Ductal carcinoma in situ extent",
        "mm",
        ("dcis extent", "extent of dcis", "dcis span"),
        True,
    ),
    Attribute(
        "eic", "Extensive intraductal component", "binary", ("eic", "extensive intraductal component"), True
    ),
    Attribute("lvi", "Lymphovascular invasion", "binary", ("lvi", "lymphovascular invasion"), False),
    Attribute("pni", "Perineural invasion", "binary", ("pni", "perineural invasion"), False),
    Attribute("er", "Oestrogen receptor", "er", ("er", "estrogen receptor", "oestrogen receptor"), True),
    Attribute("her2", "HER2", "her2", ("her2", "her-2", "her2/neu"), True),
    Attribute("ki67", "Ki-67", "percent", ("ki-67", "ki67", "ki-67 index"), False),
    Attribute(
        "size",
        "Microscopic size",
        "mm",
        ("microscopic size", "invasive size", "tumour size", "tumor size"),
        True,
    ),
    Attribute("multifocal", "Multifocality", "binary", ("multifocality", "multifocal"), False),
    Attribute(
        "calcification", "Microcalcification", "binary", ("microcalcification", "microcalcifications"), True
    ),
)
MISSING = frozenset(
    ("", "unknown", "not reported", "not assessed", "indeterminate", "pending", "n/a", "not stated")
)
POSITIVE = frozenset(("present", "identified", "detected", "yes", "positive", "seen"))
NEGATIVE = frozenset(("absent", "negative", "no", "not identified", "not detected", "not seen", "none"))
TYPES = {
    "invasive ductal carcinoma": "invasive ductal carcinoma",
    "invasive carcinoma of no special type": "invasive carcinoma of no special type",
    "invasive lobular carcinoma": "invasive lobular carcinoma",
    "ductal carcinoma in situ": "ductal carcinoma in situ",
    "mixed ductal and lobular carcinoma": "mixed ductal and lobular carcinoma",
    "mucinous carcinoma": "mucinous carcinoma",
    "tubular carcinoma": "tubular carcinoma",
    "idc": "invasive ductal carcinoma",
    "ilc": "invasive lobular carcinoma",
    "dcis": "ductal carcinoma in situ",
}


def normalize_value(kind: str, raw: str) -> str | None:
    value = " ".join(raw.casefold().strip(" .").split())
    if value in MISSING:
        return None
    if kind == "type":
        return TYPES.get(value)
    if kind == "grade":
        match = re.fullmatch(r"(?:grade )?(1|2|3|i|ii|iii)(?:\s*/\s*3)?", value)
        if match:
            number = match[1]
            return str(len(number)) if number.startswith("i") else number
        return None
    if kind in {"binary", "er", "her2"}:
        if value in POSITIVE:
            return "present" if kind == "binary" else "positive"
        if value in NEGATIVE:
            return "absent" if kind == "binary" else "negative"
        if kind == "her2" and value in {"0", "1+", "2+", "3+", "equivocal"}:
            return value
        if kind == "er" and value == "low positive":
            return value
        return None
    match = re.fullmatch(r"(\d+(?:\.\d+)?)\s*(mm|cm|%)", value)
    if match is None:
        return None
    quantity = float(match[1])
    unit = match[2]
    if kind == "percent" and unit == "%" and quantity <= 100:
        return f"{quantity:g}%"
    if kind == "mm" and unit in {"mm", "cm"}:
        millimetres = quantity * (10 if unit == "cm" else 1)
        return f"{millimetres:g} mm"
    return None


@dataclass(frozen=True)
class AttributeSet:
    values: tuple[str | None, ...]

    def __post_init__(self) -> None:
        if len(self.values) != len(INVENTORY):
            raise ValueError("Attribute slots must match Table S6")
        for spec, value in zip(INVENTORY, self.values, strict=True):
            if value is not None and normalize_value(spec.kind, value) != value:
                raise ValueError(f"Noncanonical value for {spec.field}")

    def sentences(self) -> tuple[str, ...]:
        return tuple(
            "[MASK]" if value is None else f"{spec.title}: {value}."
            for spec, value in zip(INVENTORY, self.values, strict=True)
        )

    def present(self) -> tuple[bool, ...]:
        return tuple(value is not None for value in self.values)

    def fields(self) -> dict[str, str]:
        return {
            spec.field: value for spec, value in zip(INVENTORY, self.values, strict=True) if value is not None
        }

    @classmethod
    def from_fields(cls, fields: Mapping[str, str]) -> AttributeSet:
        unknown = set(fields) - {spec.field for spec in INVENTORY}
        if unknown:
            raise ValueError("Unrecognised biopsy attribute")
        values: list[str | None] = []
        for spec in INVENTORY:
            raw = fields.get(spec.field, "")
            normalized = normalize_value(spec.kind, raw)
            if normalized is None and raw.casefold().strip() not in MISSING:
                raise ValueError(f"Invalid structured value for {spec.field}")
            values.append(normalized)
        return cls(tuple(values))


class CoreBiopsyParser:
    def __init__(self) -> None:
        self.labels = {alias: spec for spec in INVENTORY for alias in spec.aliases}
        alternatives = "|".join(re.escape(key) for key in sorted(self.labels, key=len, reverse=True))
        self.label = re.compile(rf"^\s*({alternatives})\s*(?:[:=]\s*|\s+is\s+|\s+)(.*?)\s*$", re.I)

    def extract(self, text: str, source: str) -> AttributeSet:
        if source != "preoperative_core":
            raise ValueError("A preoperative core biopsy is required")
        observed: dict[str, set[str]] = defaultdict(set)
        for clause in re.split(r"[\n;]|\.(?:\s+|$)", text):
            match = self.label.fullmatch(clause)
            if match is None:
                continue
            spec = self.labels[match[1].casefold()]
            parsed = normalize_value(spec.kind, match[2])
            if parsed is not None:
                observed[spec.field].add(parsed)
        values = tuple(
            next(iter(observed[s.field])) if len(observed[s.field]) == 1 else None for s in INVENTORY
        )
        return AttributeSet(values)


@dataclass(frozen=True)
class ParserAgreement:
    field: str
    total: int
    exact: int
    missing_reference: int
    missed_value: int
    spurious_value: int
    kappa: float | None


def abstraction_agreement(
    reference: Sequence[AttributeSet], parsed: Sequence[AttributeSet]
) -> list[ParserAgreement]:
    if len(reference) != len(parsed) or not reference:
        raise ValueError("Paired abstractions are required")
    results = []
    for index, spec in enumerate(INVENTORY):
        pairs = [
            (left.values[index], right.values[index]) for left, right in zip(reference, parsed, strict=True)
        ]
        levels = sorted({v or "" for pair in pairs for v in pair})
        indices = {value: i for i, value in enumerate(levels)}
        table = np.zeros((len(levels), len(levels)), dtype=np.int64)
        misses = additions = absent = 0
        for left, right in pairs:
            table[indices[left or ""], indices[right or ""]] += 1
            absent += int(left is None)
            misses += int(left is not None and right is None)
            additions += int(left is None and right is not None)
        total = len(pairs)
        exact = int(table.trace())
        expected = float(table.sum(axis=0) @ table.sum(axis=1)) / total**2
        kappa = (exact / total - expected) / (1 - expected) if expected < 1 else None
        results.append(ParserAgreement(spec.field, total, exact, absent, misses, additions, kappa))
    return results
