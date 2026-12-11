from __future__ import annotations

import json
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterator

import numpy as np
from PIL import Image

from .attributes import CoreBiopsyParser
from .bags import store_bag
from .cohorts import coded, relative_file
from .geometry import registered_distances
from .histology import RasterSlide, Slide, StainBasis, WholeSlide, select_tiles, tissue_mask


@dataclass(frozen=True)
class Block:
    block: str
    slide: Path
    closest_margin: bool
    frozen: bool
    fold_fraction: float
    mpp: float

    @classmethod
    def read(cls, row: dict[str, Any], base: Path) -> Block:
        required = {"block", "slide", "closest_margin", "frozen", "fold_fraction", "mpp"}
        if set(row) != required:
            raise ValueError("Incomplete block description")
        if type(row["closest_margin"]) is not bool or type(row["frozen"]) is not bool:
            raise ValueError("Invalid block designation")
        fold = float(row["fold_fraction"])
        if not 0 <= fold <= 1 or not np.isclose(row["mpp"], 0.5, atol=0.005):
            raise ValueError("Expected a 20x frozen slide at 0.5 micrometres per pixel")
        return cls(
            coded(row["block"]),
            relative_file(base, row["slide"]),
            row["closest_margin"],
            row["frozen"],
            fold,
            float(row["mpp"]),
        )


def index_block(blocks: list[Block]) -> Block | None:
    if len({block.block for block in blocks}) != len(blocks):
        raise ValueError("Duplicate frozen block")
    frozen = [block for block in blocks if block.frozen]
    if not frozen:
        return None
    if len(frozen) == 1:
        return frozen[0]
    closest = [block for block in frozen if block.closest_margin]
    if len(closest) != 1:
        raise ValueError("Gross description must identify one closest-margin block")
    return closest[0]


@contextmanager
def open_slide(path: Path) -> Iterator[Slide]:
    if path.suffix.lower() in {".png", ".jpg", ".jpeg"}:
        with Image.open(path) as image:
            yield RasterSlide(image)
    else:
        with WholeSlide(path) as image_slide:
            yield image_slide


@dataclass(frozen=True)
class Accounting:
    case: str
    blocks: int
    candidates: int
    retained: int
    reason: str | None
    low_focus: float | None
    fold: float | None


def prepare_index(
    case: str,
    blocks: list[Block],
    output: Path,
    reference: np.ndarray,
    radiograph: dict[str, Any] | None,
    tolerance: float,
) -> Accounting:
    selected = index_block(blocks)
    if selected is None:
        return Accounting(case, len(blocks), 0, 0, "no_block", None, None)
    with open_slide(selected.slide) as slide:
        shape = tuple(max(1, int(np.ceil(value / 16))) for value in slide.dimensions)
        thumbnail = slide.thumbnail((shape[0], shape[1]))
        mask = tissue_mask(thumbnail, selected.mpp)
        selection = select_tiles(slide, mask, reference, selected.fold_fraction)
        if selection.exclusion is None:
            retained = selection.patches
            if radiograph is None:
                distances = np.full(len(retained), np.inf)
            else:
                distances = registered_distances(
                    [p.centre() for p in retained],
                    radiograph["outline"],
                    radiograph["slide_outline"],
                    radiograph["ink_edge"],
                    selected.mpp,
                    tolerance,
                )
            store_bag(output, slide, retained, StainBasis.fit(thumbnail), distances)
        return Accounting(
            case,
            len(blocks),
            selection.candidates,
            len(selection.patches),
            selection.exclusion,
            selection.low_focus_fraction,
            selection.fold_fraction,
        )


def eligible(row: dict[str, Any]) -> str | None:
    if row["procedure"] != "breast_conserving":
        return "procedure"
    if row["diagnosis"] not in {"invasive", "dcis", "mixed"}:
        return "diagnosis"
    if row["oriented"] is not True:
        return "unoriented"
    if row["ink_on_tumour"] is None:
        return "no_final_margin"
    if type(row["ink_on_tumour"]) is not int or row["ink_on_tumour"] not in (0, 1):
        raise ValueError("Final margin endpoint must be binary")
    return None


def prepare_cohort(source: Path, target: Path, focus_reference: Path, tolerance: float) -> None:
    import tempfile

    from .cohorts import read_records

    reference = np.load(focus_reference, allow_pickle=False)
    if reference.ndim != 1:
        raise ValueError("Supply a one-dimensional development focus reference")
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        raise FileExistsError("Preparation requires a new output directory")
    parser = CoreBiopsyParser()
    seen = set()
    required = {
        "case",
        "cluster",
        "month",
        "site",
        "prospective",
        "ink_on_tumour",
        "procedure",
        "diagnosis",
        "oriented",
        "blocks",
        "radiograph",
        "source",
        "biopsy",
    }
    with tempfile.TemporaryDirectory(dir=target.parent) as temporary:
        staging = Path(temporary) / "prepared"
        staging.mkdir()
        with (
            source.open() as stream,
            (staging / "specimens.jsonl").open("w") as manifest,
            (staging / "accounting.jsonl").open("w") as ledger,
        ):
            for number, line in enumerate(stream, 1):
                row = json.loads(line)
                if set(row) != required:
                    raise ValueError(f"Invalid acquisition schema at row {number}")
                case = coded(row["case"])
                if case in seen:
                    raise ValueError("Repeated specimen in acquisition log")
                seen.add(case)
                blocks = [Block.read(block, source.parent) for block in row["blocks"]]
                reason = eligible(row)
                name = f"bags/{case}.npz"
                if reason:
                    result = Accounting(case, len(blocks), 0, 0, reason, None, None)
                else:
                    result = prepare_index(
                        case, blocks, staging / name, reference, row["radiograph"], tolerance
                    )
                ledger.write(json.dumps(asdict(result)) + "\n")
                if result.reason is not None:
                    continue
                attrs = parser.extract(row["biopsy"], row["source"])
                record = {
                    key: row[key]
                    for key in ("case", "cluster", "month", "site", "prospective", "ink_on_tumour")
                }
                record.update({"tiles": name, "core_attributes": attrs.fields()})
                manifest.write(json.dumps(record) + "\n")
        if (staging / "specimens.jsonl").stat().st_size:
            read_records(staging / "specimens.jsonl")
        staging.rename(target)
