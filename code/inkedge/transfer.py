from __future__ import annotations

import csv
import math
from collections.abc import Iterator, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torch import Tensor, nn

from .alignment import Projection, unit
from .bags import normalize_rgb
from .encoders import uni_architecture
from .histology import RGB, StainBasis, WholeSlide, select_tiles, tissue_mask
from .probes import TARGET_CLASSES, finite_matrix, linear_probe, probe_auc
from .public_cohorts import BRCA, CAM, NODE_CLASSES, PublicSlide, checked_image, new_directory, public_catalog
from .state import file_digest


@dataclass(frozen=True)
class Quality:
    fold_fraction: float
    mpp_x: float | None
    mpp_y: float | None


def read_quality(path: Path) -> dict[str, Quality]:
    result = {}
    with path.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream, delimiter="\t")
        if reader.fieldnames is None or not {"slide", "fold_fraction"} <= set(reader.fieldnames):
            raise ValueError("Supply slide-specific measured fold fractions")
        for row in reader:
            x = float(row["mpp_x"]) if row.get("mpp_x") else None
            y = float(row["mpp_y"]) if row.get("mpp_y") else None
            if (x is None) != (y is None) or (
                (x is not None or y is not None) and not row.get("scale_source", "").strip()
            ):
                raise ValueError("Pixel-scale overrides require two measured axes and their source")
            fold = float(row["fold_fraction"])
            if not 0 <= fold <= 1 or row["slide"] in result:
                raise ValueError("Duplicate slide or invalid measured fold area")
            result[row["slide"]] = Quality(fold, x, y)
    if not result:
        raise ValueError("No slides selected for quality-controlled extraction")
    return result


class DiagnosticView:
    def __init__(self, native: WholeSlide, qc: Quality) -> None:
        self.native = native
        properties = native.handle.properties
        declared_x, declared_y = properties.get("openslide.mpp-x"), properties.get("openslide.mpp-y")
        if qc.mpp_x is not None and qc.mpp_y is not None:
            mx, my = qc.mpp_x, qc.mpp_y
            if (
                declared_x
                and declared_y
                and not np.allclose([mx, my], [float(declared_x), float(declared_y)], rtol=0.02)
            ):
                raise ValueError("Measured scale conflicts with the slide header")
        elif declared_x and declared_y:
            mx, my = float(declared_x), float(declared_y)
        else:
            raise ValueError("Missing physical pixel scale; supply measured mpp_x, mpp_y and scale_source")
        if not all(math.isfinite(v) and 0 < v <= 0.51 for v in (mx, my)):
            raise ValueError("A measured native resolution of at least approximately 20x is required")
        self.rx, self.ry = 0.5 / mx, 0.5 / my
        w, h = native.dimensions
        self.dimensions = math.floor(w / self.rx), math.floor(h / self.ry)

    def thumbnail(self, size: tuple[int, int]) -> RGB:
        return self.native.thumbnail(size)

    def read(self, x: int, y: int, width: int) -> RGB:
        left, top = round(x * self.rx), round(y * self.ry)
        right, bottom = round((x + width) * self.rx), round((y + width) * self.ry)
        if x < 0 or y < 0 or width <= 0 or x + width > self.dimensions[0] or y + width > self.dimensions[1]:
            raise ValueError("Diagnostic patch outside slide")
        region = self.native.handle.read_region((left, top), 0, (right - left, bottom - top)).convert("RGB")
        return np.asarray(region.resize((width, width), Image.Resampling.LANCZOS))


def frozen_branch(bundle: Path) -> nn.Module:
    state = torch.load(bundle, weights_only=True, mmap=True, map_location="cpu")
    if state.get("version") != 1 or state.get("settings", {}).get("variant") not in {"aligned", "image"}:
        raise ValueError("Select a locked aligned or image-only development fit for Table S9")
    with torch.device("meta"):
        vision = uni_architecture()
        projection = Projection(1536, 512)
    for prefix, module in (("vision.", vision), ("image_map.", projection)):
        selected = {
            key[len(prefix) :]: value for key, value in state["model"].items() if key.startswith(prefix)
        }
        module.load_state_dict(selected, strict=True, assign=True)
    return nn.Sequential(vision, projection).requires_grad_(False).eval()


@torch.no_grad()
def mean_image_embedding(
    encoder: nn.Module, images: Iterator[RGB], batch_size: int, device: torch.device
) -> np.ndarray:
    from itertools import batched

    if batch_size < 1:
        raise ValueError("Tile batch size must be positive")
    total: Tensor | None = None
    count = 0
    for batch in batched(images, batch_size):
        pixels = torch.from_numpy(np.stack(batch)).permute(0, 3, 1, 2).to(device).float() / 255
        embeddings = encoder(normalize_rgb(pixels))
        if embeddings.ndim != 2 or len(embeddings) != len(batch) or not torch.isfinite(embeddings).all():
            raise ValueError("Invalid frozen tile embedding")
        partial = embeddings.double().sum(0)
        total = partial if total is None else total + partial
        count += len(batch)
    if total is None:
        raise ValueError("No retained diagnostic tissue")
    return unit((total / count).float()).cpu().numpy()


def extract_public(
    catalog: Path,
    image_root: Path,
    quality: Path,
    focus_file: Path,
    bundle: Path,
    output: Path,
    tile_batch: int,
) -> None:
    slides = public_catalog(catalog)
    qc = read_quality(quality)
    if qc.keys() - {r.slide for r in slides}:
        raise ValueError("Quality table contains slides outside the catalogue")
    reference = np.load(focus_file, allow_pickle=False)
    if reference.ndim != 1 or not len(reference) or not np.isfinite(reference).all() or (reference < 0).any():
        raise ValueError("Supply a measured development focus-reference vector")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    encoder = frozen_branch(bundle).to(device)
    records = []
    features = []
    audit = []
    with new_directory(output) as directory:
        for row in slides:
            if row.slide not in qc:
                continue
            with WholeSlide(checked_image(image_root, row)) as native:
                slide = DiagnosticView(native, qc[row.slide])
                w, h = slide.dimensions
                thumb = slide.thumbnail((max(1, math.ceil(w / 16)), max(1, math.ceil(h / 16))))
                mask = tissue_mask(thumb, 0.5)
                selection = select_tiles(slide, mask, reference, qc[row.slide].fold_fraction)
                audit.append(
                    (row.slide, selection.candidates, len(selection.patches), selection.exclusion or "")
                )
                if selection.exclusion:
                    continue
                stain = StainBasis.fit(thumb)
                images = (
                    stain.normalize(slide.read(tile.x, tile.y, tile.width)) for tile in selection.patches
                )
                features.append(mean_image_embedding(encoder, images, tile_batch, device))
                records.append(row.slide)
        with (directory / "tile-accounting.tsv").open("w", newline="") as stream:
            writer = csv.writer(stream, delimiter="\t")
            writer.writerow(("slide", "candidates", "retained", "exclusion"))
            writer.writerows(audit)
        if features:
            np.savez(
                directory / "embeddings.npz",
                slide_ids=np.asarray(records),
                features=np.stack(features),
                catalog_sha256=file_digest(catalog),
                fit_sha256=file_digest(bundle),
            )


def join_embeddings(catalog: Path, archive: Path) -> tuple[list[PublicSlide], np.ndarray, int]:
    rows = public_catalog(catalog)
    lookup = {r.slide: r for r in rows}
    with np.load(archive, allow_pickle=False) as data:
        ids = data["slide_ids"]
        matrix = finite_matrix(data["features"])
        if "catalog_sha256" in data and str(data["catalog_sha256"].item()) != file_digest(catalog):
            raise ValueError("Features belong to a different catalogue snapshot")
    if ids.shape != (len(matrix),) or ids.dtype.kind != "U":
        raise ValueError("Expected one text slide ID per embedding")
    keys = ids.tolist()
    if len(set(keys)) != len(keys) or set(keys) - lookup.keys():
        raise ValueError("Unknown or repeated embedding slide ID")
    order = np.argsort(ids, kind="stable")
    return [lookup[keys[i]] for i in order], matrix[order], len(rows)


def center_transfer(rows: Sequence[PublicSlide], features: np.ndarray, seed: int) -> list[dict[str, Any]]:
    labels = np.array([r.node_class for r in rows])
    centers = np.array([r.center for r in rows])
    if len(np.unique(centers)) < 2:
        raise ValueError("Center transfer requires at least two observed centers")
    results = []
    for center in np.unique(centers):
        held = centers == center
        fitted_patients = {row.patient for row, test in zip(rows, held, strict=True) if not test}
        held_patients = {row.patient for row, test in zip(rows, held, strict=True) if test}
        if fitted_patients & held_patients:
            raise ValueError("Challenge patient crosses the held-center boundary")
        if set(labels[~held]) != set(NODE_CLASSES):
            raise ValueError("Reference centers lack a native metastasis category")
        classifier = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, random_state=seed))
        classifier.fit(features[~held], labels[~held])
        predicted = classifier.predict(features[held])
        auc = None
        if set(labels[held]) == set(NODE_CLASSES):
            auc = probe_auc(labels[held], classifier.predict_proba(features[held]), classifier.classes_)
        results.append(
            {
                "held_center": str(center),
                "training_patients": len(fitted_patients),
                "held_patients": len(held_patients),
                "held_slides": int(held.sum()),
                "slide_accuracy": float(accuracy_score(labels[held], predicted)),
                "macro_ovr_auc": auc,
            }
        )
    return results


def public_probe(
    catalog: Path, archive: Path, endpoint: str, seed: int, image_only: Path | None = None
) -> dict[str, Any]:
    rows, features, size = join_embeddings(catalog, archive)
    result: dict[str, Any] = {
        "collection": rows[0].collection,
        "catalogued_slides": size,
        "embedded_slides": len(rows),
        "endpoint": endpoint,
        "seed": seed,
    }
    if endpoint == "center_transfer":
        if image_only is not None:
            raise ValueError("Paired image-only comparison belongs to Table S9")
        if rows[0].collection != CAM:
            raise ValueError("Center transfer requires CAMELYON17 node annotations")
        result["held_centers"] = center_transfer(rows, features, seed)
    else:
        if rows[0].collection != BRCA or endpoint not in TARGET_CLASSES:
            raise ValueError("Use a TCGA-BRCA grade, subtype or nodal-status endpoint")
        labels = [getattr(row, endpoint) for row in rows]
        keep = np.array([bool(label) for label in labels])
        patients = [r.patient for r, valid in zip(rows, keep, strict=True) if valid]
        if not keep.any():
            raise ValueError("No observed labels for the requested endpoint")
        target = np.array(labels)[keep]
        transfer = linear_probe(endpoint, features[keep], target, patients, seed)
        if image_only is not None:
            other_rows, other_features, _ = join_embeddings(catalog, image_only)
            if [r.slide for r in other_rows] != [r.slide for r in rows]:
                raise ValueError("Table S9 requires identical slide sets for both representations")
            comparator = linear_probe(endpoint, other_features[keep], target, patients, seed)
            result["image_only"] = {
                "pooled_auc": comparator.pooled_auc,
                "folds": [asdict(f) for f in comparator.folds],
            }
            result["aligned_minus_image_auc"] = transfer.pooled_auc - comparator.pooled_auc
        result.update(
            labelled_slides=len(patients),
            labelled_patients=len(set(patients)),
            missing_labels=int((~keep).sum()),
            pooled_auc=transfer.pooled_auc,
            folds=[asdict(fold) for fold in transfer.folds],
        )
    return result
