from __future__ import annotations

import csv
import hashlib
import json
import re
from collections import Counter, defaultdict
from collections.abc import Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any
from urllib.parse import urlencode, urlsplit
from urllib.request import urlopen
from uuid import UUID

from .cohorts import relative_file

BRCA = "TCGA-BRCA"
CAM = "CAMELYON17"
SUBTYPES = {
    "BRCA_LumA": "LumA",
    "BRCA_LumB": "LumB",
    "BRCA_Her2": "HER2-enriched",
    "BRCA_Basal": "Basal-like",
}
NODE_CLASSES = ("negative", "itc", "micro", "macro")
PN_STAGES = ("pN0", "pN0(i+)", "pN1mi", "pN1", "pN2", "pN3")
GDC_FIELDS = (
    "file_id,file_name,file_size,md5sum,state,access,experimental_strategy,data_type,"
    "cases.case_id,cases.submitter_id,cases.project.project_id,cases.diagnoses.diagnosis_is_primary_disease,"
    "cases.diagnoses.ajcc_pathologic_n,cases.diagnoses.tumor_grade"
)


@contextmanager
def new_directory(output: Path) -> Iterator[Path]:
    if output.exists():
        raise FileExistsError("Choose a new output directory")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        result = Path(tmp) / "collection"
        result.mkdir()
        yield result
        result.rename(output)


@dataclass(frozen=True)
class PublicSlide:
    collection: str
    slide: str
    patient: str
    path: str
    md5: str = ""
    size: str = ""
    grade: str = ""
    subtype: str = ""
    nodal_status: str = ""
    center: str = ""
    node_class: str = ""
    patient_stage: str = ""

    def __post_init__(self) -> None:
        if self.collection not in {BRCA, CAM} or not self.slide or not self.patient:
            raise ValueError("Invalid public slide identity")
        if self.grade not in {"", "1", "2", "3"} or self.subtype not in {"", *SUBTYPES.values()}:
            raise ValueError("Unknown grade or molecular subtype")
        if self.nodal_status not in {"", "pN0", "pN+"}:
            raise ValueError("Unknown binary nodal stage")
        if self.collection == CAM:
            if self.node_class not in NODE_CLASSES or self.center not in tuple("01234"):
                raise ValueError("Invalid slide-level challenge annotations")
            if self.patient_stage not in PN_STAGES or any((self.grade, self.subtype, self.nodal_status)):
                raise ValueError("Incompatible challenge endpoints")
        elif any((self.node_class, self.center, self.patient_stage)):
            raise ValueError("Challenge annotations cannot label a diagnostic breast slide")
        if self.collection == BRCA and (
            not re.fullmatch(r"[a-fA-F0-9]{32}", self.md5) or int(self.size) <= 0
        ):
            raise ValueError("Diagnostic slides require file size and MD5")
        if Path(self.path).is_absolute() or ".." in Path(self.path).parts or "\\" in self.path:
            raise ValueError("Public slide path must be relative")


def public_catalog(path: Path) -> list[PublicSlide]:
    with path.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream, delimiter="\t")
        if reader.fieldnames != [f.name for f in fields(PublicSlide)]:
            raise ValueError("Unexpected public slide catalogue header")
        rows = [PublicSlide(**row) for row in reader]
    validate_catalog(rows)
    return rows


def validate_catalog(rows: Sequence[PublicSlide]) -> None:
    if not rows or len({r.collection for r in rows}) != 1:
        raise ValueError("Expected one nonempty public collection")
    if len({r.slide for r in rows}) != len(rows) or len({r.path for r in rows}) != len(rows):
        raise ValueError("Repeated public slide or file")


def write_catalog(output: Path, rows: Sequence[PublicSlide], sources: Mapping[str, str]) -> None:
    validate_catalog(rows)
    with new_directory(output) as directory:
        with (directory / "slides.tsv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=[f.name for f in fields(PublicSlide)], delimiter="\t")
            writer.writeheader()
            writer.writerows(asdict(row) for row in rows)
        summary = {
            "collection": rows[0].collection,
            "slides": len(rows),
            "patients": len({r.patient for r in rows}),
            "inputs_sha256": dict(sources),
            "available": {
                key: dict(Counter(getattr(r, key) for r in rows if getattr(r, key)))
                for key in ("grade", "subtype", "nodal_status", "center", "node_class")
            },
        }
        (directory / "coverage.json").write_text(json.dumps(summary, indent=2) + "\n")
        if rows[0].collection == BRCA:
            with (directory / "gdc-manifest.tsv").open("w", newline="") as stream:
                manifest = csv.writer(stream, delimiter="\t")
                manifest.writerow(("id", "filename", "md5", "size", "state"))
                manifest.writerows((r.slide, Path(r.path).name, r.md5, r.size, "released") for r in rows)


def gdc_snapshot(project_url: str, target: Path) -> None:
    parsed = urlsplit(project_url)
    if (
        parsed.scheme != "https"
        or parsed.hostname != "api.gdc.cancer.gov"
        or parsed.path != "/projects/TCGA-BRCA"
    ):
        raise ValueError("Expected the GDC breast project endpoint")
    filters = {
        "op": "and",
        "content": [
            {"op": "in", "content": {"field": field, "value": [value]}}
            for field, value in (
                ("cases.project.project_id", BRCA),
                ("access", "open"),
                ("data_type", "Slide Image"),
                ("experimental_strategy", "Diagnostic Slide"),
            )
        ],
    }
    hits: list[dict[str, Any]] = []
    total: int | None = None
    while total is None or len(hits) < total:
        params = urlencode(
            {
                "filters": json.dumps(filters),
                "fields": GDC_FIELDS,
                "format": "JSON",
                "size": 500,
                "from": len(hits),
                "sort": "file_id:asc",
            }
        )
        with urlopen(f"{parsed.scheme}://{parsed.netloc}/files?{params}", timeout=60) as response:
            page = json.load(response)["data"]
        pagination = page["pagination"]
        if pagination["from"] != len(hits) or (total is not None and total != pagination["total"]):
            raise ValueError("GDC inventory changed during pagination")
        total = int(pagination["total"])
        if not page["hits"]:
            raise ValueError("GDC returned an empty diagnostic slide page")
        hits.extend(page["hits"])
    if len(hits) != total or len({r["file_id"] for r in hits}) != total:
        raise ValueError("Incomplete or overlapping GDC inventory")
    with target.open("x") as stream:
        json.dump({"data": {"hits": hits, "pagination": {"total": total, "count": len(hits)}}}, stream)


def standard_n(value: str) -> str:
    compact = re.sub(r"\s+", "", value).upper().removeprefix("P")
    if re.fullmatch(r"N0(?:\((?:I|MOL)[+-]\))?(?:\(SN\))?", compact):
        return "pN0"
    if re.fullmatch(r"N(?:1MI|[1-3][ABC]?)(?:\(SN\))?", compact):
        return "pN+"
    return ""


def standard_grade(value: str) -> str:
    match = re.fullmatch(r"(?:G(?:rade)?\s*)?([123])", value.strip(), re.I)
    return match[1] if match else ""


def consensus(values: Iterable[str]) -> str:
    observed = {value for value in values if value}
    return next(iter(observed)) if len(observed) == 1 else ""


def subtype_annotations(path: Path | None) -> dict[str, str]:
    seen: dict[str, set[str]] = defaultdict(set)
    if path is not None:
        for item in json.loads(path.read_text()):
            if item["studyId"] != "brca_tcga_pan_can_atlas_2018" or item["clinicalAttributeId"] != "SUBTYPE":
                raise ValueError("Expected breast PanCancer Atlas molecular subtypes")
            seen[item["patientId"]].add(item["value"])
    return {key: SUBTYPES.get(next(iter(values)), "") for key, values in seen.items() if len(values) == 1}


def diagnostic_slides(
    snapshot: Path, subtype_file: Path | None = None, grades: Path | None = None
) -> list[PublicSlide]:
    payload = json.loads(snapshot.read_text())
    data = payload["data"]
    hits = data["hits"]
    declared = data.get("pagination", {}).get("total", len(hits))
    if len(hits) != declared:
        raise ValueError("Incomplete GDC response; export all pages or a complete filtered subset")
    annotations = subtype_annotations(subtype_file)
    curated = {}
    if grades is not None:
        with grades.open(newline="", encoding="utf-8-sig") as stream:
            reader = csv.DictReader(stream, delimiter="\t")
            if reader.fieldnames != ["file_id", "grade", "source"]:
                raise ValueError("Grade table requires file_id, grade and source")
            for entry in reader:
                key = str(UUID(entry["file_id"]))
                value = standard_grade(entry["grade"])
                if not value or not entry["source"].strip() or key in curated:
                    raise ValueError("Invalid or duplicate curated grade")
                curated[key] = value
    rows = []
    for hit in hits:
        if (hit.get("access"), hit.get("data_type"), hit.get("experimental_strategy")) != (
            "open",
            "Slide Image",
            "Diagnostic Slide",
        ) or hit.get("state", "released") != "released":
            raise ValueError("Non-diagnostic or unreleased file in GDC input")
        cases = hit["cases"]
        if len(cases) != 1 or cases[0]["project"]["project_id"] != BRCA:
            raise ValueError("Expected exactly one TCGA-BRCA case per diagnostic slide")
        case = cases[0]
        patient = case["submitter_id"]
        key = str(UUID(hit["file_id"]))
        name = hit["file_name"]
        if not re.fullmatch(r"TCGA-[A-Z0-9]{2}-[A-Z0-9]{4}", patient) or not name.startswith(patient + "-"):
            raise ValueError("Diagnostic slide and case barcode disagree")
        if Path(name).name != name or not name.lower().endswith(".svs"):
            raise ValueError("Expected a native SVS filename")
        dx = [d for d in case.get("diagnoses", []) if d.get("diagnosis_is_primary_disease") is True]
        n = consensus(standard_n(d.get("ajcc_pathologic_n") or "") for d in dx)
        grade = consensus(standard_grade(d.get("tumor_grade") or "") for d in dx)
        if key in curated and grade and curated[key] != grade:
            raise ValueError("Curated and GDC grades disagree")
        rows.append(
            PublicSlide(
                BRCA,
                key,
                patient,
                f"{key}/{name}",
                hit["md5sum"],
                str(hit["file_size"]),
                curated.get(key, grade),
                annotations.get(patient, ""),
                n,
            )
        )
    if curated.keys() - {r.slide for r in rows}:
        raise ValueError("Curated grades contain slides outside the selected cohort")
    validate_catalog(rows)
    return rows


def challenge_slides(stages: Path, checksums: Path | None = None) -> list[PublicSlide]:
    digests: dict[str, str] = {}
    if checksums is not None:
        for line in checksums.read_text().splitlines():
            digest, relative = line.split(maxsplit=1)
            name = relative.removeprefix("*").removeprefix("./")
            if name.startswith("images/"):
                if not re.fullmatch(r"[0-9a-fA-F]{32}", digest) or name in digests:
                    raise ValueError("Invalid challenge image checksum entry")
                digests[name] = digest
    patients: dict[str, tuple[str, str]] = {}
    nodes = []
    with stages.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames is None or not {"patient", "stage", "center"} <= set(reader.fieldnames):
            raise ValueError("Use the official CAMELYON17 stages.csv with center assignments")
        for row in reader:
            item, label, center = row["patient"], row["stage"], row["center"]
            match = re.fullmatch(r"(patient_\d{3})(?:_node_[0-4]\.tif|\.zip)", item)
            if not match or center not in tuple("01234"):
                raise ValueError("Invalid CAMELYON17 subject or center")
            patient = match[1]
            if item.endswith(".zip"):
                if patient in patients or label not in PN_STAGES:
                    raise ValueError("Duplicate or unknown patient stage")
                patients[patient] = (center, label)
            else:
                nodes.append((patient, item, label, center))
    rows = []
    for patient, item, label, center in nodes:
        if patient not in patients or patients[patient][0] != center:
            raise ValueError("Missing or inconsistent challenge patient linkage")
        if checksums is not None and f"images/{item}" not in digests:
            raise ValueError("Missing image checksum in the challenge inventory")
        rows.append(
            PublicSlide(
                CAM,
                item,
                patient,
                f"images/{item}",
                md5=digests.get(f"images/{item}", ""),
                center=center,
                node_class=label,
                patient_stage=patients[patient][1],
            )
        )
    validate_catalog(rows)
    return rows


def checked_image(root: Path, row: PublicSlide) -> Path:
    image = relative_file(root, row.path)
    if row.size and image.stat().st_size != int(row.size):
        raise ValueError("GDC slide size differs from its manifest")
    if row.md5:
        with image.open("rb") as stream:
            checksum = hashlib.file_digest(stream, "md5").hexdigest()
        if checksum != row.md5.lower():
            raise ValueError("Public slide checksum mismatch")
    return image
