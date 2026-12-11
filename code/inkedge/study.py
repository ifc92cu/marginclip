from __future__ import annotations

import csv
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

from .alignment import MarginCLIP
from .attributes import INVENTORY
from .bags import CorePairs, Tokenizer, collate
from .calibration import Recalibration, fit_calibration
from .cohorts import Accrual, Specimen, partitions, read_records
from .corruption import corrupt_report
from .discrimination import development_threshold, probabilities
from .encoders import BiomedicalSentences, BiopsyTokens, convolutional_tiles, uni_tiles
from .fitting import fit_stage, process_group
from .protocol import Fitting
from .state import atomic_save, file_digest, set_seed


def construct(
    vision_file: Path, language_dir: Path, settings: Fitting
) -> tuple[MarginCLIP, Tokenizer | None]:
    text = (
        torch.nn.Identity() if settings.variant in {"image", "frozen"} else BiomedicalSentences(language_dir)
    )
    tokenizer = None if settings.variant in {"image", "frozen"} else BiopsyTokens(language_dir)
    if settings.variant == "resnet":
        vision = convolutional_tiles()
        width = 2048
    elif settings.variant == "report":
        vision = torch.nn.Identity()
        width = 1536
    else:
        vision = uni_tiles(vision_file, settings.variant == "frozen")
        width = 1536
    model = MarginCLIP(vision, text, width, 768, variant=settings.variant, chunk=settings.chunk)
    return model, tokenizer


@torch.no_grad()
def study_risks(
    model: MarginCLIP,
    data: CorePairs,
    batch_size: int,
    device: torch.device,
    condition: str = "intact",
    seed: int = 17,
) -> tuple[list[str], list[float], list[int]]:
    model.eval()
    codes = []
    risks = []
    choices = []
    rng = torch.Generator().manual_seed(seed)
    for host in DataLoader(data, batch_size=batch_size, collate_fn=collate):
        if condition != "intact":
            if data.tokenizer is None:
                raise ValueError("Corruption experiments require a text modality")
            host = corrupt_report(host, condition, data.tokenizer, rng)
        result = model(host.to(device))
        codes.extend(host.cases)
        if condition in {"permuted", "generic"}:
            choices.extend([-1] * len(host.cases))
        else:
            choices.extend(result.selected.cpu().tolist())
        risks.extend(result.logits.float().sigmoid().cpu().tolist())
    return codes, risks, choices


def fit_protocol(
    manifest: Path,
    end_month: int,
    config: Path,
    overrides: list[str],
    vision_file: Path,
    language_dir: Path,
    destination: Path,
    candidates: list[float],
    resume: bool,
) -> None:
    settings = Fitting.read(config, overrides)
    probabilities(candidates)
    rows = read_records(manifest)
    groups = partitions(rows, Accrual(end_month, settings.tuning_fraction, settings.seed))
    needed = {"training", "tuning", settings.evaluation_split}
    if not needed <= groups.keys():
        raise ValueError("Incomplete partitions for fitting and tuning")
    digest = file_digest(manifest)
    with process_group(settings.world_size) as workers:
        set_seed(settings.seed)
        model, tokenizer = construct(vision_file, language_dir, settings)
        set_seed(settings.seed + workers.rank)
        train = CorePairs(groups["training"], tokenizer, True, image_required=settings.variant != "report")
        stop = CorePairs(
            groups[settings.evaluation_split], tokenizer, False, image_required=settings.variant != "report"
        )
        for stage in settings.stages():
            fit_stage(model, train, stop, settings, workers, stage, destination, digest, resume)
        if workers.rank == 0:
            tuning = CorePairs(
                groups["tuning"], tokenizer, False, image_required=settings.variant != "report"
            )
            _, risks, _ = study_risks(model, tuning, settings.local_batch, workers.device)
            labels = [row.label for row in tuning.rows]
            calibration = fit_calibration(labels, risks)
            threshold = development_threshold(labels, calibration.apply(risks), candidates)
            atomic_save(
                {
                    "version": 1,
                    "model": model.state_dict(),
                    "calibration": asdict(calibration),
                    "threshold": threshold,
                    "candidate_thresholds": candidates,
                    "seed": settings.seed,
                    "settings": asdict(settings),
                    "cohort_digest": digest,
                    "end_month": end_month,
                },
                destination / "development.pt",
            )


def evaluate_partition(
    manifest: Path,
    partition: str,
    bundle: Path,
    vision_file: Path,
    language_dir: Path,
    output: Path,
    condition: str = "intact",
) -> None:
    if partition not in {"internal", "external", "silent"}:
        raise ValueError("Select a held evaluation partition")
    state = torch.load(bundle, weights_only=True, map_location="cpu")
    if file_digest(manifest) != state["cohort_digest"]:
        raise ValueError("Evaluation must use the same locked cohort plan")
    settings = Fitting(**state["settings"])
    rows = read_records(manifest)
    groups = partitions(rows, Accrual(state["end_month"], settings.tuning_fraction, settings.seed))
    if partition not in groups:
        raise ValueError("Requested evaluation partition is empty")
    model, tokenizer = construct(vision_file, language_dir, settings)
    model.load_state_dict(state["model"], strict=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data = CorePairs(groups[partition], tokenizer, False, image_required=settings.variant != "report")
    codes, raw, choices = study_risks(
        model.to(device), data, settings.local_batch, device, condition, settings.seed
    )
    calibration = Recalibration(**state["calibration"])
    calibrated = calibration.apply(raw)
    write_scores(output, data.rows, codes, calibrated, state["threshold"], choices)


def write_scores(
    output: Path,
    rows: tuple[Specimen, ...],
    cases: list[str],
    risks: np.ndarray,
    threshold: float,
    choices: list[int],
) -> None:
    if cases != [row.case for row in rows] or len(risks) != len(rows):
        raise ValueError("Model scores are not aligned to specimens")
    if len(choices) != len(rows) or any(c < -1 or c >= len(INVENTORY) for c in choices):
        raise ValueError("Unaligned attribution ranks")
    with output.open("x", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "case",
                "cluster",
                "site",
                "ink_on_tumour",
                "risk",
                "fixed_threshold",
                "above_threshold",
                "attribute",
                "phrase",
            ]
        )
        for row, risk, rank in zip(rows, risks, choices, strict=True):
            visible = (
                risk >= threshold
                and rank >= 0
                and INVENTORY[rank].attribution
                and row.attributes.present()[rank]
            )
            phrase = row.attributes.sentences()[rank] if visible else ""
            field = INVENTORY[rank].field if visible else ""
            writer.writerow(
                [
                    row.case,
                    row.cluster,
                    row.site,
                    row.label,
                    float(risk),
                    threshold,
                    int(risk >= threshold),
                    field,
                    phrase,
                ]
            )


def combine_score_tables(first: Path, second: Path, target: Path) -> None:
    def load(path: Path) -> dict[str, dict[str, str]]:
        with path.open(newline="") as stream:
            values: dict[str, dict[str, str]] = {}
            for row in csv.DictReader(stream):
                case = row["case"]
                if case in values:
                    raise ValueError("Duplicate evaluation row")
                values[case] = row
            return values

    aligned = load(first)
    image = load(second)
    if not aligned or aligned.keys() != image.keys():
        raise ValueError("Paired evaluation requires matching cases")
    rows = []
    for case, left in aligned.items():
        right = image[case]
        fields = ("case", "cluster", "site", "ink_on_tumour")
        if any(left[field] != right[field] for field in fields):
            raise ValueError("Specimen metadata differ across models")
        record = {field: left[field] for field in fields}
        record.update(
            risk=left["risk"],
            image_only=right["risk"],
            aligned_threshold=left["fixed_threshold"],
            image_threshold=right["fixed_threshold"],
        )
        rows.append(record)
    with target.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def save_summary(target: Path, summary: Any) -> None:
    content = json.dumps(summary, indent=2, allow_nan=False)
    with target.open("x", encoding="utf-8") as stream:
        stream.write(content + "\n")
