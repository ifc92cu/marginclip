from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np

from .cohorts import Accrual, cohort_composition, partitions, read_records
from .criteria import assess_estimates
from .endpoints import FollowUp, WorkflowTimes, followup_report, timing_report
from .preparation import prepare_cohort
from .probes import linear_probe
from .public_cohorts import challenge_slides, diagnostic_slides, gdc_snapshot, write_catalog
from .readers import Read, ReaderPanel
from .scorebook import compare_models, read_scores
from .state import file_digest
from .study import combine_score_tables, evaluate_partition, fit_protocol, save_summary
from .transfer import extract_public, public_probe
from .window import Operation, WindowAudit


def command_line() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="inkedge")
    commands = parser.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("prepare", help="Select index blocks and build slide-specific tissue bags")
    prepare.add_argument("acquisitions", type=Path)
    prepare.add_argument("focus_reference", type=Path)
    prepare.add_argument("output", type=Path)
    prepare.add_argument("--landmark-tolerance", type=float, default=20.0)
    audit = commands.add_parser("accrual", help="Inspect partition composition and exclusions")
    audit.add_argument("manifest", type=Path)
    audit.add_argument("end_month", type=int)
    audit.add_argument("output", type=Path)
    audit.add_argument("--seed", type=int, default=17)
    audit.add_argument("--tuning-fraction", type=float, default=0.15)
    fit = commands.add_parser("fit", help="Fit the encoders, margin head and development calibration")
    fit.add_argument("manifest", type=Path)
    fit.add_argument("end_month", type=int)
    fit.add_argument("configuration", type=Path)
    fit.add_argument("vision_file", type=Path)
    fit.add_argument("language_dir", type=Path)
    fit.add_argument("output", type=Path)
    fit.add_argument("--candidate-thresholds", type=float, nargs="+", required=True)
    fit.add_argument("--set", action="append", default=[])
    fit.add_argument("--resume", action="store_true")
    held = commands.add_parser("held", help="Evaluate a locked research cohort")
    held.add_argument("manifest", type=Path)
    held.add_argument("partition", choices=["internal", "external", "silent"])
    held.add_argument("bundle", type=Path)
    held.add_argument("vision_file", type=Path)
    held.add_argument("language_dir", type=Path)
    held.add_argument("output", type=Path)
    held.add_argument(
        "--report-condition",
        default="intact",
        choices=["intact", "drop_quarter", "drop_half", "permuted", "generic", "absent"],
    )
    pair = commands.add_parser("pair", help="Join two held-cohort score tables")
    pair.add_argument("aligned", type=Path)
    pair.add_argument("image", type=Path)
    pair.add_argument("output", type=Path)
    compare = commands.add_parser(
        "compare", help="Estimate paired discrimination, calibration and decision value"
    )
    compare.add_argument("paired_scores", type=Path)
    compare.add_argument("output", type=Path)
    compare.add_argument("--threshold", type=float, help="Use a common threshold for sensitivity analysis")
    compare.add_argument("--replicates", default=2000, type=int)
    compare.add_argument("--seed", default=17, type=int)
    readers = commands.add_parser("readers", help="Analyse crossed retrospective reading sessions")
    readers.add_argument("panel", type=Path)
    readers.add_argument("output", type=Path)
    window = commands.add_parser("window", help="Summarise recorded silent-window observations")
    window.add_argument("observations", type=Path)
    window.add_argument("output", type=Path)
    window.add_argument("--threshold", type=float, required=True)
    probe = commands.add_parser(
        "probe", help="Fit patient-grouped linear transfer probes on archived embeddings"
    )
    probe.add_argument("embeddings", type=Path)
    probe.add_argument("endpoint", choices=["grade", "subtype", "nodal_status"])
    probe.add_argument("output", type=Path)
    probe.add_argument("--seed", type=int, default=17)
    ancillary = commands.add_parser(
        "audit", help="Analyse follow-up, recorded timings or prespecified endpoints"
    )
    ancillary.add_argument("analysis", choices=["followup", "timings", "criteria"])
    ancillary.add_argument("records", type=Path)
    ancillary.add_argument("output", type=Path)
    snapshot = commands.add_parser("gdc-snapshot", help="Fetch the open TCGA-BRCA diagnostic-slide inventory")
    snapshot.add_argument("output", type=Path)
    snapshot.add_argument("--urls", type=Path, default=Path("dataset_urls.txt"))
    brca = commands.add_parser("brca-index", help="Join GDC diagnostic slides to case-level transfer labels")
    brca.add_argument("snapshot", type=Path)
    brca.add_argument("output", type=Path)
    brca.add_argument("--subtypes", type=Path)
    brca.add_argument("--grades", type=Path)
    cam = commands.add_parser(
        "camelyon-index", help="Index CAMELYON17 node slides, centers and patient stages"
    )
    cam.add_argument("stages", type=Path)
    cam.add_argument("output", type=Path)
    cam.add_argument("--checksums", type=Path)
    embedding = commands.add_parser(
        "public-embed", help="Extract frozen WSI representations for transfer evaluation"
    )
    embedding.add_argument("catalog", type=Path)
    embedding.add_argument("slides", type=Path)
    embedding.add_argument("quality", type=Path)
    embedding.add_argument("focus_reference", type=Path)
    embedding.add_argument("fit_bundle", type=Path)
    embedding.add_argument("output", type=Path)
    embedding.add_argument("--tile-batch", type=int, default=16)
    public = commands.add_parser(
        "public-probe", help="Evaluate labelled slide representations by patient or by center"
    )
    public.add_argument("catalog", type=Path)
    public.add_argument("embeddings", type=Path)
    public.add_argument("endpoint", choices=["grade", "subtype", "nodal_status", "center_transfer"])
    public.add_argument("output", type=Path)
    public.add_argument(
        "--image-only",
        type=Path,
        help="Compare against image-only features on identical TCGA slides and folds",
    )
    public.add_argument("--seed", type=int, default=17)
    return parser


def main(argv: list[str] | None = None) -> None:
    args = command_line().parse_args(argv)
    if args.command == "gdc-snapshot":
        addresses = [s for s in args.urls.read_text().splitlines() if s.endswith("/projects/TCGA-BRCA")]
        if len(addresses) != 1:
            raise ValueError("Expected a single GDC project link in the resource list")
        gdc_snapshot(addresses[0], args.output)
    elif args.command == "brca-index":
        sources = {"GDC": file_digest(args.snapshot)}
        if args.subtypes:
            sources["PanCancer Atlas subtypes"] = file_digest(args.subtypes)
        if args.grades:
            sources["Curated grade table"] = file_digest(args.grades)
        write_catalog(args.output, diagnostic_slides(args.snapshot, args.subtypes, args.grades), sources)
    elif args.command == "camelyon-index":
        sources = {"official stages": file_digest(args.stages)}
        if args.checksums:
            sources["official file checksums"] = file_digest(args.checksums)
        write_catalog(args.output, challenge_slides(args.stages, args.checksums), sources)
    elif args.command == "public-embed":
        extract_public(
            args.catalog,
            args.slides,
            args.quality,
            args.focus_reference,
            args.fit_bundle,
            args.output,
            args.tile_batch,
        )
    elif args.command == "public-probe":
        save_summary(
            args.output,
            public_probe(args.catalog, args.embeddings, args.endpoint, args.seed, args.image_only),
        )
    elif args.command == "prepare":
        prepare_cohort(args.acquisitions, args.output, args.focus_reference, args.landmark_tolerance)
    elif args.command == "accrual":
        groups = partitions(
            read_records(args.manifest), Accrual(args.end_month, args.tuning_fraction, args.seed)
        )
        save_summary(args.output, {name: cohort_composition(rows) for name, rows in groups.items()})
    elif args.command == "fit":
        fit_protocol(
            args.manifest,
            args.end_month,
            args.configuration,
            args.set,
            args.vision_file,
            args.language_dir,
            args.output,
            args.candidate_thresholds,
            args.resume,
        )
    elif args.command == "held":
        evaluate_partition(
            args.manifest,
            args.partition,
            args.bundle,
            args.vision_file,
            args.language_dir,
            args.output,
            args.report_condition,
        )
    elif args.command == "pair":
        combine_score_tables(args.aligned, args.image, args.output)
    elif args.command == "compare":
        save_summary(
            args.output,
            compare_models(read_scores(args.paired_scores), args.threshold, args.replicates, args.seed),
        )
    elif args.command == "readers":
        panel = json.loads(args.panel.read_text())
        study = ReaderPanel(panel["truth"], [Read(**item) for item in panel["reads"]])
        save_summary(
            args.output,
            {
                "reader_metrics": study.by_reader(),
                "arbitration": study.arbitration(),
                "agreement": {mode: study.interreader(mode) for mode in ("unaided", "image", "aligned")},
                "aligned_minus_unaided": study.paired_effect("aligned", "unaided"),
            },
        )
    elif args.command == "window":
        rows = [Operation(**json.loads(line)) for line in args.observations.read_text().splitlines()]
        audit = WindowAudit(rows, args.threshold)
        save_summary(
            args.output,
            {
                "burden": audit.burden(),
                "operating_point": audit.confusion(),
                "two_week_excess": audit.weekly_excess(),
                "rolling": audit.rolling(),
            },
        )
    elif args.command == "audit":
        records = json.loads(args.records.read_text())
        if args.analysis == "criteria":
            save_summary(args.output, [asdict(r) for r in assess_estimates(records)])
        elif args.analysis == "timings":
            times = timing_report([WorkflowTimes(**row) for row in records])
            save_summary(args.output, {key: asdict(value) for key, value in times.items()})
        else:
            follow = followup_report([FollowUp(**row) for row in records])
            save_summary(args.output, {key: asdict(value) for key, value in follow.items()})
    elif args.command == "probe":
        with np.load(args.embeddings, allow_pickle=False) as data:
            fitted = linear_probe(
                args.endpoint, data["features"], data["labels"], data["clusters"].tolist(), args.seed
            )
        save_summary(
            args.output,
            {
                "target": fitted.target,
                "folds": [asdict(fold) for fold in fitted.folds],
                "pooled_auc": fitted.pooled_auc,
            },
        )


if __name__ == "__main__":
    main()
