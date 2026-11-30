"""Command-line entry point for the Research2027 scaffold."""

from __future__ import annotations

import argparse
from pathlib import Path

from . import __version__
from .data.manifest import manifest_report, write_json, write_parquet
from .data.ravdess import build_ravdess_manifest
from .data.splits import build_ravdess_splits, split_report


def build_parser() -> argparse.ArgumentParser:
    """Build the command-line parser."""
    parser = argparse.ArgumentParser(
        prog="mockingbird2027",
        description="Research2027 speech representation research scaffold.",
    )
    parser.add_argument("--version", action="version", version=__version__)
    subparsers = parser.add_subparsers(dest="command")
    subparsers.add_parser("smoke", help="run the synthetic scaffold smoke check")

    manifest_parser = subparsers.add_parser("manifest", help="build a validated dataset manifest")
    manifest_subparsers = manifest_parser.add_subparsers(dest="dataset", required=True)
    ravdess_parser = manifest_subparsers.add_parser("ravdess", help="build the RAVDESS manifest")
    ravdess_parser.add_argument("root", type=Path, help="root containing official RAVDESS WAV files")
    ravdess_parser.add_argument(
        "--output-dir", type=Path, default=Path("artifacts"), help="artifact output directory"
    )
    ravdess_parser.add_argument("--speaker-folds", type=int, default=6)
    ravdess_parser.add_argument(
        "--allow-incomplete",
        action="store_true",
        help="permit a development subset instead of the complete 1,440-file corpus",
    )

    extract_parser = subparsers.add_parser("extract", help="extract frozen encoder representations")
    extract_subparsers = extract_parser.add_subparsers(dest="model", required=True)
    wavlm_parser = extract_subparsers.add_parser(
        "wavlm", help="extract microsoft/wavlm-base-plus hidden states"
    )
    wavlm_parser.add_argument("manifest", type=Path, help="validated RAVDESS Parquet manifest")
    wavlm_parser.add_argument(
        "--cache-root", type=Path, default=Path("artifacts/embeddings")
    )
    wavlm_parser.add_argument("--revision", default="main")
    wavlm_parser.add_argument("--device", default="auto")
    wavlm_parser.add_argument("--batch-size", type=int, default=4)
    wavlm_parser.add_argument("--smoke-size", type=int, default=16)
    wavlm_parser.add_argument(
        "--smoke-only", action="store_true", help="validate only the smoke cache"
    )
    probe_parser = subparsers.add_parser(
        "probe", help="run M3 only from the validated WavLM/RAVDESS cache"
    )
    probe_parser.add_argument(
        "--config", type=Path,
        default=Path("configs") / "experiments" / "m3_wavlm_ravdess.json",
        help="predeclared M3 JSON configuration; run from research2027",
    )
    probe_parser.add_argument("--output-dir", type=Path, help="new results directory")
    probe_parser.add_argument(
        "--validate-only", action="store_true", help="check inputs without fitting probes"
    )
    intervention_parser = subparsers.add_parser(
        "intervene", help="run frozen-protocol M4 with validity and identifiability gates"
    )
    intervention_parser.add_argument(
        "--config", type=Path,
        default=Path("configs") / "experiments" / "m4_wavlm_ravdess.json",
    )
    intervention_parser.add_argument("--output-dir", type=Path)
    intervention_parser.add_argument("--validate-only", action="store_true")
    validity_parser = subparsers.add_parser(
        "validity", help="run the frozen four-arm M4-V1 validity-only experiment"
    )
    validity_parser.add_argument(
        "--config", type=Path,
        default=Path("configs") / "experiments" / "m4_validity_v1.json",
    )
    validity_parser.add_argument("--output-dir", type=Path)
    validity_parser.add_argument("--validate-only", action="store_true")
    das_parser = subparsers.add_parser(
        "das", help="exploratory matched-pair DAS discovery and locked erasure validation",
    )
    das_parser.add_argument("phase", choices=("prepare", "fit", "evaluate", "verify"))
    das_parser.add_argument(
        "--config", type=Path, default=Path("configs") / "experiments" / "das_statement.json",
    )
    das_parser.add_argument("--output-dir", type=Path)
    replication = subparsers.add_parser("cross-validity", help="staged frozen wav2vec 2.0 statement-validity replication")
    replication.add_argument("phase", choices=("extract", "fit", "evaluate", "verify"))
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run the command-line interface."""
    args = build_parser().parse_args(argv)
    if args.command == "smoke":
        print("Research2027 scaffold OK")
    elif args.command == "manifest" and args.dataset == "ravdess":
        rows = build_ravdess_manifest(args.root, require_complete=not args.allow_incomplete)
        assignments = build_ravdess_splits(rows, speaker_folds=args.speaker_folds)

        manifest_path = args.output_dir / "manifests" / "ravdess.parquet"
        splits_path = args.output_dir / "manifests" / "ravdess_splits.parquet"
        report_path = args.output_dir / "reports" / "ravdess_manifest_report.json"
        write_parquet(rows, manifest_path)
        write_parquet(assignments, splits_path)
        report = manifest_report(rows)
        report["splits"] = split_report(assignments)
        write_json(report, report_path)
        print(f"Wrote {len(rows)} validated utterances to {manifest_path}")
        print(f"Wrote split metadata to {splits_path}")
        print(f"Wrote manifest report to {report_path}")
    elif args.command == "extract" and args.model == "wavlm":
        from .models.extract import run_m2_extraction

        smoke_result, full_result = run_m2_extraction(
            args.manifest,
            args.cache_root,
            smoke_size=args.smoke_size,
            smoke_only=args.smoke_only,
            revision=args.revision,
            device=args.device,
            batch_size=args.batch_size,
        )
        if smoke_result is None:
            print("Smoke extraction skipped because a valid full cache already exists.")
        else:
            print(
                f"Smoke cache validated: {smoke_result.path} "
                f"({smoke_result.layer_count} layers, "
                f"{smoke_result.utterance_count}x{smoke_result.hidden_size})"
            )
        if full_result is not None:
            print(
                f"Full cache validated: {full_result.path} "
                f"({full_result.layer_count} layers, "
                f"{full_result.utterance_count}x{full_result.hidden_size})"
            )
    elif args.command == "probe":
        from .analysis.m3 import run_m3

        run_m3(args.config, args.output_dir, validate_only=args.validate_only)
    elif args.command == "intervene":
        from .analysis.m4 import run_m4

        run_m4(args.config, args.output_dir, validate_only=args.validate_only)
    elif args.command == "validity":
        from .analysis.validity import run_validity

        run_validity(args.config, args.output_dir, validate_only=args.validate_only)
    elif args.command == "das":
        from .analysis.das_experiment import run_das

        run_das(args.phase, args.config, args.output_dir)
    elif args.command == "cross-validity":
        if args.phase == "extract":
            from .models.w2v2 import extract

            extract()
        else:
            from .analysis.cross_encoder import main as run_cross

            run_cross([args.phase])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
