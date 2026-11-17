from __future__ import annotations

import argparse
import json
import sys
import traceback
from pathlib import Path
from typing import Any

from .config import (
    RuntimeFailure,
    exit_code,
)


def _command(parent, name: str, help_text: str, handler, *paths: tuple[str, str]):
    """A production command; paths are its required path options, (option, help)."""
    parser = parent.add_parser(name, help=help_text, description=help_text)
    parser.set_defaults(handler=handler)
    for option, option_help in paths:
        parser.add_argument(option, type=Path, required=True, help=option_help)
    return parser


def _rank_start(value: str) -> int | str:
    return value if value == "auto" else int(value)


def _plddt_threshold(value: str) -> float:
    threshold = float(value)
    if not 0.0 <= threshold < 100.0:
        raise argparse.ArgumentTypeError(f"pLDDT threshold outside [0, 100): {value}")
    return threshold


def _positive_int(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError(f"must be a positive integer: {value}")
    return number


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="afdb", description="Reproducible AlphaFold DB pipeline")
    steps = parser.add_subparsers(dest="step", required=True, title="commands")
    # The production universe: select -> members -> universe, all in the same --output-dir.
    select = _command(
        steps,
        "select",
        "Select the AFDB v6 clusters with rep_plddt > R and avg_plddt > A "
        "(file 2; strict, by default R = 90 and A = 85)",
        _select,
        ("--source-dir", "directory with the AFDB clusters files"),
        ("--output-dir", "output directory of select, members and universe"),
    )
    select.epilog = (
        "Output names: the default thresholds keep the historical names "
        "(afdb_clusters_avgplddt_gt85.parquet, afdb_cluster_members_avgplddt_gt85.parquet, "
        "afdb_production_model_universe_avgplddt_gt85.parquet...); other thresholds carry the tag "
        "rep<R>_avg<A>, with 'p' for the decimal point: --avg-plddt-gt 80 writes "
        "afdb_clusters_rep90_avg80.parquet and --avg-plddt-gt 87.5, afdb_clusters_rep90_avg87p5.parquet. "
        "members and universe read the filter from the select summary in --output-dir, which holds a "
        "single filter."
    )
    select.add_argument(
        "--downloaded-on", required=True, help="download date of the AFDB clusters files (YYYY-MM-DD)"
    )
    # The defaults are those of afdb.clusters (DEFAULT_REP_PLDDT_GT, DEFAULT_AVG_PLDDT_GT).
    select.add_argument(
        "--rep-plddt-gt",
        type=_plddt_threshold,
        default=90.0,
        metavar="R",
        help="representative pLDDT strictly greater than R (default %(default)g)",
    )
    select.add_argument(
        "--avg-plddt-gt",
        type=_plddt_threshold,
        default=85.0,
        metavar="A",
        help="mean cluster pLDDT strictly greater than A (default %(default)g)",
    )
    members = _command(
        steps,
        "members",
        "Expand the cluFlag 1 members (file 1) of the selected clusters",
        _members,
        ("--source-dir", "directory with the AFDB clusters files"),
        ("--output-dir", "the output directory of afdb select"),
    )
    universe = _command(
        steps,
        "universe",
        "Join the members with accession_ids.csv and materialize the ranked production universe",
        _universe,
        ("--output-dir", "the output directory of afdb select and members"),
        ("--accessions", "AFDB accession_ids.csv"),
    )
    universe.add_argument(
        "--source-commit", required=True, help="code commit recorded in the universe manifest"
    )
    universe.add_argument(
        "--max-members-per-cluster",
        type=_positive_int,
        default=None,
        metavar="K",
        help="at most K models per cluster: those of the representative (when it is in "
        "the universe), then others in a fixed pseudo-random order independent of the "
        "global rank; by default, all of them. The universe, its manifest and its "
        "exclusion TSVs carry the suffix _k<K>",
    )
    for option, bound, default in (("--min-length", "minimum", 40), ("--max-length", "maximum", 1200)):
        universe.add_argument(
            option,
            type=_positive_int,
            default=default,
            help=f"{bound} model length in residues, model_end - model_start + 1 (default %(default)s); "
            "other lengths than 40 and 1200 add the suffix _len<MIN>-<MAX> to the output names",
        )
    universe.epilog = (
        "Only models of --min-length to --max-length residues whose model_id is of the "
        "AFDB UniProt class, AF-<accession>-F<n> (the models the Foldseek clusters were computed on). "
        "One model per accession and residue range: among the "
        "AF-<accession>-F<n> models with the same accession, model_start and model_end, the one with the "
        "highest model_version is kept (then the smallest model_id); the other models of the range with an "
        "equal or lower model_version, of any class, are listed in same_range_duplicates_<tag>.tsv.gz, and "
        "the remaining models of other classes (AF-<number>...) in model_id_class_exclusions_<tag>.tsv.gz. "
        "Distinct ranges of one accession are all kept. Entries (accessions) that are cluFlag 1 members "
        "of more than one selected cluster are left out, since their cluster is ambiguous; afdb members "
        "lists them in ambiguous_entry_ids_<tag>.tsv.gz and the manifest counts them "
        "(ambiguous_entry_id_count). "
        "cluster_universe_size is the number of models of the cluster in the universe before the K cap."
    )
    for heavy in (members, universe):
        heavy.add_argument("--temp-dir", type=Path, help="DuckDB temporary files (default --output-dir)")
        heavy.add_argument("--memory-limit", default="4GB", help="DuckDB memory limit (default %(default)s)")
        heavy.add_argument(
            "--threads", type=_positive_int, default=8, help="DuckDB threads (default %(default)s)"
        )
    batch = steps.add_parser("batch", help="production batches")
    b = batch.add_subparsers(dest="command", required=True)
    batch_root = ("--batch-root", "the batch workspace (afdb batch prepare: WORKSPACE_ROOT/BATCH_ID)")
    prepare = _command(
        b,
        "prepare",
        "Prepare an offline production batch",
        _batch_prepare,
        ("--universe", "production universe Parquet of afdb universe"),
    )
    prepare.add_argument(
        "--batch-id", required=True, help="batch name: letters, digits, '.', '_' and '-' (for example b000)"
    )
    prepare.add_argument(
        "--rank-start",
        type=_rank_start,
        required=True,
        help="first rank, or auto: the next one after the COMPLETE batches",
    )
    prepare.add_argument(
        "--count", type=_positive_int, required=True, help="models in the batch: the global_rank slice length"
    )
    prepare.add_argument(
        "--workspace-root", type=Path, required=True, help="directory of the batch workspaces"
    )
    batch_run = _command(
        b,
        "run",
        "Download (resume), parse, export, compact and complete a prepared batch",
        _batch_run,
        batch_root,
    )
    batch_run.add_argument(
        "--retry-failed",
        action="store_true",
        help="attempt the permanent download and parse failures again (batch_manifest.json: "
        "permanent_failures), then export, compact and complete the batch again; a COMPLETE batch "
        "is RETRYING until it is COMPLETE again",
    )
    batch_run.add_argument(
        "--accept-transient-failures",
        action="store_true",
        help="complete the batch even though transient download failures remain (HTTP 429 budget "
        "spent, 5xx, timeouts, transport errors...): they become exclusions and batch_manifest.json "
        "records them as accepted; also accepts those of a COMPLETE batch whose transient failures "
        "were not accepted (completed by an earlier version)",
    )
    batch_run.add_argument(
        "--reexport",
        action="store_true",
        help="export, compact and complete a COMPLETE batch again from its parsed models, without "
        "downloading or parsing anything: a batch exported by an older version gets the export of "
        "this one; the batch is RETRYING until it is COMPLETE again",
    )
    batch_run.epilog = (
        "The stages run in order and each resumes from its state: after an interruption (Ctrl+C, "
        "exit 130) or a failure, the same command continues where the batch stopped. Each stage "
        "reads its config in the batch: config/step3_download.yaml, config/step3_parse.yaml and "
        "config/cif_only_export.yaml (the training shard size). The export keeps every model that "
        "parses cleanly (PARSED_OK), whatever its pLDDT: afdb batch finalize selects. "
        "Permanent download failures are definitive (HTTP 404/410, model or version absent from the "
        "AlphaFold DB API) or transient (any other reason). Definitive download failures and parse "
        "failures become exclusions and the batch completes. Transient download failures do not show "
        "a model absent: with any of them left, the batch is not marked COMPLETE and the command exits "
        "with code 3; run it again later with --retry-failed, or accept them with "
        "--accept-transient-failures. batch_manifest.json counts the failures by class and reason "
        "(permanent_failures). A COMPLETE batch is not run again. --retry-failed works on a COMPLETE or "
        "partial batch, --reexport on a COMPLETE one; both are refused once the PAE step 4 has run on "
        "the batch, and they cannot be combined."
    )
    files = _command(
        b, "files", "List the CIF files of a batch for a bulk download", _batch_files, batch_root
    )
    files.add_argument("--out", type=Path, help="TSV to write (default: stdout)")
    import_ = _command(
        b, "import", "Import bulk-downloaded CIF files into a batch", _batch_import, batch_root
    )
    import_.add_argument("--from", dest="source", type=Path, required=True, help="directory of CIF files")
    import_.add_argument(
        "--allow-v4",
        action="store_true",
        help="also import v4 files (the Google Cloud bucket): some v4 models differ from v6 ones; their "
        "coordinates_version is 4 in the exported metadata and the manifests count them. The v4 PAE "
        "files (<model_id>-predicted_aligned_error_v4.json[.gz]) of models with v4 coordinates are "
        "imported too, for afdb batch pae, which never takes the v6 PAE of v4 coordinates",
    )
    import_.epilog = (
        "Searches --from recursively for <model_id>-model_v<N>.cif and .cif.gz files. A file of a batch "
        "model of its version (v6) passes the check of a download, is stored where afdb batch run stores "
        "it and is recorded as downloaded (size, SHA-256), so the run keeps it and downloads the rest. "
        "Downloaded models are never replaced; skipped files and their reasons go to "
        "reports/step3b_import_report.tsv. On a COMPLETE batch, run afdb batch run --retry-failed after it. "
        "Refused once afdb batch pae has run on the batch (exit 3)."
    )
    complete = _command(b, "complete", "Validate a batch and mark it COMPLETE", _batch_complete, batch_root)
    complete.add_argument(
        "--accept-transient-failures",
        action="store_true",
        help="complete the batch even though transient download failures remain: they become "
        "exclusions and batch_manifest.json records them as accepted",
    )
    complete.epilog = (
        "The complete stage of afdb batch run, alone: with transient download failures (HTTP 429 "
        "budget spent, 5xx, timeouts, transport errors...) and without --accept-transient-failures, "
        "the failures are recorded by class and reason (permanent_failures), the batch is not marked "
        "COMPLETE and the command exits with code 3."
    )
    pae = _command(
        b,
        "pae",
        "Optional step 4 (PAE) of a COMPLETE batch: download the predicted aligned error of its "
        "eligible models and summarise it in one table (resumes)",
        _batch_pae,
        batch_root,
    )
    pae.add_argument(
        "--dry-run",
        action="store_true",
        help="show the plan (eligible models, pending downloads) without writing or using the network",
    )
    pae.add_argument(
        "--yes",
        action="store_true",
        help="approve the PAE download and parse of this run; without --yes (and without --dry-run) "
        "nothing is written or downloaded",
    )
    pae.epilog = (
        "Eligible: the PARSED_OK and PARSED_WITH_WARNINGS strict monomers of the step-3 metadata whose "
        "coordinates cover their residue range, up to 1,200 residues; every other model gets its "
        "exclusion reason. The PAE follows the coordinates: for v4 coordinates (afdb batch import "
        "--allow-v4), the v4 PAE file imported with them, never the v6 one (without it: "
        "NO_PAE_FOR_COORDINATES). The PAE files are downloaded like the CIF files (2 connections, the "
        "same rate limit and HTTP 429 cooldown), validated before they are stored and kept "
        "gzip-compressed in data/raw/afdb_pae/json_gz; the download resumes from state/step4b. Writes "
        "data/parquet/step4c_pae_metadata.parquet (and its CSV) with one row per model, and "
        "pae_manifest.json next to batch_manifest.json, without touching the batch outputs; with a "
        "COMPLETE pae_manifest.json nothing is repeated. Downloads that failed for a reason that may "
        "pass (HTTP 429 budget, 5xx, timeouts...) stop the run before the table (exit 5): run it again "
        "later. HTTP 404/410 and invalid PAE files are recorded as DOWNLOAD_FAILED rows."
    )
    finalize = _command(b, "finalize", "Finalize the dataset from COMPLETE batches", _batch_finalize)
    finalize.add_argument(
        "--batch-manifest",
        type=Path,
        action="append",
        required=True,
        help="batch_manifest.json of a COMPLETE batch (repeatable)",
    )
    finalize.add_argument(
        "--production-universe-manifest",
        type=Path,
        required=True,
        help="production_universe_manifest.json of afdb universe",
    )
    finalize.add_argument("--output", type=Path, required=True, help="dataset manifest to write")
    finalize.add_argument(
        "--source-commit", required=True, help="code commit recorded in the dataset manifest"
    )
    finalize.add_argument(
        "--min-model-plddt",
        type=_plddt_threshold,
        default=70.0,
        metavar="X",
        help="the dataset is the active models with a mean pLDDT (cif_plddt_mean) of at least X "
        "(default %(default)g)",
    )
    finalize.epilog = (
        "Writes the dataset manifest and, next to it, <its name>_models.parquet: one row per selected "
        "model with model_id, rep_id, cif_plddt_mean, batch_id, its training shard (relative to the "
        "manifest) and its row in the shard. Another threshold only needs finalize again. Refuses a "
        "batch with transient download failures it did not accept (exit 3): retry them with afdb "
        "batch run --retry-failed or accept them with --accept-transient-failures; and a batch "
        "exported by an older version, which left out its low-pLDDT models (exit 3): afdb batch run "
        "--reexport exports it again. The dataset manifest records the definitive and the accepted "
        "transient download failures."
    )
    return parser


def _print(document: Any) -> int:
    print(json.dumps(document, indent=2, sort_keys=True))
    return 0


def _select(args: argparse.Namespace) -> int:
    from .clusters import select_clusters

    return _print(
        select_clusters(
            args.source_dir,
            args.output_dir,
            downloaded_on=args.downloaded_on,
            rep_plddt_gt=args.rep_plddt_gt,
            avg_plddt_gt=args.avg_plddt_gt,
        )
    )


def _members(args: argparse.Namespace) -> int:
    from .members import expand_members

    return _print(
        expand_members(
            args.source_dir,
            args.output_dir,
            temp_dir=args.temp_dir,
            memory_limit=args.memory_limit,
            threads=args.threads,
        )
    )


def _universe(args: argparse.Namespace) -> int:
    from .universe import materialize

    return _print(
        materialize(
            args.output_dir,
            args.accessions,
            source_commit=args.source_commit,
            temp_dir=args.temp_dir,
            memory_limit=args.memory_limit,
            threads=args.threads,
            max_members_per_cluster=args.max_members_per_cluster,
            min_length=args.min_length,
            max_length=args.max_length,
        )
    )


def _batch_prepare(args: argparse.Namespace) -> int:
    from .batch import next_rank_start, prepare_batch

    rank_start = args.rank_start
    if rank_start == "auto":
        rank_start = next_rank_start(args.workspace_root, args.batch_id, args.count)
    return _print(prepare_batch(args.universe, args.batch_id, rank_start, args.count, args.workspace_root))


def _batch_run(args: argparse.Namespace) -> int:
    from .batch import run_batch

    return run_batch(
        args.batch_root,
        retry_failed=args.retry_failed,
        accept_transient_failures=args.accept_transient_failures,
        reexport=args.reexport,
    )


def _batch_files(args: argparse.Namespace) -> int:
    from .batch import batch_files

    frame = batch_files(args.batch_root)
    frame.to_csv(args.out or sys.stdout, sep="\t", index=False, lineterminator="\n")
    return _print({"models": len(frame), "out": str(args.out)}) if args.out else 0


def _batch_import(args: argparse.Namespace) -> int:
    from .batch import import_batch_files

    return _print(import_batch_files(args.batch_root, args.source, allow_v4=args.allow_v4))


def _batch_complete(args: argparse.Namespace) -> int:
    from .batch import complete_batch

    return _print(complete_batch(args.batch_root, accept_transient_failures=args.accept_transient_failures))


def _batch_pae(args: argparse.Namespace) -> int:
    from .pae.batch import run_batch_pae

    return run_batch_pae(args.batch_root, dry_run=args.dry_run, approved=args.yes)


def _batch_finalize(args: argparse.Namespace) -> int:
    from .batch import finalize_dataset

    return _print(
        finalize_dataset(
            args.batch_manifest,
            args.production_universe_manifest,
            args.output,
            source_commit=args.source_commit,
            min_model_plddt=args.min_model_plddt,
        )
    )


def run_handler(args: argparse.Namespace) -> int:
    """Run a command and map its exception to the documented exit code (afdb.config.exit_code),
    with a one-line message on stderr; a traceback only for an unexpected exception type."""
    command = " ".join(part for part in (args.step, getattr(args, "command", None)) if part)
    try:
        return args.handler(args)
    except KeyboardInterrupt:
        print(f"afdb {command}: interrupted", file=sys.stderr)
        return 130
    except Exception as exc:
        code = exit_code(exc)
        if code is None:
            traceback.print_exc()
            code = RuntimeFailure.exit_code
        print(f"afdb {command}: {type(exc).__name__}: {exc}", file=sys.stderr)
        return code


def main(argv: list[str] | None = None) -> int:
    # Every command prints its result on stdout; a failure exits with the documented code.
    return run_handler(build_parser().parse_args(argv))
