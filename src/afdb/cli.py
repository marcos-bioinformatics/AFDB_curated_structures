from __future__ import annotations

import argparse
import json
import sys
import traceback
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .config import (
    AfdbError,
    ConfigurationError,
    IntegrityError,
    LockOccupied,
    PreflightBlocked,
    RuntimeFailure,
    config_path,
    find_project_root,
    is_workspace,
    load_yaml_strict,
    warn_ignored_keys,
)


@dataclass
class CommandResult:
    command: str
    config: Path
    project_root: Path
    dry_run: bool
    status: str = "PASS"
    resume: bool = False
    overwrite: bool = False
    inputs: list[str] = field(default_factory=list)
    outputs: list[str] = field(default_factory=list)
    counts: dict[str, Any] = field(default_factory=dict)
    report: str | None = None
    exit_code: int = 0


def read_and_preflight(
    config_file: str | Path,
    command_key: str,
    required_inputs: list[str],
    outputs: list[str],
    dry_run: bool,
    command: str,
    resume: bool = False,
    overwrite: bool = False,
) -> tuple[dict[str, Any], CommandResult]:
    path = Path(config_file).expanduser().resolve()
    cfg = load_yaml_strict(path, command_key)
    warn_ignored_keys(cfg, command_key, path)
    root = find_project_root(path)
    input_paths = [config_path(cfg, root, key) for key in required_inputs]
    output_paths = [config_path(cfg, root, key) for key in outputs]
    result = CommandResult(
        command=command,
        config=path,
        project_root=root,
        dry_run=dry_run,
        resume=resume,
        overwrite=overwrite,
        inputs=[str(p.relative_to(root)) for p in input_paths],
        outputs=[str(p.relative_to(root)) for p in output_paths],
    )
    missing = [str(p.relative_to(root)) for p in input_paths if not p.exists()]
    if missing:
        raise PreflightBlocked("missing upstream inputs: " + ", ".join(missing))
    return cfg, result


def finish_internal(result: CommandResult, return_code: int) -> CommandResult:
    if return_code != 0:
        if return_code == 3:
            raise PreflightBlocked("the internal preflight blocked the run")
        if return_code == 4:
            raise IntegrityError("the internal runner detected an integrity failure")
        if return_code == 6:
            raise LockOccupied("the internal lock is held")
        raise RuntimeFailure(f"the internal runner exited with code {return_code}")
    return result


# The step3 commands take the run lock (.afdb-step3.lock) in a dry run too, which writes its owner.
STEP3_DRY_RUN = (
    "validate the config, its inputs and the run lock without downloading, parsing or writing "
    "outputs; only the lock file .afdb-step3.lock records its owner"
)
STEP4_DRY_RUN = "validate the config and its inputs without writing or using the network"
RESUME = "resume from the validated state"


def _leaf(
    parent,
    name: str,
    help_text: str,
    *,
    dry_run: str = STEP4_DRY_RUN,
    resume: str | None = None,
    retry: bool = False,
    overwrite: bool = False,
):
    """A step3/step4 command; resume is the help of its --resume (None: no --resume)."""
    parser = parent.add_parser(name, help=help_text, description=help_text)
    parser.add_argument("--config", required=True, help="configuration YAML")
    parser.add_argument("--dry-run", action="store_true", help=dry_run)
    if resume:
        parser.add_argument("--resume", action="store_true", help=resume)
    if retry:
        parser.add_argument("--retry-failed", action="store_true", help="retry the recorded failures")
    if overwrite:
        parser.add_argument("--overwrite", action="store_true", help="rebuild incompatible outputs")
    return parser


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


def _fraction(value: str) -> float:
    number = float(value)
    if not 0.0 <= number <= 1.0:
        raise argparse.ArgumentTypeError(f"outside [0, 1]: {value}")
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
        "the universe), then those with the lowest global rank; by default, all of "
        "them. The universe, its manifest and its exclusion TSVs carry the suffix "
        "_k<K>",
    )
    universe.epilog = (
        "Only models of 40 to 1,200 residues (model_end - model_start + 1) whose model_id is of the "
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
    step3 = steps.add_parser("step3", help="CIF download and parsing")
    s3 = step3.add_subparsers(dest="command", required=True)
    _leaf(
        s3,
        "download-cif",
        "Prepare and download the CIF files",
        dry_run=STEP3_DRY_RUN,
        resume="no effect, kept for symmetry with parse-cif: the download always resumes from its state",
        retry=True,
    )
    _leaf(
        s3, "parse-cif", "Parse the downloaded mmCIF files", dry_run=STEP3_DRY_RUN, resume=RESUME, retry=True
    )
    step4 = steps.add_parser("step4", help="PAE preparation, download and parsing")
    s4 = step4.add_subparsers(dest="command", required=True)
    _leaf(s4, "prepare-pae", "Build the PAE eligibility and manifest", overwrite=True)
    _leaf(s4, "download-pae", "Download and validate the PAE files", resume=RESUME, retry=True)
    _leaf(
        s4, "parse-pae", "Parse the PAE files and join them with the CIF metadata", resume=RESUME, retry=True
    )
    export = _command(
        steps,
        "export",
        "Export the CIF-only metadata and the Step 3C exclusions",
        _export,
        ("--selection", "batch_selection.parquet of the batch"),
        ("--model-metadata", "Step 3 model metadata (data/parquet/step3c_model_metadata.parquet)"),
        ("--backbone-dir", "Step 3 canonical backbone shards (data/parquet/step3c/backbone_shards)"),
        ("--output-dir", "output directory (final/ in a batch)"),
    )
    export.add_argument(
        "--batch-root",
        type=Path,
        help="batch whose download and parse states (state/step3b/full_download_state.sqlite, "
        "state/step3c/parse_state.sqlite) give the exact exclusion reasons; by default the marked "
        "workspace (.afdb-workspace.json) that holds --model-metadata, if any",
    )
    export.add_argument("--download-state", type=Path, help="download state (overrides --batch-root)")
    export.add_argument("--parse-state", type=Path, help="parse state (overrides --batch-root)")
    # The default is that of afdb.export (DEFAULT_MIN_MODEL_PLDDT).
    export.add_argument(
        "--min-model-plddt",
        type=_plddt_threshold,
        default=70.0,
        metavar="X",
        help="training policy: PARSED_OK models with a mean pLDDT (cif_plddt_mean) "
        "below X are excluded from training (exclusion_stage training_policy, "
        "LOW_MODEL_PLDDT); default %(default)g",
    )
    compact = _command(
        steps,
        "compact",
        "Compact the canonical backbones into training shards",
        _compact,
        ("--active-metadata", "active metadata of afdb export (afdb_cif_only_model_metadata_full.parquet)"),
        (
            "--canonical-backbone-dir",
            "Step 3 canonical backbone shards (data/parquet/step3c/backbone_shards)",
        ),
        ("--exclusions", "exclusions of afdb export (cif_only_exclusions.parquet)"),
        ("--output-dir", "output directory (final/ in a batch)"),
    )
    compact.add_argument(
        "--training-models-per-backbone-shard",
        type=_positive_int,
        default=5_000,
        help="models per training shard, in global_rank order (default %(default)s)",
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
    batch_run.epilog = (
        "Permanent download failures are definitive (HTTP 404/410, model or version absent from the "
        "AlphaFold DB API) or transient (any other reason). Definitive download failures and parse "
        "failures become exclusions and the batch completes. Transient download failures do not show "
        "a model absent: with any of them left, the batch is not marked COMPLETE and the command exits "
        "with code 3; run it again later with --retry-failed, or accept them with "
        "--accept-transient-failures. batch_manifest.json counts the failures by class and reason "
        "(permanent_failures). A COMPLETE batch is not run again. --retry-failed works on a COMPLETE or "
        "partial batch; it is refused once the PAE step 4 has run on the batch."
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
        "Optional step 4 (PAE) of a COMPLETE batch: write its configs and run "
        "prepare-pae, download-pae and parse-pae (resume)",
        _batch_pae,
        batch_root,
    )
    pae.add_argument(
        "--dry-run",
        action="store_true",
        help="show the plan (configs, eligible models, pending downloads) without writing "
        "or using the network",
    )
    pae.add_argument(
        "--yes",
        action="store_true",
        help="approve the full PAE download and parse of this run (the step4 commands need "
        "PAE_FULL_DOWNLOAD_APPROVED=YES and PAE_FULL_PARSE_APPROVED=YES instead); without "
        "--yes (and without --dry-run) nothing is written or downloaded",
    )
    pae.epilog = (
        "Writes config/step4_prepare_pae.yaml, config/step4_download.yaml and config/step4_parse.yaml "
        "inside the batch: the config/production templates with the batch paths and, like the CIF "
        "downloader, 2 concurrent downloads, its rate limit, 1 API request per second and a free-disk "
        "minimum proportional to the batch. Then runs the three steps; each one resumes from its own state. "
        "Existing configs that differ are refused: their sha256 is part of each step's identity. Records "
        "outputs and counts in pae_manifest.json, next to batch_manifest.json, without touching the "
        "batch outputs; with a COMPLETE pae_manifest.json nothing is repeated. Requires the optional "
        "extra: pip install 'afdb-curated-structures[pae]'."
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
    finalize.epilog = (
        "Refuses a batch with transient download failures it did not accept (exit 3): retry them "
        "with afdb batch run --retry-failed or accept them with --accept-transient-failures. The "
        "dataset manifest records the definitive and the accepted transient download failures."
    )
    split = _command(
        steps,
        "split",
        "Assign train/val/test by Foldseek cluster (rep_id), enforce the "
        "sequence separation and measure the structural one (fold_novel tier) in the COMPLETE "
        "batches",
        _split,
        ("--universe", "production universe Parquet of afdb universe"),
        ("--out", "output directory"),
    )
    split.add_argument(
        "--batch-root",
        type=Path,
        action="append",
        default=[],
        help="COMPLETE batch whose active models are audited (repeatable)",
    )
    split.add_argument(
        "--dataset-manifest", type=Path, help="manifest of afdb batch finalize: audit its batches"
    )
    # The defaults are those of afdb.split (DEFAULT_FRACTIONS, DEFAULT_SEED...).
    split.add_argument(
        "--fractions",
        type=float,
        nargs=3,
        default=[0.90, 0.05, 0.05],
        metavar=("TRAIN", "VAL", "TEST"),
        help="cluster fractions (default %(default)s)",
    )
    split.add_argument("--seed", type=int, default=20261030, help="hash seed (default %(default)s)")
    split.add_argument(
        "--seq-id",
        type=_fraction,
        default=0.30,
        help="minimum identity (MMseqs2 fident) of a sequence leak (default %(default)s)",
    )
    split.add_argument(
        "--seq-cov",
        type=_fraction,
        default=0.50,
        help="minimum query or target coverage, max(qcov, tcov) (default %(default)s)",
    )
    split.add_argument(
        "--tm",
        type=_fraction,
        default=0.50,
        help="minimum TM-score of a structural hit, max(qtmscore, ttmscore) in Foldseek's "
        "TM-align mode: struct_hit_to_train, and a leak with --structure-action enforce "
        "(default %(default)s)",
    )
    split.add_argument(
        "--structure-action",
        choices=("report", "enforce"),
        default="report",
        help="report: measure and report the structural similarity to train without moving "
        "clusters; enforce: also move to train the val/test clusters with a structural "
        "hit (the previous behaviour) (default %(default)s)",
    )
    split.add_argument(
        "--fold-tm",
        type=_fraction,
        default=0.50,
        help="TM-score, max(qtmscore, ttmscore), from which an audited model's hit to train "
        "makes its val/test cluster seq_novel instead of fold_novel (default %(default)s)",
    )
    split.add_argument(
        "--fold-novel-search",
        choices=("exhaustive", "prefilter"),
        default="exhaustive",
        help="exhaustive: align the fold_novel candidates with every audited train model without "
        "Foldseek's prefilter (--exhaustive-search 1), so that 'no hit' is not a prefilter artefact; "
        "prefilter: keep the tiers of the audit rounds alone, cheaper on very large audits "
        "(default %(default)s)",
    )
    split.add_argument("--mmseqs", default="mmseqs", help="MMseqs2 executable (default %(default)s)")
    split.add_argument("--foldseek", default="foldseek", help="Foldseek executable (default %(default)s)")
    split.add_argument(
        "--threads", type=_positive_int, default=8, help="MMseqs2 and Foldseek threads (default %(default)s)"
    )
    split.add_argument(
        "--max-rounds", type=_positive_int, default=10, help="maximum audit rounds (default %(default)s)"
    )
    split.add_argument("--no-structure-audit", action="store_true", help="audit the sequence only")
    split.add_argument(
        "--dry-run", action="store_true", help="validate and show the plan without writing or searching"
    )
    split.epilog = (
        "Without --batch-root or --dataset-manifest it only writes the per-cluster assignment of the whole "
        "universe (cluster_split.parquet and split_manifest.json). With batches, it searches the val/test "
        "models against the train ones with MMseqs2 (sequences from the training shards) and Foldseek (the "
        "batch CIF files); every val/test cluster with a sequence leak moves to train and the next round "
        "searches the remaining val/test models against the moved ones, until a round without leaks. The "
        "structural similarity to train is measured per model (struct_max_tm_to_train, "
        "struct_hit_to_train) without moving anything, except with --structure-action enforce. Every test "
        "and val cluster gets a tier (test_tier, val_tier): fold_novel if no audited model reaches "
        "--fold-tm with an audited train model, seq_novel if one does, unaudited if none was audited. "
        "The rounds search with Foldseek's prefilter; the fold_novel candidates are then checked "
        "without it (--fold-novel-search). The tiers are relative to the audited train models: "
        "provisional (tier_provisional, tier_scope audited_batches) unless every active model of the "
        "--dataset-manifest dataset was audited; split_manifest.json records the audited fraction of "
        "train (tiers.train_coverage). It also writes model_split.parquet, leakage_pairs.tsv and "
        "moved_clusters.tsv. Exits with code 1 if --max-rounds is reached with leaks."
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
        )
    )


def _enclosing_workspace(path: Path) -> Path | None:
    """The marked workspace (a batch root) that holds path, if any."""
    return next((parent for parent in path.resolve().parents if is_workspace(parent)), None)


def _export(args: argparse.Namespace) -> int:
    from .export import export_cif_only

    batch_root = args.batch_root or _enclosing_workspace(args.model_metadata)
    if batch_root is None and not (args.download_state and args.parse_state):
        print(
            "warning: afdb export: no batch root (--batch-root) and no --download-state/--parse-state: "
            "the exclusion reasons come from the model metadata only",
            file=sys.stderr,
        )
    return _print(
        export_cif_only(
            args.selection.resolve(),
            args.model_metadata.resolve(),
            args.backbone_dir.resolve(),
            args.output_dir.resolve(),
            download_state_path=args.download_state.resolve() if args.download_state else None,
            parse_state_path=args.parse_state.resolve() if args.parse_state else None,
            min_model_plddt=args.min_model_plddt,
            batch_root=batch_root.resolve() if batch_root else None,
        )
    )


def _compact(args: argparse.Namespace) -> int:
    from .export import compact_training_backbones

    return _print(
        compact_training_backbones(
            args.active_metadata,
            args.canonical_backbone_dir,
            args.output_dir,
            exclusions_path=args.exclusions,
            training_models_per_backbone_shard=args.training_models_per_backbone_shard,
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
    )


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
        )
    )


def _split(args: argparse.Namespace) -> int:
    from .split import run_split

    try:
        document = run_split(
            args.universe,
            args.out,
            batch_roots=args.batch_root,
            dataset_manifest=args.dataset_manifest,
            fractions=args.fractions,
            seed=args.seed,
            seq_id=args.seq_id,
            seq_cov=args.seq_cov,
            tm=args.tm,
            fold_tm=args.fold_tm,
            structure_action=args.structure_action,
            fold_novel_search=args.fold_novel_search,
            mmseqs=args.mmseqs,
            foldseek=args.foldseek,
            threads=args.threads,
            structure_audit=not args.no_structure_audit,
            max_rounds=args.max_rounds,
            dry_run=args.dry_run,
        )
    except AfdbError as exc:
        print(f"afdb split: {exc}", file=sys.stderr)
        return exc.exit_code
    _print(document)
    return 1 if document["status"] == "NOT_CONVERGED" else 0


def _dispatch(args: argparse.Namespace) -> CommandResult:
    kwargs = {"dry_run": args.dry_run}
    if hasattr(args, "resume"):
        kwargs["resume"] = args.resume
    if hasattr(args, "retry_failed"):
        kwargs["retry_failed"] = args.retry_failed
    if hasattr(args, "overwrite"):
        kwargs["overwrite"] = args.overwrite
    key = (args.step, args.command)
    if key == ("step3", "download-cif"):
        from .steps.step3_download_cif import run
    elif key == ("step3", "parse-cif"):
        from .steps.step3_parse_cif import run
    elif args.step == "step4":
        # The PAE step is optional: its dependencies are in the "pae" extra.
        from .pae import require_pae_extra

        require_pae_extra()
        from .steps import step4_pae

        run = {
            "prepare-pae": step4_pae.prepare,
            "download-pae": step4_pae.download,
            "parse-pae": step4_pae.parse,
        }[args.command]
    else:
        raise AssertionError(key)
    return run(args.config, **kwargs)


def _summary(result: CommandResult) -> str:
    payload = {
        "command": result.command,
        "config": str(result.config),
        "project_root": str(result.project_root),
        "dry_run": result.dry_run,
        "resume": result.resume,
        "overwrite": result.overwrite,
        "status": result.status,
        "inputs": result.inputs,
        "outputs": result.outputs,
        "counts": result.counts,
        "report": result.report,
        "exit_code": result.exit_code,
    }
    return json.dumps(payload, indent=2, sort_keys=True)


# Exit codes of the exceptions that are not AfdbError (which carry their own): a missing input or
# an output that would be overwritten blocks the command (3), an invalid argument value is a
# usage error (2); any other failure is a runtime failure (5), and an interruption is 130.
EXCEPTION_EXIT_CODES = (
    ((FileNotFoundError, FileExistsError), PreflightBlocked.exit_code),
    ((ValueError,), ConfigurationError.exit_code),
    ((RuntimeError,), RuntimeFailure.exit_code),
)


def run_handler(args: argparse.Namespace) -> int:
    """Run a production command (select ... split) and map its exception to the documented exit
    code, with a one-line message on stderr; a traceback only for an unexpected exception type."""
    command = " ".join(part for part in (args.step, getattr(args, "command", None)) if part)
    try:
        return args.handler(args)
    except KeyboardInterrupt:
        print(f"afdb {command}: interrupted", file=sys.stderr)
        return 130
    except AfdbError as exc:
        print(f"afdb {command}: {type(exc).__name__}: {exc}", file=sys.stderr)
        return exc.exit_code
    except Exception as exc:
        code = next((code for types, code in EXCEPTION_EXIT_CODES if isinstance(exc, types)), None)
        if code is None:
            traceback.print_exc()
            code = RuntimeFailure.exit_code
        print(f"afdb {command}: {type(exc).__name__}: {exc}", file=sys.stderr)
        return code


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    # The production commands print their JSON; their failures exit with the documented codes.
    if hasattr(args, "handler"):
        return run_handler(args)
    command = f"{args.step} {args.command}"
    config = Path(args.config).expanduser().resolve()
    try:
        result = _dispatch(args)
    except KeyboardInterrupt:
        print(
            json.dumps(
                {"command": command, "config": str(config), "status": "FAIL", "exit_code": 130}, indent=2
            ),
            file=sys.stderr,
        )
        return 130
    except AfdbError as exc:
        try:
            root = find_project_root(config)
        except AfdbError:
            root = Path("<unresolved>")
        print(
            json.dumps(
                {
                    "command": command,
                    "config": str(config),
                    "project_root": str(root),
                    "dry_run": bool(args.dry_run),
                    "resume": bool(getattr(args, "resume", False)),
                    "overwrite": bool(getattr(args, "overwrite", False)),
                    "status": exc.status,
                    "inputs": [],
                    "outputs": [],
                    "counts": {},
                    "report": None,
                    "message": str(exc),
                    "exit_code": exc.exit_code,
                },
                indent=2,
            ),
            file=sys.stderr,
        )
        return exc.exit_code
    except Exception as exc:
        if not args.dry_run:
            traceback.print_exc()
        print(
            json.dumps(
                {
                    "command": command,
                    "config": str(config),
                    "status": "FAIL",
                    "message": str(exc),
                    "exit_code": 5,
                },
                indent=2,
            ),
            file=sys.stderr,
        )
        return 5
    print(_summary(result))
    return result.exit_code
