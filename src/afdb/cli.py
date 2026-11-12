from __future__ import annotations

import argparse
import json
import sys
import traceback
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .config import (
    PreflightBlocked,
    RuntimeFailure,
    config_path,
    exit_code,
    find_project_root,
    load_yaml_strict,
)


# The result and the config preflight of the afdb step4 commands (afdb.steps.step4_pae), which
# print the result as a JSON summary (_dispatch, _summary, _step4); no other command uses them.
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


STEP4_DRY_RUN = "validate the config and its inputs without writing or using the network"
RESUME = "resume from the validated state"


def _leaf(
    parent,
    name: str,
    help_text: str,
    *,
    resume: str | None = None,
    retry: bool = False,
    overwrite: bool = False,
):
    """A step4 command; resume is the help of its --resume (None: no --resume)."""
    parser = parent.add_parser(name, help=help_text, description=help_text)
    parser.set_defaults(handler=_step4)
    parser.add_argument("--config", required=True, help="configuration YAML")
    parser.add_argument("--dry-run", action="store_true", help=STEP4_DRY_RUN)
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
    step4 = steps.add_parser("step4", help="PAE preparation, download and parsing")
    s4 = step4.add_subparsers(dest="command", required=True)
    _leaf(s4, "prepare-pae", "Build the PAE eligibility and manifest", overwrite=True)
    _leaf(s4, "download-pae", "Download and validate the PAE files", resume=RESUME, retry=True)
    _leaf(
        s4, "parse-pae", "Parse the PAE files and join them with the CIF metadata", resume=RESUME, retry=True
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
        "The stages run in order and each resumes from its state: after an interruption (Ctrl+C, "
        "exit 130) or a failure, the same command continues where the batch stopped. Each stage "
        "reads its config in the batch: config/step3_download.yaml, config/step3_parse.yaml and "
        "config/cif_only_export.yaml (min_model_plddt, the training shard size). "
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
        help="approve the full PAE download and parse of this run; without --yes (and without "
        "--dry-run) nothing is written or downloaded",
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
        "hit (default %(default)s)",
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
    # The PAE step is optional: its dependencies are in the "pae" extra.
    from .pae import require_pae_extra

    require_pae_extra()
    from .steps import step4_pae

    run = {
        "prepare-pae": step4_pae.prepare,
        "download-pae": step4_pae.download,
        "parse-pae": step4_pae.parse,
    }[args.command]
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
        "exit_code": 0,
    }
    return json.dumps(payload, indent=2, sort_keys=True)


def _step4(args: argparse.Namespace) -> int:
    """afdb step4 <command>: one PAE step (afdb.steps.step4_pae), its summary JSON on stdout."""
    print(_summary(_dispatch(args)))
    return 0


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
