"""`afdb batch pae`: the optional PAE step 4 of one COMPLETE production batch.

It writes the three step-4 configs inside the batch (next to its step-3 configs), runs
prepare-pae -> download-pae -> parse-pae, each resuming from its own state, and records
outputs and counts in pae_manifest.json next to batch_manifest.json. The core batch
outputs are only read.
"""

from __future__ import annotations

import json
import math
import os
import sqlite3
import traceback
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq
import yaml

from .. import USER_AGENT, __version__
from ..batch import _cif_only_config, _read_batch_manifest
from ..config import AfdbError, ConfigurationError, PreflightBlocked, atomic_write_json, sha256_file
from ..download import RATE_LIMIT_DEFAULTS, disk_requirement
from . import VALIDATED, require_pae_extra, utc_now

PAE_MANIFEST = "pae_manifest.json"
PAE_MANIFEST_SCHEMA = "afdb.production-batch.pae-manifest.v2"
CONFIG_FILES = {
    "prepare": "step4_prepare_pae.yaml",
    "download": "step4_download.yaml",
    "parse": "step4_parse.yaml",
}
# As the core CIF batch: 2 download connections, 1 API request per second, 8 parse workers.
DOWNLOAD_CONCURRENCY = 2
PARSE_WORKERS = 8
MAX_MODEL_LENGTH = 1200
# Step-4 layout inside the batch, relative to the batch root (as config/production/step4_*.yaml).
PAE_STORAGE = "data/raw/afdb_pae/json_gz"
PAE_FULL_MANIFEST = "data/manifests/step4b_pae_full_manifest.parquet"
DOWNLOAD_STATE = "state/step4b/pae_download_state.sqlite"
DOWNLOAD_RESULTS = "data/parquet/step4b_pae_full_download_results.parquet"
DOWNLOAD_SUMMARY = "reports/final/step4b_pae_full_validation.json"
PREPARE_REPORT = "reports/final/step4_prepare_pae_report.json"
PARSE_REPORT = "reports/final/step4c_pae_full_run.json"
OUTPUTS = {
    "pae_metadata_parquet": "data/parquet/step4c_pae_metadata.parquet",
    "pae_cif_joined_parquet": "data/parquet/step4c_pae_cif_joined.parquet",
    "pae_metadata_csv": "data/exports/step4c_pae_metadata.csv",
    "pae_cif_joined_csv": "data/exports/step4c_pae_cif_joined.csv",
}
Configs = Mapping[str, tuple[Path, dict[str, Any]]]


# Configs: the production templates with the batch's paths, the core downloader's
# conservative network settings and a free-disk floor sized like the CIF download.
def step4_configs(batch_root: Path, manifest: Mapping[str, Any]) -> dict[str, tuple[Path, dict[str, Any]]]:
    """{stage: (config path, document)} of the three step-4 configs of a batch."""
    batch_root = batch_root.resolve()
    config_dir = (batch_root / manifest["paths"]["download_config"]).parent
    project_root = Path(os.path.relpath(batch_root, config_dir)).as_posix()
    step3c = _cif_only_config(batch_root, manifest)["model_metadata"].relative_to(batch_root).as_posix()
    disk_bytes = disk_requirement(int(manifest["requested_count"]), None)["required_free_disk_bytes"]
    prepare = {
        "project_root": project_root,
        "input_step3c": step3c,
        "output_eligibility": "data/parquet/step4b_pre_pae_eligible_models.parquet",
        "output_manifest": PAE_FULL_MANIFEST,
        "pae_storage_root": PAE_STORAGE,
        "report_json": PREPARE_REPORT,
        "max_model_length": MAX_MODEL_LENGTH,
        "eligibility_policy": "allow_subset",
        "allowed_parse_statuses": ["PARSED_OK", "PARSED_WITH_WARNINGS"],
    }
    download = {
        "project_root": project_root,
        "input_manifest": PAE_FULL_MANIFEST,
        "storage_root": PAE_STORAGE,
        "state_path": DOWNLOAD_STATE,
        "api_cache_path": "state/step4b/api_fallback_cache.ndjson.gz",
        "output_results_parquet": DOWNLOAD_RESULTS,
        "output_results_csv": "data/exports/step4b_pae_full_download_results.csv",
        "output_summary_json": DOWNLOAD_SUMMARY,
        "provenance_manifest": "data/manifests/step4b_pae_full_download_manifest.json",
        "output_hashes": "data/manifests/step4b_pae_full_download_sha256.txt",
        "fixed_concurrency": DOWNLOAD_CONCURRENCY,
        "max_pae_tolerance": 0.5,
        "compression_level": 6,
        "direct_download": {
            "connect_timeout_seconds": 15,
            "read_timeout_seconds": 300,
            "total_timeout_seconds": 600,
            "max_attempts": 5,
            "backoff_base_seconds": 1,
            "backoff_max_seconds": 64,
            "user_agent": USER_AGENT,
        },
        "api_fallback": {
            "enabled": True,
            "base_url": "https://alphafold.ebi.ac.uk/api/prediction",
            "requests_per_second": 1,
        },
        "rate_limit": dict(RATE_LIMIT_DEFAULTS),
        "resources": {"minimum_free_disk_gb": math.ceil(disk_bytes / 1024**3)},
    }
    parse = {
        "project_root": project_root,
        "input_manifest": PAE_FULL_MANIFEST,
        "download_summary": DOWNLOAD_SUMMARY,
        "download_results": DOWNLOAD_RESULTS,
        "cif_metadata": step3c,
        "storage_root": PAE_STORAGE,
        "state_path": "state/step4c/pae_parse_state.sqlite",
        "model_shard_dir": "data/parquet/step4c/pae_model_shards_full",
        "residue_shard_dir": "data/parquet/step4c/pae_residue_shards_full",
        "output_metadata_parquet": OUTPUTS["pae_metadata_parquet"],
        "output_metadata_csv": OUTPUTS["pae_metadata_csv"],
        "output_join_parquet": OUTPUTS["pae_cif_joined_parquet"],
        "output_join_csv": OUTPUTS["pae_cif_joined_csv"],
        "run_report": PARSE_REPORT,
        "parse_failures_csv": "data/exports/step4c_pae_full_parse_failures.csv",
        "fixed_workers": PARSE_WORKERS,
        "batch_size": 500,
        "max_pae_tolerance": 0.5,
    }
    documents = {"prepare": prepare, "download": download, "parse": parse}
    return {stage: (config_dir / CONFIG_FILES[stage], documents[stage]) for stage in CONFIG_FILES}


def _render(document: Mapping[str, Any]) -> str:
    return yaml.safe_dump(dict(document), sort_keys=False)


def config_states(configs: Configs) -> dict[str, str]:
    """ "new" or "unchanged" per config; any other existing content is refused.

    The sha256 of each config is part of its step identity, so a config edited by hand
    (or written by another afdb version) would make every later resume fail.
    """
    states = {}
    for stage, (path, document) in configs.items():
        if not path.exists():
            states[stage] = "new"
        elif path.read_text(encoding="utf-8") == _render(document):
            states[stage] = "unchanged"
        else:
            raise ConfigurationError(
                f"{path} differs from the config afdb batch pae writes for this batch; run "
                f"afdb step4 prepare-pae/download-pae/parse-pae --config by hand to keep it, "
                f"or remove it (and the step-4 state it produced) to regenerate it"
            )
    return states


def _write_configs(configs: Configs, states: Mapping[str, str]) -> str:
    for stage, (path, document) in configs.items():
        if states[stage] == "new":
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(_render(document), encoding="utf-8")
    written = sum(state == "new" for state in states.values())
    return f"{written} written, {len(states) - written} unchanged"


# Stages: each resumes from its own state and returns (summary line, counts).
def _prepare(configs: Configs) -> tuple[str, dict[str, Any]]:
    from .prepare import run

    report = run(configs["prepare"][0])
    eligibility = report["step4_eligibility"]
    counts = {
        "input_models": eligibility["input_model_count"],
        "eligible_models": eligibility["eligible_model_count"],
        "excluded_models": eligibility["excluded_model_count"],
        "exclusion_counts_by_reason": eligibility["exclusion_counts_by_reason"],
    }
    excluded = f", excluded {counts['exclusion_counts_by_reason']}" if counts["excluded_models"] else ""
    action = {"CREATED": "created", "NOOP": "unchanged", "OVERWRITTEN": "overwritten"}[report["action"]]
    return (
        f"{counts['eligible_models']}/{counts['input_models']} models eligible{excluded} ({action})",
        counts,
    )


def _download(configs: Configs) -> tuple[str, dict[str, Any]]:
    from .download import run

    summary = run(configs["download"][0], resume=True, approved=True)
    metrics = summary["metrics"]
    counts = {
        "download_status": summary["status"],
        "pae_validated": summary["validated"],
        "pae_permanent_failures": summary["permanent_failures"],
    }
    return (
        f"{summary['validated']} validated ({metrics['successes']} downloaded now, "
        f"{metrics['skipped_resume']} already done), "
        f"{summary['permanent_failures']} permanent failures",
        counts,
    )


def _parse(configs: Configs) -> tuple[str, dict[str, Any]]:
    from .parse import run

    report = run(configs["parse"][0], resume=True, approved=True)
    counts = {
        "parse_status": report["status"],
        "pae_output_written": report["output_written"],
        "pae_input_unavailable": report["input_unavailable"],
        "pae_parse_failed": report["parse_failed"],
        "pae_universe": report["pae_universe"],
    }
    return (
        f"{report['output_written']} models with PAE metrics, {report['input_unavailable']} unavailable, "
        f"{report['parse_failed']} failed",
        counts,
    )


STAGES: tuple[tuple[str, Callable[[Configs], tuple[str, dict[str, Any]]]], ...] = (
    ("prepare", _prepare),
    ("download", _download),
    ("parse", _parse),
)


def _record(
    batch_root: Path, manifest: Mapping[str, Any], configs: Configs, counts: Mapping[str, Any]
) -> dict[str, Any]:
    counts = dict(counts)
    document = {
        "schema_version": PAE_MANIFEST_SCHEMA,
        "batch_id": manifest["batch_id"],
        "status": "COMPLETE",
        "afdb_version": __version__,
        "completed_at_utc": utc_now(),
        "universe": manifest["universe"],
        # Universe fingerprint of the models with a PAE (the eligible ones), as parse-pae read it.
        "pae_universe": counts.pop("pae_universe"),
        "counts": counts,
        "configs": {stage: path.relative_to(batch_root).as_posix() for stage, (path, _) in configs.items()},
        "reports": {"prepare": PREPARE_REPORT, "download": DOWNLOAD_SUMMARY, "parse": PARSE_REPORT},
        "pae_storage_root": PAE_STORAGE,
        "outputs": dict(OUTPUTS),
        "hashes": {
            name: sha256_file(batch_root / path)
            for name, path in OUTPUTS.items()
            if name.endswith("_parquet")
        },
    }
    atomic_write_json(batch_root / PAE_MANIFEST, document)
    return document


def _output_lines(document: Mapping[str, Any]) -> list[str]:
    parquets = [path for name, path in document["outputs"].items() if name.endswith("_parquet")]
    return [
        f"  outputs   {parquets[0]}",
        *(f"            {path}" for path in parquets[1:]),
        f"  manifest  {PAE_MANIFEST}",
    ]


# Dry run: what a real run would write, download and parse, without writing or network.
def _validated_downloads(batch_root: Path) -> int:
    path = batch_root / DOWNLOAD_STATE
    if not path.is_file():
        return 0
    # A file URI built by pathlib, so that '?', '#' or '%' in the path stay part of it.
    connection = sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True)
    try:
        return int(
            connection.execute("SELECT count(*) FROM downloads WHERE state=?", (VALIDATED,)).fetchone()[0]
        )
    finally:
        connection.close()


def _plan(batch_root: Path, configs: Configs, states: Mapping[str, str], approved: bool) -> list[str]:
    from .prepare import INPUT_COLUMNS, evaluate_eligibility, settings

    document = configs["prepare"][1]
    statuses, maximum, _ = settings(document)
    frame = pq.read_table(batch_root / document["input_step3c"], columns=list(INPUT_COLUMNS)).to_pandas()
    eligibility, _, _ = evaluate_eligibility(frame, allowed_parse_statuses=statuses, max_model_length=maximum)
    eligible = int(eligibility.pre_pae_eligible.sum())
    excluded = {
        str(reason): int(count)
        for reason, count in eligibility.loc[~eligibility.pre_pae_eligible, "exclusion_reason"]
        .value_counts()
        .items()
    }
    validated = min(_validated_downloads(batch_root), eligible)
    files = ", ".join(
        f"{path.relative_to(batch_root).as_posix()} ({states[stage]})" for stage, (path, _) in configs.items()
    )
    return [
        f"  configs   {files}",
        f"  prepare   {eligible}/{len(eligibility)} models eligible"
        + (f", excluded {excluded}" if excluded else ""),
        f"  download  {eligible - validated} PAE files to download, {validated} already validated "
        f"(concurrency {configs['download'][1]['fixed_concurrency']})",
        f"  parse     {eligible} models, {configs['parse'][1]['fixed_workers']} workers",
        "  approval  " + ("--yes given" if approved else "missing: the real run needs --yes"),
    ]


def run_batch_pae(batch_root: Path, *, dry_run: bool = False, approved: bool = False) -> int:
    """Run (or plan, with dry_run) the PAE step 4 of a COMPLETE batch; returns the exit code."""
    batch_root = batch_root.expanduser().resolve()
    label = f"batch {batch_root.name} PAE"
    try:
        manifest_path = batch_root / "batch_manifest.json"
        if not manifest_path.is_file():
            raise ConfigurationError(f"no batch_manifest.json in {batch_root}")
        manifest = _read_batch_manifest(manifest_path)
        label = f"batch {manifest['batch_id']} PAE"
        if manifest["status"] != "COMPLETE":
            raise PreflightBlocked(
                f"the batch is {manifest['status']}, not COMPLETE: run afdb batch run first"
            )
        recorded = batch_root / PAE_MANIFEST
        if recorded.is_file() and not dry_run:
            document = json.loads(recorded.read_text(encoding="utf-8"))
            if document.get("status") == "COMPLETE":
                counts = document["counts"]
                print(
                    "\n".join(
                        [
                            f"{label}: already COMPLETE",
                            f"  counts    {counts['eligible_models']} eligible, "
                            f"{counts['pae_validated']} downloaded, "
                            f"{counts['pae_output_written']} with PAE metrics",
                            *_output_lines(document),
                        ]
                    )
                )
                return 0
        require_pae_extra()
        configs = step4_configs(batch_root, manifest)
        states = config_states(configs)
        if dry_run:
            print(
                "\n".join(
                    [
                        f"{label}: dry run, nothing written and no network",
                        *_plan(batch_root, configs, states, approved),
                    ]
                )
            )
            return 0
        if not approved:
            raise ConfigurationError(
                "afdb batch pae downloads the PAE of every eligible model from AlphaFold DB: "
                "check the plan with --dry-run, then pass --yes to approve"
            )
    except AfdbError as exc:
        print(f"{label}: {exc.status} (exit {exc.exit_code})\n  {exc}")
        return exc.exit_code
    lines, code, counts = [f"  configs   PASS  {_write_configs(configs, states)}"], 0, {}
    for name, stage in STAGES:
        try:
            summary, stage_counts = stage(configs)
        except Exception as exc:
            if not isinstance(exc, AfdbError):
                traceback.print_exc()
            code = exc.exit_code if isinstance(exc, AfdbError) else 5
            lines.append(f"  {name:<9} FAIL  {type(exc).__name__}: {exc}")
            break
        counts.update(stage_counts)
        lines.append(f"  {name:<9} PASS  {summary}")
    if not code:
        lines.extend(_output_lines(_record(batch_root, manifest, configs, counts)))
    print("\n".join([f"{label}: {f'FAIL (exit {code})' if code else 'COMPLETE'}", *lines]))
    return code
