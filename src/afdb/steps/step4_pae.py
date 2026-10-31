"""`afdb step4 prepare-pae|download-pae|parse-pae --config X`: the PAE steps one by one (afdb.pae).

--dry-run only checks the config and its inputs. The download and the parse need
PAE_FULL_DOWNLOAD_APPROVED=YES and PAE_FULL_PARSE_APPROVED=YES (afdb batch pae --yes approves its
own run instead).
"""

from __future__ import annotations

import os
from pathlib import Path

from ..cli import CommandResult, read_and_preflight
from ..pae import APPROVAL


def _approved(step: str) -> bool:
    return os.environ.get(APPROVAL[step]) == "YES"


def prepare(config: str | Path, *, dry_run: bool = False, overwrite: bool = False) -> CommandResult:
    _, result = read_and_preflight(
        config,
        "step4_prepare",
        ["input_step3c"],
        ["output_eligibility", "output_manifest", "report_json"],
        dry_run,
        "step4 prepare-pae",
        overwrite=overwrite,
    )
    if dry_run:
        return result
    from ..pae.prepare import run

    report = run(result.config, overwrite=overwrite)
    result.status, result.report = report["status"], result.outputs[-1]
    result.counts = {"action": report["action"], **report["step4_eligibility"]}
    return result


def download(
    config: str | Path, *, dry_run: bool = False, resume: bool = False, retry_failed: bool = False
) -> CommandResult:
    _, result = read_and_preflight(
        config,
        "step4_download",
        ["input_manifest"],
        ["output_results_parquet", "output_summary_json"],
        dry_run,
        "step4 download-pae",
        resume=resume,
    )
    if dry_run:
        return result
    from ..pae.download import run

    summary = run(result.config, resume=resume, retry_failed=retry_failed, approved=_approved("download"))
    result.status, result.report = summary["status"].replace(" ", "_"), result.outputs[-1]
    result.counts = {key: summary[key] for key in ("models", "validated", "permanent_failures")}
    return result


def parse(
    config: str | Path, *, dry_run: bool = False, resume: bool = False, retry_failed: bool = False
) -> CommandResult:
    _, result = read_and_preflight(
        config,
        "step4_parse",
        ["input_manifest", "download_summary", "download_results", "cif_metadata", "storage_root"],
        ["output_metadata_parquet", "output_join_parquet", "run_report"],
        dry_run,
        "step4 parse-pae",
        resume=resume,
    )
    if dry_run:
        return result
    from ..pae.parse import run

    report = run(result.config, resume=resume, retry_failed=retry_failed, approved=_approved("parse"))
    result.status, result.report = report["status"].replace(" ", "_"), result.outputs[-1]
    result.counts = {key: report[key] for key in ("output_written", "input_unavailable", "parse_failed")}
    return result
