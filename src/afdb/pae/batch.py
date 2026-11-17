"""`afdb batch pae`: the optional PAE step 4 of one COMPLETE production batch.

The batch's step-3 metadata, whose universe must be the batch's, gives the eligible models
(afdb.pae.eligibility). Under one lock, their PAE files are downloaded and validated, resuming from
the download state (afdb.pae.download), and every stored file is parsed into one table, written
at the end (afdb.pae.metrics). pae_manifest.json, next to batch_manifest.json, records the
outputs, their sha256, the parameters and the counts; a COMPLETE one makes the command a no-op.
The core batch files are only read.
"""

from __future__ import annotations

import json
import traceback
from collections import Counter
from collections.abc import Mapping
from contextlib import closing
from pathlib import Path
from typing import Any

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from .. import __version__
from ..batch import _cif_only_config, _read_batch_manifest
from ..clusters import utc_now
from ..config import (
    AfdbError,
    ConfigurationError,
    IntegrityError,
    PreflightBlocked,
    RuntimeFailure,
    atomic_write_json,
    sha256_file,
)
from ..download import RATE_LIMIT_DEFAULTS
from ..export import DOWNLOAD_STATE as CIF_DOWNLOAD_STATE
from ..state import ProcessLock, coordinates_versions, read_only
from ..universe import read_universe, universe_fingerprint
from . import (
    DOWNLOAD_STATE,
    LOCK,
    MAX_MODEL_LENGTH,
    METADATA_CSV,
    METADATA_PARQUET,
    PAE_MANIFEST,
    PIPELINE_VERSION,
    STORAGE,
    pae_path,
)
from .download import CONCURRENCY, MAX_PAE_TOLERANCE, VALIDATED, download
from .eligibility import STEP3_COLUMNS, evaluate
from .metrics import parse, write_outputs

PAE_MANIFEST_SCHEMA = "afdb.production-batch.pae-manifest.v3"
OUTPUTS = {"pae_metadata_parquet": METADATA_PARQUET, "pae_metadata_csv": METADATA_CSV}


def _inputs(batch_root: Path, manifest: Mapping[str, Any]) -> tuple[dict[str, Any], pd.DataFrame]:
    """The batch universe and the eligibility of every model of the step-3 metadata; the PAE of
    each one is that of the version of its coordinates."""
    path = _cif_only_config(batch_root, manifest)["model_metadata"]
    try:
        universe = read_universe(path)
    except RuntimeError as exc:
        raise IntegrityError(f"{path}: {exc}") from exc
    if universe != manifest["universe"]:
        raise IntegrityError(f"{path} does not hold the models of the batch (another universe fingerprint)")
    missing = sorted(set(STEP3_COLUMNS) - set(pq.read_schema(path).names))
    if missing:
        raise IntegrityError(f"{path} lacks the columns {missing}")
    frame = pq.read_table(path, columns=list(STEP3_COLUMNS)).to_pandas()
    versions = coordinates_versions(batch_root / CIF_DOWNLOAD_STATE)
    frame["coordinates_version"] = frame.model_id.map(versions).fillna(frame.model_version.astype(str))
    imported = [
        model_id
        for model_id, version, own in frame[["model_id", "coordinates_version", "model_version"]].itertuples(
            index=False
        )
        if version != str(own) and pae_path(batch_root / STORAGE, model_id, version).is_file()
    ]
    return universe, evaluate(frame, imported=imported)


def _excluded(eligibility: pd.DataFrame) -> dict[str, int]:
    return dict(sorted(eligibility.exclusion_reason.dropna().value_counts().items()))


def _eligible_line(eligibility: pd.DataFrame) -> str:
    excluded = _excluded(eligibility)
    eligible = len(eligibility) - sum(excluded.values())
    return f"{eligible}/{len(eligibility)} models eligible" + (f", excluded {excluded}" if excluded else "")


def _output_lines() -> list[str]:
    return [
        f"  outputs   {METADATA_PARQUET}",
        f"            {METADATA_CSV}",
        f"  manifest  {PAE_MANIFEST}",
    ]


def _plan(batch_root: Path, eligibility: pd.DataFrame, approved: bool) -> list[str]:
    """What a real run would download and parse, read without writing anything."""
    ok = eligibility[eligibility.exclusion_reason.isna()]
    eligible, imported = set(ok.model_id), set(ok.model_id[ok.pae_version.ne(ok.model_version)])
    validated, path = set(), batch_root / DOWNLOAD_STATE
    if path.is_file():
        with closing(read_only(path)) as state:
            query = state.execute("SELECT model_id FROM downloads WHERE state=?", (VALIDATED,))
            validated = eligible & {model_id for (model_id,) in query}
    return [
        f"  eligible  {_eligible_line(eligibility)}",
        f"  download  {len(eligible - validated - imported)} PAE files to download, {len(validated)} already "
        f"validated, {len(imported - validated)} imported with their coordinates (concurrency {CONCURRENCY})",
        f"  parse     {len(eligible)} models",
        "  approval  " + ("--yes given" if approved else "missing: the real run needs --yes"),
    ]


def _record(
    batch_root: Path,
    manifest: Mapping[str, Any],
    eligibility: pd.DataFrame,
    downloaded: Mapping[str, Any],
    table: pa.Table,
) -> None:
    ok = [
        model_id
        for model_id, status in zip(
            table["model_id"].to_pylist(), table["pae_status"].to_pylist(), strict=True
        )
        if status == "OK"
    ]
    excluded = _excluded(eligibility)
    document = {
        "schema_version": PAE_MANIFEST_SCHEMA,
        "batch_id": manifest["batch_id"],
        "status": "COMPLETE",
        "afdb_version": __version__,
        "pipeline_version": PIPELINE_VERSION,
        "completed_at_utc": utc_now(),
        "universe": manifest["universe"],
        # Universe fingerprint of the models with PAE metrics.
        "pae_universe": universe_fingerprint(ok) if ok else None,
        "parameters": {
            "max_model_length": MAX_MODEL_LENGTH,
            "max_pae_tolerance": MAX_PAE_TOLERANCE,
            "download_concurrency": CONCURRENCY,
            "rate_limit": dict(RATE_LIMIT_DEFAULTS),
        },
        "counts": {
            "input_models": len(eligibility),
            "eligible_models": len(eligibility) - sum(excluded.values()),
            "excluded_models": sum(excluded.values()),
            "exclusion_counts_by_reason": excluded,
            "pae_models": len(ok),
            # The PAE of each model is that of the version of its coordinates (v4: imported).
            "pae_models_by_version": dict(
                sorted(Counter(eligibility.set_index("model_id").pae_version[ok]).items())
            ),
            "download_failed": downloaded["failed"],
            "download_failure_counts_by_reason": downloaded["failure_counts_by_reason"],
        },
        "pae_storage_root": STORAGE,
        "download_state": DOWNLOAD_STATE,
        "outputs": dict(OUTPUTS),
        "hashes": {name: sha256_file(batch_root / path) for name, path in OUTPUTS.items()},
    }
    atomic_write_json(batch_root / PAE_MANIFEST, document)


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
        if not dry_run and recorded.is_file():
            document = json.loads(recorded.read_text(encoding="utf-8"))
            if document.get("status") == "COMPLETE":
                counts = document["counts"]
                print(
                    "\n".join(
                        [
                            f"{label}: already COMPLETE",
                            f"  counts    {counts['eligible_models']} eligible, {counts['pae_models']} with "
                            f"PAE metrics, {counts['download_failed']} download failures",
                            *_output_lines(),
                        ]
                    )
                )
                return 0
        universe, eligibility = _inputs(batch_root, manifest)
        if dry_run:
            print(
                "\n".join(
                    [
                        f"{label}: dry run, nothing written and no network",
                        *_plan(batch_root, eligibility, approved),
                    ]
                )
            )
            return 0
        eligible = eligibility[eligibility.exclusion_reason.isna()]
        if eligible.empty:
            raise RuntimeFailure(f"no PAE-eligible model: {_excluded(eligibility)}")
        if not approved:
            raise ConfigurationError(
                "afdb batch pae downloads the PAE of every eligible model from AlphaFold DB: "
                "check the plan with --dry-run, then pass --yes to approve"
            )
    except AfdbError as exc:
        print(f"{label}: {exc.status} (exit {exc.exit_code})\n  {exc}")
        return exc.exit_code
    lines, code, stage = [f"  eligible  {_eligible_line(eligibility)}"], 0, "lock"
    try:
        with ProcessLock(batch_root / LOCK, "afdb batch pae"):
            stage = "download"
            downloaded = download(batch_root, eligible, universe)
            done, failed = downloaded, downloaded["failure_counts_by_reason"]
            lines.append(
                f"  download  PASS  {done['validated']} validated ({done['downloaded_now']} downloaded now, "
                f"{done['already_done']} already done), {done['failed']} failed"
                + (f" {failed}" if failed else "")
            )
            stage = "parse"
            table = parse(batch_root, eligibility, downloaded["rows"])
            write_outputs(batch_root, table, universe)
            lines.append(f"  parse     PASS  {downloaded['validated']} models with PAE metrics")
            _record(batch_root, manifest, eligibility, downloaded, table)
    except Exception as exc:
        if not isinstance(exc, AfdbError):
            traceback.print_exc()
        code = exc.exit_code if isinstance(exc, AfdbError) else RuntimeFailure.exit_code
        lines.append(f"  {stage:<9} FAIL  {type(exc).__name__}: {exc}")
    if not code:
        lines.extend(_output_lines())
    print("\n".join([f"{label}: {f'FAIL (exit {code})' if code else 'COMPLETE'}", *lines]))
    return code
