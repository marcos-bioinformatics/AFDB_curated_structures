from __future__ import annotations

import contextlib
import heapq
import json
import os
import re
import shutil
import sys
import traceback
from collections.abc import Iterator, Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.dataset as ds
import pyarrow.parquet as pq
import yaml

from . import USER_AGENT
from .config import (
    ConfigurationError,
    IntegrityError,
    PreflightBlocked,
    RuntimeFailure,
    StrictSafeLoader,
    config_path,
    exit_code,
    load_yaml_strict,
    nested,
    resolve_project_path,
    sha256_file,
    write_json,
)
from .export import (
    EXPORT_CONTRACT_SCHEMA_VERSION,
    EXPORT_POLICY,
    PROVENANCE_FILE,
    TRAINING_ORDER,
    compact_training_backbones,
    export_cif_only,
)
from .state import run_lock
from .universe import (
    CAP_DEFINITION,
    CAP_KEY,
    MODEL_RECORD_FIELDS,
    UNIVERSE_KEY,
    assert_same_universe,
    read_universe,
    stored_universe,
    universe_fingerprint,
    write_parquet_with_universe,
)

BATCH_MANIFEST_SCHEMA = "afdb.production-batch.manifest.v1"
WORKSPACE_SCHEMA = "afdb.workspace.v1"
CIF_ONLY_CONFIG_SCHEMA = "afdb.cif-only.production-config.v1"
# v2: the models of the dataset are selected by min_model_plddt (selected_models).
DATASET_SCHEMA_VERSION = "afdb.production-dataset.manifest.v2"
# afdb batch finalize selects the active models with a mean pLDDT (cif_plddt_mean) of at least
# min_model_plddt; another threshold only needs another finalize. The selection has one row per
# model and says where to read it: its training shard (relative to the dataset manifest) and row.
DEFAULT_MIN_MODEL_PLDDT = 70.0
SELECTION_COLUMNS = [
    "model_id",
    "coordinates_version",
    "rep_id",
    "cif_plddt_mean",
    "batch_id",
    "shard",
    "shard_row",
]
_BATCH_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
# Status of a COMPLETE batch reopened by `afdb batch run --retry-failed` until it completes again.
RETRYING = "RETRYING"
# Outputs of the optional PAE step 4, built on the core outputs that a retry would change.
STEP4_PATHS = ("pae_manifest.json", "state/step4b")


def _write_yaml(path: Path, document: Any) -> None:
    path.write_text(yaml.safe_dump(document, sort_keys=False), encoding="utf-8")


def _relative(path: Path, base: Path) -> str:
    """path relative to the directory base (with '..' when it lies outside), POSIX style."""
    return Path(os.path.relpath(Path(path).resolve(), Path(base).resolve())).as_posix()


def _read_batch_manifest(path: Path) -> dict[str, Any]:
    document = json.loads(path.read_text(encoding="utf-8"))
    if document.get("schema_version") != BATCH_MANIFEST_SCHEMA:
        raise RuntimeError(f"invalid batch manifest schema: {path}")
    return document


def _replace_manifest(path: Path, manifest: Mapping[str, Any]) -> None:
    temporary = path.with_name(f".{path.name}.tmp")
    write_json(temporary, manifest)
    temporary.replace(path)


# Prepare: exact global_rank slice -> marked workspace with Step 3 inputs and configs.
# The configs hold only keys the code reads.
def _download_config() -> dict[str, Any]:
    from .download import RATE_LIMIT_DEFAULTS

    return {
        "project_root": "..",
        "fixed_concurrency": 2,
        "continue_on_permanent_failure": True,
        "inputs": {
            "model_level": "input/step2_member_models.parquet",
            "member_level": "input/step2_members.parquet",
            "step2_manifest": "input/step2_manifest.json",
        },
        "full_manifest": "data/parquet/step3_download_manifest.parquet",
        "full_ids_tsv": "data/exports/step3b_full_download_ids.tsv",
        "full_state": "state/step3b/full_download_state.sqlite",
        "direct_download": {
            "connect_timeout_seconds": 15,
            "read_timeout_seconds": 180,
            "total_timeout_seconds": 240,
            "max_attempts": 5,
            "backoff_base_seconds": 1,
            "backoff_max_seconds": 32,
            "user_agent": USER_AGENT,
            "minimum_response_bytes": 500,
        },
        "api_fallback": {
            "enabled": True,
            "base_url": "https://alphafold.ebi.ac.uk/api/prediction",
            "requests_per_second": 1,
        },
        "rate_limit": dict(RATE_LIMIT_DEFAULTS),
        # shard_characters must be 2 (afdb.download.SHARD_CHARACTERS): the parse reads that layout.
        "storage": {"root": "data/raw/afdb_cif/cif_raw", "shard_characters": 2},
        # Free disk needed: max(minimum_free_disk_gb, pending models x disk_bytes_per_model x
        # disk_safety_factor); the defaults of afdb.download.disk_requirement.
        "resources": {"disk_bytes_per_model": 300_000, "disk_safety_factor": 2, "minimum_free_disk_gb": 1},
        "output": {"parquet_compression": "zstd"},
    }


def _parse_config() -> dict[str, Any]:
    return {
        "project_root": "..",
        "inputs": {
            "model_level": "input/step2_member_models.parquet",
            "full_download_manifest": "data/parquet/step3_download_manifest.parquet",
            "full_download_state": "state/step3b/full_download_state.sqlite",
            "cif_raw_root": "data/raw/afdb_cif/cif_raw",
        },
        "parallel": {
            "start_method": "spawn",
            "default_max_workers_laptop": 8,
            "models_per_output_shard": 200,
            "max_tasks_per_child": 1000,
        },
        # Consecutive CA-CA and C-N distances outside [min, max] (Angstrom) are intrachain breaks
        # (INTRACHAIN_BREAKS); the CA contacts are counted within the cutoff and from the separation.
        # The separation sets only the total (ca_contacts_8A); the short, medium and long range
        # columns use the CASP ranges 6-11, 12-23 and >= 24, with CA atoms (CASP uses CB).
        "qc": {
            "ca_ca_min_warning": 2.5,
            "ca_ca_max_warning": 4.5,
            "c_n_min_warning": 1.0,
            "c_n_max_warning": 1.8,
            "ca_contact_cutoff_angstrom": 8.0,
            "ca_contact_min_sequence_separation": 3,
        },
        "output": {"parquet_compression": "zstd", "coordinate_dtype": "float32"},
        # Secondary structure metadata (afdb.dssp): mkdssp >= 4 on PATH, per-model timeout.
        "dssp": {"enabled": True, "executable": "mkdssp", "timeout_seconds": 120},
    }


def check_cap_order(universe_path: Path) -> None:
    """A universe that left models out by the cap (a cluster with fewer models than its
    cluster_universe_size) must record that it was capped in the order of this version,
    CAP_DEFINITION: the order of an earlier version may differ (up to commit a0a7202, each
    cluster's first models by global rank, a biased sample)."""
    schema = pq.read_schema(universe_path)
    if (schema.metadata or {}).get(CAP_KEY) == CAP_DEFINITION.encode() or (
        "cluster_universe_size" not in schema.names
    ):
        return
    table = pq.read_table(universe_path, columns=["rep_id", "cluster_universe_size"])
    clusters = table.group_by("rep_id").aggregate([("cluster_universe_size", "max"), ("rep_id", "count")])
    if pc.any(pc.less(clusters["rep_id_count"], clusters["cluster_universe_size_max"])).as_py():
        raise PreflightBlocked(
            f"{universe_path} was capped by an older version, which did not record its cap order (up to "
            "commit a0a7202, each cluster's first models by global rank, a biased sample): build it "
            "again with afdb universe --max-members-per-cluster"
        )


def prepare_batch(
    universe_path: Path,
    batch_id: str,
    rank_start: int,
    count: int,
    workspace_root: Path,
) -> dict[str, Any]:
    universe_path = universe_path.expanduser().resolve()
    workspace_root = workspace_root.expanduser().resolve()
    if not universe_path.is_file():
        raise FileNotFoundError(universe_path)
    if not _BATCH_ID.fullmatch(batch_id):
        raise ValueError("batch_id contains unsafe characters")
    if type(rank_start) is not int or rank_start <= 0:
        raise ValueError("rank_start must be a positive integer")
    if type(count) is not int or count <= 0:
        raise ValueError("count must be a positive integer")
    rank_end = rank_start + count - 1
    batch_root = workspace_root / batch_id
    if batch_root.exists():
        raise FileExistsError(batch_root)
    check_cap_order(universe_path)
    # `afdb universe` stores the fingerprint of the whole universe; older files carry none.
    production_universe = stored_universe(universe_path)
    if production_universe is None:
        print(
            f"warning: {universe_path} has no {UNIVERSE_KEY.decode()} fingerprint, not verified",
            file=sys.stderr,
        )
    table = ds.dataset(universe_path, format="parquet").to_table(
        filter=(ds.field("global_rank") >= rank_start) & (ds.field("global_rank") <= rank_end)
    )
    frame = table.to_pandas().sort_values("global_rank").reset_index(drop=True)
    if len(frame) != count:
        raise RuntimeError(f"batch slice cardinality mismatch: observed={len(frame)} expected={count}")
    expected_ranks = list(range(rank_start, rank_end + 1))
    if frame.global_rank.astype(int).tolist() != expected_ranks:
        raise RuntimeError("batch ranks are not exact and contiguous")
    if frame.model_id.astype(str).duplicated(keep=False).any():
        raise RuntimeError("duplicate model_id in batch slice")
    canonical = frame.loc[:, list(MODEL_RECORD_FIELDS)].copy()
    for column in ("model_id", "accession", "model_version"):
        canonical[column] = canonical[column].astype(str)
    for column in ("model_start", "model_end", "model_length"):
        canonical[column] = canonical[column].astype("int64")
    universe = universe_fingerprint(canonical.model_id)
    input_dir = batch_root / "input"
    config_dir = batch_root / "config"
    input_dir.mkdir(parents=True)
    config_dir.mkdir()
    write_json(batch_root / ".afdb-workspace.json", {"schema_version": WORKSPACE_SCHEMA})
    selection_path = batch_root / "batch_selection.parquet"
    pq.write_table(pa.Table.from_pandas(frame, preserve_index=False), selection_path, compression="zstd")
    frame.to_csv(
        batch_root / "batch_selection.csv.gz",
        index=False,
        na_rep="",
        compression={"method": "gzip", "compresslevel": 6, "mtime": 0},
    )
    model_path = input_dir / "step2_member_models.parquet"
    write_parquet_with_universe(canonical, model_path, universe)
    members = frame.copy()
    members["accession_join_status"] = "MATCHED"
    member_path = input_dir / "step2_members.parquet"
    pq.write_table(pa.Table.from_pandas(members, preserve_index=False), member_path, compression="zstd")
    step2_manifest = {
        "step": "step2",
        "scope": batch_id,
        "created_at_utc": datetime.now(UTC).isoformat(),
        "universe": universe,
    }
    step2_manifest_path = input_dir / "step2_manifest.json"
    write_json(step2_manifest_path, step2_manifest)
    _write_yaml(config_dir / "step3_download.yaml", _download_config())
    _write_yaml(config_dir / "step3_parse.yaml", _parse_config())
    _write_yaml(
        config_dir / "cif_only_export.yaml",
        {
            "schema_version": CIF_ONLY_CONFIG_SCHEMA,
            "training_policy": EXPORT_POLICY,
            "training_models_per_backbone_shard": 5_000,
            "selection": "batch_selection.parquet",
            "model_metadata": "data/parquet/step3c_model_metadata.parquet",
            "canonical_backbone_dir": "data/parquet/step3c/backbone_shards",
            "output_dir": "final",
        },
    )
    manifest = {
        "schema_version": BATCH_MANIFEST_SCHEMA,
        "batch_id": batch_id,
        "global_rank_start": rank_start,
        "global_rank_end": rank_end,
        "requested_count": count,
        "universe": universe,
        "status": "PREPARED",
        "active_universe": None,
        "excluded_count": None,
        "active_model_count": None,
        "download_summary": None,
        "parse_summary": None,
        "training_backbone_manifest_path": None,
        "metadata_parquet_path": None,
        "compact_csv_path": None,
        "exclusions_path": None,
        # Relative to the batch root, so that the manifest holds no path of the machine.
        "production_universe_path": _relative(universe_path, batch_root),
        "production_universe_path_is_provenance_only": True,
        # The universe the slice was cut from (its afdb.universe fingerprint, None for a legacy
        # file without one, and the Parquet sha256): afdb batch finalize matches them with the
        # universe manifest.
        "production_universe": production_universe,
        "production_universe_sha256": sha256_file(universe_path),
        "paths": {
            "selection": "batch_selection.parquet",
            "step3_model_input": "input/step2_member_models.parquet",
            "step3_member_input": "input/step2_members.parquet",
            "step2_manifest": "input/step2_manifest.json",
            "download_config": "config/step3_download.yaml",
            "parse_config": "config/step3_parse.yaml",
            "cif_only_config": "config/cif_only_export.yaml",
        },
        "hashes": {
            "selection": sha256_file(selection_path),
            "step3_model_input": sha256_file(model_path),
            "step3_member_input": sha256_file(member_path),
            "step2_manifest": sha256_file(step2_manifest_path),
        },
    }
    write_json(batch_root / "batch_manifest.json", manifest)
    return manifest


def next_rank_start(workspace_root: Path, batch_id: str, count: int) -> int:
    """First global_rank after the COMPLETE batches; the new slice may overlap no batch."""
    batches = [
        _read_batch_manifest(path)
        for path in sorted(workspace_root.expanduser().resolve().glob("*/batch_manifest.json"))
    ]
    start = (
        max((int(item["global_rank_end"]) for item in batches if item["status"] == "COMPLETE"), default=0) + 1
    )
    intervals = sorted(
        [(int(item["global_rank_start"]), int(item["global_rank_end"]), item["batch_id"]) for item in batches]
        + [(start, start + count - 1, batch_id)]
    )
    for previous, current in zip(intervals, intervals[1:], strict=False):
        if current[0] <= previous[1]:
            raise RuntimeError(f"overlapping global_rank intervals: {previous[2]} and {current[2]}")
    return start


# Complete: validate the final artifacts and mark the manifest COMPLETE.
def download_failure_classes(exclusions_path: Path | None) -> dict[str, dict[str, Any]]:
    """{definitive|transient: {"count": n, "reasons": {reason: n}}} of the download exclusions
    (exclusion_stage download) of the exclusions Parquet, classified by afdb.download
    failure_reason and failure_class; both classes empty for None (a batch without failures)."""
    from .download import FAILURE_CLASSES, failure_class, failure_reason

    classes: dict[str, dict[str, Any]] = {name: {"count": 0, "reasons": {}} for name in FAILURE_CLASSES}
    if exclusions_path is None:
        return classes
    columns = ["exclusion_stage", "download_error_type", "download_error_message"]
    table = pq.read_table(exclusions_path, columns=columns)
    for stage, error_type, message in zip(*(table.column(name).to_pylist() for name in columns), strict=True):
        if stage != "download":
            continue
        reason = failure_reason(error_type, message)
        entry = classes[failure_class(reason)]
        entry["count"] += 1
        entry["reasons"][reason] = entry["reasons"].get(reason, 0) + 1
    for entry in classes.values():
        entry["reasons"] = dict(sorted(entry["reasons"].items()))
    return classes


def _reasons(entry: Mapping[str, Any]) -> str:
    return ", ".join(f"{reason}: {count}" for reason, count in entry["reasons"].items()) or "none"


def coordinates_versions(metadata_path: Path) -> dict[str, int]:
    """Active models by the AlphaFold DB version of their coordinates (coordinates_version; the
    model_version of a batch exported before the column, when every file was downloaded)."""
    names = pq.read_schema(metadata_path).names
    column = "coordinates_version" if "coordinates_version" in names else "model_version"
    values = pq.read_table(metadata_path, columns=[column]).column(0).to_pylist()
    return {version: values.count(version) for version in sorted(set(values))}


def unaccepted_transient_failures(manifest: Mapping[str, Any]) -> int:
    """Transient download failures of a COMPLETE batch manifest that were not accepted."""
    failures = manifest["permanent_failures"]
    return 0 if failures["transient_accepted"] else int(failures["download_classes"]["transient"]["count"])


def complete_batch(batch_root: Path, *, accept_transient_failures: bool = False) -> dict[str, Any]:
    """Validate the final artifacts and mark the batch COMPLETE.

    permanent_failures records the download failures by class and reason
    (download_failure_classes) and whether the transient ones were accepted
    (accept_transient_failures). With transient failures that are not accepted, the batch is not
    marked COMPLETE (afdb batch complete and the complete stage of afdb batch run alike): the
    counts are recorded and PreflightBlocked is raised.
    """
    batch_root = batch_root.expanduser().resolve()
    manifest_path = batch_root / "batch_manifest.json"
    final = batch_root / "final"
    contract_path = final / "cif_only_export_contract.json"
    training_path = final / "training_backbone_manifest.json"
    manifest = _read_batch_manifest(manifest_path)
    contract = json.loads(contract_path.read_text(encoding="utf-8"))
    training = json.loads(training_path.read_text(encoding="utf-8"))
    # The export must come from this batch's universe; requested = active + excluded.
    universe = manifest["universe"]
    active = contract["active_universe"]
    assert_same_universe(universe, contract["parent_universe"], "prepared/exported batch universe")
    assert_same_universe(active, training["active_universe"], "training backbone active universe")
    requested = int(manifest["requested_count"])
    excluded = int(contract["excluded_model_count"])
    if requested != universe["model_count"] or requested != active["model_count"] + excluded:
        raise RuntimeError("batch requested/active/excluded reconciliation failed")
    artifacts = {
        "metadata_parquet": final / "afdb_cif_only_model_metadata_full.parquet",
        "compact_csv": final / "afdb_cif_only_model_metadata_compact.csv.gz",
        "exclusions": final / "cif_only_exclusions.parquet",
        "training_backbone_manifest": training_path,
        # Run provenance (parse times, CIF paths): differs between two runs of the same batch.
        "provenance": final / PROVENANCE_FILE,
    }
    for path in artifacts.values():
        if not path.is_file():
            raise FileNotFoundError(path)
    if sum(int(shard["row_count"]) for shard in training["shards"]) != active["model_count"]:
        raise RuntimeError("training shard rows do not reconcile with the active universe")
    # The models that `afdb batch run --retry-failed` attempts again (they are exclusions now).
    download_failures = int(contract["download_failure_count"])
    parse_failures = int(contract["parse_failure_count"])
    classes = download_failure_classes(artifacts["exclusions"] if download_failures else None)
    transient = classes["transient"]["count"]
    permanent = {
        "download": download_failures,
        "parse": parse_failures,
        "total": download_failures + parse_failures,
        # Definitive: the model or version is absent from AlphaFold DB; transient: anything else.
        "download_classes": classes,
        "transient_accepted": bool(transient) and accept_transient_failures,
    }
    if transient and not accept_transient_failures:
        _replace_manifest(manifest_path, {**manifest, "permanent_failures": permanent})
        raise PreflightBlocked(
            f"{transient} transient download failures ({_reasons(classes['transient'])}) do not show "
            "that the models are absent from AlphaFold DB, so the batch is not marked COMPLETE: run "
            f"afdb batch run --batch-root {batch_root} --retry-failed later to download them again, or "
            "add --accept-transient-failures to keep them as exclusions and complete the batch"
        )
    # The export decides: one of an older version (an earlier contract) left out the models under
    # its min_model_plddt, and afdb batch finalize refuses it until afdb batch run --reexport. The
    # fields of the older batch manifests go once the export is current.
    if contract.get("schema_version") == EXPORT_CONTRACT_SCHEMA_VERSION:
        for key in ("min_model_plddt", "training_model_count"):
            manifest.pop(key, None)
    manifest.update(
        {
            "status": "COMPLETE",
            "export_contract_schema": contract.get("schema_version"),
            "active_universe": active,
            "excluded_count": excluded,
            # Every PARSED_OK model, whatever its pLDDT: afdb batch finalize selects the dataset.
            "active_model_count": active["model_count"],
            "download_summary": {
                "success": contract["download_success_count"],
                "failure": contract["download_failure_count"],
            },
            "parse_summary": {
                "output_written": contract["parse_output_written_count"],
                "parsed_ok": contract["parsed_ok_count"],
                "parsed_with_warnings": contract["parsed_with_warnings_count"],
                "failure": contract["parse_failure_count"],
            },
            "permanent_failures": permanent,
            # Not all v6 when CIF files of another version were imported (afdb batch import).
            "coordinates_versions": coordinates_versions(artifacts["metadata_parquet"]),
            "training_backbone_manifest_path": "final/training_backbone_manifest.json",
            "metadata_parquet_path": "final/afdb_cif_only_model_metadata_full.parquet",
            "compact_csv_path": "final/afdb_cif_only_model_metadata_compact.csv.gz",
            "exclusions_path": "final/cif_only_exclusions.parquet",
            "provenance_path": f"final/{PROVENANCE_FILE}",
        }
    )
    manifest.setdefault("hashes", {}).update({name: sha256_file(path) for name, path in artifacts.items()})
    _replace_manifest(manifest_path, manifest)
    return manifest


# Finalize: COMPLETE batches -> global dataset manifest with one active universe.
def _resolve_under(root: Path, value: str, field: str) -> Path:
    raw = Path(value)
    path = raw.resolve() if raw.is_absolute() else (root / raw).resolve()
    try:
        path.relative_to(root.resolve())
    except ValueError as exc:
        raise RuntimeError(f"{field} escapes batch root: {value}") from exc
    if not path.is_file():
        raise FileNotFoundError(path)
    return path


def _model_ids(path: Path) -> Iterator[str]:
    for batch in pq.ParquetFile(path).iter_batches(batch_size=4_096, columns=["model_id"]):
        yield from batch.column(0).to_pylist()


def _universe_binding(document: Mapping[str, Any], path: Path) -> tuple[dict[str, Any] | None, str]:
    """The universe fingerprint (None in the manifests written before the fingerprints) and the
    universe Parquet sha256 of an `afdb universe` manifest."""
    universe = document.get("universe")
    sha256 = ((document.get("files") or {}).get("model_universe") or {}).get("sha256")
    if not isinstance(sha256, str) or not (universe is None or isinstance(universe, dict)):
        raise IntegrityError(
            f"{path} is not a production universe manifest of afdb universe: it lacks the sha256 of the "
            "universe Parquet (files.model_universe.sha256)"
        )
    return universe, sha256


def _describe_universe(universe: Mapping[str, Any] | None, sha256: str) -> str:
    fingerprint = (
        "no fingerprint"
        if universe is None
        else f"{universe.get('model_count')} models sha256={universe.get('sha256')}"
    )
    return f"{fingerprint}, Parquet sha256 {sha256}"


def _assert_batch_of_universe(
    document: Mapping[str, Any], manifest_path: Path, universe: Mapping[str, Any] | None, sha256: str
) -> None:
    """The batch was prepared from the universe Parquet of the production universe manifest: the
    same fingerprint (both None for a universe written before the fingerprints) and sha256."""
    batch_universe, batch_sha256 = document["production_universe"], document["production_universe_sha256"]
    if batch_universe != universe or batch_sha256 != sha256:
        raise IntegrityError(
            f"{manifest_path}: the batch was prepared from another production universe "
            f"({_describe_universe(batch_universe, batch_sha256)}), not from that of the manifest "
            f"({_describe_universe(universe, sha256)})"
        )


def _accepted_download_failures(document: Mapping[str, Any], manifest_path: Path) -> dict[str, Any]:
    """The download failures of a COMPLETE batch for the dataset manifest: definitive and accepted
    transient counts and reasons. A batch with transient failures it did not accept is refused."""
    classes = document["permanent_failures"]["download_classes"]
    if unaccepted_transient_failures(document):
        transient = classes["transient"]
        raise PreflightBlocked(
            f"{manifest_path}: {transient['count']} transient download failures ({_reasons(transient)}) "
            "were not accepted; they do not show the models absent from AlphaFold DB: run afdb batch run "
            f"--batch-root {manifest_path.parent} --retry-failed, or accept them with "
            "--accept-transient-failures"
        )
    return {
        "definitive": classes["definitive"]["count"],
        "transient_accepted": classes["transient"]["count"],
        "reasons": {name: entry["reasons"] for name, entry in classes.items()},
    }


def selection_path(output_path: Path) -> Path:
    """The selected models of the dataset manifest output_path: <its name>_models.parquet."""
    return output_path.with_name(f"{output_path.stem}_models.parquet")


def finalize_dataset(
    batch_manifest_paths: list[Path],
    production_universe_manifest: Path,
    output_path: Path,
    *,
    source_commit: str,
    min_model_plddt: float = DEFAULT_MIN_MODEL_PLDDT,
) -> dict[str, Any]:
    if not batch_manifest_paths:
        raise ValueError("at least one batch manifest is required")
    if not 0.0 <= min_model_plddt < 100.0:
        raise ValueError(f"min_model_plddt outside [0, 100): {min_model_plddt!r}")
    production_universe_manifest = production_universe_manifest.expanduser().resolve()
    output_path = output_path.expanduser().resolve()
    # Every path of the dataset manifest is relative to its own directory.
    base = output_path.parent
    universe_document = json.loads(production_universe_manifest.read_text(encoding="utf-8"))
    # Every batch must be a slice of this production universe, so that the global_rank intervals
    # compare ranks of one ranking.
    production_universe, production_sha256 = _universe_binding(
        universe_document, production_universe_manifest
    )
    batches: list[dict[str, Any]] = []
    metadata_paths: list[Path] = []
    shards: list[dict[str, Any]] = []
    selections: list[tuple[int, pd.DataFrame]] = []
    requested_total = active_total = excluded_total = 0
    for manifest_path in batch_manifest_paths:
        manifest_path = manifest_path.expanduser().resolve()
        root = manifest_path.parent
        document = _read_batch_manifest(manifest_path)
        if document.get("status") != "COMPLETE":
            raise RuntimeError(f"batch is not COMPLETE: {manifest_path}")
        if document.get("export_contract_schema") != EXPORT_CONTRACT_SCHEMA_VERSION:
            raise PreflightBlocked(
                f"{manifest_path}: exported by an older version (export contract "
                f"{document.get('export_contract_schema') or 'not recorded'}), which may have left out "
                "low-pLDDT models: export it again first, without any download, with afdb batch run "
                f"--batch-root {root} --reexport"
            )
        _assert_batch_of_universe(document, manifest_path, production_universe, production_sha256)
        failures = _accepted_download_failures(document, manifest_path)
        universe = document["universe"]
        active = document["active_universe"]
        metadata = _resolve_under(root, document["metadata_parquet_path"], "metadata_parquet_path")
        if sha256_file(metadata) != document["hashes"]["metadata_parquet"]:
            raise RuntimeError(f"bad metadata hash: {manifest_path}")
        assert_same_universe(active, read_universe(metadata), f"batch active metadata {manifest_path}")
        for field, hash_key in (
            ("compact_csv_path", "compact_csv"),
            ("exclusions_path", "exclusions"),
            ("training_backbone_manifest_path", "training_backbone_manifest"),
        ):
            artifact = _resolve_under(root, document[field], field)
            if sha256_file(artifact) != document["hashes"][hash_key]:
                raise RuntimeError(f"bad {field} hash: {manifest_path}")
        training_manifest_path = _resolve_under(
            root,
            document["training_backbone_manifest_path"],
            "training_backbone_manifest_path",
        )
        training_manifest = json.loads(training_manifest_path.read_text(encoding="utf-8"))
        assert_same_universe(
            active, training_manifest["active_universe"], f"training manifest active universe {manifest_path}"
        )
        locations = []
        for shard in training_manifest["shards"]:
            shard_path = _resolve_under(training_manifest_path.parent, shard["path"], "training shard")
            if sha256_file(shard_path) != shard["sha256"]:
                raise RuntimeError(f"bad training shard hash: {shard_path}")
            ids = pq.read_table(shard_path, columns=["model_id"]).column(0).to_pylist()
            locations.append(
                pd.DataFrame(
                    {"model_id": ids, "shard": _relative(shard_path, base), "shard_row": range(len(ids))}
                )
            )
            shards.append(
                {
                    "batch_id": document["batch_id"],
                    "path": _relative(shard_path, base),
                    "row_count": shard["row_count"],
                    "file_size_bytes": shard["file_size_bytes"],
                    "sha256": shard["sha256"],
                }
            )
        columns = ["model_id", "coordinates_version", "rep_id", "cif_plddt_mean"]
        try:
            models = pd.concat(locations, ignore_index=True).merge(
                pq.read_table(metadata, columns=columns).to_pandas(),
                on="model_id",
                how="left",
                validate="one_to_one",
                indicator=True,
            )
        except pd.errors.MergeError as exc:
            raise IntegrityError(
                f"{manifest_path}: a model repeated in the training shards or the metadata"
            ) from exc
        if not models.pop("_merge").eq("both").all() or len(models) != active["model_count"]:
            raise IntegrityError(f"{manifest_path}: the training shards and the metadata hold other models")
        selected = models[models.cif_plddt_mean >= min_model_plddt].assign(batch_id=document["batch_id"])
        selections.append((int(document["global_rank_start"]), selected))
        requested = int(document["requested_count"])
        excluded = int(document["excluded_count"])
        if requested != active["model_count"] + excluded:
            raise RuntimeError(f"batch requested/active/excluded mismatch: {manifest_path}")
        requested_total += requested
        active_total += active["model_count"]
        excluded_total += excluded
        metadata_paths.append(metadata)
        batches.append(
            {
                "batch_id": document["batch_id"],
                "batch_root": _relative(root, base),
                "global_rank_start": int(document["global_rank_start"]),
                "global_rank_end": int(document["global_rank_end"]),
                "universe": universe,
                "active_universe": active,
                "active_count": active["model_count"],
                "excluded_count": excluded,
                "selected_count": len(selected),
                "download_failures": failures,
                "coordinates_versions": coordinates_versions(metadata),
            }
        )
    batches.sort(key=lambda item: item["global_rank_start"])
    for previous, current in zip(batches, batches[1:], strict=False):
        if current["global_rank_start"] <= previous["global_rank_end"]:
            raise RuntimeError(
                f"overlapping global_rank intervals: {previous['batch_id']} and {current['batch_id']}"
            )
    # Each metadata file is model_id sorted, so the merge streams; a model in two batches fails.
    global_universe = universe_fingerprint(
        heapq.merge(*(_model_ids(path) for path in metadata_paths)), presorted=True
    )
    if global_universe["model_count"] != active_total:
        raise RuntimeError("global active universe count mismatch")
    # The selected models, in the order of the training shards.
    selected = pd.concat([frame for _, frame in sorted(selections, key=lambda item: item[0])])
    if selected.empty:
        raise RuntimeError(f"no active model has a mean pLDDT of at least {min_model_plddt:g}")
    selection, selected_universe = selection_path(output_path), universe_fingerprint(selected.model_id)
    write_parquet_with_universe(
        selected.loc[:, SELECTION_COLUMNS].reset_index(drop=True), selection, selected_universe
    )
    manifest = {
        "dataset_schema_version": DATASET_SCHEMA_VERSION,
        "source_commit": source_commit,
        "paths_relative_to": "the directory of this manifest",
        "production_universe_manifest": {
            "path": _relative(production_universe_manifest, base),
            "sha256": sha256_file(production_universe_manifest),
            "model_count": universe_document["model_count"],
            "universe": production_universe,
            "model_universe_sha256": production_sha256,
        },
        "batch_count": len(batches),
        "requested_total": requested_total,
        "active_total": active_total,
        "excluded_total": excluded_total,
        # The dataset: the active models with cif_plddt_mean >= min_model_plddt.
        "min_model_plddt": min_model_plddt,
        "selected_total": len(selected),
        "selected_models": {
            "path": _relative(selection, base),
            "sha256": sha256_file(selection),
            "universe": selected_universe,
        },
        # Every download failure is an exclusion: definitive ones (the model or version is absent
        # from AlphaFold DB) and transient ones the batch accepted (--accept-transient-failures).
        "download_failures": {
            name: sum(item["download_failures"][name] for item in batches)
            for name in ("definitive", "transient_accepted")
        },
        "batches_with_accepted_transient_failures": [
            item["batch_id"] for item in batches if item["download_failures"]["transient_accepted"]
        ],
        # Active models by the AlphaFold DB version of their coordinates (afdb batch import).
        "coordinates_versions": {
            version: sum(item["coordinates_versions"].get(version, 0) for item in batches)
            for version in sorted({version for item in batches for version in item["coordinates_versions"]})
        },
        "batches": batches,
        # The shards hold every active model, whatever its pLDDT: the dataset is selected_models.
        "shard_count": len(shards),
        "shards": shards,
        "global_active_universe": global_universe,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    _replace_manifest(output_path, manifest)
    return manifest


# Run: download (resume) -> parse -> export -> compact -> complete; every stage resumes. Each
# stage gets the options of run_batch and names those it reads. `afdb batch run` is the only way
# to run them (the complete stage also alone, `afdb batch complete`).
def _stage_config(
    batch_root: Path, manifest: Mapping[str, Any], name: str, kind: str, inputs: tuple[str, ...]
) -> dict[str, Any]:
    """The config of the download or the parse (batch_manifest.json paths[name]), checked against
    the keys of its kind; a missing upstream input blocks the stage (exit 3)."""
    config = load_yaml_strict(batch_root / manifest["paths"][name], kind)
    paths = [config_path(config, batch_root, key) for key in inputs]
    missing = [_relative(path, batch_root) for path in paths if not path.exists()]
    if missing:
        raise PreflightBlocked("missing upstream inputs: " + ", ".join(missing))
    return config


def _cif_only_config(batch_root: Path, manifest: Mapping[str, Any]) -> dict[str, Any]:
    path = batch_root / manifest["paths"]["cif_only_config"]
    config = yaml.load(path.read_text(encoding="utf-8"), Loader=StrictSafeLoader)
    if (
        config.get("schema_version") != CIF_ONLY_CONFIG_SCHEMA
        or config.get("training_policy") != EXPORT_POLICY
    ):
        raise ConfigurationError(f"unsupported CIF-only config: {path}")
    for key in ("selection", "model_metadata", "canonical_backbone_dir", "output_dir"):
        config[key] = resolve_project_path(batch_root, config[key], key)
    return config


def _refuse_after_pae(batch_root: Path, what: str) -> None:
    """The outputs of the PAE step 4 were built on those that `what` changes."""
    step4 = [name for name in STEP4_PATHS if (batch_root / name).exists()]
    if step4:
        raise PreflightBlocked(
            f"the PAE step 4 was built on the outputs that {what} changes: remove {', '.join(step4)} "
            "and the other step-4 outputs first, and run afdb batch pae again afterwards"
        )


def _reopen(batch_root: Path, manifest: Mapping[str, Any], **_: bool) -> str:
    """The first stage of a retry: a COMPLETE batch becomes RETRYING until it completes again."""
    _refuse_after_pae(batch_root, "a retry")
    if manifest["status"] != "COMPLETE":
        return f"{manifest['status']} batch"
    _replace_manifest(batch_root / "batch_manifest.json", {**manifest, "status": RETRYING})
    return f"COMPLETE batch reopened, {RETRYING} until it is complete again"


def _download(batch_root: Path, manifest: Mapping[str, Any], *, retry_failed: bool = False, **_: bool) -> str:
    from .download import DOWNLOAD_REPORT, download_all, prepare

    # The batch lock (.afdb-step3.lock) is held from the config check to the end of the download.
    with run_lock(batch_root, "download") as process_lock:
        config = _stage_config(
            batch_root,
            manifest,
            "download_config",
            "step3_download",
            ("inputs.model_level", "inputs.member_level", "inputs.step2_manifest"),
        )
        # The download always resumes from its state; retry_failed puts the recorded permanent
        # failures back to pending first.
        prepare(batch_root, config, process_lock)
        code = download_all(batch_root, config, process_lock, retry_failed=retry_failed)
    result = json.loads((batch_root / DOWNLOAD_REPORT).read_text(encoding="utf-8"))
    # Below 98% success the downloader reports FAIL_SYSTEMIC (code 2) even when every other model
    # is a permanent failure; with continue_on_permanent_failure those models become export
    # exclusions instead.
    if code and not (
        config.get("continue_on_permanent_failure") is True
        and result["downloaded_unparsed"] + result["permanent_failures"] == result["scope_models"]
    ):
        raise RuntimeFailure(
            f"the download reported {result['status']}: {result['downloaded_unparsed']} of "
            f"{result['scope_models']} models downloaded ({DOWNLOAD_REPORT})"
        )
    line = f"{result['downloaded_unparsed']} downloaded, {result['permanent_failures']} permanent failures"
    if retry_failed:
        line += (
            f" ({result.get('recovered_failed', 0)} of {result.get('retried_failed', 0)} retried recovered)"
        )
    return line


def _parse(batch_root: Path, manifest: Mapping[str, Any], *, retry_failed: bool = False, **_: bool) -> str:
    from . import parse

    with run_lock(batch_root, "parse") as process_lock:
        config = _stage_config(
            batch_root,
            manifest,
            "parse_config",
            "step3_parse",
            (
                "inputs.model_level",
                "inputs.full_download_manifest",
                "inputs.full_download_state",
                "inputs.cif_raw_root",
            ),
        )
        # One worker task parses and writes one canonical shard of models_per_output_shard models.
        workers, models_per_shard = (
            int(nested(config, f"parallel.{key}"))
            for key in ("default_max_workers_laptop", "models_per_output_shard")
        )
        # resume skips the parsed models, failures included; retry_failed also parses the failed
        # ones again.
        parse.parse_all(
            batch_root,
            config,
            process_lock,
            workers,
            models_per_shard,
            resume=True,
            retry_failed=retry_failed,
        )
    summary = json.loads((batch_root / "reports/step3c_full_parse_summary.json").read_text(encoding="utf-8"))
    counts = ", ".join(f"{count} {status}" for status, count in sorted(summary["status_counts"].items()))
    # Models without DSSP stay in the batch; the count is only reported.
    dssp_warnings = summary.get("dssp_warning_count", 0)
    return f"{counts}, {dssp_warnings} without DSSP" if dssp_warnings else counts


def _export(batch_root: Path, manifest: Mapping[str, Any], **_: bool) -> str:
    config = _cif_only_config(batch_root, manifest)
    result = export_cif_only(
        config["selection"],
        config["model_metadata"],
        config["canonical_backbone_dir"],
        config["output_dir"],
        # The download and parse states, for the exclusion reasons, are those of this batch.
        batch_root=batch_root,
    )
    return f"{result['model_count']} active, {result['excluded_model_count']} excluded"


def _compact(batch_root: Path, manifest: Mapping[str, Any], *, retry_failed: bool = False, **_: bool) -> str:
    config = _cif_only_config(batch_root, manifest)
    final = config["output_dir"]
    training = final / "training_backbone_manifest.json"
    replaced: list[Path] = []
    aside = final / ".training-backbone-replaced"
    note = ""
    if training.is_file():
        contract = json.loads((final / "cif_only_export_contract.json").read_text(encoding="utf-8"))
        existing = json.loads(training.read_text(encoding="utf-8"))
        if existing.get("active_universe") == contract["active_universe"]:
            # Shards built with another size or order do not match this config: rebuild them.
            built = (existing.get("training_models_per_backbone_shard"), existing.get("canonical_order"))
            if built != (config["training_models_per_backbone_shard"], TRAINING_ORDER):
                raise ConfigurationError(
                    f"{training} was built with {built[0]} models per shard in order {built[1]!r}, not "
                    f"{config['training_models_per_backbone_shard']} in order {TRAINING_ORDER!r}: remove "
                    "final/training_backbone_shards and final/training_backbone_manifest.json to rebuild"
                )
            return "already compacted"
        if retry_failed:
            # The retry changed the active models: the old shards stay aside until the new ones exist.
            shutil.rmtree(aside, ignore_errors=True)
            aside.mkdir()
            replaced = [path for path in (training, final / "training_backbone_shards") if path.exists()]
            for path in replaced:
                path.replace(aside / path.name)
            note = f" (replaced the shards of {existing.get('active_model_count')} models)"
    try:
        result = compact_training_backbones(
            final / "afdb_cif_only_model_metadata_full.parquet",
            config["canonical_backbone_dir"],
            final,
            exclusions_path=final / "cif_only_exclusions.parquet",
            training_models_per_backbone_shard=config["training_models_per_backbone_shard"],
        )
    except BaseException:
        for path in replaced:
            if not path.exists():
                (aside / path.name).replace(path)
        raise
    finally:
        if replaced:
            shutil.rmtree(aside, ignore_errors=True)
    return f"{result['shard_count']} shards, {result['total_rows']} rows{note}"


def _complete(
    batch_root: Path, manifest: Mapping[str, Any], *, accept_transient_failures: bool = False, **_: bool
) -> str:
    # Unaccepted transient download failures stop the batch here, before it is COMPLETE.
    completed = complete_batch(batch_root, accept_transient_failures=accept_transient_failures)
    accepted = completed["permanent_failures"]["download_classes"]["transient"]["count"]
    note = f" ({accepted} transient download failures accepted)" if accepted else ""
    return f"{completed['status']}{note}"


BATCH_STAGES = (
    ("download", _download),
    ("parse", _parse),
    ("export", _export),
    ("compact", _compact),
    ("complete", _complete),
)
# The stages of afdb batch run --reexport: no download and no parse.
REEXPORT_STAGES = ("export", "compact", "complete")


def _failure_hint(manifest_path: Path) -> list[str]:
    failures = _read_batch_manifest(manifest_path).get("permanent_failures") or {}
    if not failures.get("total"):
        return []
    lines = [
        f"  {failures['total']} permanent failures ({failures['download']} download, {failures['parse']} "
        "parse) are exclusions: afdb batch run --retry-failed attempts them again"
    ]
    classes = failures.get("download_classes")
    if classes and failures["download"]:
        accepted = " (accepted)" if failures.get("transient_accepted") else ""
        lines.append(
            f"  download failures: {classes['definitive']['count']} definitive "
            f"({_reasons(classes['definitive'])}), {classes['transient']['count']} transient{accepted} "
            f"({_reasons(classes['transient'])})"
        )
    return lines


def run_batch(
    batch_root: Path,
    *,
    retry_failed: bool = False,
    accept_transient_failures: bool = False,
    reexport: bool = False,
) -> int:
    """Download, parse, export, compact and complete a batch; a COMPLETE batch is left as it is.
    stdout gets the summary, one line per stage; the stages' own output goes to stderr, and so
    does the one-line message of a failure. Every stage resumes: after an interruption or a
    failure, the same call continues where the batch stopped.

    retry_failed (afdb batch run --retry-failed) first attempts the recorded permanent download
    and parse failures again, in a COMPLETE batch too: it is RETRYING until the complete stage
    marks it COMPLETE again with the new counts. A RETRYING batch goes on with its retry.

    reexport (afdb batch run --reexport) exports, compacts and completes a COMPLETE batch again
    from its parsed models, without downloading or parsing anything: a batch exported by an older
    version gets the export of this one. The batch is RETRYING meanwhile, and the transient
    download failures it had accepted stay accepted.

    Transient download failures (afdb.download.failure_class) stop the batch at the complete
    stage, exit 3, unless accept_transient_failures; on a COMPLETE batch that holds unaccepted
    ones (completed by an earlier version), accept_transient_failures runs the complete stage
    again to accept them.
    """
    batch_root = batch_root.expanduser().resolve()
    manifest_path = batch_root / "batch_manifest.json"
    manifest = _read_batch_manifest(manifest_path)
    if reexport and retry_failed:
        raise ConfigurationError("--reexport and --retry-failed are different operations: choose one")
    retry = retry_failed or manifest["status"] == RETRYING
    if reexport:
        if manifest["status"] not in ("COMPLETE", RETRYING):
            raise PreflightBlocked(
                f"--reexport works on a COMPLETE batch and this one is {manifest['status']}: "
                "run afdb batch run first"
            )
        accepted = (manifest.get("permanent_failures") or {}).get("transient_accepted")
        accept_transient_failures = accept_transient_failures or bool(accepted)
        # Like a retry from the export on: the shards of other active models are replaced.
        retry = True
        stages = (("reexport", _reopen), *(stage for stage in BATCH_STAGES if stage[0] in REEXPORT_STAGES))
    elif retry:
        stages = (("retry", _reopen), *BATCH_STAGES)
    elif manifest["status"] == "COMPLETE":
        accept = accept_transient_failures and unaccepted_transient_failures(manifest)
        stages = (("complete", _complete),) if accept else ()
    else:
        stages = BATCH_STAGES
    options = {"retry_failed": retry, "accept_transient_failures": accept_transient_failures}
    lines, code = [], 0
    for name, stage in stages:
        try:
            # stdout holds the summary only: the JSON reports of the stages go to stderr.
            with contextlib.redirect_stdout(sys.stderr):
                result = stage(batch_root, manifest, **options)
            lines.append(f"  {name:<9} PASS  {result}")
        except Exception as exc:
            # The exit codes and the one-line message on stderr of every afdb command
            # (afdb.cli.run_handler); a traceback only for an unexpected exception type.
            code = exit_code(exc)
            if code is None:
                traceback.print_exc()
                code = RuntimeFailure.exit_code
            print(f"afdb batch run: {type(exc).__name__}: {exc}", file=sys.stderr)
            lines.append(f"  {name:<9} FAIL  {type(exc).__name__}: {exc}")
            break
    status = f"FAIL (exit {code})" if code else "COMPLETE" if stages else "already COMPLETE"
    if not code:
        lines += _failure_hint(manifest_path)
    print("\n".join([f"batch {manifest['batch_id']}: {status}", *lines]))
    return code


# Bulk downloads: the files of a batch, to fetch them outside the pipeline, and their import.
def _model_input_config(batch_root: Path) -> dict[str, Any]:
    manifest = _read_batch_manifest(batch_root / "batch_manifest.json")
    return _stage_config(batch_root, manifest, "download_config", "step3_download", ("inputs.model_level",))


def batch_files(batch_root: Path) -> Any:
    """afdb batch files: the table of afdb.download.batch_files."""
    from .download import batch_files

    batch_root = batch_root.expanduser().resolve()
    return batch_files(batch_root, _model_input_config(batch_root))


def import_batch_files(batch_root: Path, source: Path, *, allow_v4: bool = False) -> dict[str, Any]:
    """afdb batch import: afdb.download.import_files under the batch lock."""
    from .download import import_files

    batch_root, source = batch_root.expanduser().resolve(), source.expanduser().resolve()
    if not source.is_dir():
        raise FileNotFoundError(f"not a directory: {source}")
    _refuse_after_pae(batch_root, "an import")
    config = _model_input_config(batch_root)
    with run_lock(batch_root, "import") as process_lock:
        return import_files(batch_root, config, process_lock, source, allow_v4=allow_v4)
