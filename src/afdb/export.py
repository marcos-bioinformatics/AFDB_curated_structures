from __future__ import annotations

import gzip
import os
import shutil
import sqlite3
from collections import defaultdict
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pandas as pd
import pyarrow as pa
import pyarrow.dataset as ds
import pyarrow.parquet as pq

from .config import sha256_file, write_json
from .universe import (
    MODEL_RECORD_FIELDS,
    RANKING_SEED,
    assert_same_records,
    assert_same_universe,
    read_universe,
    universe_fingerprint,
    write_parquet_with_universe,
)
from .versions import BACKBONE_SCHEMA_VERSION

# v2: min_model_plddt and low_model_plddt_count.
EXPORT_CONTRACT_SCHEMA_VERSION = "afdb.cif-only-export.contract.v2"
EXPORT_POLICY = "parsed_ok_only"
# Training policy: a PARSED_OK model whose mean pLDDT (cif_plddt_mean) is below the threshold is
# excluded from training (stage training_policy, reason LOW_MODEL_PLDDT); its metrics stay in the
# Step 3 model metadata.
DEFAULT_MIN_MODEL_PLDDT = 70.0
LOW_MODEL_PLDDT = "LOW_MODEL_PLDDT"
MANIFEST_SCHEMA_VERSION = "afdb.training-backbone.manifest.v1"
DEFAULT_TRAINING_MODELS_PER_SHARD = 5_000
# Training shards follow the deterministic shuffle of the production universe.
TRAINING_ORDER_COLUMN = "global_rank"
TRAINING_ORDER = (
    f"global_rank ASC: the production universe rank, SHA256('{RANKING_SEED}\\t' + model_id) ASC, model_id ASC"
)

COMPACT_COLUMNS = [
    "model_id",
    "accession",
    "model_version",
    "model_start",
    "model_end",
    "model_length",
    "rep_id",
    "entry_id",
    "n_members",
    "rep_plddt",
    "avg_plddt",
    "cif_parse_status",
    "cif_parse_warning_count",
    "cif_parse_reason_codes",
    "cif_n_polymer_residues",
    "cif_n_coordinate_residues",
    "cif_n_chains",
    "cif_structural_scope_class",
    "cif_backbone_complete_fraction",
    "cif_has_intrachain_breaks",
    "cif_n_intrachain_breaks_union",
    "cif_fraction_in_largest_segment",
    "cif_exact_coordinate_length_match",
    "cif_exact_canonical_length_match",
    "cif_coordinate_nan_count",
    "cif_coordinate_inf_count",
    "cif_qa_global_plddt",
    "cif_plddt_mean",
    "cif_plddt_median",
    "cif_plddt_min",
    "cif_plddt_q05",
    "cif_plddt_q10",
    "cif_fraction_plddt_ge_90",
    "cif_fraction_plddt_70_90",
    "cif_fraction_plddt_50_70",
    "cif_fraction_plddt_lt_50",
    "cif_longest_plddt_lt_50_span",
    "cif_longest_plddt_lt_70_span",
    "cif_internal_plddt_lt_50_span_count",
    "cif_n_terminal_plddt_lt_50_tail_length",
    "cif_c_terminal_plddt_lt_50_tail_length",
    "cif_ca_radius_of_gyration",
    "cif_ca_max_pairwise_distance",
    # CA-CA contacts within 8 A per residue: all of |i-j| >= 3, then the CASP ranges short
    # (6-11), medium (12-23) and long (>= 24) (afdb.geometry.CONTACT_CLASSES; CASP uses CB).
    "cif_ca_contact_density",
    "cif_short_range_contact_density",
    "cif_medium_range_contact_density",
    "cif_long_range_contact_density",
    "cif_ca_rg_normalized",
    "cif_dssp_fraction_helix",
    "cif_dssp_fraction_strand",
    "cif_dssp_fraction_coil",
    "cif_dssp_status",
    "final_status",
    "warnings",
]


# The exclusions table: the model record, then text columns only. Written with this schema whether
# it is empty or not (pandas alone types an empty or all-null text column as Arrow null).
EXCLUSION_TEXT_COLUMNS = [
    "download_state",
    "download_error_type",
    "download_error_message",
    "cif_parse_state",
    "cif_parse_status",
    "cif_parse_reason_codes",
    "cif_parse_error_type",
    "cif_parse_error_message",
    "exclusion_stage",
    "exclusion_reason",
]
INTEGER_RECORD_FIELDS = ("model_start", "model_end", "model_length")
# The download state of a model whose CIF file is stored (afdb.download.DOWNLOADED_STATES; not
# imported, afdb.download loads httpx and duckdb).
DOWNLOADED = "DOWNLOADED_UNPARSED"
EXCLUSION_SCHEMA = pa.schema(
    [(name, pa.int64() if name in INTEGER_RECORD_FIELDS else pa.string()) for name in MODEL_RECORD_FIELDS]
    + [(name, pa.string()) for name in EXCLUSION_TEXT_COLUMNS]
)


class TrainingBackboneCompactionError(RuntimeError):
    pass


def _assert_unique_model_ids(frame: pd.DataFrame, context: str) -> None:
    if "model_id" not in frame:
        raise RuntimeError(f"{context}: model_id missing")
    duplicates = frame.loc[frame.model_id.astype(str).duplicated(keep=False), "model_id"]
    if len(duplicates):
        examples = sorted(set(duplicates.astype(str)))[:20]
        raise RuntimeError(f"{context}: duplicate model_id: {examples}")


# Run provenance of the Step 3 parse: when and in how long each model was parsed and where its
# CIF file was looked for and found. Two runs of the same batch differ in them, so the published
# metadata leaves them out; final/provenance.parquet keeps them, with the paths relative to the
# batch root. Names as in the Step 3 metadata; the final tables add the cif_ prefix.
PROVENANCE_TIME_COLUMNS = ("parsed_at_utc", "parse_elapsed_seconds")
PROVENANCE_PATH_COLUMNS = ("discovered_path", "expected_raw_path")
PROVENANCE_COLUMNS = PROVENANCE_TIME_COLUMNS + PROVENANCE_PATH_COLUMNS
# The parse of earlier versions also recorded the absolute path of a gzip CIF file: never
# published either, if Step 3 metadata of those versions is exported again.
LEGACY_PROVENANCE_COLUMNS = ("expected_gzip_path",)
PROVENANCE_FILE = "provenance.parquet"
PROVENANCE_SCHEMA = pa.schema(
    [("model_id", pa.string())]
    + [
        (f"cif_{name}", pa.float64() if name == "parse_elapsed_seconds" else pa.string())
        for name in PROVENANCE_COLUMNS
    ]
)


def _write_csv_gzip(frame: pd.DataFrame, path: Path, sep: str = ",") -> None:
    """A gzip file whose bytes depend on its content only: no file name and mtime 0 in the
    header (pandas would write the temporary file name, which holds the process id)."""
    with (
        path.open("wb") as raw,
        gzip.GzipFile(filename="", mode="wb", compresslevel=6, mtime=0, fileobj=raw) as gz,
    ):
        frame.to_csv(gz, sep=sep, index=False, na_rep="", lineterminator="\n", encoding="utf-8")


def _relative_to_batch(value: Any, batch_root: Path) -> str | None:
    if value is None or pd.isna(value):
        return None
    return Path(os.path.relpath(Path(str(value)), batch_root)).as_posix()


def provenance_table(full: pd.DataFrame, batch_root: Path) -> pa.Table:
    """model_id and the run-provenance columns (PROVENANCE_COLUMNS, cif_ prefix) of every
    requested model, by model_id, with the CIF paths relative to batch_root."""
    frame = pd.DataFrame({"model_id": full.model_id.astype(str)})
    for name in PROVENANCE_COLUMNS:
        column = f"cif_{name}"
        values = full[column] if column in full else pd.Series(None, index=full.index, dtype=object)
        if name in PROVENANCE_PATH_COLUMNS:
            values = values.map(lambda value: _relative_to_batch(value, batch_root))
        elif name == "parse_elapsed_seconds":
            values = pd.to_numeric(values, errors="coerce")
        else:
            values = values.astype(object).where(values.notna(), None)
        frame[column] = values.to_numpy()
    frame = frame.sort_values("model_id").reset_index(drop=True)
    return pa.Table.from_pandas(frame, schema=PROVENANCE_SCHEMA, preserve_index=False)


def _validate_backbone_schema(
    schema: pa.Schema, path: Path, error: type[RuntimeError] = RuntimeError
) -> None:
    missing = {"model_id", "backbone_schema_version", "plddt"} - set(schema.names)
    if missing:
        raise error(f"backbone shard columns missing {sorted(missing)}: {path}")
    plddt = schema.field("plddt").type
    if not pa.types.is_list(plddt) or not pa.types.is_float32(plddt.value_type):
        raise error(f"backbone plddt must be list<float32>: {path}: {plddt}")


# CIF-only export: Step 3C metadata -> active (PARSED_OK) metadata and exclusions.
def _canonical_selection(selection: pd.DataFrame) -> pd.DataFrame:
    frame = selection.copy()
    if "accession" not in frame:
        if "entry_id" not in frame:
            raise RuntimeError("selection lacks both accession and entry_id")
        frame.insert(frame.columns.get_loc("model_id") + 1, "accession", frame.entry_id)
    missing = [column for column in MODEL_RECORD_FIELDS if column not in frame]
    if missing:
        raise RuntimeError(f"selection canonical fields missing: {missing}")
    return frame


def _scan_backbones(
    backbone_dir: Path,
    requested_lengths: Mapping[str, int],
    active_ids: set[str],
) -> dict[str, Any]:
    paths = sorted(backbone_dir.glob("part-*.parquet"))
    if active_ids and not paths:
        raise RuntimeError(f"no Step 3C backbone shards found: {backbone_dir}")
    seen: set[str] = set()
    active_seen: set[str] = set()
    rows = 0
    for path in paths:
        _validate_backbone_schema(pq.read_schema(path), path)
        scanner = ds.dataset(path, format="parquet").scanner(
            columns=["model_id", "backbone_schema_version", "plddt"],
            batch_size=1024,
        )
        for batch in scanner.to_batches():
            ids = batch.column("model_id").to_pylist()
            versions = batch.column("backbone_schema_version").to_pylist()
            plddt = batch.column("plddt")
            for index, (raw_id, version) in enumerate(zip(ids, versions, strict=True)):
                model_id = str(raw_id)
                if model_id in seen:
                    raise RuntimeError(f"duplicate model_id in backbone shards: {model_id}")
                seen.add(model_id)
                rows += 1
                if model_id not in requested_lengths:
                    raise RuntimeError(f"backbone model_id outside requested universe: {model_id}")
                if type(version) is not int or version != BACKBONE_SCHEMA_VERSION:
                    raise RuntimeError(
                        f"wrong backbone schema version for {model_id}: {version!r}; "
                        f"required {BACKBONE_SCHEMA_VERSION}"
                    )
                if model_id in active_ids:
                    length = len(plddt[index].as_py())
                    if length != int(requested_lengths[model_id]):
                        raise RuntimeError(
                            f"residue pLDDT length mismatch: {model_id}: "
                            f"observed={length} expected={requested_lengths[model_id]}"
                        )
                    active_seen.add(model_id)
    missing_active = sorted(active_ids - active_seen)
    if missing_active:
        raise RuntimeError(f"active models missing backbone rows: {missing_active[:20]}")
    return {"backbone_rows": rows, "active_backbone_rows": len(active_seen), "backbone_shards": len(paths)}


def _read_optional_state(path: Path | None, table: str) -> pd.DataFrame:
    if path is None:
        return pd.DataFrame()
    # A file URI built by pathlib, so that '?', '#' or '%' in the path stay part of it.
    con = sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True)
    try:
        return pd.read_sql_query(f"SELECT * FROM {table}", con)
    finally:
        con.close()


# The download and parse states inside a batch root.
DOWNLOAD_STATE = "state/step3b/full_download_state.sqlite"
PARSE_STATE = "state/step3c/parse_state.sqlite"


def _state_paths(
    batch_root: Path | None,
    download_state_path: Path | None,
    parse_state_path: Path | None,
) -> tuple[Path | None, Path | None]:
    """The states that give the exclusion reasons: each explicit path, otherwise the one of
    batch_root. A state named either way must exist; without both, that state is not read."""
    paths = []
    for explicit, relative in ((download_state_path, DOWNLOAD_STATE), (parse_state_path, PARSE_STATE)):
        path = explicit if explicit is not None else (batch_root / relative if batch_root else None)
        if path is not None and not path.is_file():
            raise FileNotFoundError(f"state for the exclusion reasons not found: {path}")
        paths.append(path)
    return paths[0], paths[1]


def check_min_model_plddt(value: Any) -> float:
    if type(value) not in (int, float) or not 0.0 <= value < 100.0:
        raise ValueError(f"min_model_plddt must be a number in [0, 100): {value!r}")
    return float(value)


def _build_exclusions(
    full: pd.DataFrame,
    downloads: pd.DataFrame,
    parses: pd.DataFrame,
    low_plddt: frozenset[str] = frozenset(),
) -> pd.DataFrame:
    download_columns = ["model_id", "state", "error_type", "error_message"]
    if len(downloads):
        _assert_unique_model_ids(downloads, "download state")
        download = downloads.loc[:, download_columns].rename(
            columns={
                "state": "download_state",
                "error_type": "download_error_type",
                "error_message": "download_error_message",
            }
        )
    else:
        download = pd.DataFrame(
            columns=["model_id", "download_state", "download_error_type", "download_error_message"]
        )
    if len(parses):
        _assert_unique_model_ids(parses, "parse state")
        parse = parses.loc[:, ["model_id", "state", "error_type", "error_message"]].rename(
            columns={
                "state": "cif_parse_state",
                "error_type": "cif_parse_error_type",
                "error_message": "cif_parse_error_message",
            }
        )
    else:
        parse = pd.DataFrame(
            columns=["model_id", "cif_parse_state", "cif_parse_error_type", "cif_parse_error_message"]
        )
    low = full.model_id.astype(str).isin(low_plddt)
    base = full.loc[
        ~full.cif_parse_status.eq("PARSED_OK") | low,
        list(MODEL_RECORD_FIELDS) + ["cif_download_state", "cif_parse_status", "cif_parse_reason_codes"],
    ].copy()
    base = base.rename(columns={"cif_download_state": "download_state"})
    base = base.merge(download, on="model_id", how="left", suffixes=("", "_sqlite"), validate="one_to_one")
    if "download_state_sqlite" in base:
        base["download_state"] = base.download_state_sqlite.combine_first(base.download_state)
        base = base.drop(columns=["download_state_sqlite"])
    base = base.merge(parse, on="model_id", how="left", validate="one_to_one")
    base["cif_parse_state"] = base.cif_parse_state.combine_first(base.cif_parse_status)
    base["exclusion_stage"] = "parse"
    base["exclusion_reason"] = base.cif_parse_reason_codes.combine_first(base.cif_parse_status)
    download_failure = ~base.download_state.fillna("").eq(DOWNLOADED) | base.cif_parse_status.eq(
        "FILE_MISSING"
    )
    parse_failure = base.cif_parse_status.eq("PARSE_FAILED")
    warning = base.cif_parse_status.eq("PARSED_WITH_WARNINGS")
    base.loc[download_failure, "exclusion_stage"] = "download"
    base.loc[download_failure, "exclusion_reason"] = base.loc[
        download_failure, "download_error_type"
    ].combine_first(base.loc[download_failure, "cif_parse_reason_codes"])
    base.loc[~download_failure & parse_failure, "exclusion_stage"] = "parse"
    base.loc[~download_failure & parse_failure, "exclusion_reason"] = base.loc[
        ~download_failure & parse_failure, "cif_parse_error_type"
    ].combine_first(base.loc[~download_failure & parse_failure, "cif_parse_reason_codes"])
    base.loc[~download_failure & ~parse_failure & warning, "exclusion_stage"] = "training_policy"
    base.loc[~download_failure & ~parse_failure & warning, "exclusion_reason"] = base.loc[
        ~download_failure & ~parse_failure & warning, "cif_parse_reason_codes"
    ]
    # PARSED_OK models under min_model_plddt: the training policy is their only exclusion reason.
    low = base.model_id.astype(str).isin(low_plddt)
    base.loc[low, "exclusion_stage"] = "training_policy"
    base.loc[low, "exclusion_reason"] = LOW_MODEL_PLDDT
    return base.loc[:, EXCLUSION_SCHEMA.names].sort_values("model_id").reset_index(drop=True)


def _typed_exclusions(exclusions: pd.DataFrame) -> pd.DataFrame:
    """The exclusions with the dtypes of EXCLUSION_SCHEMA: int64 record ranges, and text columns
    of strings and None (no NaN), so that an empty table keeps the schema of a non-empty one."""
    frame = exclusions.loc[:, EXCLUSION_SCHEMA.names].copy()
    for field in EXCLUSION_SCHEMA:
        column = frame[field.name]
        if pa.types.is_integer(field.type):
            frame[field.name] = column.astype("int64")
        else:
            frame[field.name] = column.astype(object).where(column.notna(), None)
    return frame


def export_cif_only(
    selection_path: Path,
    model_metadata_path: Path,
    backbone_dir: Path,
    output_dir: Path,
    *,
    download_state_path: Path | None = None,
    parse_state_path: Path | None = None,
    min_model_plddt: float = DEFAULT_MIN_MODEL_PLDDT,
    batch_root: Path | None = None,
) -> dict[str, Any]:
    """Active (training) metadata and exclusions of the requested models.

    Active: PARSED_OK with cif_plddt_mean >= min_model_plddt. Every other model is an exclusion
    with its stage (download, parse or training_policy) and reason. The download and parse
    states (the exact failure reasons) are download_state_path and parse_state_path, by default
    those of batch_root; a state named either way must exist.

    The published files are the same for two runs of the same batch: the run provenance of the
    parse (PROVENANCE_COLUMNS) goes to provenance.parquet, one row per requested model, with the
    CIF paths relative to batch_root (by default the parent of output_dir), and the gzip files
    carry no name or time.
    """
    min_model_plddt = check_min_model_plddt(min_model_plddt)
    selection = _canonical_selection(pd.read_parquet(selection_path))
    models = pd.read_parquet(model_metadata_path)
    _assert_unique_model_ids(selection, "selection")
    _assert_unique_model_ids(models, "model metadata")
    parent = read_universe(model_metadata_path)
    assert_same_universe(parent, universe_fingerprint(selection.model_id), "CIF-only requested selection")
    assert_same_records(selection, models, "selection/Step 3")

    additional = [column for column in models.columns if column not in MODEL_RECORD_FIELDS]
    step3 = models[["model_id", *additional]].rename(
        columns={column: f"cif_{column}" for column in additional}
    )
    full_requested = selection.merge(step3, on="model_id", how="left", validate="one_to_one")
    if "cif_parse_status" not in full_requested:
        raise RuntimeError("Step 3 model metadata lacks parse_status")
    if "cif_download_state" not in full_requested:
        full_requested["cif_download_state"] = full_requested.cif_parse_status.map(
            lambda value: "PERMANENT_FAILURE" if value == "FILE_MISSING" else "DOWNLOADED_UNPARSED"
        )
    parsed_ok = full_requested.loc[full_requested.cif_parse_status.eq("PARSED_OK")]
    if "cif_plddt_mean" not in full_requested:
        raise RuntimeError("Step 3 model metadata lacks plddt_mean")
    if parsed_ok.cif_plddt_mean.isna().any():
        raise RuntimeError(
            "PARSED_OK models without plddt_mean: "
            f"{sorted(parsed_ok.model_id[parsed_ok.cif_plddt_mean.isna()].astype(str))[:20]}"
        )
    low_plddt = frozenset(parsed_ok.model_id[parsed_ok.cif_plddt_mean < min_model_plddt].astype(str))
    # The run provenance goes to its own table (provenance_table), not to the published metadata.
    provenance = provenance_table(full_requested, batch_root if batch_root is not None else output_dir.parent)
    run_columns = [f"cif_{name}" for name in (*PROVENANCE_COLUMNS, *LEGACY_PROVENANCE_COLUMNS)]
    active = parsed_ok.loc[~parsed_ok.model_id.astype(str).isin(low_plddt)].drop(
        columns=[column for column in run_columns if column in parsed_ok]
    )
    active["final_status"] = "COMPLETE"
    active["warnings"] = ""
    active = active.sort_values("model_id").reset_index(drop=True)
    _assert_unique_model_ids(active, "active training universe")
    if not len(active):
        raise RuntimeError("active training universe must be non-empty")
    active_universe = universe_fingerprint(active.model_id)
    requested_lengths = {
        str(row.model_id): int(row.model_length)
        for row in selection[["model_id", "model_length"]].itertuples(index=False)
    }
    backbone_summary = _scan_backbones(backbone_dir, requested_lengths, set(active.model_id.astype(str)))
    download_path, parse_path = _state_paths(batch_root, download_state_path, parse_state_path)
    downloads = _read_optional_state(download_path, "downloads")
    parses = _read_optional_state(parse_path, "parses")
    exclusions = _typed_exclusions(_build_exclusions(full_requested, downloads, parses, low_plddt))
    if len(full_requested) != len(active) + len(exclusions):
        raise RuntimeError("requested != training_eligible + excluded")
    if set(exclusions.model_id.astype(str)) != (
        set(selection.model_id.astype(str)) - set(active.model_id.astype(str))
    ):
        raise RuntimeError("exclusions do not equal requested minus active")

    missing_compact = [column for column in COMPACT_COLUMNS if column not in active]
    if missing_compact:
        raise RuntimeError(f"CIF-only compact columns missing: {missing_compact}")
    compact = active.loc[:, COMPACT_COLUMNS].copy()
    if any(column.lower().startswith("pae_") for column in active.columns):
        raise RuntimeError("CIF-only output contains pae_ columns")

    output_dir.mkdir(parents=True, exist_ok=True)
    final_paths = {
        "full_parquet": output_dir / "afdb_cif_only_model_metadata_full.parquet",
        "compact_csv_gz": output_dir / "afdb_cif_only_model_metadata_compact.csv.gz",
        "contract": output_dir / "cif_only_export_contract.json",
        "exclusions_parquet": output_dir / "cif_only_exclusions.parquet",
        "exclusions_tsv_gz": output_dir / "cif_only_exclusions.tsv.gz",
        "provenance_parquet": output_dir / PROVENANCE_FILE,
    }
    temporary = {key: path.with_name(f".{path.name}.{os.getpid()}.tmp") for key, path in final_paths.items()}
    for path in temporary.values():
        path.unlink(missing_ok=True)
    try:
        write_parquet_with_universe(active, temporary["full_parquet"], active_universe, parent=parent)
        _write_csv_gzip(compact, temporary["compact_csv_gz"])
        pq.write_table(
            pa.Table.from_pandas(exclusions, schema=EXCLUSION_SCHEMA, preserve_index=False),
            temporary["exclusions_parquet"],
            compression="zstd",
        )
        _write_csv_gzip(exclusions, temporary["exclusions_tsv_gz"], sep="\t")
        pq.write_table(provenance, temporary["provenance_parquet"], compression="zstd")
        with gzip.open(temporary["compact_csv_gz"], "rt", encoding="utf-8") as handle:
            compact_rows = sum(1 for _ in handle) - 1
        if compact_rows != len(active):
            raise RuntimeError("compact CSV row count mismatch")
        download_success = int(
            full_requested.get("cif_download_state", pd.Series(dtype=str)).eq(DOWNLOADED).sum()
        )
        if len(downloads):
            download_success = int(downloads.state.eq(DOWNLOADED).sum())
        parsed_ok = int(full_requested.cif_parse_status.eq("PARSED_OK").sum())
        warnings = int(full_requested.cif_parse_status.eq("PARSED_WITH_WARNINGS").sum())
        parse_failures = int(full_requested.cif_parse_status.eq("PARSE_FAILED").sum())
        # Failed parses also have their row in a model shard (state PARSE_FAILED).
        parse_written = (
            int(parses.state.isin(["OUTPUT_WRITTEN", "PARSE_FAILED"]).sum())
            if len(parses)
            else parsed_ok + warnings
        )
        exclusion_counts = exclusions.exclusion_stage.value_counts().sort_index().to_dict()
        contract = {
            "schema_version": EXPORT_CONTRACT_SCHEMA_VERSION,
            "policy": EXPORT_POLICY,
            "min_model_plddt": min_model_plddt,
            "low_model_plddt_count": len(low_plddt),
            "requested_model_count": len(full_requested),
            "download_success_count": download_success,
            "download_failure_count": len(full_requested) - download_success,
            "parse_output_written_count": parse_written,
            "parsed_ok_count": parsed_ok,
            "parsed_with_warnings_count": warnings,
            "parse_failure_count": parse_failures,
            "training_eligible_count": len(active),
            "excluded_model_count": len(exclusions),
            "exclusion_counts_by_reason": exclusion_counts,
            "parent_and_active_universe_equal": parent == active_universe,
            "parent_universe": parent,
            "active_universe": active_universe,
            "outputs": {
                "full_parquet": {"rows": len(active), "sha256": sha256_file(temporary["full_parquet"])},
                "compact_csv_gz": {"rows": compact_rows, "sha256": sha256_file(temporary["compact_csv_gz"])},
                "exclusions_parquet": {
                    "rows": len(exclusions),
                    "sha256": sha256_file(temporary["exclusions_parquet"]),
                },
                "exclusions_tsv_gz": {
                    "rows": len(exclusions),
                    "sha256": sha256_file(temporary["exclusions_tsv_gz"]),
                },
            },
            # Not hashed here, so that the contract, like the outputs above, is the same for two
            # runs of the same batch; its sha256 is in batch_manifest.json.
            "provenance": {
                "path": PROVENANCE_FILE,
                "rows": provenance.num_rows,
                "columns": PROVENANCE_SCHEMA.names[1:],
                "paths_relative_to": "the batch root",
            },
            **backbone_summary,
        }
        write_json(temporary["contract"], contract)
        for key in (
            "full_parquet",
            "compact_csv_gz",
            "exclusions_parquet",
            "exclusions_tsv_gz",
            "provenance_parquet",
            "contract",
        ):
            os.replace(temporary[key], final_paths[key])
    finally:
        for path in temporary.values():
            path.unlink(missing_ok=True)
    return {
        "status": "PASS",
        "policy": EXPORT_POLICY,
        "min_model_plddt": min_model_plddt,
        "low_model_plddt_count": len(low_plddt),
        "requested_model_count": len(full_requested),
        "model_count": len(active),
        "unique_model_ids": int(active.model_id.nunique()),
        "excluded_model_count": len(exclusions),
        **backbone_summary,
        "universe": active_universe,
        **{key: str(path) for key, path in final_paths.items()},
    }


# Training backbones: canonical Step 3C shards -> deterministic shards of active models.
def _load_active_and_parent(
    active_metadata_path: Path,
    exclusions_path: Path | None,
) -> tuple[pd.DataFrame, dict[str, Any], dict[str, Any], set[str]]:
    # read_universe also rejects duplicate active model_ids.
    active_universe = read_universe(active_metadata_path)
    parent = read_universe(active_metadata_path, parent=True)
    if TRAINING_ORDER_COLUMN not in pq.read_schema(active_metadata_path).names:
        raise TrainingBackboneCompactionError(
            f"active metadata lacks {TRAINING_ORDER_COLUMN}: {active_metadata_path}"
        )
    active = pq.read_table(
        active_metadata_path, columns=[*MODEL_RECORD_FIELDS, TRAINING_ORDER_COLUMN]
    ).to_pandas()
    ranks = active[TRAINING_ORDER_COLUMN]
    if ranks.isna().any() or ranks.duplicated().any() or not pd.api.types.is_integer_dtype(ranks):
        raise TrainingBackboneCompactionError(
            f"active {TRAINING_ORDER_COLUMN} must be unique non-null integers: {active_metadata_path}"
        )
    requested = active.model_id.astype(str).tolist()
    if exclusions_path is not None:
        if not exclusions_path.is_file():
            raise TrainingBackboneCompactionError(f"exclusions Parquet absent: {exclusions_path}")
        requested += pq.read_table(exclusions_path, columns=["model_id"]).column(0).to_pylist()
    # Active plus excluded is the parent universe: no duplicate, no overlap, no missing model.
    try:
        assert_same_universe(parent, universe_fingerprint(requested), "active plus exclusions")
    except RuntimeError as exc:
        raise TrainingBackboneCompactionError(str(exc)) from exc
    return active, active_universe, parent, set(requested)


def compact_training_backbones(
    active_metadata_path: Path,
    canonical_backbone_dir: Path,
    output_dir: Path,
    *,
    exclusions_path: Path | None = None,
    training_models_per_backbone_shard: int = DEFAULT_TRAINING_MODELS_PER_SHARD,
) -> dict[str, Any]:
    active_metadata_path = active_metadata_path.expanduser().resolve()
    canonical_backbone_dir = canonical_backbone_dir.expanduser().resolve()
    output_dir = output_dir.expanduser().resolve()
    exclusions_path = exclusions_path.expanduser().resolve() if exclusions_path else None
    if type(training_models_per_backbone_shard) is not int or training_models_per_backbone_shard <= 0:
        raise TrainingBackboneCompactionError("training_models_per_backbone_shard must be a positive integer")
    active, active_universe, parent, parent_ids = _load_active_and_parent(
        active_metadata_path, exclusions_path
    )
    active_lengths = {
        str(row.model_id): int(row.model_length)
        for row in active[["model_id", "model_length"]].itertuples(index=False)
    }
    active_ids = set(active_lengths)
    ranked = active.assign(model_id=active.model_id.astype(str)).sort_values(TRAINING_ORDER_COLUMN)
    ordered_active_ids = ranked.model_id.tolist()
    rank_of = dict(
        zip(ordered_active_ids, ranked[TRAINING_ORDER_COLUMN].astype("int64").tolist(), strict=True)
    )
    shard_of = {
        model_id: index // training_models_per_backbone_shard
        for index, model_id in enumerate(ordered_active_ids)
    }

    paths = sorted(canonical_backbone_dir.glob("*.parquet"), key=lambda item: item.name)
    if not paths:
        raise TrainingBackboneCompactionError(f"no canonical backbone shards found: {canonical_backbone_dir}")
    locations: dict[str, tuple[Path, int]] = {}
    reference_schema: pa.Schema | None = None
    for path in paths:
        schema = pq.read_schema(path)
        _validate_backbone_schema(schema, path, TrainingBackboneCompactionError)
        if reference_schema is None:
            reference_schema = schema
        elif not schema.remove_metadata().equals(reference_schema.remove_metadata()):
            raise TrainingBackboneCompactionError(f"canonical backbone schema mismatch: {path}")
        table = pq.read_table(path, columns=["model_id", "backbone_schema_version", "plddt"])
        ids = table.column("model_id").to_pylist()
        versions = table.column("backbone_schema_version").to_pylist()
        plddt = table.column("plddt")
        for index, (raw_id, version) in enumerate(zip(ids, versions, strict=True)):
            model_id = str(raw_id)
            if model_id in locations:
                raise TrainingBackboneCompactionError(
                    f"duplicate model_id across canonical backbone shards: {model_id}"
                )
            if model_id not in parent_ids:
                raise TrainingBackboneCompactionError(
                    f"extra inactive model_id outside parent universe: {model_id}"
                )
            if type(version) is not int or version != BACKBONE_SCHEMA_VERSION:
                raise TrainingBackboneCompactionError(
                    f"wrong backbone schema version for {model_id}: {version!r}"
                )
            if model_id in active_ids and len(plddt[index].as_py()) != active_lengths[model_id]:
                raise TrainingBackboneCompactionError(f"active plddt length mismatch: {model_id}")
            locations[model_id] = (path, index)
    missing = sorted(active_ids - locations.keys())
    if missing:
        raise TrainingBackboneCompactionError(
            f"active model_id missing from canonical backbone shards: {missing[:20]}"
        )

    final_shards = output_dir / "training_backbone_shards"
    final_manifest = output_dir / "training_backbone_manifest.json"
    if final_shards.exists() or final_manifest.exists():
        raise TrainingBackboneCompactionError(f"training backbone outputs already exist under {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)
    staging = output_dir / f".training-backbone-compaction.{os.getpid()}.tmp"
    staging_shards = staging / "training_backbone_shards"
    staging_pieces = staging / "pieces"
    staging_manifest = staging / "training_backbone_manifest.json"
    if staging.exists():
        shutil.rmtree(staging)
    staging_shards.mkdir(parents=True)
    staging_pieces.mkdir()
    manifest_shards: list[dict[str, Any]] = []
    try:
        # The rank order scatters every training shard over the canonical shards: read each
        # canonical shard once and append its active rows to one piece file per training shard.
        by_path: dict[Path, dict[int, list[int]]] = defaultdict(lambda: defaultdict(list))
        for model_id in ordered_active_ids:
            path, row_index = locations[model_id]
            by_path[path][shard_of[model_id]].append(row_index)
        writers: dict[int, pq.ParquetWriter] = {}
        try:
            for path in sorted(by_path, key=lambda item: item.name):
                source = pq.read_table(path)
                for shard_number, indices in sorted(by_path[path].items()):
                    if shard_number not in writers:
                        writers[shard_number] = pq.ParquetWriter(
                            staging_pieces / f"{shard_number:05d}.parquet", source.schema
                        )
                    writers[shard_number].write_table(source.take(pa.array(sorted(indices), type=pa.int64())))
        finally:
            for writer in writers.values():
                writer.close()
        for shard_number, start in enumerate(
            range(0, len(ordered_active_ids), training_models_per_backbone_shard)
        ):
            shard_ids = ordered_active_ids[start : start + training_models_per_backbone_shard]
            piece_path = staging_pieces / f"{shard_number:05d}.parquet"
            combined = pq.read_table(piece_path)
            piece_path.unlink()
            combined_ids = combined.column("model_id").to_pylist()
            positions = {str(model_id): index for index, model_id in enumerate(combined_ids)}
            if len(positions) != len(combined_ids):
                raise TrainingBackboneCompactionError(
                    f"duplicate model_id while constructing training shard {shard_number}"
                )
            ordered = combined.take(
                pa.array([positions[model_id] for model_id in shard_ids], type=pa.int64())
            )
            output_path = staging_shards / f"backbone-{shard_number:05d}.parquet"
            pq.write_table(ordered, output_path, compression="zstd")
            observed_ids = pq.read_table(output_path, columns=["model_id"]).column(0).to_pylist()
            if [str(value) for value in observed_ids] != shard_ids:
                raise TrainingBackboneCompactionError(
                    f"training shard deterministic order mismatch: {output_path}"
                )
            manifest_shards.append(
                {
                    "path": f"training_backbone_shards/{output_path.name}",
                    "row_count": len(shard_ids),
                    "file_size_bytes": output_path.stat().st_size,
                    "sha256": sha256_file(output_path),
                    "global_rank_first": rank_of[shard_ids[0]],
                    "global_rank_last": rank_of[shard_ids[-1]],
                }
            )
        total_rows = sum(item["row_count"] for item in manifest_shards)
        if total_rows != active_universe["model_count"]:
            raise TrainingBackboneCompactionError(f"training shard row reconciliation failed: {total_rows}")
        manifest: dict[str, Any] = {
            "schema_version": MANIFEST_SCHEMA_VERSION,
            "active_model_count": active_universe["model_count"],
            "training_models_per_backbone_shard": training_models_per_backbone_shard,
            "shard_count": len(manifest_shards),
            "backbone_schema_version": BACKBONE_SCHEMA_VERSION,
            "plddt_dtype": "list<float32>",
            "coordinate_dtype": (
                str(reference_schema.field("ca_coords").type)
                if "ca_coords" in reference_schema.names
                else None
            ),
            "total_rows": total_rows,
            "unique_model_ids": len(ordered_active_ids),
            "active_universe": active_universe,
            "parent_universe": parent,
            "order_column": TRAINING_ORDER_COLUMN,
            "canonical_order": TRAINING_ORDER,
            "shards": manifest_shards,
        }
        write_json(staging_manifest, manifest)
        staging_pieces.rmdir()
        os.replace(staging_shards, final_shards)
        os.replace(staging_manifest, final_manifest)
        staging.rmdir()
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        if final_shards.exists() and not final_manifest.exists():
            shutil.rmtree(final_shards)
        raise
    return manifest
