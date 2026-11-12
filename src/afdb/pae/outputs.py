"""PAE Parquet outputs: the model and residue shards, the metadata table and its join with step 3.

The shard schemas are fixed; their fingerprints (sha256 of the serialized schema) are columns of
every model row. The metadata table has one row per manifest model: its download record, its
parse state and, for the parsed models, the model metrics (DuckDB over the committed model
shards). The joined table adds every scalar column of the step-3 metadata (a name the metadata
already has gets the step3c_ prefix) and the PAE/length reconciliation. Both tables carry the
universe fingerprint and have a CSV export; the four files are replaced together at the end.
"""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import duckdb
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from ..config import IntegrityError, sha256_file, temp_path
from ..export import LEGACY_PROVENANCE_COLUMNS, PROVENANCE_COLUMNS

PAE_SCHEMA_VERSION = 1
MODEL_ARROW_SCHEMA_VERSION = 1
RESIDUE_ARROW_SCHEMA_VERSION = 1
# The sequence-separation bands (name, lowest and highest |i - j|) and the thresholds (A) of the
# fractions: of the whole matrix, and of the off-diagonal, the bands and the long range.
SEPARATION = (
    ("sep_0", 0, 0),
    ("sep_1_2", 1, 2),
    ("sep_3_5", 3, 5),
    ("sep_6_11", 6, 11),
    ("sep_12_23", 12, 23),
    ("sep_24_47", 24, 47),
    ("sep_48_95", 48, 95),
    ("sep_96_191", 96, 191),
    ("sep_192_plus", 192, 10**12),
)
THRESHOLDS = (2, 5, 10, 15, 20, 25, 30)
BAND_THRESHOLDS = (5, 10, 15, 20)
RESIDUE_ARRAY_FIELDS = (
    "row_mean_pae",
    "row_min_pae",
    "row_fraction_le_5",
    "row_fraction_le_10",
    "row_fraction_le_15",
    "column_mean_pae",
    "column_min_pae",
    "column_fraction_le_5",
    "column_fraction_le_10",
    "column_fraction_le_15",
)
# Provenance columns of a model row; the model shards' other columns are the PAE metrics.
MODEL_PROVENANCE = (
    ("model_id", pa.string()),
    ("model_version", pa.string()),
    ("pae_schema_version", pa.int16()),
    ("model_arrow_schema_version", pa.int16()),
    ("residue_arrow_schema_version", pa.int16()),
    ("model_schema_fingerprint", pa.string()),
    ("residue_schema_fingerprint", pa.string()),
    ("step4c_pipeline_version", pa.string()),
    ("pae_n_res", pa.int32()),
    ("pae_n_values", pa.int64()),
    ("pae_matrix_square", pa.bool_()),
    ("pae_top_level_format", pa.string()),
    ("max_predicted_aligned_error", pa.float64()),
    ("expected_length", pa.int32()),
    ("input_local_path", pa.string()),
    ("input_gzip_bytes", pa.int64()),
    ("input_gzip_sha256", pa.string()),
    ("input_raw_bytes", pa.int64()),
    ("input_raw_sha256", pa.string()),
    ("step4b_download_state", pa.string()),
    ("step4b_max_pae", pa.float64()),
)


def _model_fields() -> list[pa.Field]:
    """Non-null provenance and counts, then the nullable float metrics, in the historical order."""
    fields = [pa.field(name, kind, nullable=False) for name, kind in MODEL_PROVENANCE]
    floats = [
        "pae_min",
        "pae_max_observed",
        "pae_mean",
        "pae_std",
        "pae_upper_triangle_mean",
        "pae_lower_triangle_mean",
        "pae_upper_lower_mean_difference",
        "parse_elapsed_seconds",
        "pae_q05",
        "pae_q10",
        "pae_q25",
        "pae_median",
        "pae_q75",
        "pae_q90",
        "pae_q95",
        "pae_q99",
    ]
    floats += [f"fraction_pae_le_{value}" for value in THRESHOLDS]
    floats += [f"fraction_offdiag_pae_le_{value}" for value in BAND_THRESHOLDS]
    for prefix in ("pae_diagonal_", "pae_offdiag_", *(f"pae_{name}_" for name, _, _ in SEPARATION)):
        fields.append(pa.field(prefix + "count", pa.int64(), nullable=False))
        floats += [prefix + suffix for suffix in ("mean", "std", "min", "max")]
        if prefix.startswith("pae_sep_"):
            floats += [f"{prefix}fraction_le_{value}" for value in BAND_THRESHOLDS]
    fields.append(pa.field("pae_long_range_count", pa.int64(), nullable=False))
    floats += [f"pae_long_range_{suffix}" for suffix in ("mean", "std", "min", "max", "q25", "median", "q75")]
    floats += [f"pae_long_range_fraction_le_{value}" for value in BAND_THRESHOLDS]
    return fields + [pa.field(name, pa.float64()) for name in floats]


def _schema(fields: list[pa.Field], kind: str, version: int) -> pa.Schema:
    return pa.schema(
        fields,
        metadata={
            b"step": b"4C",
            b"kind": kind.encode(),
            b"arrow_schema_version": str(version).encode(),
            b"pae_schema_version": str(PAE_SCHEMA_VERSION).encode(),
        },
    )


MODEL_SCHEMA = _schema(_model_fields(), "model", MODEL_ARROW_SCHEMA_VERSION)
RESIDUE_SCHEMA = _schema(
    [
        pa.field("model_id", pa.string(), nullable=False),
        pa.field("pae_schema_version", pa.int16(), nullable=False),
        pa.field("residue_arrow_schema_version", pa.int16(), nullable=False),
        pa.field("pae_n_res", pa.int32(), nullable=False),
        *[
            pa.field(name, pa.list_(pa.field("element", pa.float32())), nullable=False)
            for name in RESIDUE_ARRAY_FIELDS
        ],
    ],
    "residue",
    RESIDUE_ARROW_SCHEMA_VERSION,
)
MODEL_SCHEMA_FINGERPRINT = hashlib.sha256(MODEL_SCHEMA.serialize().to_pybytes()).hexdigest()
RESIDUE_SCHEMA_FINGERPRINT = hashlib.sha256(RESIDUE_SCHEMA.serialize().to_pybytes()).hexdigest()
# The model columns left out of the metadata table: the base table has them (or their download value).
_BASE_DUPLICATES = (
    "model_id",
    "model_version",
    "expected_length",
    "input_local_path",
    "input_gzip_bytes",
    "input_gzip_sha256",
    "input_raw_bytes",
    "input_raw_sha256",
    "step4b_download_state",
    "step4b_max_pae",
)
# Model columns of the shards left out of the metadata and joined tables (pae_manifest.json hashes
# them) because they change from one run to the next: the parse time of each model. It stays in
# the model shards and, as elapsed, in the parse state.
RUN_COLUMNS = ("parse_elapsed_seconds",)


def _table(rows: list[Mapping[str, Any]], schema: pa.Schema) -> pa.Table:
    table = pa.Table.from_pylist(rows, schema=schema)
    nulls = [
        field.name
        for field, column in zip(schema, table.columns, strict=True)
        if not field.nullable and column.null_count
    ]
    if nulls:
        raise IntegrityError(f"null values in the non-null PAE columns {nulls}")
    return table


def generation_id_of(model_ids: list[str], pipeline_versions: set[str]) -> str:
    """The id of a shard generation: 32 hex digits of the sha256 of the parser version and the
    sorted model_ids, so that two runs that parse the same models write the same ids."""
    if len(pipeline_versions) != 1:
        raise IntegrityError(f"one PAE shard generation holds several parser versions: {pipeline_versions}")
    document = {"pipeline_version": next(iter(pipeline_versions)), "model_ids": sorted(model_ids)}
    return hashlib.sha256(json.dumps(document, sort_keys=True).encode()).hexdigest()[:32]


def write_shards(
    model_rows: list[dict], residue_rows: list[dict], model_dir: Path, residue_dir: Path, batch_id: str
) -> dict[str, Any]:
    """Write one model shard and one residue shard (new names, atomic); returns their record."""
    ids = [row["model_id"] for row in model_rows]
    if len(set(ids)) != len(ids) or sorted(row["model_id"] for row in residue_rows) != sorted(ids):
        raise IntegrityError("the model and residue rows of a PAE shard differ or repeat models")
    for row in residue_rows:
        if any(len(row[name]) != row["pae_n_res"] for name in RESIDUE_ARRAY_FIELDS):
            raise IntegrityError(f"residue arrays of {row['model_id']} do not have pae_n_res values")
    generation_id = generation_id_of(ids, {row["step4c_pipeline_version"] for row in model_rows})
    record = {"generation_id": generation_id, "batch_id": batch_id, "row_count": len(ids), "model_ids": ids}
    for kind, rows, schema, directory in (
        ("model", model_rows, MODEL_SCHEMA, model_dir),
        ("residue", residue_rows, RESIDUE_SCHEMA, residue_dir),
    ):
        path = directory / f"batch-{batch_id}-generation-{generation_id}-{kind}.parquet"
        directory.mkdir(parents=True, exist_ok=True)
        temporary = directory / f".{path.name}.part"
        try:
            pq.write_table(_table(rows, schema), temporary, compression="zstd")
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)
        record[f"{kind}_path"], record[f"{kind}_sha256"] = str(path), sha256_file(path)
    return record


def remove_orphan_shards(directories: tuple[Path, ...], committed: set[str]) -> list[str]:
    """Delete shard files (and temporaries) that no committed generation of the state records."""
    removed = []
    for directory in directories:
        for path in sorted(directory.glob("*")) if directory.is_dir() else []:
            if (
                path.is_file()
                and str(path) not in committed
                and (path.name.startswith(".") or path.name.startswith("batch-"))
            ):
                path.unlink()
                removed.append(str(path))
    return removed


def _quote(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def _sql(value: str | Path) -> str:
    return "'" + str(value).replace("'", "''") + "'"


def scalar_columns(path: Path) -> list[str]:
    """The step-3 columns that are not nested (lists, structs, maps: the backbone and vectors),
    without the run provenance of the step-3 parse (parse times, CIF paths: afdb.export
    PROVENANCE_COLUMNS and LEGACY_PROVENANCE_COLUMNS), which the published step-3 metadata leaves
    out too."""
    run_columns = {*PROVENANCE_COLUMNS, *LEGACY_PROVENANCE_COLUMNS}
    return [
        field.name
        for field in pq.read_schema(path)
        if not pa.types.is_nested(field.type) and field.name not in run_columns
    ]


def _base(data: pd.DataFrame, state_rows: pd.DataFrame, root: Path | None = None) -> pd.DataFrame:
    """Download record (step4b_*) and parse state (pae_parse_*, step4c_*) of every manifest model.

    step4b_local_path is relative to root (the batch root) when given; the parse time of the
    state (elapsed) is left out, as the other run-dependent values."""
    base = data[
        [
            "model_id",
            "model_version",
            "expected_length",
            "local_path",
            "gzip_bytes",
            "gzip_sha256",
            "raw_bytes",
            "raw_sha256",
            "pae_n_res",
            "pae_n_values",
            "max_pae",
            "state",
        ]
    ].rename(
        columns={
            "state": "step4b_download_state",
            "local_path": "step4b_local_path",
            "gzip_bytes": "step4b_gzip_bytes",
            "gzip_sha256": "step4b_gzip_sha256",
            "raw_bytes": "step4b_raw_bytes",
            "raw_sha256": "step4b_raw_sha256",
            "pae_n_res": "step4b_pae_n_res",
            "pae_n_values": "step4b_pae_n_values",
            "max_pae": "step4b_max_pae",
        }
    )
    if root is not None:
        base["step4b_local_path"] = [
            None if value is None or pd.isna(value) else Path(os.path.relpath(str(value), root)).as_posix()
            for value in base.step4b_local_path
        ]
    state = state_rows[["model_id", "state", "generation_id", "error_code", "error_message"]].rename(
        columns={
            "state": "pae_parse_state",
            "generation_id": "step4c_generation_id",
            "error_code": "pae_parse_reason_code",
            "error_message": "pae_parse_error",
        }
    )
    merged = base.merge(state, on="model_id", how="inner", validate="one_to_one")
    for name in ("pae_parse_state", "step4c_generation_id", "pae_parse_reason_code", "pae_parse_error"):
        merged[name] = merged[name].astype("string")
    return merged


def build_outputs(
    paths: Mapping[str, Path],
    data: pd.DataFrame,
    state_rows: pd.DataFrame,
    model_shards: list[str],
    cif_path: Path,
    universe: Mapping[str, Any],
    root: Path | None = None,
) -> None:
    """Write the metadata and joined tables and their CSV exports, then replace the four files.

    Their content depends on the data only, not on the run: no parse times (RUN_COLUMNS, the
    state's elapsed), no step-3 run provenance, deterministic generation ids and, with root (the
    batch root), step4b_local_path relative to it."""
    if not model_shards:
        raise IntegrityError("no committed PAE model shard: nothing to join")
    targets = {
        key: paths[key]
        for key in (
            "output_metadata_parquet",
            "output_metadata_csv",
            "output_join_parquet",
            "output_join_csv",
        )
    }
    for target in targets.values():
        for stale in target.parent.glob(f".{target.name}.*.tmp"):
            stale.unlink()
    staged = {key: temp_path(target) for key, target in targets.items()}
    base = temp_path(targets["output_metadata_parquet"])
    kv = f"KV_METADATA {{'afdb.universe': {_sql(json.dumps(dict(universe), sort_keys=True))}}}"
    metadata, joined = staged["output_metadata_parquet"], staged["output_join_parquet"]
    try:
        _base(data, state_rows, root).to_parquet(base, index=False, compression="zstd")
        shards = ",".join(_sql(path) for path in model_shards)
        connection = duckdb.connect()
        try:
            connection.execute(f"""COPY (
                SELECT b.*, m.* EXCLUDE ({",".join(_BASE_DUPLICATES + RUN_COLUMNS)})
                FROM read_parquet({_sql(base)}) b LEFT JOIN read_parquet([{shards}]) m USING(model_id)
                ORDER BY model_id) TO {_sql(metadata)} (FORMAT PARQUET, COMPRESSION ZSTD, {kv})""")
            names = set(pq.read_schema(metadata).names)
            step3 = {
                name: f"step3c_{name}" if name in names else name
                for name in scalar_columns(cif_path)
                if name != "model_id"
            }
            projection = ",\n".join(f"c.{_quote(name)} AS {_quote(alias)}" for name, alias in step3.items())
            length, coordinate, chains, monomer = (
                _quote(step3.get(name, name))
                for name in (
                    "model_length",
                    "coordinate_sequence_length",
                    "n_polymer_chains",
                    "monomer_candidate_strict",
                )
            )
            connection.execute(f"""COPY (
                WITH joined AS (
                  SELECT m.*, {projection}
                  FROM read_parquet({_sql(metadata)}) m
                  INNER JOIN read_parquet({_sql(cif_path)}) c USING(model_id))
                SELECT *,
                  pae_n_res - {length} AS pae_n_res_minus_model_length,
                  pae_n_res - {coordinate} AS pae_n_res_minus_coordinate_sequence_length,
                  CASE WHEN pae_n_res IS NULL THEN 'NOT_EVALUABLE'
                    WHEN {coordinate} IS NOT NULL AND pae_n_res={coordinate} THEN 'EXACT_COORDINATE_LENGTH'
                    WHEN {chains}>1 AND {monomer}=false AND {length}>0 AND pae_n_res % {length}=0
                      THEN 'MULTICHAIN_MULTIPLE_EXPLAINED'
                    ELSE 'MISMATCH' END AS pae_reconciliation_status,
                  CASE WHEN pae_n_res IS NULL OR {length} IS NULL THEN 'NOT_EVALUABLE'
                    WHEN pae_n_res={length} THEN 'EXACT_MODEL_LENGTH' ELSE 'MISMATCH' END
                    AS pae_model_length_comparison_status,
                  CASE WHEN pae_n_res IS NULL OR {coordinate} IS NULL THEN 'NOT_EVALUABLE'
                    WHEN pae_n_res={coordinate} THEN 'EXACT_COORDINATE_LENGTH' ELSE 'MISMATCH' END
                    AS pae_coordinate_length_comparison_status,
                  pae_n_res / NULLIF({length},0) AS pae_chain_multiple,
                  pae_parse_state='OUTPUT_WRITTEN' AND pae_n_res={coordinate} AS pae_analytical_success
                FROM joined ORDER BY model_id) TO {_sql(joined)} (FORMAT PARQUET, COMPRESSION ZSTD, {kv})""")
            for table, csv in ((metadata, "output_metadata_csv"), (joined, "output_join_csv")):
                connection.execute(
                    f"COPY (SELECT * FROM read_parquet({_sql(table)})) "
                    f"TO {_sql(staged[csv])} (FORMAT CSV, HEADER, DELIMITER ',')"
                )
        finally:
            connection.close()
        expected = set(data.model_id)
        for table in (metadata, joined):
            ids = pq.read_table(table, columns=["model_id"]).column(0).to_pylist()
            if len(ids) != len(expected) or set(ids) != expected:
                raise IntegrityError(f"the PAE output {table.name} does not hold each manifest model once")
        for key, target in targets.items():
            os.replace(staged[key], target)
    finally:
        base.unlink(missing_ok=True)
        for temporary in staged.values():
            temporary.unlink(missing_ok=True)
