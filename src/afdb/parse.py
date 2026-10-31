from __future__ import annotations

import gzip
import hashlib
import json
import math
import multiprocessing as mp
import os
import re
import resource
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import gemmi
import numpy as np
import pandas as pd
import psutil
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from tqdm import tqdm

from .config import ConfigurationError, PreflightBlocked, sha256_file
from .dssp import WARNING_STATUSES as DSSP_WARNING_STATUSES
from .dssp import assign as assign_dssp
from .dssp import settings as dssp_settings
from .geometry import (
    AA,
    C_N_RANGE,
    CA_CA_RANGE,
    backbone_metrics,
    category_rows,
    clean,
    compactness,
    extract_modelcif_metadata,
    pipe,
    plddt_local_map,
    plddt_summary,
)
from .state import DownloadState, ParseState, assert_run_lock, parse_outcome_count, transaction
from .universe import (
    MODEL_RECORD_FIELDS,
    assert_same_records,
    assert_same_universe,
    read_universe,
    universe_fingerprint,
    write_parquet_with_universe,
)
from .versions import BACKBONE_SCHEMA_VERSION, MODEL_SCHEMA_VERSION, PARSER_VERSION

BACKBONE_PLDDT_ARROW_TYPE = pa.list_(pa.float32())
# N/CA/C/O coordinates are stored as list<list<output.coordinate_dtype>>; torsions and
# metrics are computed in float64 before the cast.
COORDINATE_FIELDS = ("n_coords", "ca_coords", "c_coords", "o_coords")
COORDINATE_DTYPES = {"float32": pa.float32(), "float64": pa.float64()}
DEFAULT_COORDINATE_DTYPE = "float32"
# The DSSP fields are null when DSSP fails, so a shard may hold no value to infer their type from.
DSSP_ARROW_TYPES = {
    "dssp_ss8": pa.string(),
    "dssp_fraction_helix": pa.float64(),
    "dssp_fraction_strand": pa.float64(),
    "dssp_fraction_coil": pa.float64(),
    "dssp_status": pa.string(),
    "dssp_version": pa.string(),
}
MODEL_RE = re.compile(r"^AF-(?P<accession>.+)-F(?P<fragment>[1-9][0-9]*)$")


def coordinate_arrow_type(dtype: str = DEFAULT_COORDINATE_DTYPE) -> pa.DataType:
    if dtype not in COORDINATE_DTYPES:
        raise ConfigurationError(
            f"output.coordinate_dtype must be {' or '.join(sorted(COORDINATE_DTYPES))}: {dtype!r}"
        )
    return pa.list_(pa.list_(COORDINATE_DTYPES[dtype]))


# Canonical Step 3C layout.
def model_shards_dir(root: Path) -> Path:
    return Path(root) / "data/parquet/step3c/model_shards"


def backbone_shards_dir(root: Path) -> Path:
    return Path(root) / "data/parquet/step3c/backbone_shards"


def full_model_metadata_path(root: Path) -> Path:
    return Path(root) / "data/parquet/step3c_model_metadata.parquet"


def exports_dir(root: Path) -> Path:
    return Path(root) / "data/exports"


def parse_state_path(root: Path) -> Path:
    return Path(root) / "state/step3c/parse_state.sqlite"


def require_model_shards(root: Path, pattern: str = "part-*.parquet") -> list[Path]:
    directory = model_shards_dir(root)
    paths = sorted(directory.glob(pattern))
    if not paths:
        raise RuntimeError(
            "phase=step3c_consolidation; artifact_type=model_shards; "
            f"path={directory}; pattern={pattern}; cause=no model shards found"
        )
    return paths


def require_backbone_shards(
    root: Path, *, expected_count: int, pattern: str = "part-*.parquet"
) -> list[Path]:
    directory = backbone_shards_dir(root)
    paths = sorted(directory.glob(pattern))
    if expected_count > 0 and not paths:
        raise RuntimeError(
            "phase=step3c_consolidation; artifact_type=backbone_shards; "
            f"path={directory}; pattern={pattern}; expected_count={expected_count}; "
            "cause=no backbone shards found"
        )
    return paths


# Atomic writers and shards.
def _atomic(path: Path, write):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
    try:
        write(tmp)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def atomic_text(path: Path, text: str):
    _atomic(path, lambda tmp: tmp.write_text(text, encoding="utf-8"))


def atomic_json(path, obj):
    atomic_text(path, json.dumps(obj, indent=2, sort_keys=True, default=str) + "\n")


def atomic_csv(frame, path):
    _atomic(
        path, lambda tmp: frame.to_csv(tmp, index=False, encoding="utf-8", na_rep="", lineterminator="\n")
    )


def atomic_frame(frame, path):
    _atomic(path, lambda tmp: frame.to_parquet(tmp, index=False, compression="zstd"))


def _shard_columns(layouts) -> list[str]:
    """Union of the column lists in layouts, in an order that does not depend on theirs.

    The widest layout leads, then the columns only narrower ones hold: a parsed model's row has
    every key of a PARSE_FAILED row but error_type and error_message, so a shard keeps the parsed
    models' column order whatever model comes first. Parsed rows differ too: a global QA alias
    (qa_global_iptm, say) is a key only of the models whose CIF has that metric. Ties are broken
    by the column names.
    """
    distinct = sorted({tuple(keys) for keys in layouts}, key=lambda keys: (-len(keys), keys))
    return list(dict.fromkeys(name for keys in distinct for name in keys))


def atomic_parquet(rows, path: Path, compression="zstd", coordinate_dtype=DEFAULT_COORDINATE_DTYPE):
    coordinate_type = coordinate_arrow_type(coordinate_dtype)
    versions = {r.get("model_schema_version") for r in rows if r.get("model_schema_version") is not None}
    backbone_versions = {
        r.get("backbone_schema_version") for r in rows if r.get("backbone_schema_version") is not None
    }
    if versions and versions != {MODEL_SCHEMA_VERSION}:
        raise RuntimeError(f"MODEL_SCHEMA_VERSION_MISMATCH {versions}")
    if backbone_versions and backbone_versions != {BACKBONE_SCHEMA_VERSION}:
        raise RuntimeError(f"BACKBONE_SCHEMA_VERSION_MISMATCH {backbone_versions}")
    if path.is_file():
        prior_schema = pq.read_schema(path)
        prior = pq.read_table(path, columns=["model_schema_version"]).column(0).to_pylist()
        if set(prior) != {MODEL_SCHEMA_VERSION}:
            raise RuntimeError("REFUSE_TO_MIX_OLD_SCHEMA_SHARD")
        if "plddt" in prior_schema.names and pa.types.is_list(prior_schema.field("plddt").type):
            prior_backbone = pq.read_table(path, columns=["backbone_schema_version"]).column(0).to_pylist()
            if set(prior_backbone) != {BACKBONE_SCHEMA_VERSION}:
                raise RuntimeError("REFUSE_TO_MIX_OLD_BACKBONE_SCHEMA_SHARD")
            if prior_schema.field("plddt").type != BACKBONE_PLDDT_ARROW_TYPE:
                raise RuntimeError("REFUSE_TO_MIX_OLD_PLDDT_DTYPE_SHARD")
            if any(
                name in prior_schema.names and prior_schema.field(name).type != coordinate_type
                for name in COORDINATE_FIELDS
            ):
                raise RuntimeError("REFUSE_TO_MIX_OLD_COORDINATE_DTYPE_SHARD")

    def write(tmp):
        # The columns of every row, not of the first one only (Table.from_pylist): a shard whose
        # first model failed to parse lost the metric columns of all its other models, and one
        # whose first model had no ipTM lost the qa_global_iptm of the others. A key a row lacks
        # is null; the types are inferred from all the rows, as before.
        names = _shard_columns(rows)
        table = pa.Table.from_arrays([[row.get(name) for row in rows] for name in names], names=names)
        if "plddt" in table.column_names and pa.types.is_list(table.schema.field("plddt").type):
            plddt = pa.array([row.get("plddt") for row in rows], type=BACKBONE_PLDDT_ARROW_TYPE)
            index = table.schema.get_field_index("plddt")
            table = table.set_column(index, pa.field("plddt", BACKBONE_PLDDT_ARROW_TYPE), plddt)
        for name in COORDINATE_FIELDS:
            if name in table.column_names:
                coords = pa.array([row.get(name) for row in rows], type=coordinate_type)
                table = table.set_column(
                    table.schema.get_field_index(name), pa.field(name, coordinate_type), coords
                )
        for name, arrow_type in DSSP_ARROW_TYPES.items():
            if name in table.column_names:
                values = pa.array([row.get(name) for row in rows], type=arrow_type)
                table = table.set_column(
                    table.schema.get_field_index(name), pa.field(name, arrow_type), values
                )
        pq.write_table(table, tmp, compression=compression)
        if pq.read_metadata(tmp).num_rows != len(rows):
            raise RuntimeError("PARQUET_ROW_COUNT_MISMATCH")

    _atomic(path, write)
    return path


def drop_models_from_shard(path: Path, model_ids, compression="zstd") -> int:
    """Rewrite a shard without model_ids, or remove it when nothing else is left; returns the rows dropped."""
    if not path.is_file():
        return 0
    table = pq.read_table(path)
    drop = pc.is_in(
        table.column("model_id"), value_set=pa.array(sorted(str(x) for x in model_ids), type=pa.string())
    )
    kept = table.filter(pc.invert(drop))
    dropped = table.num_rows - kept.num_rows
    if dropped and kept.num_rows:
        _atomic(path, lambda tmp: pq.write_table(kept, tmp, compression=compression))
    elif dropped:
        path.unlink()
    return dropped


def read_shards(paths):
    paths = [Path(x) for x in paths if Path(x).is_file()]
    if not paths:
        return pd.DataFrame()
    tables = [pq.read_table(x) for x in paths]
    # One Arrow schema for every shard, then one conversion: a column that a shard lacks or holds
    # only nulls of (Arrow type null) takes the type of the other shards, explicitly, instead of
    # pandas guessing the dtypes of a concatenation with empty or all-NA columns.
    frame = pa.concat_tables(tables, promote_options="permissive").to_pandas()
    # Shards may hold different columns (one of failed models only has fewer); the column order
    # must not depend on which shard comes first.
    columns = _shard_columns(t.column_names for t in tables)
    return frame if list(frame.columns) == columns else frame.loc[:, columns]


# Per-residue arrays of a backbone row: all as long as residue_letters_1 (and dssp_ss8 when set).
BACKBONE_ARRAY_FIELDS = (
    "chain_ids",
    "label_seq_ids",
    "auth_seq_ids",
    "insertion_codes",
    "residue_names_3",
    "plddt",
    "n_coords",
    "ca_coords",
    "c_coords",
    "o_coords",
    "atom_masks",
    "backbone_complete_mask",
    "segment_ids",
    "phi",
    "psi",
    "omega",
)
BACKBONE_SCAN_COLUMNS = ("model_id", "backbone_schema_version", "residue_letters_1", *BACKBONE_ARRAY_FIELDS)
BACKBONE_SCAN_BATCH_ROWS = 256


def _lengths(values: pa.Array) -> np.ndarray:
    """Lengths of list or string values; -1 for a null."""
    if pa.types.is_null(values.type):  # a column without any value (dssp_ss8 when DSSP is off)
        return np.full(len(values), -1, dtype=np.int64)
    length = pc.list_value_length(values) if pa.types.is_list(values.type) else pc.utf8_length(values)
    return pc.fill_null(length, -1).to_numpy(zero_copy_only=False).astype(np.int64)


def _rows_with_inner_width(values: pa.Array, width: int) -> np.ndarray:
    """Rows of a list<list> array with an inner list not of the given width (or null)."""
    bad = np.zeros(len(values), dtype=bool)
    inner = _lengths(pc.list_flatten(values)) != width
    if inner.any():
        parents = pc.list_parent_indices(values).to_numpy(zero_copy_only=False)
        bad[np.unique(parents[inner])] = True
    return bad


def validate_backbone(batch: pa.RecordBatch | pa.Table) -> bool:
    """Array lengths and coordinate and mask widths of backbone rows, in Arrow (no row copies).

    The first failing row raises, with the first failing check in this order: equal per-residue
    array lengths, the sequence length, the DSSP string length, coordinate widths (3), atom mask
    widths (4).
    """
    if isinstance(batch, pa.Table):
        for part in batch.to_batches():
            validate_backbone(part)
        return True
    if not batch.num_rows:
        return True
    ids = batch.column("model_id").to_pylist()
    n = _lengths(batch.column(BACKBONE_ARRAY_FIELDS[0]))
    arrays = n < 0
    for name in BACKBONE_ARRAY_FIELDS[1:]:
        arrays |= _lengths(batch.column(name)) != n
    sequence = _lengths(batch.column("residue_letters_1")) != n
    dssp = np.zeros(batch.num_rows, dtype=bool)
    if "dssp_ss8" in batch.schema.names:
        lengths = _lengths(batch.column("dssp_ss8"))
        dssp = (lengths >= 0) & (lengths != n)
    coordinates = np.zeros(batch.num_rows, dtype=bool)
    for name in COORDINATE_FIELDS:
        coordinates |= _rows_with_inner_width(batch.column(name), 3)
    masks = _rows_with_inner_width(batch.column("atom_masks"), 4)
    checks = (
        (arrays, lambda i: f"BACKBONE_ARRAY_LENGTH_MISMATCH {ids[i]}"),
        (sequence, lambda i: "BACKBONE_SEQUENCE_LENGTH_MISMATCH"),
        (dssp, lambda i: f"BACKBONE_DSSP_LENGTH_MISMATCH {ids[i]}"),
        (coordinates, lambda i: "COORDINATE_WIDTH_MISMATCH"),
        (masks, lambda i: "MASK_WIDTH_MISMATCH"),
    )
    failing = np.logical_or.reduce([bad for bad, _ in checks])
    if failing.any():
        row = int(np.argmax(failing))
        raise ValueError(next(message(row) for bad, message in checks if bad[row]))
    return True


def scan_backbone_shards(paths) -> dict[str, Any]:
    """Validate the backbone shards one record batch at a time, without loading the batch's
    backbones into memory: validate_backbone on every row, one row per model_id (a duplicate
    fails, as it does in the export), and the backbone schema versions present."""
    seen: set[str] = set()
    versions: set[int] = set()
    rows = 0
    for path in paths:
        names = pq.read_schema(path).names
        missing = [name for name in BACKBONE_SCAN_COLUMNS if name not in names]
        if missing:
            raise ValueError(f"BACKBONE_COLUMNS_MISSING {missing}: {path}")
        columns = [*BACKBONE_SCAN_COLUMNS, *(["dssp_ss8"] if "dssp_ss8" in names else [])]
        for batch in pq.ParquetFile(path).iter_batches(batch_size=BACKBONE_SCAN_BATCH_ROWS, columns=columns):
            validate_backbone(batch)
            for model_id in batch.column("model_id").to_pylist():
                if str(model_id) in seen:
                    raise RuntimeError(
                        f"Step 3 parse full output: duplicate model_id in backbone shards: {model_id}"
                    )
                seen.add(str(model_id))
            versions.update(
                int(v) for v in batch.column("backbone_schema_version").to_pylist() if v is not None
            )
            rows += batch.num_rows
        # The allocator (mimalloc by default) would otherwise keep the freed pages of every shard.
        pa.default_memory_pool().release_unused()
    return {"rows": rows, "schema_versions": versions}


# Model ID-derived fields, set at consolidation.
def derived_id(model_id, accession):
    if model_id is None or pd.isna(model_id):
        return {
            "is_opaque": None,
            "model_id_pattern_valid": None,
            "model_fragment_ordinal": None,
            "is_f1_model": None,
        }
    match = MODEL_RE.fullmatch(str(model_id))
    if not match:
        return {
            "is_opaque": True,
            "model_id_pattern_valid": False,
            "model_fragment_ordinal": None,
            "is_f1_model": None,
        }
    fragment = int(match.group("fragment"))
    valid = accession is not None and not pd.isna(accession) and match.group("accession") == str(accession)
    return {
        "is_opaque": False,
        "model_id_pattern_valid": bool(valid),
        "model_fragment_ordinal": fragment,
        "is_f1_model": fragment == 1,
    }


def derive_model_fields(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    derived = [derived_id(mid, acc) for mid, acc in zip(out.model_id, out.accession, strict=True)]
    for key in ["is_opaque", "model_id_pattern_valid", "model_fragment_ordinal", "is_f1_model"]:
        out[key] = [x[key] for x in derived]
    if out.model_id.notna().any() and (
        out.loc[out.model_id.notna(), "is_opaque"].isna().any()
        or out.loc[out.model_id.notna(), "model_id_pattern_valid"].isna().any()
    ):
        raise ValueError("NULL_DERIVED_ID_FIELD")
    return out


# Gemmi reading and residue extraction.
def read_document(path: Path):
    if path.name.endswith(".gz"):
        with gzip.open(path, "rt", encoding="utf-8") as handle:
            return gemmi.cif.read_string(handle.read())
    return gemmi.cif.read(str(path))


def as_float(value, default=float("nan")):
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def alt_rank(value: str | None):
    return (0, "") if not value else ((1, "A") if value == "A" else (2, value))


def extract_residues(block) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    rows = category_rows(block, "_atom_site.")
    chosen = {}
    all_alt = hydrogen = nan_count = inf_count = zero_occ = 0
    occupancies = []
    duplicate_atom = 0
    nonpoly_res = set()
    water = set()
    model_ids = set()
    auth_chains = []
    for row in rows:
        model = row.get("pdbx_PDB_model_num") or "1"
        model_ids.add(model)
        element = (row.get("type_symbol") or "").upper()
        hydrogen += element in {"H", "D"}
        occ = as_float(row.get("occupancy"))
        occupancies.append(occ)
        zero_occ += math.isfinite(occ) and occ == 0
        xyz = [as_float(row.get("Cartn_x")), as_float(row.get("Cartn_y")), as_float(row.get("Cartn_z"))]
        nan_count += sum(math.isnan(x) for x in xyz)
        inf_count += sum(math.isinf(x) for x in xyz)
        alt = row.get("label_alt_id")
        all_alt += bool(alt)
        label_seq = row.get("label_seq_id")
        comp = row.get("label_comp_id") or "UNK"
        chain = row.get("label_asym_id") or ""
        auth_chains.append(row.get("auth_asym_id"))
        if label_seq is None:
            key = (model, chain, row.get("auth_seq_id"), comp)
            (water if comp in {"HOH", "WAT", "DOD"} else nonpoly_res).add(key)
            continue
        try:
            label_seq_i = int(label_seq)
        except ValueError:
            continue
        ins = row.get("pdbx_PDB_ins_code") or ""
        atom_name = row.get("label_atom_id") or row.get("auth_atom_id") or ""
        atom_key = (model, chain, label_seq_i, ins, atom_name)
        candidate = {
            "model": model,
            "chain": chain,
            "label_seq": label_seq_i,
            "ins": ins,
            "name": comp,
            "auth_seq": row.get("auth_seq_id") or str(label_seq_i),
            "auth_chain": row.get("auth_asym_id") or chain,
            "atom": atom_name,
            "alt": alt,
            "occ": occ,
            "coord": xyz,
            "biso": as_float(row.get("B_iso_or_equiv")),
            "element": element,
        }
        if atom_key in chosen:
            duplicate_atom += 1
            old = chosen[atom_key]
            old_occ = old["occ"] if math.isfinite(old["occ"]) else -1
            new_occ = occ if math.isfinite(occ) else -1
            # Highest occupancy wins; ties prefer blank, then A, then lexical.
            if (-new_occ, alt_rank(alt)) >= (-old_occ, alt_rank(old["alt"])):
                continue
        chosen[atom_key] = candidate
    grouped = defaultdict(list)
    for atom in chosen.values():
        grouped[(atom["model"], atom["chain"], atom["label_seq"], atom["ins"])].append(atom)
    local_qa, qa_name = plddt_local_map(block)
    residues = []
    affected_alt = set()

    def residue_sort(item):
        model = str(item[0][0])
        return (
            (0, int(model), item[0][1], item[0][2], item[0][3])
            if model.isdigit()
            else (1, model, item[0][1], item[0][2], item[0][3])
        )

    for key, atoms in sorted(grouped.items(), key=residue_sort):
        model, chain, label_seq, ins = key
        names = {a["atom"]: a for a in atoms}
        ca = names.get("CA")
        for atom in atoms:
            if atom["alt"]:
                affected_alt.add(key)
        qa = local_qa.get((str(model), chain, label_seq))
        biso = ca["biso"] if ca else float("nan")
        residues.append(
            {
                "model": str(model),
                "chain": chain,
                "label_seq": label_seq,
                "ins": ins,
                "auth_seq": atoms[0]["auth_seq"],
                "auth_chain": atoms[0]["auth_chain"],
                "name": atoms[0]["name"],
                "letter": AA.get(atoms[0]["name"], "X"),
                "N": names.get("N", {}).get("coord"),
                "CA": names.get("CA", {}).get("coord"),
                "C": names.get("C", {}).get("coord"),
                "O": names.get("O", {}).get("coord"),
                "qa_plddt": qa,
                "biso_plddt": biso,
                "plddt": qa if qa is not None else biso,
                "atom_count": len(atoms),
            }
        )
    residue_keys = [(r["model"], r["chain"], r["label_seq"], r["ins"]) for r in residues]
    scalar = {
        "n_atom_site_rows": len(rows),
        "n_atoms": len(chosen),
        "n_hydrogen_atoms": hydrogen,
        "n_models": len(model_ids),
        "model_numbers_pipe": pipe(sorted(model_ids)),
        "n_chains": len({(r["model"], r["chain"]) for r in residues}),
        "n_polymer_chain_instances": len({(r["model"], r["chain"]) for r in residues}),
        "n_polymer_chains": len({r["chain"] for r in residues}),
        "n_water_molecules": len(water),
        "n_nonpolymer_residues": len(nonpoly_res),
        "n_polymer_residues": len(residues),
        "n_coordinate_residues": len(residues),
        "n_standard_residues": sum(r["name"] in AA for r in residues),
        "n_nonstandard_residues": sum(r["name"] not in AA and r["name"] != "UNK" for r in residues),
        "n_unknown_residues": sum(r["letter"] == "X" for r in residues),
        "n_altloc_atoms": all_alt,
        "n_residues_with_altloc": len(affected_alt),
        "n_altloc_atoms_discarded": duplicate_atom,
        "n_residues_affected_by_altloc": len(affected_alt),
        "altloc_policy_used": "highest_occupancy_then_lexical",
        "occupancy_min": float(np.nanmin(occupancies)) if occupancies else None,
        "occupancy_max": float(np.nanmax(occupancies)) if occupancies else None,
        "occupancy_mean": float(np.nanmean(occupancies)) if occupancies else None,
        "zero_occupancy_atoms": zero_occ,
        "coordinate_nan_count": nan_count,
        "coordinate_inf_count": inf_count,
        "duplicate_atom_key_count": duplicate_atom,
        "duplicate_residue_key_count": len(residue_keys) - len(set(residue_keys)),
        "auth_asym_ids_pipe": pipe(auth_chains),
    }
    qa_vals = np.array([np.nan if r["qa_plddt"] is None else r["qa_plddt"] for r in residues], float)
    bi_vals = np.array([r["biso_plddt"] for r in residues], float)
    both = np.isfinite(qa_vals) & np.isfinite(bi_vals)
    scalar["plddt_source"] = "modelcif_local" if np.isfinite(qa_vals).any() else "ca_b_iso_or_equiv"
    scalar["qa_vs_biso_mean_abs_difference"] = (
        float(np.abs(qa_vals[both] - bi_vals[both]).mean()) if both.any() else None
    )
    scalar["qa_vs_biso_max_abs_difference"] = (
        float(np.abs(qa_vals[both] - bi_vals[both]).max()) if both.any() else None
    )
    scalar.update(plddt_summary([r["plddt"] for r in residues], [r["chain"] for r in residues]))
    scalar["qa_local_metric_name"] = qa_name
    return residues, scalar


QC_RANGES = (
    ("ca_ca_min_warning", "ca_ca_max_warning", CA_CA_RANGE),
    ("c_n_min_warning", "c_n_max_warning", C_N_RANGE),
)


def qc_settings(config: dict[str, Any]) -> dict[str, Any]:
    """The qc block of a step3_parse config, checked before any worker starts.

    ca_ca_min_warning/ca_ca_max_warning and c_n_min_warning/c_n_max_warning (Angstrom; by default
    2.5-4.5 and 1.0-1.8) bound the consecutive CA-CA and C-N distances: outside them a pair is an
    intrachain break (INTRACHAIN_BREAKS) and a *_warning_outlier bond.
    """
    qc = config.get("qc", {})
    if not isinstance(qc, dict):
        raise ConfigurationError(f"qc must be a mapping: {qc!r}")
    for low_key, high_key, default in QC_RANGES:
        low, high = qc.get(low_key, default[0]), qc.get(high_key, default[1])
        for key, value in ((low_key, low), (high_key, high)):
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 <= value < math.inf:
                raise ConfigurationError(f"qc.{key} must be a non-negative number: {value!r}")
        if low >= high:
            raise ConfigurationError(f"qc.{low_key} ({low!r}) must be below qc.{high_key} ({high!r})")
    return qc


def backbone_and_qc(residues: list[dict], qc: dict) -> tuple[dict, dict]:
    def coord(r, name):
        return r[name] if r[name] is not None else [float("nan")] * 3

    masks = [[int(r[x] is not None) for x in ["N", "CA", "C", "O"]] for r in residues]
    complete = [int(all(x)) for x in masks]
    n = len(residues)
    per_chain = defaultdict(list)
    for i, r in enumerate(residues):
        per_chain[(r["model"], r["chain"])].append(i)
    terminal = set()
    for idx in per_chain.values():
        terminal.update(idx[:1])
        terminal.update(idx[-1:])
    missing_any = [i for i, m in enumerate(complete) if not m]
    scalar = {
        "n_residues_with_N": sum(m[0] for m in masks),
        "n_residues_with_CA": sum(m[1] for m in masks),
        "n_residues_with_C": sum(m[2] for m in masks),
        "n_residues_with_O": sum(m[3] for m in masks),
        "n_residues_with_NCACO": sum(complete),
        "backbone_complete_fraction": sum(complete) / n if n else 0,
        "missing_N_count": n - sum(m[0] for m in masks),
        "missing_CA_count": n - sum(m[1] for m in masks),
        "missing_C_count": n - sum(m[2] for m in masks),
        "missing_O_count": n - sum(m[3] for m in masks),
        "internal_missing_backbone_count": sum(i not in terminal for i in missing_any),
        "terminal_missing_backbone_count": sum(i in terminal for i in missing_any),
    }
    for atom, index in zip(["N", "CA", "C", "O"], range(4), strict=True):
        scalar[f"fraction_residues_with_{atom}"] = sum(m[index] for m in masks) / n if n else 0
    geom, phi, psi, omega, segments = backbone_metrics(
        residues,
        (qc.get("ca_ca_min_warning", CA_CA_RANGE[0]), qc.get("ca_ca_max_warning", CA_CA_RANGE[1])),
        (qc.get("c_n_min_warning", C_N_RANGE[0]), qc.get("c_n_max_warning", C_N_RANGE[1])),
    )
    scalar.update(geom)
    scalar.update(
        compactness(
            [coord(r, "CA") for r in residues],
            [r["chain"] for r in residues],
            [r["label_seq"] for r in residues],
            qc.get("ca_contact_cutoff_angstrom", 8),
            qc.get("ca_contact_min_sequence_separation", 3),
        )
    )
    backbone = {
        "chain_ids": [r["chain"] for r in residues],
        "label_seq_ids": [r["label_seq"] for r in residues],
        "auth_seq_ids": [str(r["auth_seq"]) for r in residues],
        "insertion_codes": [r["ins"] for r in residues],
        "residue_names_3": [r["name"] for r in residues],
        "residue_letters_1": "".join(r["letter"] for r in residues),
        "plddt": [float(r["plddt"]) for r in residues],
        "n_coords": [coord(r, "N") for r in residues],
        "ca_coords": [coord(r, "CA") for r in residues],
        "c_coords": [coord(r, "C") for r in residues],
        "o_coords": [coord(r, "O") for r in residues],
        "atom_masks": masks,
        "backbone_complete_mask": complete,
        "segment_ids": segments,
        "phi": phi,
        "psi": psi,
        "omega": omega,
    }
    return backbone, scalar


# One CIF -> model metadata row and backbone row.
def comparison_status(expected, candidates):
    values = [str(x) for x in candidates if clean(x) is not None]
    unique = list(dict.fromkeys(values))
    if not unique:
        return "NOT_AVAILABLE"
    if len(unique) > 1:
        return "AMBIGUOUS"
    if expected is None:
        return "NOT_EVALUABLE"
    return "MATCH" if unique[0] == str(expected) else "MISMATCH"


def status_bool(status):
    return True if status == "MATCH" else (False if status == "MISMATCH" else None)


def range_status(start, end, cif_start, cif_end):
    if clean(cif_start) is None and clean(cif_end) is None:
        return "NOT_AVAILABLE"
    if clean(cif_start) is None or clean(cif_end) is None:
        return "NOT_EVALUABLE"
    try:
        return "MATCH" if (int(cif_start), int(cif_end)) == (int(start), int(end)) else "MISMATCH"
    except (TypeError, ValueError):
        return "NOT_EVALUABLE"


def parse_cif(path: Path, local: dict[str, Any], qc: dict, dssp: dict | None = None) -> tuple[dict, dict]:
    """One CIF -> (model metadata row, backbone row); dssp holds afdb.dssp.settings (None: no DSSP).

    A DSSP failure is not a parse warning: it leaves the parse status as it is.
    """
    started = time.monotonic()
    doc = read_document(path)
    if len(doc) < 1:
        raise ValueError("MMCIF_DATA_BLOCK_MISSING")
    block = doc.sole_block()
    meta = extract_modelcif_metadata(block)
    residues, atoms = extract_residues(block)
    if atoms["n_atom_site_rows"] < 1:
        raise ValueError("ATOM_SITE_MISSING")
    if not residues:
        raise ValueError("POLYMER_RESIDUES_MISSING")
    backbone, metrics = backbone_and_qc(residues, qc)
    ss8, secondary = assign_dssp(path, residues, dssp)
    model_id = str(local["model_id"])
    accession = str(local["accession"])
    coord_len = len(residues)
    model_candidates = [meta.get("cif_entry_id"), meta.get("cif_struct_entry_id"), block.name]
    dbcode = meta.get("cif_database_accession")
    if dbcode and str(dbcode).startswith("AF-"):
        model_candidates.append(dbcode)
    model_status = comparison_status(model_id, model_candidates)
    accession_status = comparison_status(
        accession, [meta.get("cif_target_db_accession"), meta.get("target_reference_db_accession")]
    )
    seq_status = range_status(
        local["model_start"],
        local["model_end"],
        meta.get("cif_target_seq_start"),
        meta.get("cif_target_seq_end"),
    )
    n_models = int(atoms.get("n_models") or 0)
    n_chains = int(atoms.get("n_polymer_chains") or 0)
    n_entities = int(meta.get("n_polymer_entities") or 0)
    is_multi = n_chains > 1
    is_single = n_models == 1 and n_chains == 1
    monomer = n_models == 1 and n_entities == 1 and n_chains == 1
    if n_models > 1:
        scope = "MULTI_MODEL"
    elif n_chains == 0:
        scope = "NO_POLYMER_CHAIN"
    elif n_chains == 1:
        scope = "SINGLE_POLYMER_CHAIN"
    elif n_chains > 1:
        scope = "MULTI_POLYMER_CHAIN"
    else:
        scope = "UNKNOWN"
    reason = []
    if model_status == "MISMATCH":
        reason.append("MODEL_ID_METADATA_MISMATCH")
    if accession_status == "MISMATCH":
        reason.append("ACCESSION_MISMATCH")
    if seq_status == "MISMATCH":
        reason.append("SEQUENCE_RANGE_MISMATCH")
    if coord_len != int(local["model_length"]):
        reason.append("COORDINATE_LENGTH_MISMATCH")
    if metrics.get("n_intrachain_breaks_union", 0):
        reason.append("INTRACHAIN_BREAKS")
    if is_multi:
        reason.append("MULTICHAIN_MODEL")
    if n_models > 1:
        reason.append("MULTI_MODEL_CIF")
    if n_chains == 0:
        reason.append("NO_POLYMER_CHAIN")
    if not atoms.get("plddt_values_in_range", False):
        reason.append("PLDDT_OUT_OF_RANGE")
    canonical_len = meta.get("canonical_sequence_length")
    scalar = {
        **local,
        **meta,
        **atoms,
        **metrics,
        **secondary,
        "coordinate_sequence": "".join(r["letter"] for r in residues),
        "coordinate_sequence_length": coord_len,
        "model_id_comparison_status": model_status,
        "accession_comparison_status": accession_status,
        "sequence_range_comparison_status": seq_status,
        "model_id_match": status_bool(model_status),
        "accession_match": status_bool(accession_status),
        "sequence_range_match": status_bool(seq_status),
        "is_multichain_model": is_multi,
        "is_single_polymer_chain_model": is_single,
        "structural_scope_class": scope,
        "monomer_candidate_strict": monomer,
        "ca_count_minus_model_length": metrics["n_residues_with_CA"] - int(local["model_length"]),
        "coordinate_length_minus_model_length": coord_len - int(local["model_length"]),
        "canonical_length_minus_model_length": None
        if canonical_len is None
        else canonical_len - int(local["model_length"]),
        "exact_ca_length_match": metrics["n_residues_with_CA"] == int(local["model_length"]),
        "exact_coordinate_length_match": coord_len == int(local["model_length"]),
        "exact_canonical_length_match": None
        if canonical_len is None
        else canonical_len == int(local["model_length"]),
        "exact_sequence_length_match": None
        if canonical_len is None
        else canonical_len == int(local["model_length"]),
        "parse_status": "PARSED_WITH_WARNINGS" if reason else "PARSED_OK",
        "parse_warning_count": len(reason),
        "parse_error_count": 0,
        "parse_reason_codes": "|".join(reason) if reason else "OK",
        "parse_elapsed_seconds": time.monotonic() - started,
        "parser_version": PARSER_VERSION,
        "gemmi_version": gemmi.__version__,
        "pipeline_version": PARSER_VERSION,
        "model_schema_version": MODEL_SCHEMA_VERSION,
        "backbone_schema_version": BACKBONE_SCHEMA_VERSION,
    }
    backbone = {
        "model_id": model_id,
        "pipeline_version": PARSER_VERSION,
        "model_schema_version": MODEL_SCHEMA_VERSION,
        "backbone_schema_version": BACKBONE_SCHEMA_VERSION,
        **backbone,
        "dssp_ss8": ss8,
    }
    return scalar, backbone


# Worker: one batch of CIF -> one model shard and one backbone shard.
def worker_rss_bytes():
    return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024)


def parse_batch(task):
    started = time.monotonic()
    model_rows = []
    backbones = []
    times = []
    atoms = residues = input_bytes = 0
    # Error messages name the CIF relative to the batch root, not by its path on this machine.
    root_prefix = str(Path(task["root"])) + os.sep
    for local in task["rows"]:
        path = Path(local["discovered_path"])
        input_bytes += int(local.get("file_size_bytes") or 0)
        one = time.monotonic()
        try:
            scalar, backbone = parse_cif(path, local, task["qc"], dssp=task.get("dssp"))
            scalar["parsed_at_utc"] = datetime.now(UTC).isoformat()
            model_rows.append(scalar)
            backbones.append(backbone)
            times.append(float(scalar["parse_elapsed_seconds"]))
            atoms += int(scalar["n_atoms"])
            residues += int(scalar["n_coordinate_residues"])
        except Exception as exc:
            elapsed = time.monotonic() - one
            times.append(elapsed)
            model_rows.append(
                {
                    **local,
                    "parse_status": "PARSE_FAILED",
                    "parse_warning_count": 0,
                    "parse_error_count": 1,
                    "parse_reason_codes": type(exc).__name__,
                    "parse_elapsed_seconds": elapsed,
                    "error_type": type(exc).__name__,
                    "error_message": str(exc).replace(root_prefix, "")[:1000],
                    "parsed_at_utc": datetime.now(UTC).isoformat(),
                    "pipeline_version": PARSER_VERSION,
                    "model_schema_version": MODEL_SCHEMA_VERSION,
                    "backbone_schema_version": BACKBONE_SCHEMA_VERSION,
                    "canonical_sequence_status": "PARSE_FAILED",
                }
            )
    shard = str(task["shard_id"])
    root = Path(task["root"])
    writing = time.monotonic()
    model_path = model_shards_dir(root) / f"part-{shard}.parquet"
    backbone_path = backbone_shards_dir(root) / f"part-{shard}.parquet"
    atomic_parquet(model_rows, model_path, task.get("compression", "zstd"))
    if backbones:
        atomic_parquet(
            backbones,
            backbone_path,
            task.get("compression", "zstd"),
            task.get("coordinate_dtype", DEFAULT_COORDINATE_DTYPE),
        )
    statuses = [r["parse_status"] for r in model_rows]
    return {
        "shard_id": shard,
        "model_path": str(model_path),
        "backbone_path": str(backbone_path) if backbones else None,
        "models": [
            {
                "model_id": r["model_id"],
                "parse_status": r["parse_status"],
                "parse_elapsed_seconds": r.get("parse_elapsed_seconds"),
                "error_type": r.get("error_type"),
                "error_message": r.get("error_message"),
            }
            for r in model_rows
        ],
        "ok": statuses.count("PARSED_OK"),
        "warn": statuses.count("PARSED_WITH_WARNINGS"),
        "fail": statuses.count("PARSE_FAILED"),
        "dssp_warnings": sum(r.get("dssp_status") in DSSP_WARNING_STATUSES for r in model_rows),
        "missing": 0,
        "atoms": atoms,
        "residues": residues,
        "input_bytes": input_bytes,
        "times": times,
        "wall_seconds": time.monotonic() - started,
        "write_seconds": time.monotonic() - writing,
        "rss_bytes": worker_rss_bytes(),
        "worker_pid": os.getpid(),
    }


class ParseProgress:
    def __init__(self, total, workers):
        self.counts = {"ok": 0, "warn": 0, "fail": 0, "missing": 0}
        self.workers = workers
        self.bar = tqdm(
            total=total,
            desc="Parsing CIF",
            dynamic_ncols=True,
            mininterval=0.5,
            smoothing=0.1,
            disable=not sys.stderr.isatty(),
        )

    def update(self, result):
        for key in self.counts:
            self.counts[key] += int(result.get(key, 0))
        self.bar.update(len(result.get("models", [])))
        self.bar.set_postfix(
            **self.counts,
            workers=self.workers,
            rss_gb=f"{result.get('rss_bytes', 0) / 2**30:.2f}",
            shard=result.get("shard_id", ""),
        )

    def close(self):
        self.bar.close()


# Orchestration.
def utc():
    return datetime.now(UTC).isoformat()


def build_inventory(root: Path, config):
    # afdb.download pulls in duckdb and httpx; keep it out of the spawned parse workers.
    from .download import raw_path

    models = pd.read_parquet(root / config["inputs"]["model_level"])
    manifest = pd.read_parquet(root / config["inputs"]["full_download_manifest"])
    # The model input, the download manifest and the download state must hold the same models.
    universe = universe_fingerprint(models.model_id)
    assert_same_universe(universe, universe_fingerprint(manifest.model_id), "Step 3 parse download manifest")
    assert_same_records(models, manifest, "Step 3 parse download manifest")
    with DownloadState(root / config["inputs"]["full_download_state"], readonly=True) as downloads:
        downloads.assert_known(models.model_id)
        states = {r["model_id"]: r for r in downloads.rows()}
    rows = []
    collisions = {}
    for local in models.to_dict("records"):
        mid = str(local["model_id"])
        version = str(local["model_version"])
        rp = raw_path(root / config["inputs"]["cif_raw_root"], mid, version, 2)
        chosen = rp if rp.is_file() else None
        state = states.get(mid, {})
        expected_hash = None
        if chosen is not None and state.get("local_path") == str(chosen):
            expected_hash = state.get("sha256")
        reason = "RAW_PRESENT" if chosen else "FILE_MISSING"
        size = chosen.stat().st_size if chosen else None
        file_hash = (
            str(expected_hash)
            if expected_hash and str(expected_hash) != "nan"
            else (sha256_file(chosen) if chosen else None)
        )
        row = {
            **local,
            "expected_raw_path": str(rp),
            "discovered_path": str(chosen) if chosen else None,
            "storage_format": "cif" if chosen else "none",
            "file_exists": chosen is not None,
            "file_size_bytes": size,
            "file_sha256": file_hash,
            "download_state": state.get("state") or "UNKNOWN",
            "parse_required": chosen is not None,
            "inventory_reason_code": reason,
        }
        rows.append(row)
        if chosen:
            collisions.setdefault(str(chosen), []).append(mid)
    frame = pd.DataFrame(rows).sort_values("model_id").reset_index(drop=True)
    bad = {p: x for p, x in collisions.items() if len(x) > 1}
    if bad:
        raise RuntimeError("INVENTORY_PATH_COLLISION_GATE_FAILED")
    atomic_frame(frame, root / "data/parquet/step3c_file_inventory.parquet")
    atomic_csv(frame, root / "data/exports/step3c_file_inventory.csv")
    summary = {
        "created_at_utc": utc(),
        "expected": universe["model_count"],
        "rows": len(frame),
        "unique_model_ids": frame.model_id.nunique(),
        "universe": universe,
        "raw_found": int(frame.storage_format.eq("cif").sum()),
        "missing": int((~frame.file_exists).sum()),
        "path_collisions": len(bad),
        "download_state_counts": frame.download_state.value_counts().to_dict(),
    }
    atomic_json(root / "reports/step3c_file_inventory_summary.json", summary)
    return frame, summary


def batches(rows, size):
    records = rows.to_dict("records")
    return [records[i : i + size] for i in range(0, len(records), size)]


def run_level(root: Path, frame, workers, models_per_shard, config, state, *, retry_failed=False, dssp=None):
    # One task parses the models of one canonical shard and writes it; dssp: afdb.dssp.settings.
    ids = state.eligible(frame.model_id.tolist(), retry_failed=retry_failed)
    todo = frame[frame.model_id.isin(ids)]
    if todo.empty:
        return None
    tasks = []
    level_started = time.monotonic()
    proc = psutil.Process()
    swap0 = psutil.swap_memory().used
    compression = config["output"]["parquet_compression"]
    qc = qc_settings(config)
    for rows in batches(todo, models_per_shard):
        token = hashlib.sha256("|".join(r["model_id"] for r in rows).encode()).hexdigest()[:16]
        shard = f"full-w{workers:02d}-{token}"
        state.mark_parsing([r["model_id"] for r in rows], shard)
        tasks.append(
            {
                "root": str(root),
                "rows": rows,
                "qc": qc,
                "shard_id": shard,
                "compression": compression,
                "coordinate_dtype": config["output"].get("coordinate_dtype", DEFAULT_COORDINATE_DTYPE),
                "dssp": dssp,
            }
        )
    # A model parsed again (--retry-failed, or a retry interrupted after mark_parsing) leaves the
    # shards an earlier attempt wrote it to, so that no model_id is ever in two shards.
    for path, model_ids in state.prior_outputs(todo.model_id).items():
        drop_models_from_shard(Path(path), model_ids, compression)
    progress = ParseProgress(len(todo), workers)
    results = []
    parent_peak = proc.memory_info().rss
    ctx = mp.get_context(config["parallel"].get("start_method", "spawn"))
    try:
        with ProcessPoolExecutor(
            max_workers=workers,
            mp_context=ctx,
            max_tasks_per_child=int(config["parallel"].get("max_tasks_per_child", 20)),
        ) as pool:
            futures = [pool.submit(parse_batch, t) for t in tasks]
            try:
                for future in as_completed(futures):
                    result = future.result()
                    state.complete(result)
                    results.append(result)
                    progress.update(result)
                    parent_peak = max(parent_peak, proc.memory_info().rss)
            except BaseException:
                # Ctrl+C or a failed shard: the queued shards are cancelled instead of parsed and
                # discarded; the running ones end, and the next run resumes the unparsed models.
                pool.shutdown(wait=False, cancel_futures=True)
                raise
    finally:
        progress.close()
    wall = time.monotonic() - level_started
    times = [x for r in results for x in r["times"]]
    total = len(todo)
    residues = sum(r["residues"] for r in results)
    atoms = sum(r["atoms"] for r in results)
    ibytes = sum(r["input_bytes"] for r in results)
    rss_by_pid = {
        pid: max(r["rss_bytes"] for r in results if r["worker_pid"] == pid)
        for pid in {r["worker_pid"] for r in results}
    }
    rss = sum(rss_by_pid.values())
    q = np.quantile(times, [0.5, 0.9, 0.95, 0.99]) if times else [0] * 4
    return {
        "workers": workers,
        "models": total,
        "parsed_ok": sum(r["ok"] for r in results),
        "parsed_with_warnings": sum(r["warn"] for r in results),
        "parse_failed": sum(r["fail"] for r in results),
        "dssp_warnings": sum(r.get("dssp_warnings", 0) for r in results),
        "wall_seconds": wall,
        "cif_per_second": total / wall,
        "residues_per_second": residues / wall,
        "atoms_per_second": atoms / wall,
        "input_mib_per_second": ibytes / 2**20 / wall,
        "parse_p50_seconds": q[0],
        "parse_p90_seconds": q[1],
        "parse_p95_seconds": q[2],
        "parse_p99_seconds": q[3],
        "parent_rss_max_bytes": parent_peak,
        "aggregate_worker_rss_upper_bytes": rss,
        "worker_rss_max_bytes": max((r["rss_bytes"] for r in results), default=0),
        "swap_delta_bytes": max(0, psutil.swap_memory().used - swap0),
        "parquet_write_seconds": sum(r["write_seconds"] for r in results),
        "rss_measurement": "DIRECT_MEASUREMENT",
    }


def verify_input_hashes(frame):
    # Every CIF to parse must still hash to its inventoried sha256 (the download state's when recorded).
    mismatches = []
    for row in frame.itertuples():
        actual = sha256_file(Path(row.discovered_path))
        if actual != row.file_sha256:
            mismatches.append({"model_id": row.model_id, "expected": row.file_sha256, "actual": actual})
    return mismatches


def consolidate_full(root: Path, inventory, universe, *, refresh_companion_outputs=True, rebuild_final=False):
    model_paths = require_model_shards(root)
    parsed = read_shards(model_paths)
    if parsed.model_id.astype(str).duplicated(keep=False).any():
        raise RuntimeError("Step 3 parse full output: duplicate model_id in parse shards")
    parsed = parsed.sort_values("model_id")
    missing = inventory[~inventory.file_exists].copy()
    missing["parse_status"] = "FILE_MISSING"
    missing["parse_warning_count"] = 0
    missing["parse_error_count"] = 0
    missing["parse_reason_codes"] = "FILE_MISSING"
    missing["parsed_at_utc"] = utc()
    combined = derive_model_fields(
        pd.concat([parsed, missing], ignore_index=True, sort=False).sort_values("model_id")
    )
    # Shards left by an earlier run must describe exactly the inventoried model records.
    assert_same_records(combined, inventory, "Step 3 parse full output")
    expected_backbone = int(parsed.parse_status.ne("PARSE_FAILED").sum())
    backbone_paths = require_backbone_shards(root, expected_count=expected_backbone)
    # Shard by shard: the backbones of a whole batch are never in memory at once.
    backbone = scan_backbone_shards(backbone_paths)
    if set(parsed.model_schema_version.dropna().astype(int)) != {MODEL_SCHEMA_VERSION}:
        raise RuntimeError(f"FULL_MODEL_SCHEMA_V{MODEL_SCHEMA_VERSION}_GATE")
    if expected_backbone and backbone["schema_versions"] != {BACKBONE_SCHEMA_VERSION}:
        raise RuntimeError(f"FULL_BACKBONE_SCHEMA_V{BACKBONE_SCHEMA_VERSION}_GATE")
    # The CSV export leaves out the nested QA list (its JSON form stays).
    scalar = combined.drop(columns=[c for c in ["qa_global_metrics"] if c in combined.columns])
    if backbone["rows"] != expected_backbone:
        raise RuntimeError("FULL_BACKBONE_OUTPUT_GATE")
    export_root = exports_dir(root)
    metadata_path = full_model_metadata_path(root)
    final_valid = False
    if metadata_path.is_file():
        try:
            assert_same_universe(universe, read_universe(metadata_path), "Step 3 parse final output")
            assert_same_records(
                pd.read_parquet(metadata_path, columns=list(MODEL_RECORD_FIELDS)),
                combined,
                "Step 3 parse existing final output",
            )
            final_valid = True
        except Exception:
            final_valid = False
    # A run that parsed models (a retry of failures, say) always rewrites the final metadata.
    if rebuild_final or not final_valid:
        write_parquet_with_universe(combined, metadata_path, universe)
    companion_outputs = (
        (scalar, export_root / "step3c_model_metadata.csv"),
        (combined.head(100), export_root / "step3c_model_metadata_preview_100.csv"),
        (combined[combined.parse_status.eq("PARSE_FAILED")], export_root / "step3c_parse_failures.csv"),
        (
            combined[combined.parse_status.eq("PARSED_WITH_WARNINGS")],
            export_root / "step3c_parse_warnings.csv",
        ),
    )
    for frame, path in companion_outputs:
        if refresh_companion_outputs or not path.is_file():
            atomic_csv(frame, path)
    # DSSP failures are counted here, not as parse warnings: they exclude no model.
    dssp_counts = (
        {str(k): int(v) for k, v in combined.dssp_status.value_counts().sort_index().items()}
        if "dssp_status" in combined
        else {}
    )
    return {
        "rows": len(combined),
        "unique_model_ids": combined.model_id.nunique(),
        "backbone_rows": backbone["rows"],
        "status_counts": combined.parse_status.value_counts().to_dict(),
        "dssp_status_counts": dssp_counts,
        "dssp_warning_count": sum(n for k, n in dssp_counts.items() if k in DSSP_WARNING_STATUSES),
        "final_parquet_rebuilt": rebuild_final or not final_valid,
    }


def parse_all(
    root: Path, config, process_lock, workers: int, models_per_shard: int, *, resume=False, retry_failed=False
):
    """Parse every downloaded CIF of the universe into canonical shards of models_per_shard models.

    Each worker also runs DSSP on its models (config block dssp, see afdb.dssp.settings).
    The caller holds the Step 3 lock. resume skips the models the state already parsed (failures
    included); retry_failed also skips the parsed ones but parses the failed ones again. Without
    either, a state that already holds parsed models blocks the run.
    """
    root = Path(root).resolve()
    assert_run_lock(process_lock, root)
    if type(models_per_shard) is not int or models_per_shard <= 0:
        raise ConfigurationError("parallel.models_per_output_shard must be a positive integer")
    coordinate_arrow_type(config["output"].get("coordinate_dtype", DEFAULT_COORDINATE_DTYPE))
    qc_settings(config)
    # An enabled DSSP without a working mkdssp stops the run here, before anything is written.
    dssp = dssp_settings(config)
    parsed = parse_outcome_count(parse_state_path(root))
    if parsed and not (resume or retry_failed):
        raise PreflightBlocked(
            f"{parse_state_path(root)} already records {parsed} parsed models: --resume skips them "
            "and --retry-failed also parses the failed ones again"
        )
    for directory in (model_shards_dir(root), backbone_shards_dir(root), root / "reports", exports_dir(root)):
        directory.mkdir(parents=True, exist_ok=True)
    inventory, inv = build_inventory(root, config)
    parseable = inventory[inventory.file_exists].sort_values("model_id").copy()
    mismatched = verify_input_hashes(parseable)
    if mismatched:
        raise RuntimeError(f"INPUT_HASH_GATE_BEFORE {len(mismatched)}")
    with ParseState(parse_state_path(root)) as state:
        with transaction(state.con):
            state.assert_known(inventory.model_id)
            state.seed(inventory.to_dict("records"))
            state.recover()
        # workers=0 parses nothing and only consolidates.
        metric = (
            run_level(
                root,
                parseable,
                workers,
                models_per_shard,
                config,
                state,
                retry_failed=retry_failed,
                dssp=dssp,
            )
            if workers
            else None
        )
    if metric:
        atomic_json(root / "state/step3c/parse_metrics.json", metric)
    full = consolidate_full(
        root, inventory, inv["universe"], refresh_companion_outputs=bool(metric), rebuild_final=bool(metric)
    )
    atomic_json(root / "reports/step3c_full_parse_summary.json", full)
    if full["dssp_warning_count"]:
        failed = {k: n for k, n in full["dssp_status_counts"].items() if k in DSSP_WARNING_STATUSES}
        print(
            f"warning: DSSP gave no secondary structure for {full['dssp_warning_count']} models {failed}; "
            "they keep null DSSP fields (dssp_status) and are not excluded",
            file=sys.stderr,
        )
    print(json.dumps({"status": "PASS", "scope": "all", **full}, indent=2))
