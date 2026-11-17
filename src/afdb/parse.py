"""The quality information of a model: one CIF file -> one metadata row and one backbone row.

The metadata row (METADATA) holds the confidence (pLDDT), integrity, geometry, contacts and
secondary structure of the model; the backbone row (BACKBONE) its residues, N/CA/C/O coordinates,
pLDDT, torsions and DSSP states. docs/COLUMNS.md describes every column. A model that parses with
a warning (PARSED_WITH_WARNINGS: more than one chain, chain breaks, a length or identity that does
not match its record, non-finite coordinates, an incomplete backbone...) keeps its rows; afdb
finalize leaves it out of the dataset.
"""

from __future__ import annotations

import gzip
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

import gemmi
import pyarrow as pa

from .common import write_parquet
from .dssp import assign as assign_dssp
from .geometry import (
    AA,
    C_N_RANGE,
    CA_CA_RANGE,
    backbone_metrics,
    category_rows,
    clean,
    compactness,
    extract_modelcif_metadata,
    modelcif_identity,
    plddt_local_map,
    plddt_summary,
)

# A contact: two CA atoms within CONTACT_CUTOFF A, at least MIN_SEPARATION residues apart.
CONTACT_CUTOFF, MIN_SEPARATION = 8.0, 3
_TYPES = {"s": pa.string(), "i": pa.int64(), "f": pa.float64(), "b": pa.bool_()}
# The metadata columns, in order, with their types (s string, i integer, f float, b boolean).
_METADATA = """
    software_names_pipe:s software_versions_pipe:s n_polymer_entities:i canonical_sequence_length:i
    qa_global_plddt:f n_models:i n_chains:i n_polymer_chains:i n_polymer_residues:i
    n_coordinate_residues:i coordinate_nan_count:i coordinate_inf_count:i plddt_mean:f plddt_median:f
    plddt_min:f plddt_q05:f plddt_q10:f plddt_q25:f fraction_plddt_ge_90:f fraction_plddt_70_90:f
    fraction_plddt_50_70:f fraction_plddt_lt_50:f longest_plddt_lt_50_span:i longest_plddt_lt_70_span:i
    n_terminal_plddt_lt_50_tail_length:i c_terminal_plddt_lt_50_tail_length:i
    internal_plddt_lt_50_span_count:i longest_internal_plddt_lt_50_span:i
    n_terminal_plddt_lt_70_tail_length:i c_terminal_plddt_lt_70_tail_length:i
    internal_plddt_lt_70_span_count:i longest_internal_plddt_lt_70_span:i plddt_values_in_range:b
    n_residues_with_CA:i n_residues_with_NCACO:i backbone_complete_fraction:f
    n_intrachain_sequence_index_gaps:i n_intrachain_ca_ca_breaks:i n_intrachain_c_n_breaks:i
    n_intrachain_breaks_union:i has_intrachain_breaks:b fraction_in_largest_segment:f
    omega_cis_fraction:f omega_noncanonical_fraction:f ca_radius_of_gyration:f
    ca_max_pairwise_distance:f ca_pca_extent_1:f ca_pca_extent_2:f ca_pca_extent_3:f ca_rg_normalized:f
    ca_contacts_8A:i ca_contact_density:f short_range_ca_contacts_8A:i short_range_contact_density:f
    medium_range_ca_contacts_8A:i medium_range_contact_density:f long_range_ca_contacts_8A:i
    long_range_contact_density:f dssp_fraction_helix:f dssp_fraction_strand:f dssp_fraction_coil:f
    dssp_status:s dssp_version:s coordinate_sequence_length:i model_id_comparison_status:s
    accession_comparison_status:s sequence_range_comparison_status:s structural_scope_class:s
    monomer_candidate_strict:b exact_coordinate_length_match:b exact_canonical_length_match:b
    parse_status:s parse_warning_count:i parse_reason_codes:s"""
METADATA = pa.schema(
    [("model_id", pa.string())]
    + [(name, _TYPES[kind]) for name, kind in (item.split(":") for item in _METADATA.split())]
)
_STRINGS, _INTS, _FLOATS = pa.list_(pa.string()), pa.list_(pa.int64()), pa.list_(pa.float64())
_COORDS = pa.list_(pa.list_(pa.float32()))
BACKBONE = pa.schema(
    [("model_id", pa.string()), ("chain_ids", _STRINGS), ("label_seq_ids", _INTS),
     ("auth_seq_ids", _STRINGS), ("insertion_codes", _STRINGS), ("residue_names_3", _STRINGS),
     ("residue_letters_1", pa.string()), ("plddt", pa.list_(pa.float32())), ("n_coords", _COORDS),
     ("ca_coords", _COORDS), ("c_coords", _COORDS), ("o_coords", _COORDS), ("atom_masks", pa.list_(_INTS)),
     ("backbone_complete_mask", _INTS), ("segment_ids", _INTS), ("phi", _FLOATS), ("psi", _FLOATS),
     ("omega", _FLOATS), ("dssp_ss8", pa.string())]
)  # fmt: skip


def read_document(path: Path) -> gemmi.cif.Document:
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
    """The polymer residues of the atom sites, one atom per residue and atom name, and the model
    metadata columns they give (raises ATOM_SITE_MISSING without atom sites)."""
    rows = category_rows(block, "_atom_site.")
    chosen = {}
    nan_count = inf_count = 0
    model_ids = set()
    for row in rows:
        model = row.get("pdbx_PDB_model_num") or "1"
        model_ids.add(model)
        occ = as_float(row.get("occupancy"))
        xyz = [as_float(row.get("Cartn_x")), as_float(row.get("Cartn_y")), as_float(row.get("Cartn_z"))]
        nan_count += sum(math.isnan(x) for x in xyz)
        inf_count += sum(math.isinf(x) for x in xyz)
        alt = row.get("label_alt_id")
        label_seq = row.get("label_seq_id")
        comp = row.get("label_comp_id") or "UNK"
        chain = row.get("label_asym_id") or ""
        if label_seq is None:  # water and other non-polymer residues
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
        }
        if atom_key in chosen:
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
    # The per-residue pLDDT: the local pLDDT of the ModelCIF QA metrics, else the CA B-factor.
    local_qa = plddt_local_map(block)
    residues = []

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
        qa = local_qa.get((str(model), chain, label_seq))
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
                "plddt": qa if qa is not None else (ca["biso"] if ca else float("nan")),
            }
        )
    if not rows:
        raise ValueError("ATOM_SITE_MISSING")
    scalar = {
        "n_models": len(model_ids),
        "n_chains": len({(r["model"], r["chain"]) for r in residues}),
        "n_polymer_chains": len({r["chain"] for r in residues}),
        "n_polymer_residues": len(residues),
        "n_coordinate_residues": len(residues),
        "coordinate_nan_count": nan_count,
        "coordinate_inf_count": inf_count,
    }
    scalar.update(plddt_summary([r["plddt"] for r in residues], [r["chain"] for r in residues]))
    return residues, scalar


def backbone_and_qc(residues: list[dict]) -> tuple[dict, dict]:
    def coord(r, name):
        return r[name] if r[name] is not None else [float("nan")] * 3

    masks = [[int(r[x] is not None) for x in ["N", "CA", "C", "O"]] for r in residues]
    complete = [int(all(x)) for x in masks]
    n = len(residues)
    scalar = {
        "n_residues_with_CA": sum(m[1] for m in masks),
        "n_residues_with_NCACO": sum(complete),
        "backbone_complete_fraction": sum(complete) / n if n else 0,
    }
    geom, phi, psi, omega, segments = backbone_metrics(residues, CA_CA_RANGE, C_N_RANGE)
    scalar.update(geom)
    scalar.update(
        compactness(
            [coord(r, "CA") for r in residues],
            [r["chain"] for r in residues],
            [r["label_seq"] for r in residues],
            CONTACT_CUTOFF,
            MIN_SEPARATION,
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


def range_status(start, end, cif_start, cif_end):
    if clean(cif_start) is None and clean(cif_end) is None:
        return "NOT_AVAILABLE"
    if clean(cif_start) is None or clean(cif_end) is None:
        return "NOT_EVALUABLE"
    try:
        return "MATCH" if (int(cif_start), int(cif_end)) == (int(start), int(end)) else "MISMATCH"
    except (TypeError, ValueError):
        return "NOT_EVALUABLE"


def parse_cif(path: Path, model: dict[str, Any], dssp: dict | None = None) -> tuple[dict, dict]:
    """One CIF -> (metadata row, backbone row). model is its record (model_id, accession,
    model_start, model_end, model_length); dssp the afdb.dssp.settings (None: no DSSP). A DSSP
    failure is not a parse warning."""
    doc = read_document(path)
    if len(doc) < 1:
        raise ValueError("MMCIF_DATA_BLOCK_MISSING")
    block = doc.sole_block()
    meta = extract_modelcif_metadata(block)
    residues, atoms = extract_residues(block)
    if not residues:
        raise ValueError("POLYMER_RESIDUES_MISSING")
    backbone, metrics = backbone_and_qc(residues)
    ss8, secondary = assign_dssp(path, residues, dssp)
    model_id = str(model["model_id"])
    coord_len = len(residues)
    cif_model_ids, cif_accession, cif_start, cif_end = modelcif_identity(block)
    model_status = comparison_status(model_id, cif_model_ids)
    accession_status = comparison_status(str(model["accession"]), [cif_accession])
    seq_status = range_status(model["model_start"], model["model_end"], cif_start, cif_end)
    n_models, n_chains = atoms["n_models"], atoms["n_polymer_chains"]
    if n_models > 1:
        scope = "MULTI_MODEL"
    elif n_chains == 1:
        scope = "SINGLE_POLYMER_CHAIN"
    else:
        scope = "MULTI_POLYMER_CHAIN"
    model_length = int(model["model_length"])
    reason = [
        code
        for code, failed in (
            ("MODEL_ID_METADATA_MISMATCH", model_status == "MISMATCH"),
            ("ACCESSION_MISMATCH", accession_status == "MISMATCH"),
            ("SEQUENCE_RANGE_MISMATCH", seq_status == "MISMATCH"),
            ("COORDINATE_LENGTH_MISMATCH", coord_len != model_length),
            ("INTRACHAIN_BREAKS", bool(metrics["n_intrachain_breaks_union"])),
            ("MULTICHAIN_MODEL", n_chains > 1),
            ("MULTI_MODEL_CIF", n_models > 1),
            ("PLDDT_OUT_OF_RANGE", not atoms["plddt_values_in_range"]),
            ("COORDINATES_NOT_FINITE", bool(atoms["coordinate_nan_count"] or atoms["coordinate_inf_count"])),
            ("BACKBONE_INCOMPLETE", metrics["n_residues_with_NCACO"] < coord_len),
        )
        if failed
    ]
    canonical_len = meta["canonical_sequence_length"]
    row = {
        "model_id": model_id,
        **meta,
        **atoms,
        **metrics,
        **secondary,
        "coordinate_sequence_length": coord_len,
        "model_id_comparison_status": model_status,
        "accession_comparison_status": accession_status,
        "sequence_range_comparison_status": seq_status,
        "structural_scope_class": scope,
        "monomer_candidate_strict": n_models == 1 and meta["n_polymer_entities"] == 1 and n_chains == 1,
        "exact_coordinate_length_match": coord_len == model_length,
        "exact_canonical_length_match": None if canonical_len is None else canonical_len == model_length,
        "parse_status": "PARSED_WITH_WARNINGS" if reason else "PARSED_OK",
        "parse_warning_count": len(reason),
        "parse_reason_codes": "|".join(reason) if reason else "OK",
    }
    return row, {"model_id": model_id, **backbone, "dssp_ss8": ss8}


def chunk_files(directory: Path, chunk: str) -> tuple[Path, Path]:
    """The metadata and backbone files of a parse chunk."""
    return directory / f"{chunk}.metadata.parquet", directory / f"{chunk}.backbone.parquet"


def parse_chunk(task: dict[str, Any]) -> list[tuple[str, str, str | None]]:
    """Parse the models of one chunk (a worker process) and write the rows of those that parsed;
    returns (model_id, parse_status, error) for every model, PARSE_FAILED with its error."""
    rows, backbones, outcomes = [], [], []
    for model in task["models"]:
        try:
            row, backbone = parse_cif(Path(model["path"]), model, task["dssp"])
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}".replace(task["root"] + "/", "")[:500]
            outcomes.append((model["model_id"], "PARSE_FAILED", error))
            continue
        rows.append(row)
        backbones.append(backbone)
        outcomes.append((model["model_id"], row["parse_status"], None))
    if rows:
        metadata, backbone = chunk_files(Path(task["directory"]), task["chunk"])
        write_parquet(pa.Table.from_pylist(rows, schema=METADATA), metadata)
        write_parquet(pa.Table.from_pylist(backbones, schema=BACKBONE), backbone)
    return outcomes
