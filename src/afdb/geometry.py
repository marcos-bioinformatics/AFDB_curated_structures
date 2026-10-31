from __future__ import annotations

import contextlib
import json
import re
from collections import defaultdict
from typing import Any

import numpy as np

AA = {
    "ALA": "A",
    "ARG": "R",
    "ASN": "N",
    "ASP": "D",
    "CYS": "C",
    "GLN": "Q",
    "GLU": "E",
    "GLY": "G",
    "HIS": "H",
    "ILE": "I",
    "LEU": "L",
    "LYS": "K",
    "MET": "M",
    "PHE": "F",
    "PRO": "P",
    "SER": "S",
    "THR": "T",
    "TRP": "W",
    "TYR": "Y",
    "VAL": "V",
    "SEC": "U",
    "PYL": "O",
}


# ModelCIF metadata.
def clean(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return None if text in {"", ".", "?"} else text


def category_rows(block, prefix: str) -> list[dict[str, str | None]]:
    table = block.find_mmcif_category(prefix)
    if len(table) == 0:
        return []
    tags = [str(tag).removeprefix(prefix) for tag in table.tags]
    return [{tag: clean(value) for tag, value in zip(tags, row, strict=True)} for row in table]


def value(block, tag: str) -> str | None:
    try:
        return clean(block.find_value(tag))
    except Exception:
        return None


def pipe(values) -> str | None:
    result = [str(x) for x in values if clean(x) is not None]
    return "|".join(dict.fromkeys(result)) if result else None


def normalize_sequence(text):
    text = clean(text)
    if not text:
        return None
    # Gemmi may preserve the paired semicolons which delimit an mmCIF
    # multiline text field. Remove only that external syntactic pair;
    # semicolons inside the sequence are left untouched.
    text = str(text).strip()
    if len(text) >= 2 and text.startswith(";") and text.endswith(";"):
        text = text[1:-1].strip()
    text = re.sub(r"\([^)]*\)", "X", text)
    return re.sub(r"\s+", "", text)


def canonical_sequences(entity_poly, entity_poly_seq):
    by_entity = {}
    sources = {}
    for row in entity_poly:
        eid = row.get("entity_id") or row.get("id")
        if not eid:
            continue
        seq = normalize_sequence(row.get("pdbx_seq_one_letter_code_can"))
        source = "entity_poly.pdbx_seq_one_letter_code_can"
        if not seq:
            seq = normalize_sequence(row.get("pdbx_seq_one_letter_code"))
            source = "entity_poly.pdbx_seq_one_letter_code"
        if seq:
            by_entity[str(eid)] = seq
            sources[str(eid)] = source
    reconstructed = {}
    for row in entity_poly_seq:
        eid = row.get("entity_id")
        mon = row.get("mon_id")
        if eid and mon:
            reconstructed.setdefault(str(eid), []).append(AA.get(str(mon).upper(), "X"))
    for eid, letters in reconstructed.items():
        if eid not in by_entity:
            by_entity[eid] = "".join(letters)
            sources[eid] = "entity_poly_seq.mon_id"
    count = len(by_entity)
    if count == 1:
        eid = next(iter(by_entity))
        seq = by_entity[eid]
        src = sources[eid]
        status = "AVAILABLE_RECONSTRUCTED" if src == "entity_poly_seq.mon_id" else "AVAILABLE_SINGLE_ENTITY"
        return seq, src, status, count, False, by_entity
    if count > 1:
        return None, None, "MULTIPLE_ENTITIES", count, True, by_entity
    return None, None, "MISSING_SOURCE", 0, False, {}


def global_qa(qa, values):
    defs = {str(x.get("id")): x for x in qa if x.get("id") is not None}
    joined = []
    for row in values:
        mid = str(row.get("metric_id")) if row.get("metric_id") is not None else None
        definition = defs.get(mid)
        try:
            number = float(row.get("metric_value")) if row.get("metric_value") is not None else None
        except (TypeError, ValueError):
            number = None
        joined.append(
            {
                "metric_id": mid,
                "name": definition.get("name") if definition else None,
                "type": definition.get("type") if definition else None,
                "mode": definition.get("mode") if definition else None,
                "software_group_id": definition.get("software_group_id") if definition else None,
                "value": number,
                "definition_found": definition is not None,
            }
        )
    unresolved = sum(not x["definition_found"] for x in joined)
    found = sum(x["definition_found"] for x in joined)
    out = {
        "qa_global_metrics": joined,
        "qa_global_metric_definition_count": sum((x.get("mode") or "").lower() == "global" for x in qa),
        "qa_global_metric_value_count": len(values),
        "qa_global_metric_joined_count": found,
        "qa_global_metric_unresolved_count": unresolved,
        "qa_global_metrics_complete": unresolved == 0,
        "qa_global_metrics_json": json.dumps(
            joined, separators=(",", ":"), ensure_ascii=False, allow_nan=False
        ),
        "qa_global_metric_names_pipe": pipe(x["name"] for x in joined),
        "qa_global_metric_values_pipe": pipe(x["value"] for x in joined),
    }
    aliases = {
        "plddt": "qa_global_plddt",
        "ptm": "qa_global_ptm",
        "iptm": "qa_global_iptm",
        "pdockq": "qa_global_pdockq",
        "ipsae": "qa_global_ipsae",
    }
    for item in joined:
        normalized = re.sub(r"[^a-z0-9]", "", (item.get("name") or "").lower())
        if normalized in aliases and item["value"] is not None:
            out[aliases[normalized]] = item["value"]
    return out


def extract_modelcif_metadata(block) -> dict[str, Any]:
    audit = category_rows(block, "_audit_conform.")
    models = category_rows(block, "_ma_model_list.")
    software = category_rows(block, "_software.")
    entities = category_rows(block, "_entity.")
    entity_poly = category_rows(block, "_entity_poly.")
    entity_poly_seq = category_rows(block, "_entity_poly_seq.")
    asyms = category_rows(block, "_struct_asym.")
    qa = category_rows(block, "_ma_qa_metric.")
    qa_values = category_rows(block, "_ma_qa_metric_global.")
    qa_local = category_rows(block, "_ma_qa_metric_local.")
    db2 = category_rows(block, "_database_2.")
    target = category_rows(block, "_ma_target_ref_db_details.")
    first_model = models[0] if models else {}
    first_target = target[0] if target else {}
    polymer = [x for x in entities if x.get("type") == "polymer"]
    nonpoly = [x for x in entities if x.get("type") != "polymer"]
    canonical, source, status, entity_count, ambiguous, by_entity = canonical_sequences(
        entity_poly, entity_poly_seq
    )
    result = {
        "cif_data_block_name": block.name,
        "cif_entry_id": value(block, "_entry.id"),
        "cif_struct_entry_id": value(block, "_struct.entry_id"),
        "cif_model_name": first_model.get("model_name"),
        "cif_model_ordinal_id": first_model.get("ordinal_id"),
        "cif_model_group": first_model.get("model_group_id"),
        "cif_model_type": first_model.get("model_type"),
        "cif_model_id_text": first_model.get("model_id"),
        "cif_database_accession": db2[0].get("database_code") if db2 else None,
        "cif_target_db_name": first_target.get("db_name"),
        "cif_target_db_accession": first_target.get("db_accession"),
        "cif_target_seq_start": first_target.get("seq_db_align_begin"),
        "cif_target_seq_end": first_target.get("seq_db_align_end"),
        "dictionary_name": audit[0].get("dict_name") if audit else None,
        "dictionary_version": audit[0].get("dict_version") if audit else None,
        "dictionary_location": audit[0].get("dict_location") if audit else None,
        "creation_date": value(block, "_pdbx_database_status.recvd_initial_deposition_date"),
        "revision_date": value(block, "_pdbx_audit_revision_history.revision_date"),
        "modelcif_present": bool(models or qa),
        "ma_model_list_present": bool(models),
        "ma_protocol_step_present": bool(category_rows(block, "_ma_protocol_step.")),
        "software_names_pipe": pipe(x.get("name") for x in software),
        "software_versions_pipe": pipe(x.get("version") for x in software),
        "software_classifications_pipe": pipe(x.get("classification") for x in software),
        "model_details": first_model.get("model_details"),
        "model_group_name": first_model.get("model_group_name"),
        "n_entities": len(entities),
        "n_polymer_entities": len(polymer),
        "n_nonpolymer_entities": len(nonpoly),
        "n_struct_asym": len(asyms),
        "entity_ids_pipe": pipe(x.get("id") for x in entities),
        "polymer_types_pipe": pipe(x.get("type") for x in entity_poly),
        "label_asym_ids_pipe": pipe(x.get("id") for x in asyms),
        "canonical_sequence": canonical,
        "canonical_sequence_length": len(canonical) if canonical else None,
        "canonical_sequence_source": source,
        "canonical_sequence_status": status,
        "canonical_sequence_entity_count": entity_count,
        "canonical_sequence_ambiguous": ambiguous,
        "canonical_sequences_by_entity_json": json.dumps(
            by_entity, separators=(",", ":"), ensure_ascii=False
        ),
        "qa_metric_names_pipe": pipe(x.get("name") for x in qa),
        "qa_local_metric_present": bool(qa_local),
        "qa_local_metric_name": next(
            (x.get("name") for x in qa if (x.get("mode") or "").lower() == "local"), None
        ),
        "qa_local_metric_count": len(qa_local),
        "database_2_ids_pipe": pipe(x.get("database_id") for x in db2),
        "database_2_codes_pipe": pipe(x.get("database_code") for x in db2),
        "target_reference_db_details": first_target.get("db_code"),
        "target_reference_db_accession": first_target.get("db_accession"),
    }
    result.update(global_qa(qa, qa_values))
    return result


def plddt_local_map(block) -> tuple[dict[tuple[str, str, int], float], str | None]:
    metrics = category_rows(block, "_ma_qa_metric.")
    ids = {
        x.get("id")
        for x in metrics
        if "plddt" in ((x.get("name") or "") + (x.get("type") or "")).lower()
        and (x.get("mode") or "").lower() == "local"
    }
    if not ids:
        return {}, None
    result = {}
    for row in category_rows(block, "_ma_qa_metric_local."):
        if row.get("metric_id") not in ids:
            continue
        with contextlib.suppress(TypeError, ValueError):
            result[(row.get("model_id") or "1", row.get("label_asym_id") or "", int(row["label_seq_id"]))] = (
                float(row["metric_value"])
            )
    return result, next((x.get("name") for x in metrics if x.get("id") in ids), "pLDDT")


# pLDDT summary.
def longest_true(mask: np.ndarray) -> int:
    best = current = 0
    for value in mask:
        current = current + 1 if value else 0
        best = max(best, current)
    return best


def low_confidence_tails(low) -> tuple[int, int, list[int]]:
    """N-terminal tail, C-terminal tail and internal runs of one chain's low-confidence mask.

    The N- (C-) terminal tail is the contiguous run of low residues starting at the first
    (last) residue, 0 if that residue is not low. Internal runs are the maximal low runs
    touching neither end. If the whole chain is low, both tails span it and no run is internal.
    """
    low = np.asarray(low, dtype=bool)
    n = len(low)
    if n == 0:
        return 0, 0, []
    if low.all():
        return n, n, []
    n_tail = int(np.argmin(low))
    c_tail = int(np.argmin(low[::-1]))
    runs = []
    current = 0
    # The slice starts and ends on a confident residue, so every run in it is internal.
    for value in low[n_tail : n - c_tail]:
        if value:
            current += 1
        elif current:
            runs.append(current)
            current = 0
    return n_tail, c_tail, runs


def plddt_summary(values, chains=None) -> dict:
    """Per-model pLDDT statistics.

    Low-confidence tails and internal spans are computed per chain for pLDDT < 50 and < 70
    (non-finite values count as not low); for a multi-chain model the tail lengths and span
    counts are summed over chains and the longest internal span is the maximum over chains.
    """
    x = np.asarray(values, dtype=float)
    valid = x[np.isfinite(x)]
    if valid.size == 0:
        return {"plddt_count": 0, "plddt_values_in_range": False}
    q = np.quantile(valid, [0.05, 0.10, 0.25, 0.75, 0.90, 0.95])
    low50 = np.isfinite(x) & (x < 50)
    low70 = np.isfinite(x) & (x < 70)
    chains = list(chains) if chains is not None and len(chains) else ["A"] * len(x)
    by_chain = defaultdict(list)
    for i, chain in enumerate(chains):
        by_chain[chain].append(i)
    tails = {}
    for threshold, low in ((50, low50), (70, low70)):
        n_tail = c_tail = 0
        runs = []
        for idx in by_chain.values():
            n_chain, c_chain, chain_runs = low_confidence_tails(low[idx])
            n_tail += n_chain
            c_tail += c_chain
            runs += chain_runs
        tails.update(
            {
                f"n_terminal_plddt_lt_{threshold}_tail_length": int(n_tail),
                f"c_terminal_plddt_lt_{threshold}_tail_length": int(c_tail),
                f"internal_plddt_lt_{threshold}_span_count": len(runs),
                f"longest_internal_plddt_lt_{threshold}_span": max(runs, default=0),
            }
        )
    return {
        "plddt_count": int(valid.size),
        "plddt_mean": float(valid.mean()),
        "plddt_median": float(np.median(valid)),
        "plddt_min": float(valid.min()),
        "plddt_max": float(valid.max()),
        "plddt_q05": float(q[0]),
        "plddt_q10": float(q[1]),
        "plddt_q25": float(q[2]),
        "plddt_q75": float(q[3]),
        "plddt_q90": float(q[4]),
        "plddt_q95": float(q[5]),
        "fraction_plddt_ge_90": float((valid >= 90).mean()),
        "fraction_plddt_70_90": float(((valid >= 70) & (valid < 90)).mean()),
        "fraction_plddt_50_70": float(((valid >= 50) & (valid < 70)).mean()),
        "fraction_plddt_lt_50": float((valid < 50).mean()),
        "longest_plddt_lt_50_span": longest_true(low50),
        "longest_plddt_lt_70_span": longest_true(low70),
        **tails,
        "plddt_values_in_range": bool(((valid >= 0) & (valid <= 100)).all()),
    }


# Backbone geometry and torsions.
def distance(a, b) -> float:
    return float(np.linalg.norm(np.asarray(a) - np.asarray(b)))


def dihedral(p0, p1, p2, p3) -> float:
    p0, p1, p2, p3 = (np.asarray(x, dtype=float) for x in (p0, p1, p2, p3))
    b0 = -(p1 - p0)
    b1 = p2 - p1
    b2 = p3 - p2
    norm = np.linalg.norm(b1)
    if norm == 0:
        return float("nan")
    b1 /= norm
    v = b0 - np.dot(b0, b1) * b1
    w = b2 - np.dot(b2, b1) * b1
    return float(np.degrees(np.arctan2(np.dot(np.cross(b1, v), w), np.dot(v, w))))


def stats(values, low=None, high=None, prefix="") -> dict:
    x = np.asarray(values, dtype=float)
    x = x[np.isfinite(x)]
    if not len(x):
        return {f"{prefix}_count": 0}
    q = np.quantile(x, [0.01, 0.05, 0.5, 0.95, 0.99])
    outlier = np.zeros(len(x), bool)
    if low is not None:
        outlier |= x < low
    if high is not None:
        outlier |= x > high
    return {
        f"{prefix}_count": len(x),
        f"{prefix}_mean": float(x.mean()),
        f"{prefix}_std": float(x.std()),
        f"{prefix}_min": float(x.min()),
        f"{prefix}_max": float(x.max()),
        f"{prefix}_q01": float(q[0]),
        f"{prefix}_q05": float(q[1]),
        f"{prefix}_median": float(q[2]),
        f"{prefix}_q95": float(q[3]),
        f"{prefix}_q99": float(q[4]),
        f"{prefix}_warning_outlier_count": int(outlier.sum()),
        f"{prefix}_warning_outlier_fraction": float(outlier.mean()),
    }


def torsion(p0, p1, p2, p3) -> float:
    return dihedral(p0, p1, p2, p3) if all(x is not None for x in (p0, p1, p2, p3)) else np.nan


# Consecutive-residue distance ranges (Angstrom) outside which a pair is an intrachain break;
# the qc block of the parse config overrides them (ca_ca_min_warning..., afdb.parse.qc_settings).
CA_CA_RANGE = (2.5, 4.5)
C_N_RANGE = (1.0, 1.8)


def backbone_metrics(
    residues: list[dict],
    ca_ca_range: tuple[float, float] = CA_CA_RANGE,
    c_n_range: tuple[float, float] = C_N_RANGE,
) -> tuple[dict, list[float], list[float], list[float], list[int]]:
    """Backbone bond and break statistics, per-residue torsions and contiguous segment ids.

    Torsions are in degrees, one value per residue i:
      phi_i   = dihedral(C_{i-1}, N_i, CA_i, C_i)
      psi_i   = dihedral(N_i, CA_i, C_i, N_{i+1})
      omega_i = dihedral(CA_{i-1}, C_{i-1}, N_i, CA_i), the peptide bond i-1 -> i
    A torsion is NaN when one of its four atoms is missing or when it spans two residues
    that are not linked: another chain or model (chain start for phi and omega, chain end
    for psi) or an intrachain break (sequence-index gap, CA-CA distance outside ca_ca_range
    or C-N distance outside c_n_range). The same ranges count the *_warning_outlier bonds.
    """
    ca_low, ca_high = ca_ca_range
    cn_low, cn_high = c_n_range
    bonds = {"n_ca": [], "ca_c": [], "c_o": [], "c_n": [], "ca_ca": []}
    # linked[i]: residue i is bonded to residue i-1 (same chain and model, no break).
    linked = []
    segment_ids = []
    segment_lengths = []
    segment_id = 0
    current = 0
    seq_gaps = ca_breaks = cn_breaks = intrachain_union = boundaries = 0
    for i, r in enumerate(residues):
        for a, b, name in [("N", "CA", "n_ca"), ("CA", "C", "ca_c"), ("C", "O", "c_o")]:
            if r[a] is not None and r[b] is not None:
                bonds[name].append(distance(r[a], r[b]))
        same = i > 0 and residues[i - 1]["chain"] == r["chain"] and residues[i - 1]["model"] == r["model"]
        broken = False
        if same:
            prev = residues[i - 1]
            gap = r["label_seq"] != prev["label_seq"] + 1
            if gap:
                seq_gaps += 1
                broken = True
            if prev["CA"] is not None and r["CA"] is not None:
                d = distance(prev["CA"], r["CA"])
                bonds["ca_ca"].append(d)
                if d < ca_low or d > ca_high:
                    ca_breaks += 1
                    broken = True
            if prev["C"] is not None and r["N"] is not None:
                d = distance(prev["C"], r["N"])
                bonds["c_n"].append(d)
                if d < cn_low or d > cn_high:
                    cn_breaks += 1
                    broken = True
        elif i and residues[i - 1]["model"] == r["model"] and residues[i - 1]["chain"] != r["chain"]:
            boundaries += 1
        linked.append(same and not broken)
        if i == 0:
            current = 1
        elif not same or broken:
            if current:
                segment_lengths.append(current)
            segment_id += 1
            current = 1
            if same and broken:
                intrachain_union += 1
        else:
            current += 1
        segment_ids.append(segment_id)
    if current:
        segment_lengths.append(current)
    n = len(residues)
    phi = [
        torsion(residues[i - 1]["C"], r["N"], r["CA"], r["C"]) if linked[i] else np.nan
        for i, r in enumerate(residues)
    ]
    psi = [
        torsion(r["N"], r["CA"], r["C"], residues[i + 1]["N"]) if i + 1 < n and linked[i + 1] else np.nan
        for i, r in enumerate(residues)
    ]
    omega = [
        torsion(residues[i - 1]["CA"], residues[i - 1]["C"], r["N"], r["CA"]) if linked[i] else np.nan
        for i, r in enumerate(residues)
    ]
    total_segments = len(segment_lengths)
    metrics = {
        "n_polymer_chain_boundaries": boundaries,
        "n_intrachain_sequence_index_gaps": seq_gaps,
        "n_intrachain_ca_ca_breaks": ca_breaks,
        "n_intrachain_c_n_breaks": cn_breaks,
        "n_intrachain_breaks_union": intrachain_union,
        "has_intrachain_breaks": bool(intrachain_union),
        "n_contiguous_segments_total": total_segments,
        "n_contiguous_segments_within_chains": total_segments,
        "n_sequence_index_gaps": seq_gaps,
        "n_ca_ca_breaks": ca_breaks,
        "n_c_n_breaks": cn_breaks,
        "n_chain_breaks_union": intrachain_union,
        "n_contiguous_segments": total_segments,
        "longest_contiguous_segment": max(segment_lengths, default=0),
        "shortest_contiguous_segment": min(segment_lengths, default=0),
        "fraction_in_largest_segment": max(segment_lengths, default=0) / len(residues) if residues else 0,
    }
    for name, vals in bonds.items():
        limits = {"ca_ca": (ca_low, ca_high), "c_n": (cn_low, cn_high)}.get(name, (None, None))
        metrics.update(stats(vals, *limits, prefix=name))
    metrics["max_ca_ca_distance_consecutive"] = metrics.get("ca_ca_max")
    metrics["max_c_n_distance_consecutive"] = metrics.get("c_n_max")
    metrics["median_ca_ca_distance_consecutive"] = metrics.get("ca_ca_median")
    metrics["median_c_n_distance_consecutive"] = metrics.get("c_n_median")
    for name, vals in [("phi", phi), ("psi", psi), ("omega", omega)]:
        metrics[f"n_{name}"] = int(np.isfinite(np.asarray(vals, dtype=float)).sum())
    om = np.abs(np.asarray(omega, dtype=float))
    om = om[np.isfinite(om)]
    if len(om):
        dev = np.abs(180 - om)
        metrics.update(
            {
                "omega_trans_fraction": float((dev <= 30).mean()),
                "omega_cis_fraction": float((om <= 30).mean()),
                "omega_noncanonical_fraction": float(((om > 30) & (dev > 30)).mean()),
                "absolute_omega_deviation_median": float(np.median(dev)),
                "absolute_omega_deviation_q95": float(np.quantile(dev, 0.95)),
            }
        )
    return metrics, phi, psi, omega, segment_ids


# CA compactness and contacts.
# Contact classes by sequence separation s=|i-j| of label_seq ids: (name, s_min, s_max exclusive).
# The ranges are those of CASP: short 6 <= s <= 11, medium 12 <= s <= 23, long s >= 24 (the
# long range of the PAE metrics too, afdb.pae.parse.LONG_RANGE). Unlike CASP, which uses CB
# atoms (CA for glycine), a contact here is two CA atoms within the cutoff (8 A).
# "total" takes its s_min from the ca_contact_min_sequence_separation setting (3): it also counts
# the local contacts 3 <= s <= 5 (helical turns), so total = local + short + medium + long.
CONTACT_CLASSES = (("short_range", 6, 12), ("medium_range", 12, 24), ("long_range", 24, None))


def ca_pair_summary(x, chain_ids, seq_ids, cutoff=8.0, min_sep=3, block=256) -> tuple[dict[str, int], float]:
    """CA-CA contact counts (distance <= cutoff) by class and the maximum CA-CA distance.

    Classes as CONTACT_CLASSES (CASP ranges, CA atoms). Pairs from different chains have no
    sequence separation and count as s=infinity: they enter total and long_range, never
    short_range or medium_range.
    """
    x = np.asarray(x, dtype=float)
    chains = np.asarray(chain_ids)
    seq = np.asarray(seq_ids, dtype=np.int64)
    counts = {"total": 0, **{name: 0 for name, _, _ in CONTACT_CLASSES}}
    max_distance = 0.0
    n = len(x)
    for start in range(0, n - 1, block):
        stop = min(start + block, n)
        d = np.sqrt(((x[start:stop, None, :] - x[None, start:, :]) ** 2).sum(axis=-1))
        upper = np.arange(start, stop)[:, None] < np.arange(start, n)[None, :]
        max_distance = max(max_distance, float(d[upper].max()))
        close = upper & (d <= cutoff)
        sep = np.abs(seq[start:stop, None] - seq[None, start:]).astype(float)
        sep[chains[start:stop, None] != chains[None, start:]] = np.inf
        counts["total"] += int((close & (sep >= min_sep)).sum())
        for name, low, high in CONTACT_CLASSES:
            selected = close & (sep >= low)
            if high is not None:
                selected &= sep < high
            counts[name] += int(selected.sum())
    return counts, max_distance


def principal_extents(x) -> np.ndarray:
    """Extents (max - min) of the points along their principal axes, by decreasing variance."""
    centered = np.asarray(x, dtype=float) - np.mean(x, axis=0)
    _, axes = np.linalg.eigh(centered.T @ centered)
    projected = centered @ axes[:, ::-1]
    return projected.max(axis=0) - projected.min(axis=0)


def compactness(coords, chain_ids, seq_ids, cutoff=8.0, min_sep=3):
    """Frame-independent CA compactness metrics and CA-CA contacts of the model."""
    points = np.asarray(coords, dtype=float)
    valid = np.isfinite(points).all(axis=1)
    x = points[valid]
    if not len(x):
        return {
            "ca_radius_of_gyration": None,
            "ca_contacts_8A": 0,
            **{f"{name}_ca_contacts_8A": 0 for name, _, _ in CONTACT_CLASSES},
        }
    center = x.mean(axis=0)
    distances = np.linalg.norm(x - center, axis=1)
    n = len(x)
    rg = float(np.sqrt(np.mean(distances**2)))
    ext = principal_extents(x)
    counts, max_distance = ca_pair_summary(
        x, np.asarray(chain_ids)[valid], np.asarray(seq_ids)[valid], cutoff, min_sep
    )
    out = {
        "ca_radius_of_gyration": rg,
        "mean_distance_to_centroid": float(distances.mean()),
        "ca_max_pairwise_distance": max_distance,
        "ca_pca_extent_1": float(ext[0]),
        "ca_pca_extent_2": float(ext[1]),
        "ca_pca_extent_3": float(ext[2]),
        "ca_pca_box_volume": float(np.prod(ext)),
        # Globular scaling Rg ~ 2.2 N^0.38 Angstrom: about 1 for a compact domain.
        "ca_rg_normalized": rg / (2.2 * n**0.38),
        "ca_contacts_8A": counts["total"],
        "ca_contact_density": counts["total"] / n,
    }
    for name, _, _ in CONTACT_CLASSES:
        out[f"{name}_ca_contacts_8A"] = counts[name]
        out[f"{name}_contact_density"] = counts[name] / n
    return out
