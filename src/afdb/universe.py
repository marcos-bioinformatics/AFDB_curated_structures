from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

# One universe fingerprint: sha256 of a schema version and the sorted model_id list.
# The production universe and its manifest carry it, so do the batch manifests and the
# schema metadata of every Step 3 Parquet.
UNIVERSE_SCHEMA_VERSION = "afdb.universe.v1"
UNIVERSE_KEY = b"afdb.universe"
PARENT_UNIVERSE_KEY = b"afdb.parent_universe"
MODEL_RECORD_FIELDS = (
    "model_id",
    "accession",
    "model_version",
    "model_start",
    "model_end",
    "model_length",
)


def _model_id(value: object) -> str:
    if not isinstance(value, str) or not value or any(character.isspace() for character in value):
        raise RuntimeError(f"invalid model_id: {value!r}")
    return value


def universe_fingerprint(model_ids: Iterable[object], *, presorted: bool = False) -> dict[str, Any]:
    """Fingerprint a model set; an empty set, a duplicate or a non-string model_id fails hard.

    With ``presorted`` the IDs are streamed (a heap merge of sorted files, say) and
    must already be strictly increasing in code-point order.
    """
    ids = map(_model_id, model_ids) if presorted else sorted(map(_model_id, model_ids))
    digest = hashlib.sha256(UNIVERSE_SCHEMA_VERSION.encode() + b"\n")
    previous, count = None, 0
    for model_id in ids:
        if previous is not None and model_id <= previous:
            raise RuntimeError(
                f"duplicate model_id: {model_id}"
                if model_id == previous
                else f"model_id not sorted: {previous} > {model_id}"
            )
        digest.update(model_id.encode("utf-8") + b"\n")
        previous, count = model_id, count + 1
    if not count:
        raise RuntimeError("model universe must be non-empty")
    return {"schema_version": UNIVERSE_SCHEMA_VERSION, "model_count": count, "sha256": digest.hexdigest()}


def assert_same_universe(expected: Mapping[str, Any], observed: Mapping[str, Any], context: str) -> None:
    if dict(expected) != dict(observed):
        raise RuntimeError(
            f"{context}: model universe mismatch: expected {expected.get('model_count')} models "
            f"sha256={expected.get('sha256')}, observed {observed.get('model_count')} models "
            f"sha256={observed.get('sha256')}"
        )


def assert_same_records(left: pd.DataFrame, right: pd.DataFrame, context: str) -> None:
    """Both frames hold the same canonical model records, whatever their row order."""
    left, right = (
        frame.loc[:, list(MODEL_RECORD_FIELDS)].sort_values("model_id").reset_index(drop=True)
        for frame in (left, right)
    )
    if len(left) != len(right):
        raise RuntimeError(f"{context}: row count mismatch: {len(left)} != {len(right)}")
    for field in MODEL_RECORD_FIELDS:
        if field in {"model_start", "model_end", "model_length"}:
            equal = (
                pd.to_numeric(left[field], errors="raise")
                .astype("int64")
                .equals(pd.to_numeric(right[field], errors="raise").astype("int64"))
            )
        else:
            equal = left[field].astype(str).equals(right[field].astype(str))
        if not equal:
            raise RuntimeError(f"{context}: canonical record mismatch for {field}")


def write_parquet_with_universe(
    frame: pd.DataFrame,
    path: Path,
    universe: Mapping[str, Any],
    *,
    parent: Mapping[str, Any] | None = None,
    compression: str = "zstd",
) -> None:
    """Atomically write ``frame`` with its fingerprint (and its parent's) in the schema metadata."""
    assert_same_universe(universe, universe_fingerprint(frame.model_id), f"write {path}")
    table = pa.Table.from_pandas(frame, preserve_index=False)
    metadata = dict(table.schema.metadata or {})
    metadata[UNIVERSE_KEY] = json.dumps(dict(universe), sort_keys=True).encode()
    if parent is not None:
        metadata[PARENT_UNIVERSE_KEY] = json.dumps(dict(parent), sort_keys=True).encode()
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        pq.write_table(table.replace_schema_metadata(metadata), temporary, compression=compression)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def read_universe(path: Path, *, parent: bool = False) -> dict[str, Any]:
    """The fingerprint stored in a Parquet file; a file's own one must match its model_id column."""
    key = PARENT_UNIVERSE_KEY if parent else UNIVERSE_KEY
    raw = (pq.read_schema(path).metadata or {}).get(key)
    if raw is None:
        raise RuntimeError(f"{key.decode()} metadata missing: {path}")
    universe = json.loads(raw)
    if not parent:
        ids = pq.read_table(path, columns=["model_id"]).column(0).to_pylist()
        assert_same_universe(universe, universe_fingerprint(ids), f"Parquet {path}")
    return universe


def stored_universe(path: Path) -> dict[str, Any] | None:
    """The verified fingerprint of a Parquet file, or None when it carries none (legacy files)."""
    if UNIVERSE_KEY not in (pq.read_schema(path).metadata or {}):
        return None
    return read_universe(path)


# The production universe: the members of `afdb members` joined to their AFDB models in
# accession_ids.csv (accession, model_start, model_end, model_id, model_version), length 40-1200,
# one row per model_id, only AF-<accession>-F<n> model IDs and one model per accession and residue
# range (the highest model_version), ranked by SHA256(RANKING_SEED + "\t" + model_id); optionally
# at most K models per cluster.
def cap_suffix(max_members_per_cluster: int | None) -> str:
    """'' for the full universe, '_k<K>' for one capped at K models per cluster."""
    if max_members_per_cluster is None:
        return ""
    if type(max_members_per_cluster) is not int or max_members_per_cluster < 1:
        raise ValueError(f"max_members_per_cluster must be a positive integer: {max_members_per_cluster!r}")
    return f"_k{max_members_per_cluster}"


def universe_file(tag: str, max_members_per_cluster: int | None = None) -> str:
    """The production universe Parquet of the cluster gate `tag` (see afdb.clusters) and cap K."""
    return f"afdb_production_model_universe_{tag}{cap_suffix(max_members_per_cluster)}.parquet"


def universe_files(tag: str, max_members_per_cluster: int | None = None) -> tuple[str, str, str, str]:
    """The universe Parquet, its manifest, its same-range duplicates TSV and its model ID class
    exclusions TSV; a cap K adds _k<K>."""
    suffix = cap_suffix(max_members_per_cluster)
    return (
        universe_file(tag, max_members_per_cluster),
        f"production_universe_manifest{suffix}.json",
        f"same_range_duplicates_{tag}{suffix}.tsv.gz",
        f"model_id_class_exclusions_{tag}{suffix}.tsv.gz",
    )


UNIVERSE = universe_file("avgplddt_gt85")  # the default gate, afdb.clusters.DEFAULT_GATE_TAG
UNIVERSE_MANIFEST = "production_universe_manifest.json"
SAME_RANGE_DUPLICATES, MODEL_ID_CLASS_EXCLUSIONS = universe_files("avgplddt_gt85")[2:]
MODEL_LENGTH_MIN, MODEL_LENGTH_MAX = 40, 1_200
RANKING_SEED = "20260809"
# length_bin of every model: its own length, model_end - model_start + 1 (afdb split stratifies
# the clusters by another bin, rep_length_bin, of the representative's length).
LENGTH_BINS = ((40, 49), (50, 99), (100, 199), (200, 399), (400, 799), (800, 1200))
VALID_MODEL = (
    "coalesce(model_id <> '' AND try_cast(model_version AS BIGINT) > 0 "
    "AND model_start >= 1 AND model_end >= model_start, false)"
)
RANK_ORDER = f"sha256('{RANKING_SEED}' || chr(9) || model_id), model_id"
# The AFDB UniProt model ID class, AF-<accession>-F<n> with the model's own accession: the models
# the AFDB Foldseek clusters were computed on. accession_ids.csv also lists models of other ID
# schemes (in AFDB v6, AF-<number> models of ColabFold, often homodimers); the universe leaves them out.
UNIPROT_MODEL_ID = (
    "(starts_with(model_id, 'AF-' || accession || '-F') AND "
    "regexp_full_match(substr(model_id, length(accession) + 6), '[1-9][0-9]*'))"
)
UNIPROT_LIKE_MODEL_ID = "regexp_full_match(model_id, 'AF-[A-Z0-9]+-F[1-9][0-9]*')"
MODEL_ID_CLASS_RULE = (
    "only model_ids of the AFDB UniProt class AF-<accession>-F<n> (the model's own "
    "accession, n >= 1), the models the AFDB Foldseek clusters were computed on. Every "
    "other model that is not a same-range duplicate of a universe model is listed in the "
    "model ID class exclusions TSV, with reason non_uniprot_model_id_class (another ID "
    "scheme, such as AF-<number>) or model_id_accession_mismatch (AF-<other "
    "accession>-F<n>)."
)
# One accession and residue range can carry several model_ids (in AFDB v6, an AF-<accession>-F1
# model and AF-<number> ones of other model versions); the universe keeps one AF-<accession>-F<n>.
RANGE_ORDER = "uniprot_model_id DESC, CAST(model_version AS BIGINT) DESC, model_id"
SAME_RANGE_RULE = (
    "one model per (accession, model_start, model_end) among the AF-<accession>-F<n> "
    "models: the highest model_version, then the smallest model_id. The other models of "
    "that range with an equal or lower model_version, whatever their ID class, are listed "
    "in the same-range duplicates TSV with the kept model. Distinct ranges of an accession "
    "are all kept (multi_range_accessions)."
)
CAP_RULE = (
    "per cluster (rep_id), the models of its representative first, then the others by global "
    f"rank SHA256('{RANKING_SEED}\\t' + model_id), model_id; at most max_members_per_cluster "
    "models (null: all of them). cluster_universe_size counts the models of the cluster "
    "before the cap."
)


def accession_scan(path: Path) -> str:
    # The parallel CSV reader of DuckDB 1.5.2 fails on this file; strict_mode=false likewise.
    from .clusters import sql_path

    return (
        f"read_csv('{sql_path(path)}', header=false, delim=',', parallel=false, "
        "auto_detect=false, quote='', escape='', strict_mode=false, columns={"
        "'accession':'VARCHAR','model_start':'BIGINT','model_end':'BIGINT',"
        "'model_id':'VARCHAR','model_version':'VARCHAR'})"
    )


def _fingerprint(con, table: str) -> dict[str, Any]:
    reader = con.execute(f"SELECT model_id FROM {table} ORDER BY model_id").to_arrow_reader(
        batch_size=100_000
    )
    return universe_fingerprint(
        (model_id for batch in reader for model_id in batch.column(0).to_pylist()), presorted=True
    )


def materialize(
    output_dir: Path,
    accessions: Path,
    *,
    source_commit: str,
    temp_dir: Path | None = None,
    memory_limit: str = "4GB",
    threads: int = 8,
    max_members_per_cluster: int | None = None,
) -> dict[str, Any]:
    """Join the members in output_dir to accession_ids.csv and write the ranked universe.

    With ``max_members_per_cluster`` K, each cluster keeps at most K models (CAP_RULE) and the
    outputs carry the suffix _k<K>; by default every member is kept.
    """
    from .clusters import (
        cluster_files,
        connect,
        copy_parquet,
        copy_to,
        find_gate,
        publish_json,
        read_json,
        refuse_existing,
        require_sha256,
        source_record,
        sql_path,
        utc_now,
    )
    from .config import sha256_file
    from .members import MEMBERSHIP_RULE, ambiguous_entries, member_files

    if not source_commit.strip():
        raise ValueError("source_commit must be non-empty")
    cap = max_members_per_cluster
    cap_suffix(cap)
    output_dir = output_dir.expanduser().resolve()
    accessions = accessions.expanduser().resolve()
    gate, clusters_doc = find_gate(output_dir)
    members_name, member_summary_name, ambiguous_name = member_files(gate.tag)
    members_doc = read_json(output_dir / member_summary_name)
    universe_path, manifest_path, duplicates_path, id_class_path = (
        output_dir / name for name in universe_files(gate.tag, cap)
    )
    refuse_existing(universe_path, manifest_path, duplicates_path, id_class_path)
    clusters_path, members_path = output_dir / cluster_files(gate.tag)[0], output_dir / members_name
    require_sha256(clusters_path, clusters_doc["files"]["clusters"]["sha256"], "afdb universe")
    require_sha256(members_path, members_doc["files"]["members"]["sha256"], "afdb universe")
    if members_doc["clusters_sha256"] != clusters_doc["files"]["clusters"]["sha256"]:
        raise RuntimeError("afdb universe: the members were expanded from other clusters")
    accession_record = source_record(accessions)
    length_bin = " ".join(
        f"WHEN model_length BETWEEN {low} AND {high} THEN '{low}-{high}'" for low, high in LENGTH_BINS
    )
    with connect(temp_dir or output_dir, memory_limit, threads) as con:
        con.execute(f"CREATE TABLE clusters AS SELECT * FROM read_parquet('{sql_path(clusters_path)}')")
        con.execute(f"CREATE TABLE members AS SELECT * FROM read_parquet('{sql_path(members_path)}')")
        con.execute(f"CREATE TABLE ambiguous AS {ambiguous_entries('members')}")
        con.execute(f"""CREATE TABLE joined AS
            SELECT m.rep_id, m.entry_id, a.model_id, a.accession, a.model_version,
              a.model_start, a.model_end, m.is_representative, m.is_dark, m.n_members,
              m.rep_length, m.avg_length, m.rep_plddt, m.avg_plddt, m.member_tax_id,
              m.cluster_lca_tax_id
            FROM members m ANTI JOIN ambiguous USING (entry_id)
            JOIN {accession_scan(accessions)} a ON m.entry_id = a.accession""")
        con.execute(f"""CREATE TABLE models AS
            SELECT rep_id, entry_id, model_id, accession, model_version, model_start, model_end,
              model_length, CASE {length_bin} END AS length_bin, is_representative, is_dark,
              n_members, rep_length, avg_length, rep_plddt, avg_plddt, member_tax_id,
              cluster_lca_tax_id
            FROM (SELECT *, model_end - model_start + 1 AS model_length FROM joined WHERE {VALID_MODEL})
            WHERE model_length BETWEEN {MODEL_LENGTH_MIN} AND {MODEL_LENGTH_MAX}""")
        entries, joined_entries, joined_rows, invalid_rows, out_of_range = con.execute(
            f"""SELECT (SELECT count(DISTINCT entry_id) FROM members ANTI JOIN ambiguous USING (entry_id)),
              count(DISTINCT entry_id), count(*), count(*) FILTER (WHERE NOT {VALID_MODEL}),
              count(*) FILTER (WHERE {VALID_MODEL} AND model_end - model_start + 1
                               NOT BETWEEN {MODEL_LENGTH_MIN} AND {MODEL_LENGTH_MAX})
            FROM joined"""
        ).fetchone()
        conflicting = con.execute(
            "SELECT count(*) FROM (SELECT model_id FROM models GROUP BY model_id HAVING "
            "count(DISTINCT (accession, model_version, model_start, model_end, model_length)) > 1)"
        ).fetchone()[0]
        if conflicting:
            raise RuntimeError(f"conflicting canonical records for model_id: {conflicting}")
        model_rows = con.execute("SELECT count(*) FROM models").fetchone()[0]
        # Repeated accession_ids.csv rows repeat a model; keep one row per model_id.
        con.execute("""CREATE TABLE unique_models AS
            SELECT * EXCLUDE (model_duplicate_rank)
            FROM (SELECT *, row_number() OVER (PARTITION BY model_id
                    ORDER BY rep_id, entry_id, member_tax_id ASC NULLS LAST) AS model_duplicate_rank
                  FROM models)
            WHERE model_duplicate_rank = 1""")
        unique_rows = con.execute("SELECT count(*) FROM unique_models").fetchone()[0]
        # Only AF-<accession>-F<n> models (MODEL_ID_CLASS_RULE), one per accession and residue range
        # (SAME_RANGE_RULE). Every other model gets one outcome: a same-range duplicate of the kept
        # model when that one has an equal or higher model_version, else a model ID class exclusion.
        window = f"(PARTITION BY accession, model_start, model_end ORDER BY {RANGE_ORDER})"
        con.execute(f"""CREATE TABLE range_ranked AS
            SELECT *, CASE WHEN range_rank = 1 AND uniprot_model_id THEN 'universe'
                WHEN kept_is_uniprot AND CAST(model_version AS BIGINT) <= CAST(kept_model_version AS BIGINT)
                THEN 'same_range' ELSE 'model_id_class' END AS outcome
            FROM (SELECT *, row_number() OVER {window} AS range_rank,
                    first_value(model_id) OVER {window} AS kept_model_id,
                    first_value(model_version) OVER {window} AS kept_model_version,
                    first_value(uniprot_model_id) OVER {window} AS kept_is_uniprot
                  FROM (SELECT *, {UNIPROT_MODEL_ID} AS uniprot_model_id FROM unique_models))""")
        con.execute("""CREATE TABLE duplicates AS
            SELECT model_id, accession, model_version, model_start, model_end, rep_id,
              kept_model_id, kept_model_version,
              CASE WHEN CAST(model_version AS BIGINT) < CAST(kept_model_version AS BIGINT)
                THEN 'older_model_version' ELSE 'same_model_version' END AS reason
            FROM range_ranked WHERE outcome = 'same_range'""")
        con.execute(f"""CREATE TABLE id_class_exclusions AS
            SELECT model_id, accession, model_version, model_start, model_end, rep_id,
              CASE WHEN {UNIPROT_LIKE_MODEL_ID} THEN 'model_id_accession_mismatch'
                ELSE 'non_uniprot_model_id_class' END AS reason
            FROM range_ranked WHERE outcome = 'model_id_class'""")
        con.execute("""CREATE TABLE universe_models AS
            SELECT * EXCLUDE (uniprot_model_id, range_rank, kept_model_id, kept_model_version,
                              kept_is_uniprot, outcome),
              count(*) OVER (PARTITION BY rep_id) AS cluster_universe_size
            FROM range_ranked WHERE outcome = 'universe'""")
        selected = "universe_models"
        if cap is not None:
            con.execute(f"""CREATE TABLE capped AS
                SELECT * EXCLUDE (cluster_rank)
                FROM (SELECT *, row_number() OVER (PARTITION BY rep_id
                        ORDER BY is_representative DESC, {RANK_ORDER}) AS cluster_rank
                      FROM universe_models)
                WHERE cluster_rank <= {cap}""")
            selected = "capped"
        con.execute(f"""CREATE TABLE ranked AS
            SELECT row_number() OVER (ORDER BY {RANK_ORDER}) AS global_rank, * FROM {selected}""")
        model_count, total_residues = con.execute("SELECT count(*), sum(model_length) FROM ranked").fetchone()
        uncapped_count, clusters_over_cap = con.execute(
            "SELECT count(*), "
            f"count(DISTINCT rep_id) FILTER (WHERE cluster_universe_size > {cap or 'cluster_universe_size'}) "
            "FROM universe_models"
        ).fetchone()
        multi_range_accessions, multi_range_models = con.execute(
            "SELECT count(*), coalesce(sum(models), 0) FROM (SELECT count(*) AS models FROM universe_models "
            "GROUP BY accession HAVING count(*) > 1)"
        ).fetchone()
        duplicate_count, duplicate_groups = con.execute(
            "SELECT count(*), count(DISTINCT (accession, model_start, model_end)) FROM duplicates"
        ).fetchone()
        reasons = {"older_model_version": 0, "same_model_version": 0}
        reasons.update(con.execute("SELECT reason, count(*) FROM duplicates GROUP BY 1").fetchall())
        id_class_count = con.execute("SELECT count(*) FROM id_class_exclusions").fetchone()[0]
        id_class_reasons = {"non_uniprot_model_id_class": 0, "model_id_accession_mismatch": 0}
        id_class_reasons.update(
            con.execute("SELECT reason, count(*) FROM id_class_exclusions GROUP BY 1").fetchall()
        )
        other_class_count, other_class_duplicates = con.execute(
            "SELECT count(*), count(*) FILTER (WHERE outcome = 'same_range') FROM range_ranked "
            "WHERE NOT uniprot_model_id"
        ).fetchone()
        universe = _fingerprint(con, "ranked")
        uncapped = universe if cap is None else _fingerprint(con, "universe_models")
        # Every cluster keeps min(K, size) models, its representative's first, and every model
        # carries the size of its cluster before the cap; no accession repeats a residue range and
        # every model_id is AF-<accession>-F<n>.
        bad_clusters = con.execute(f"""
            WITH u AS (SELECT rep_id, count(*) AS size, bool_or(is_representative) AS has_rep
                       FROM universe_models GROUP BY rep_id),
                 r AS (SELECT rep_id, count(*) AS n, bool_or(is_representative) AS has_rep,
                         min(cluster_universe_size) AS low, max(cluster_universe_size) AS high
                       FROM ranked GROUP BY rep_id)
            SELECT count(*) FROM u FULL JOIN r USING (rep_id)
            WHERE r.n IS DISTINCT FROM least(u.size, {cap or "u.size"}) OR r.low IS DISTINCT FROM u.size
              OR r.high IS DISTINCT FROM u.size OR (u.has_rep AND NOT r.has_rep)""").fetchone()[0]
        repeated_ranges = con.execute(
            "SELECT count(*) FROM (SELECT 1 FROM ranked GROUP BY accession, model_start, model_end "
            "HAVING count(*) > 1)"
        ).fetchone()[0]
        if (
            universe["model_count"] != model_count
            or uncapped["model_count"] != uncapped_count
            or unique_rows != uncapped_count + duplicate_count + id_class_count
            or bad_clusters
            or repeated_ranges
            or con.execute(
                "SELECT count(*) FROM ranked WHERE global_rank NOT BETWEEN 1 AND ? OR model_length "
                f"NOT BETWEEN {MODEL_LENGTH_MIN} AND {MODEL_LENGTH_MAX} OR NOT {UNIPROT_MODEL_ID}",
                [model_count],
            ).fetchone()[0]
        ):
            raise RuntimeError(
                "production model universe rank/length/duplicate/id-class/cap validation failed"
            )
        copy_parquet(
            con,
            "SELECT * FROM ranked ORDER BY global_rank",
            universe_path,
            {UNIVERSE_KEY.decode(): json.dumps(universe, sort_keys=True)},
        )
        for table, path in (("duplicates", duplicates_path), ("id_class_exclusions", id_class_path)):
            copy_to(
                con,
                f"SELECT * FROM {table} ORDER BY model_id",
                path,
                "FORMAT CSV, HEADER true, DELIMITER '\t', COMPRESSION gzip",
            )
        entries_with_models = con.execute("SELECT count(DISTINCT entry_id) FROM universe_models").fetchone()[
            0
        ]
        stats = con.execute(
            """SELECT min(model_length), avg(model_length), median(model_length),
                 quantile_cont(model_length, 0.90), quantile_cont(model_length, 0.95),
                 quantile_cont(model_length, 0.99), max(model_length),
                 count(DISTINCT entry_id), count(DISTINCT rep_id),
                 avg(avg_plddt), median(avg_plddt), quantile_cont(avg_plddt, 0.95),
                 min(rep_plddt), avg(rep_plddt), median(rep_plddt), quantile_cont(rep_plddt, 0.95)
               FROM ranked"""
        ).fetchone()
        bins = con.execute(
            "SELECT length_bin, count(*), count(*) / ?::DOUBLE, sum(model_length), "
            "sum(model_length) / ?::DOUBLE FROM ranked GROUP BY length_bin ORDER BY min(model_length)",
            [model_count, total_residues],
        ).fetchall()
        first = con.execute(
            "SELECT global_rank, model_id FROM ranked ORDER BY global_rank LIMIT 10"
        ).fetchall()
        last = con.execute(
            "SELECT global_rank, model_id FROM ranked ORDER BY global_rank DESC LIMIT 10"
        ).fetchall()[::-1]
        cluster_count, min_avg, null_lca, zero_lca = con.execute(
            "SELECT count(*), min(avg_plddt), count(*) FILTER (WHERE lca_tax_id IS NULL), "
            "count(*) FILTER (WHERE lca_tax_id = 0) FROM clusters"
        ).fetchone()
        member_count = con.execute("SELECT count(*) FROM members").fetchone()[0]
        ambiguous = con.execute("SELECT count(*) FROM ambiguous").fetchone()[0]
    files = {
        "clusters": clusters_path,
        "members": members_path,
        "model_universe": universe_path,
        "ambiguous_entry_ids": output_dir / ambiguous_name,
        "same_range_duplicates": duplicates_path,
        "model_id_class_exclusions": id_class_path,
    }
    manifest = {
        "schema_version": "afdb.production-universe.manifest.v4",
        "created_at": utc_now(),
        "source_commit": source_commit,
        "sources": {"afdbclusters": members_doc["source"], "accession_ids": accession_record},
        "source_paths_are_provenance_only": True,
        "cluster_filter": gate.filter,
        "membership_rule": MEMBERSHIP_RULE,
        "model_length_min": MODEL_LENGTH_MIN,
        "model_length_max": MODEL_LENGTH_MAX,
        "ranking_seed": int(RANKING_SEED),
        "ranking_definition": f"SHA256('{RANKING_SEED}\\t' + model_id) ASC, model_id ASC",
        "universe": universe,
        "max_members_per_cluster": cap,
        "cluster_cap": {
            "rule": CAP_RULE,
            "uncapped_model_count": uncapped_count,
            "uncapped_universe": uncapped,
            "clusters_over_cap": clusters_over_cap,
            "models_dropped_by_cap": uncapped_count - model_count,
        },
        "cluster_count": cluster_count,
        "member_count": member_count,
        "model_count": model_count,
        "total_residues": total_residues,
        "unique_entry_id": stats[7],
        "unique_rep_id": stats[8],
        "ambiguous_entry_id_count": ambiguous,
        "exact_duplicate_membership_count": members_doc["exact_duplicate_rows"],
        "duplicate_model_id_count": model_rows - unique_rows,
        "conflicting_model_id_count": conflicting,
        "model_id_class": {
            "rule": MODEL_ID_CLASS_RULE,
            "excluded_model_count": id_class_count,
            "excluded_by_reason": id_class_reasons,
            "basis": "unique models of the valid ranges and lengths, before any cap; each excluded model "
            "is counted once, here or in same_range_duplicates",
            "other_class_model_count": other_class_count,
            "other_class_in_same_range_duplicates": other_class_duplicates,
        },
        "same_range_duplicates": {
            "rule": SAME_RANGE_RULE,
            "ranges_with_duplicates": duplicate_groups,
            "dropped_model_count": duplicate_count,
            "dropped_by_reason": reasons,
        },
        "multi_range_accessions": {
            "basis": "accessions with several distinct residue ranges in the universe before any cap",
            "accession_count": multi_range_accessions,
            "model_count": multi_range_models,
        },
        "nmem_audit": members_doc["nmem_audit"],
        "accession_join": {
            "unambiguous_member_entries": entries,
            "entries_with_accession_rows": joined_entries,
            "entries_without_accession_rows": entries - joined_entries,
            "accession_rows": joined_rows,
            "invalid_model_rows": invalid_rows,
            "out_of_length_range_rows": out_of_range,
            "entries_with_models": entries_with_models,
        },
        "taxonomy_counts": {
            "cluster_null_lca_tax_id": null_lca,
            "cluster_zero_lca_tax_id": zero_lca,
            "member_null_member_tax_id": members_doc["member_null_member_tax_id"],
            "member_zero_member_tax_id": members_doc["member_zero_member_tax_id"],
        },
        "model_length_statistics": dict(
            zip(("min", "mean", "median", "p90", "p95", "p99", "max"), stats[0:7], strict=True)
        ),
        "avg_plddt_statistics": {"min": min_avg, "mean": stats[9], "median": stats[10], "p95": stats[11]},
        "rep_plddt_statistics": dict(zip(("min", "mean", "median", "p95"), stats[12:16], strict=True)),
        "length_bins": [
            {
                "length_bin": row[0],
                "models": row[1],
                "fraction_models": row[2],
                "total_residues": row[3],
                "fraction_residues": row[4],
            }
            for row in bins
        ],
        "first_10": [{"global_rank": rank, "model_id": model_id} for rank, model_id in first],
        "last_10": [{"global_rank": rank, "model_id": model_id} for rank, model_id in last],
        "files": {name: {"name": path.name, "sha256": sha256_file(path)} for name, path in files.items()},
    }
    publish_json(manifest_path, manifest)
    return manifest
