"""Steps 1-3, tables only (no structure is downloaded).

afdb select (steps 1-2) keeps the Foldseek clusters of file 2 of the AFDB clusters v6 files
(Barrio-Hernandez et al. 2023) whose representative pLDDT is above R and whose mean pLDDT is above
A. afdb universe (step 3) takes their Foldseek members (cluFlag 1 rows of file 1), joins them to
their AlphaFold DB models in accession_ids.csv and keeps up to K models per cluster, ranked in a
fixed pseudo-random order (global_rank). docs/OPERATIONS.md states the rules.
"""

from __future__ import annotations

import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import date
from pathlib import Path
from typing import Any

import duckdb

from .common import (
    SCHEMAS,
    Blocked,
    IntegrityError,
    UsageError,
    done_before,
    fingerprint,
    provenance,
    read_json,
    replacing,
    sha256_file,
    utc_now,
    write_json,
)

# The AFDB clusters v6 files: headerless TSVs, plain or gzip.
SUMMARY_FILE = "2-repId_isDark_nMem_repLen_avgLen_repPlddt_avgPlddt_LCAtaxId.tsv"
MEMBERSHIP_FILE = "1-AFDBClusters-repId_entryId_cluFlag_taxId.tsv"
# Upstream rewrote the cluFlag column of file 1 on this date.
CLUFLAG_CORRECTION = "2026-08-10"
# cluFlag 1: clustered by Foldseek (AFDB clusters); 2: clustered by MMseqs2 only (AFDB50).
MEMBER_FLAG, KNOWN_FLAGS = 1, (1, 2)
CLUSTERS, CLUSTERS_MANIFEST = "clusters.parquet", "clusters.json"
MODEL_LENGTH_MIN, MODEL_LENGTH_MAX = 40, 1200
# length_bin: bins that start at these lengths, the first at the minimum length.
LENGTH_BIN_STARTS = (50, 100, 200, 400, 800)
RANKING_SEED = "20260809"
RANK_ORDER = f"sha256('{RANKING_SEED}' || chr(9) || model_id), model_id"
RANKING_DEFINITION = f"SHA256('{RANKING_SEED}\\t' + model_id) ASC, model_id ASC"
# The cap keeps the representative's model first, then the others in an order of their own,
# independent of the rank, so that the models kept are not those of the first ranks.
CAP_ORDER = f"sha256('{RANKING_SEED}' || chr(9) || 'cap' || chr(9) || model_id), model_id"
CAP_DEFINITION = f"is_representative DESC, SHA256('{RANKING_SEED}\\tcap\\t' + model_id) ASC, model_id ASC"
VALID_MODEL = (
    "coalesce(model_id <> '' AND try_cast(model_version AS BIGINT) > 0 "
    "AND model_start >= 1 AND model_end >= model_start, false)"
)
# The AFDB UniProt model class, AF-<accession>-F<n> with the model's own accession: the models the
# Foldseek clusters were computed on (accession_ids.csv also lists AF-<number> models).
UNIPROT_MODEL_ID = (
    "(starts_with(model_id, 'AF-' || accession || '-F') AND "
    "regexp_full_match(substr(model_id, length(accession) + 6), '[1-9][0-9]*'))"
)
RANGE_ORDER = "uniprot_model_id DESC, CAST(model_version AS BIGINT) DESC, model_id"


def _sql(path: Path | str) -> str:
    return str(path).replace("'", "''")


@contextmanager
def connect(temp_dir: Path, memory_limit: str, threads: int) -> Iterator[duckdb.DuckDBPyConnection]:
    """A disk-backed DuckDB session in a private directory under temp_dir, removed afterwards."""
    temp_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="afdb-duckdb-", dir=temp_dir) as work:
        con = duckdb.connect(str(Path(work) / "work.duckdb"))
        try:
            con.execute(
                f"SET threads={int(threads)}; SET memory_limit='{_sql(memory_limit)}'; "
                f"SET preserve_insertion_order=false; SET temp_directory='{_sql(Path(work) / 'spill')}'; "
                "SET enable_progress_bar=false"
            )
            yield con
        finally:
            con.close()


def _copy_parquet(con: duckdb.DuckDBPyConnection, query: str, path: Path) -> None:
    with replacing(path) as temporary:
        con.execute(
            f"COPY ({query}) TO '{_sql(temporary)}' (FORMAT PARQUET, COMPRESSION ZSTD, ROW_GROUP_SIZE 100000)"
        )


def source_file(source_dir: Path, name: str) -> Path:
    """An AFDB clusters file, plain or gzip (the plain one first)."""
    for candidate in (source_dir / name, source_dir / f"{name}.gz"):
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(source_dir / name)


def source_record(path: Path) -> dict[str, Any]:
    """Provenance of a source file; a SHA256SUMS.txt next to it that lists it must agree."""
    digest, listed = sha256_file(path), None
    sums = path.parent / "SHA256SUMS.txt"
    if sums.is_file():
        for line in sums.read_text(encoding="utf-8").splitlines():
            parts = line.split()
            if len(parts) == 2 and parts[1].lstrip("*") == path.name:
                listed = parts[0]
    if listed not in (None, digest):
        raise IntegrityError(f"sha256 of {path} differs from {sums}")
    return {"path": str(path), "size_bytes": path.stat().st_size, "sha256": digest}


def select(
    source_dir: Path,
    output_dir: Path,
    *,
    downloaded_on: str,
    rep_plddt_gt: float = 90.0,
    avg_plddt_gt: float = 85.0,
    source_commit: str | None = None,
) -> dict[str, Any]:
    """Steps 1-2: the clusters of file 2 with rep_plddt > rep_plddt_gt and avg_plddt > avg_plddt_gt."""
    for value in (rep_plddt_gt, avg_plddt_gt):
        if not 0.0 <= value < 100.0:
            raise UsageError(f"pLDDT threshold outside [0, 100): {value}")
    source_dir, output_dir = source_dir.expanduser().resolve(), output_dir.expanduser().resolve()
    try:
        day = date.fromisoformat(downloaded_on).isoformat()
    except ValueError:
        raise UsageError(f"--downloaded-on is not a date (YYYY-MM-DD): {downloaded_on}") from None
    if day < CLUFLAG_CORRECTION:
        raise Blocked(
            f"cluster files downloaded on {day}, before the cluFlag correction of {CLUFLAG_CORRECTION}: "
            "their Foldseek memberships are wrong; download them again"
        )
    parameters = {
        "source_dir": str(source_dir),
        "downloaded_on": day,
        "rep_plddt_gt": float(rep_plddt_gt),
        "avg_plddt_gt": float(avg_plddt_gt),
    }
    manifest_path = output_dir / CLUSTERS_MANIFEST
    if done := done_before(manifest_path, "clusters", parameters):
        return done
    summary = source_file(source_dir, SUMMARY_FILE)
    record = source_record(summary)
    scan = (
        f"read_csv('{_sql(summary)}', delim='\\t', header=false, strict_mode=true, quote='', escape='', "
        "columns={'rep_id':'VARCHAR','is_dark':'TINYINT','n_members':'BIGINT','rep_length':'INTEGER',"
        "'avg_length':'DOUBLE','rep_plddt':'DOUBLE','avg_plddt':'DOUBLE','lca_tax_id':'BIGINT'})"
    )
    with connect(output_dir, "2GB", 4) as con:
        con.execute(f"CREATE TABLE source AS SELECT * FROM {scan}")
        total, unique = con.execute("SELECT count(*), count(DISTINCT rep_id) FROM source").fetchone()
        if total != unique:
            raise IntegrityError(f"file 2 repeats {total - unique} rep_id rows")
        con.execute(
            "CREATE TABLE clusters AS SELECT * FROM source WHERE rep_plddt > ? AND avg_plddt > ?",
            [rep_plddt_gt, avg_plddt_gt],
        )
        required = ("rep_id", "is_dark", "n_members", "rep_length", "avg_length", "rep_plddt", "avg_plddt")
        nulls = " OR ".join(f"{name} IS NULL" for name in required)
        query = f"SELECT count(*), count(*) FILTER (WHERE is_dark = 1), count(*) FILTER (WHERE {nulls})"
        count, dark, empty = con.execute(f"{query} FROM clusters").fetchone()
        if empty:
            raise IntegrityError(f"{empty} selected clusters with empty fields in file 2")
        if not count:
            raise Blocked("the cluster filter kept no cluster")
        _copy_parquet(con, "SELECT * FROM clusters ORDER BY rep_id", output_dir / CLUSTERS)
    manifest = {
        "schema_version": SCHEMAS["clusters"],
        "created_at": utc_now(),
        "provenance": provenance(source_commit),
        "parameters": parameters,
        "source": {"summary": record},
        "counts": {"source_clusters": total, "clusters": count, "dark_clusters": dark},
        "clusters_sha256": sha256_file(output_dir / CLUSTERS),
    }
    write_json(manifest_path, manifest)
    return manifest


def universe_name(cap: int | None, min_length: int, max_length: int) -> str:
    """universe, with _len<MIN>-<MAX> for other lengths than the defaults and _k<K> for a cap."""
    lengths = (min_length, max_length) != (MODEL_LENGTH_MIN, MODEL_LENGTH_MAX)
    return "universe" + (f"_len{min_length}-{max_length}" if lengths else "") + (f"_k{cap}" if cap else "")


def universe_manifest(parquet: Path) -> dict[str, Any]:
    """The manifest next to a universe Parquet; the Parquet must be the one it describes."""
    document = read_json(parquet.with_suffix(".json"), "universe")
    if sha256_file(parquet) != document["parquet_sha256"]:
        raise IntegrityError(f"{parquet} changed since afdb universe wrote it")
    return document


def _fingerprint(con: duckdb.DuckDBPyConnection, table: str) -> dict[str, Any]:
    reader = con.execute(f"SELECT model_id FROM {table} ORDER BY model_id").to_arrow_reader(100_000)
    return fingerprint(
        (model_id for batch in reader for model_id in batch.column(0).to_pylist()), presorted=True
    )


def build_universe(
    output_dir: Path,
    accessions: Path,
    *,
    source_dir: Path | None = None,
    max_members_per_cluster: int | None = None,
    min_length: int = MODEL_LENGTH_MIN,
    max_length: int = MODEL_LENGTH_MAX,
    temp_dir: Path | None = None,
    memory_limit: str = "4GB",
    threads: int = 8,
    source_commit: str | None = None,
) -> dict[str, Any]:
    """Step 3: the ranked universe of the clusters of afdb select in output_dir."""
    cap = max_members_per_cluster
    if cap is not None and cap < 1 or not 1 <= min_length <= max_length:
        raise UsageError("K must be positive and the lengths 1 <= min <= max")
    output_dir, accessions = output_dir.expanduser().resolve(), accessions.expanduser().resolve()
    clusters_doc = read_json(output_dir / CLUSTERS_MANIFEST, "clusters")
    clusters_path = output_dir / CLUSTERS
    if sha256_file(clusters_path) != clusters_doc["clusters_sha256"]:
        raise IntegrityError(f"{clusters_path} changed since afdb select wrote it")
    source_dir = (source_dir or Path(clusters_doc["parameters"]["source_dir"])).expanduser().resolve()
    if sha256_file(source_file(source_dir, SUMMARY_FILE)) != clusters_doc["source"]["summary"]["sha256"]:
        raise IntegrityError(f"file 2 in {source_dir} is not the one afdb select read")
    name = universe_name(cap, min_length, max_length)
    parquet_path, manifest_path = output_dir / f"{name}.parquet", output_dir / f"{name}.json"
    membership = source_file(source_dir, MEMBERSHIP_FILE)
    parameters = {
        "clusters_sha256": clusters_doc["clusters_sha256"],
        # A changed input (size or modification time) is not taken for the one already read.
        "inputs": {
            str(path): [path.stat().st_size, path.stat().st_mtime_ns] for path in (membership, accessions)
        },
        "max_members_per_cluster": cap,
        "min_length": min_length,
        "max_length": max_length,
    }
    if done := done_before(manifest_path, "universe", parameters):
        return done
    sources = {"membership": source_record(membership), "accession_ids": source_record(accessions)}
    starts = [min_length, *(start for start in LENGTH_BIN_STARTS if min_length < start <= max_length)]
    bins = " ".join(
        f"WHEN model_length BETWEEN {low} AND {high} THEN '{low}-{high}'"
        for low, high in zip(starts, [start - 1 for start in starts[1:]] + [max_length], strict=True)
    )
    with connect(temp_dir or output_dir, memory_limit, threads) as con:
        q = con.execute
        q(f"CREATE TABLE clusters AS SELECT * FROM read_parquet('{_sql(clusters_path)}')")
        # One pass over file 1: the rows of the selected clusters, exact duplicates counted.
        q(f"""CREATE TABLE rows AS
            SELECT m.rep_id, m.entry_id, m.cluster_flag, m.member_tax_id, count(*) AS multiplicity
            FROM read_csv('{_sql(membership)}', delim='\\t', header=false, strict_mode=true, quote='',
                 escape='', columns={{'rep_id':'VARCHAR','entry_id':'VARCHAR','cluster_flag':'SMALLINT',
                 'member_tax_id':'BIGINT'}}) m
            SEMI JOIN clusters c ON m.rep_id = c.rep_id GROUP BY 1, 2, 3, 4""")
        flags = {flag for (flag,) in q("SELECT DISTINCT cluster_flag FROM rows").fetchall()}
        if flags - set(KNOWN_FLAGS) or q("SELECT count(*) FROM rows WHERE entry_id IS NULL").fetchone()[0]:
            raise IntegrityError(f"file 1 has empty entryIds or cluFlag values outside {KNOWN_FLAGS}")
        q(f"""CREATE TABLE members AS
            SELECT r.rep_id, r.entry_id, r.member_tax_id, (r.rep_id = r.entry_id) AS is_representative,
              c.is_dark, c.n_members, c.rep_length, c.avg_length, c.rep_plddt, c.avg_plddt,
              c.lca_tax_id AS cluster_lca_tax_id, r.multiplicity
            FROM rows r JOIN clusters c ON r.rep_id = c.rep_id WHERE r.cluster_flag = {MEMBER_FLAG}""")
        member_count, pairs, duplicates = q(
            "SELECT count(*), count(DISTINCT (rep_id, entry_id)), coalesce(sum(multiplicity - 1), 0) "
            "FROM members"
        ).fetchone()
        if pairs != member_count:
            raise IntegrityError(f"{member_count - pairs} members of file 1 carry conflicting taxIds")
        # An entry that is a member of more than one selected cluster has no cluster: left out.
        q("""CREATE TABLE ambiguous AS SELECT entry_id FROM members GROUP BY entry_id
             HAVING count(DISTINCT rep_id) > 1""")
        q(f"""CREATE TABLE joined AS
            SELECT m.rep_id, m.entry_id, a.model_id, a.accession, a.model_version, a.model_start,
              a.model_end, m.is_representative, m.is_dark, m.n_members, m.rep_length, m.avg_length,
              m.rep_plddt, m.avg_plddt, m.member_tax_id, m.cluster_lca_tax_id
            FROM members m ANTI JOIN ambiguous USING (entry_id)
            JOIN read_csv('{_sql(accessions)}', header=false, delim=',', parallel=false,
                 auto_detect=false, quote='', escape='', strict_mode=false, columns={{
                 'accession':'VARCHAR','model_start':'BIGINT','model_end':'BIGINT',
                 'model_id':'VARCHAR','model_version':'VARCHAR'}}) a ON m.entry_id = a.accession""")
        q(f"""CREATE TABLE models AS
            SELECT rep_id, entry_id, model_id, accession, model_version, model_start, model_end,
              model_length, CASE {bins} END AS length_bin, is_representative, is_dark, n_members,
              rep_length, avg_length, rep_plddt, avg_plddt, member_tax_id, cluster_lca_tax_id
            FROM (SELECT *, model_end - model_start + 1 AS model_length FROM joined WHERE {VALID_MODEL})
            WHERE model_length BETWEEN {min_length} AND {max_length}""")
        if q(
            "SELECT count(*) FROM (SELECT model_id FROM models GROUP BY model_id HAVING "
            "count(DISTINCT (accession, model_version, model_start, model_end)) > 1)"
        ).fetchone()[0]:
            raise IntegrityError("accession_ids.csv gives one model_id conflicting records")
        # Repeated accession_ids.csv rows repeat a model: one row per model_id.
        q("""CREATE TABLE unique_models AS SELECT * EXCLUDE (n) FROM (SELECT *, row_number() OVER
             (PARTITION BY model_id ORDER BY rep_id, entry_id, member_tax_id ASC NULLS LAST) AS n
             FROM models) WHERE n = 1""")
        # One AF-<accession>-F<n> model per accession and residue range, the highest model_version.
        window = f"(PARTITION BY accession, model_start, model_end ORDER BY {RANGE_ORDER})"
        q(f"""CREATE TABLE universe_models AS
            SELECT * EXCLUDE (uniprot_model_id, range_rank),
              count(*) OVER (PARTITION BY rep_id) AS cluster_universe_size
            FROM (SELECT *, row_number() OVER {window} AS range_rank
                  FROM (SELECT *, {UNIPROT_MODEL_ID} AS uniprot_model_id FROM unique_models))
            WHERE range_rank = 1 AND uniprot_model_id""")
        selected = "universe_models"
        if cap is not None:
            q(f"""CREATE TABLE capped AS SELECT * EXCLUDE (cluster_rank)
                FROM (SELECT *, row_number() OVER (PARTITION BY rep_id
                        ORDER BY is_representative DESC, {CAP_ORDER}) AS cluster_rank FROM universe_models)
                WHERE cluster_rank <= {cap}""")
            selected = "capped"
        rank = f"row_number() OVER (ORDER BY {RANK_ORDER}) AS global_rank"
        q(f"CREATE TABLE ranked AS SELECT {rank}, * FROM {selected}")
        # Every cluster keeps min(K, size) models, its representative's first.
        (bad,) = q(f"""
            WITH u AS (SELECT rep_id, count(*) AS size, bool_or(is_representative) AS rep
                       FROM universe_models GROUP BY rep_id),
                 r AS (SELECT rep_id, count(*) AS n, bool_or(is_representative) AS rep
                       FROM ranked GROUP BY rep_id)
            SELECT count(*) FROM u FULL JOIN r USING (rep_id)
            WHERE r.n IS DISTINCT FROM least(u.size, {cap or "u.size"})
              OR (u.rep AND NOT r.rep)""").fetchone()
        if bad:
            raise IntegrityError(f"{bad} clusters do not keep min(K, size) models, the representative first")
        # How many rows each rule leaves, from the members to the universe.
        names = (
            "clusters", "members", "ambiguous_entries", "accession_rows", "valid_models_in_length_range",
            "unique_model_ids", "uniprot_models_one_per_range", "models", "clusters_in_universe", "residues",
        )  # fmt: skip
        values = q("""SELECT (SELECT count(*) FROM clusters), (SELECT count(*) FROM members),
            (SELECT count(*) FROM ambiguous), (SELECT count(*) FROM joined), (SELECT count(*) FROM models),
            (SELECT count(*) FROM unique_models), (SELECT count(*) FROM universe_models),
            count(*), count(DISTINCT rep_id), sum(model_length) FROM ranked""").fetchone()
        counts = {
            **dict(zip(names, map(int, values), strict=True)),
            "exact_duplicate_member_rows": int(duplicates),
        }
        universe = _fingerprint(con, "ranked")
        uncapped = universe if cap is None else _fingerprint(con, "universe_models")
        _copy_parquet(con, "SELECT * FROM ranked ORDER BY global_rank", parquet_path)
    manifest = {
        "schema_version": SCHEMAS["universe"],
        "created_at": utc_now(),
        "provenance": provenance(source_commit),
        "parameters": parameters,
        "selection": clusters_doc["parameters"],
        "sources": {"summary": clusters_doc["source"]["summary"], **sources},
        "ranking": RANKING_DEFINITION,
        "cap_order": CAP_DEFINITION if cap is not None else None,
        "universe": universe,
        "uncapped_universe": uncapped,
        "counts": counts,
        "parquet_sha256": sha256_file(parquet_path),
    }
    write_json(manifest_path, manifest)
    return manifest
