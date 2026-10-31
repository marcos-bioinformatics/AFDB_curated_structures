"""Membership: AFDB clusters v6 file 1 -> every cluFlag 1 member of the gated clusters.

File 1 lists repId, entryId, cluFlag and taxId. In v6, cluFlag 1 means clustered in AFDB
clusters (Foldseek) and 2 clustered in AFDB50 (MMseqs2) only, so the members of a cluster are
its cluFlag 1 rows; exact duplicate rows are dropped. nMem of file 2 is audited against them,
not enforced: since the 2026-08-10 upstream correction they differ for part of the clusters.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .clusters import (
    DEFAULT_GATE_TAG,
    SUMMARY_FILE,
    cluster_files,
    connect,
    copy_parquet,
    copy_to,
    find_gate,
    publish_json,
    refuse_existing,
    require_sha256,
    source_file,
    source_record,
    sql_path,
    utc_now,
)
from .config import sha256_file

MEMBERSHIP_FILE = "1-AFDBClusters-repId_entryId_cluFlag_taxId.tsv"
MEMBER_FLAG = 1
KNOWN_FLAGS = {1, 2}
MEMBERSHIP_RULE = (
    "cluFlag = 1 rows of file 1 (clustered in AFDB clusters by Foldseek, "
    "per the v6 documentation); exact duplicate rows dropped"
)


def member_files(tag: str) -> tuple[str, str, str]:
    """The members Parquet, its summary and the ambiguous entries of the gate `tag`."""
    return (
        f"afdb_cluster_members_{tag}.parquet",
        f"afdb_cluster_members_{tag}_summary.json",
        f"ambiguous_entry_ids_{tag}.tsv.gz",
    )


MEMBERS, MEMBER_SUMMARY, AMBIGUOUS = member_files(DEFAULT_GATE_TAG)
MEMBER_ORDER = "rep_id, is_representative DESC, entry_id, cluster_flag, member_tax_id ASC NULLS LAST"


def membership_scan(path: Path) -> str:
    return (
        f"read_csv('{sql_path(path)}', delim='\\t', header=false, strict_mode=true, "
        "quote='', escape='', columns={'rep_id':'VARCHAR','entry_id':'VARCHAR',"
        "'cluster_flag':'SMALLINT','member_tax_id':'BIGINT'})"
    )


def ambiguous_entries(members: str) -> str:
    """Entries that are members of more than one cluster; the universe excludes them."""
    return (
        f"SELECT entry_id, count(DISTINCT rep_id) AS rep_id_count FROM {members} "
        "GROUP BY entry_id HAVING count(DISTINCT rep_id) > 1"
    )


def nmem_audit(con) -> dict[str, Any]:
    """Per gated cluster, nMem of file 2 against its cluFlag 1 rows and distinct members."""
    con.execute(f"""CREATE TEMP TABLE nmem AS
        SELECT c.rep_id, c.n_members AS nmem,
          coalesce(sum(r.multiplicity), 0) AS flag1_rows, count(DISTINCT r.entry_id) AS members
        FROM clusters c LEFT JOIN membership_rows r
          ON r.rep_id = c.rep_id AND r.cluster_flag = {MEMBER_FLAG}
        GROUP BY c.rep_id, c.n_members""")

    def compare(column: str) -> dict[str, int]:
        equal, above, below, total = con.execute(
            f"SELECT count(*) FILTER (WHERE {column} = nmem), count(*) FILTER (WHERE {column} > nmem), "
            f"count(*) FILTER (WHERE {column} < nmem), sum({column}) FROM nmem"
        ).fetchone()
        return {"equal": equal, "above_nmem": above, "below_nmem": below, "sum": int(total)}

    clusters, nmem_sum, empty = con.execute(
        "SELECT count(*), sum(nmem), count(*) FILTER (WHERE members = 0) FROM nmem"
    ).fetchone()
    rows, members = compare("flag1_rows"), compare("members")
    largest = [
        {"rep_id": rep_id, "nmem": nmem, "flag1_rows": flag1}
        for rep_id, nmem, flag1 in con.execute(
            "SELECT rep_id, nmem, flag1_rows FROM nmem WHERE flag1_rows <> nmem "
            "ORDER BY abs(flag1_rows - nmem) DESC, rep_id LIMIT 10"
        ).fetchall()
    ]
    return {
        "basis": "nMem of file 2 versus the cluFlag 1 rows of file 1, per gated cluster",
        "clusters": clusters,
        "nmem_sum": int(nmem_sum),
        "clusters_flag1_rows_ne_nmem": clusters - rows["equal"],
        "flag1_rows_equal_percent": 100.0 * rows["equal"] / clusters,
        "flag1_rows": rows,
        "distinct_members": members,
        "clusters_without_members": empty,
        "largest_differences": largest,
    }


def expand_members(
    source_dir: Path,
    output_dir: Path,
    *,
    temp_dir: Path | None = None,
    memory_limit: str = "4GB",
    threads: int = 8,
) -> dict[str, Any]:
    """Expand the clusters of `afdb select` in output_dir with file 1 of the same source_dir."""
    source_dir = source_dir.expanduser().resolve()
    output_dir = output_dir.expanduser().resolve()
    gate, clusters_doc = find_gate(output_dir)
    clusters_path = output_dir / cluster_files(gate.tag)[0]
    members_name, summary_name, ambiguous_name = member_files(gate.tag)
    members_path, ambiguous_path = output_dir / members_name, output_dir / ambiguous_name
    summary_path = output_dir / summary_name
    refuse_existing(members_path, ambiguous_path, summary_path)
    require_sha256(clusters_path, clusters_doc["files"]["clusters"]["sha256"], "afdb members")
    # Clusters and members must come from one download of the release.
    if Path(clusters_doc["source"]["dir"]) != source_dir:
        raise RuntimeError(
            f"the clusters were selected from {clusters_doc['source']['dir']}, not from {source_dir}"
        )
    require_sha256(
        source_file(source_dir, SUMMARY_FILE),
        clusters_doc["source"]["files"]["summary"]["sha256"],
        "afdb members",
    )
    membership_path = source_file(source_dir, MEMBERSHIP_FILE)
    record = source_record(membership_path)
    with connect(temp_dir or output_dir, memory_limit, threads) as con:
        con.execute(f"CREATE TABLE clusters AS SELECT * FROM read_parquet('{sql_path(clusters_path)}')")
        # One pass over file 1: every row of a gated cluster, exact duplicates counted.
        con.execute(f"""CREATE TABLE membership_rows AS
            SELECT m.rep_id, m.entry_id, m.cluster_flag, m.member_tax_id, count(*) AS multiplicity
            FROM {membership_scan(membership_path)} m SEMI JOIN clusters c ON m.rep_id = c.rep_id
            GROUP BY 1, 2, 3, 4""")
        flags = dict(
            con.execute(
                "SELECT cluster_flag, sum(multiplicity) FROM membership_rows GROUP BY 1 ORDER BY 1"
            ).fetchall()
        )
        if set(flags) - KNOWN_FLAGS:
            raise RuntimeError(
                f"file 1 has cluFlag values outside {sorted(KNOWN_FLAGS)}: "
                f"{sorted(map(str, set(flags) - KNOWN_FLAGS))}"
            )
        if con.execute("SELECT count(*) FROM membership_rows WHERE entry_id IS NULL").fetchone()[0]:
            raise RuntimeError("file 1 has rows without entryId")
        con.execute(f"""CREATE TABLE members AS
            SELECT r.rep_id, r.entry_id, r.cluster_flag, r.member_tax_id,
              (r.rep_id = r.entry_id) AS is_representative,
              c.is_dark, c.n_members, c.rep_length, c.avg_length, c.rep_plddt, c.avg_plddt,
              c.lca_tax_id AS cluster_lca_tax_id
            FROM membership_rows r JOIN clusters c ON r.rep_id = c.rep_id
            WHERE r.cluster_flag = {MEMBER_FLAG}""")
        (member_count, pairs, entries, with_members, with_rep, null_tax, zero_tax) = con.execute(
            "SELECT count(*), count(DISTINCT (rep_id, entry_id)), count(DISTINCT entry_id), "
            "count(DISTINCT rep_id), count(DISTINCT rep_id) FILTER (WHERE is_representative), "
            "count(*) FILTER (WHERE member_tax_id IS NULL), "
            "count(*) FILTER (WHERE member_tax_id = 0) FROM members"
        ).fetchone()
        if pairs != member_count:
            raise RuntimeError(
                f"{member_count - pairs} (rep_id, entry_id) pairs of file 1 carry conflicting taxId values"
            )
        duplicates = con.execute(
            "SELECT coalesce(sum(multiplicity - 1), 0) FROM membership_rows "
            f"WHERE cluster_flag = {MEMBER_FLAG}"
        ).fetchone()[0]
        audit = nmem_audit(con)
        ambiguous = con.execute(f"SELECT count(*) FROM ({ambiguous_entries('members')})").fetchone()[0]
        copy_parquet(con, f"SELECT * FROM members ORDER BY {MEMBER_ORDER}", members_path)
        copy_to(
            con,
            f"SELECT * FROM ({ambiguous_entries('members')}) ORDER BY entry_id",
            ambiguous_path,
            "FORMAT CSV, HEADER true, DELIMITER '\t', COMPRESSION gzip",
        )
    source = dict(clusters_doc["source"])
    source["files"] = {**source["files"], "membership": record}
    summary = {
        "schema_version": "afdb.production-member-summary.v1",
        "created_at": utc_now(),
        "membership_rule": MEMBERSHIP_RULE,
        "source": source,
        "clusters_sha256": clusters_doc["files"]["clusters"]["sha256"],
        "cluster_flag_rows": {str(flag): int(count) for flag, count in flags.items()},
        "exact_duplicate_rows": int(duplicates),
        "member_count": member_count,
        "unique_entry_id": entries,
        "clusters_with_members": with_members,
        "clusters_with_representative_member": with_rep,
        "ambiguous_entry_id_count": ambiguous,
        "member_null_member_tax_id": null_tax,
        "member_zero_member_tax_id": zero_tax,
        "nmem_audit": audit,
        "files": {
            "members": {"name": members_name, "sha256": sha256_file(members_path)},
            "ambiguous_entry_ids": {"name": ambiguous_name, "sha256": sha256_file(ambiguous_path)},
        },
    }
    publish_json(summary_path, summary)
    return summary
