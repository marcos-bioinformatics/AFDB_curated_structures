"""Cluster gate: AFDB clusters v6 file 2 -> the production clusters.

The AFDB clusters v6 files (Barrio-Hernandez et al. 2023) are headerless TSVs, plain or gzip.
File 2 has one row per Foldseek cluster: repId, isDark, nMem, repLen, avgLen, repPlddt,
avgPlddt, LCAtaxId. A cluster enters production when its representative pLDDT is > 90 and
its average pLDDT is > 85 (by default; `afdb select` takes other strict thresholds); every
member of a passing cluster is kept later (afdb.members).
"""

from __future__ import annotations

import json
import os
import tempfile
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import duckdb

from .config import sha256_file, temp_path, write_json

SUMMARY_FILE = "2-repId_isDark_nMem_repLen_avgLen_repPlddt_avgPlddt_LCAtaxId.tsv"
# The cluster gate is the first, coarse filter: rep_plddt > R and avg_plddt > A, both strict.
DEFAULT_REP_PLDDT_GT = 90.0
DEFAULT_AVG_PLDDT_GT = 85.0
# The default gate keeps its historical output names; any other gate is named rep<R>_avg<A>.
DEFAULT_GATE_TAG = "avgplddt_gt85"
REQUIRED = ("rep_id", "is_dark", "n_members", "rep_length", "avg_length", "rep_plddt", "avg_plddt")
# Upstream rewrote the cluFlag column of files 1 and 5 on this date; file 2 did not change.
CLUFLAG_CORRECTION = "2026-08-10"
CLUFLAG_NOTE = (
    "AFDB clusters v6 corrected the cluFlag column of files 1 and 5 upstream on "
    "2026-08-10 (file 2 unchanged); copies downloaded before then carry the "
    "uncorrected flags."
)


def _number(value: float) -> str:
    """90.0 -> '90', 87.5 -> '87.5'; float() reads it back exactly."""
    return str(int(value)) if value.is_integer() else repr(value)


@dataclass(frozen=True)
class ClusterGate:
    """The cluster gate: rep_plddt > rep_plddt_gt and avg_plddt > avg_plddt_gt."""

    rep_plddt_gt: float = DEFAULT_REP_PLDDT_GT
    avg_plddt_gt: float = DEFAULT_AVG_PLDDT_GT

    def __post_init__(self) -> None:
        for name in ("rep_plddt_gt", "avg_plddt_gt"):
            value = float(getattr(self, name))
            if not 0.0 <= value < 100.0:
                raise ValueError(f"{name} must be in [0, 100): {value}")
            object.__setattr__(self, name, value)

    @property
    def filter(self) -> dict[str, str]:
        """The gate as the cluster summary and the universe manifest record it."""
        return {"rep_plddt": f">{_number(self.rep_plddt_gt)}", "avg_plddt": f">{_number(self.avg_plddt_gt)}"}

    @property
    def tag(self) -> str:
        """The gate in the output names: avgplddt_gt85 by default, else rep<R>_avg<A> ('.' -> 'p')."""
        if (self.rep_plddt_gt, self.avg_plddt_gt) == (DEFAULT_REP_PLDDT_GT, DEFAULT_AVG_PLDDT_GT):
            return DEFAULT_GATE_TAG
        rep, avg = (_number(value).replace(".", "p") for value in (self.rep_plddt_gt, self.avg_plddt_gt))
        return f"rep{rep}_avg{avg}"

    @classmethod
    def from_filter(cls, document: Mapping[str, Any]) -> ClusterGate:
        """The gate of a recorded filter, such as {"rep_plddt": ">90", "avg_plddt": ">85"}."""
        try:
            if set(document) != {"rep_plddt", "avg_plddt"}:
                raise ValueError
            values = [document[name] for name in ("rep_plddt", "avg_plddt")]
            if not all(isinstance(value, str) and value.startswith(">") for value in values):
                raise ValueError
            gate = cls(*(float(value[1:]) for value in values))
        except (TypeError, ValueError):
            raise RuntimeError(f"invalid cluster filter: {document!r}") from None
        if gate.filter != dict(document):
            raise RuntimeError(f"invalid cluster filter: {document!r}")
        return gate


def cluster_files(tag: str) -> tuple[str, str]:
    """The clusters Parquet and its summary written by `afdb select` for the gate `tag`."""
    return f"afdb_clusters_{tag}.parquet", f"afdb_clusters_{tag}_summary.json"


CLUSTERS = cluster_files(DEFAULT_GATE_TAG)[0]
SUMMARY_GLOB = cluster_files("*")[1]


def find_gate(output_dir: Path) -> tuple[ClusterGate, dict[str, Any]]:
    """The gate of the `afdb select` run in output_dir and its summary; one gate per directory."""
    summaries = sorted(output_dir.glob(SUMMARY_GLOB))
    if not summaries:
        raise FileNotFoundError(f"no {SUMMARY_GLOB} in {output_dir}: run afdb select first")
    if len(summaries) > 1:
        raise RuntimeError(
            f"{output_dir} holds more than one cluster gate: {[path.name for path in summaries]}"
        )
    document = read_json(summaries[0])
    gate = ClusterGate.from_filter(document["filter"])
    names = cluster_files(gate.tag)
    if (summaries[0].name, document["files"]["clusters"]["name"]) != (names[1], names[0]):
        raise RuntimeError(f"{summaries[0]} does not name the files of its filter {gate.filter}")
    return gate, document


def utc_now() -> str:
    return datetime.now(UTC).isoformat()


def sql_path(path: Path | str) -> str:
    return str(path).replace("'", "''")


def refuse_existing(*paths: Path) -> None:
    existing = [str(path) for path in paths if path.exists()]
    if existing:
        raise FileExistsError(f"outputs already exist: {existing}")


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def require_sha256(path: Path, expected: str, context: str) -> None:
    if sha256_file(path) != expected:
        raise RuntimeError(f"{context}: {path} changed since it was written")


def source_file(source_dir: Path, name: str) -> Path:
    """An AFDB clusters file, plain or gzip; the plain copy wins when both exist."""
    for candidate in (source_dir / name, source_dir / f"{name}.gz"):
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(source_dir / name)


def source_record(path: Path) -> dict[str, Any]:
    """Provenance of a source file; when a SHA256SUMS.txt next to it lists it, both must agree."""
    digest = sha256_file(path)
    listed = None
    sums = path.parent / "SHA256SUMS.txt"
    if sums.is_file():
        for line in sums.read_text(encoding="utf-8").splitlines():
            parts = line.split()
            if len(parts) == 2 and parts[1].lstrip("*") == path.name:
                listed = parts[0]
    if listed is not None and listed != digest:
        raise RuntimeError(f"sha256 of {path} differs from {sums}")
    return {
        "name": path.name,
        "path": str(path),
        "size_bytes": path.stat().st_size,
        "sha256": digest,
        "sha256sums_verified": listed is not None,
    }


def release_provenance(source_dir: Path, downloaded_on: str, files: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "release": "AFDB clusters v6",
        "dir": str(source_dir),
        "downloaded_on": downloaded_on,
        "cluflag_correction": {
            "date": CLUFLAG_CORRECTION,
            "note": CLUFLAG_NOTE,
            "source_predates_correction": downloaded_on < CLUFLAG_CORRECTION,
        },
        "files": dict(files),
    }


@contextmanager
def connect(temp_dir: Path, memory_limit: str, threads: int) -> Iterator[duckdb.DuckDBPyConnection]:
    """A disk-backed DuckDB session in a private directory under temp_dir, removed afterwards."""
    temp_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="afdb-duckdb-", dir=temp_dir) as work:
        con = duckdb.connect(str(Path(work) / "work.duckdb"))
        try:
            con.execute(f"SET threads={int(threads)}")
            con.execute(f"SET memory_limit='{sql_path(memory_limit)}'")
            con.execute("SET preserve_insertion_order=false")
            con.execute(f"SET temp_directory='{sql_path(Path(work) / 'spill')}'")
            con.execute("SET enable_progress_bar=false")
            yield con
        finally:
            con.close()


@contextmanager
def replacing(path: Path) -> Iterator[Path]:
    """A fresh temporary path next to path, so the file written there keeps the umask permissions;
    it is renamed into place when the block succeeds."""
    temporary = temp_path(path)
    temporary.unlink()
    try:
        yield temporary
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def publish_json(path: Path, document: Mapping[str, Any]) -> None:
    with replacing(path) as temporary:
        write_json(temporary, document)


def copy_to(con: duckdb.DuckDBPyConnection, query: str, path: Path, options: str) -> None:
    """COPY a query through a temporary file next to path, then rename it into place."""
    with replacing(path) as temporary:
        con.execute(f"COPY ({query}) TO '{sql_path(temporary)}' ({options})")


def copy_parquet(
    con: duckdb.DuckDBPyConnection, query: str, path: Path, metadata: Mapping[str, str] | None = None
) -> None:
    options = "FORMAT PARQUET, COMPRESSION ZSTD, ROW_GROUP_SIZE 100000"
    if metadata:
        pairs = ", ".join(
            f"'{key}': '{value.replace(chr(39), chr(39) * 2)}'" for key, value in metadata.items()
        )
        options += ", KV_METADATA {" + pairs + "}"
    copy_to(con, query, path, options)


def summary_scan(path: Path) -> str:
    return (
        f"read_csv('{sql_path(path)}', delim='\\t', header=false, strict_mode=true, "
        "quote='', escape='', columns={'rep_id':'VARCHAR','is_dark':'TINYINT',"
        "'n_members':'BIGINT','rep_length':'INTEGER','avg_length':'DOUBLE',"
        "'rep_plddt':'DOUBLE','avg_plddt':'DOUBLE','lca_tax_id':'BIGINT'})"
    )


def select_clusters(
    source_dir: Path,
    output_dir: Path,
    *,
    downloaded_on: str,
    rep_plddt_gt: float = DEFAULT_REP_PLDDT_GT,
    avg_plddt_gt: float = DEFAULT_AVG_PLDDT_GT,
) -> dict[str, Any]:
    """Gate file 2 of source_dir and write the clusters Parquet and its summary to output_dir."""
    gate = ClusterGate(rep_plddt_gt, avg_plddt_gt)
    source_dir = source_dir.expanduser().resolve()
    output_dir = output_dir.expanduser().resolve()
    downloaded_on = date.fromisoformat(downloaded_on).isoformat()
    clusters_name, summary_name = cluster_files(gate.tag)
    clusters_path, summary_path = output_dir / clusters_name, output_dir / summary_name
    refuse_existing(clusters_path, summary_path)
    # members and universe read the gate back from the one cluster summary of output_dir.
    others = sorted(path.name for path in output_dir.glob(SUMMARY_GLOB))
    if others:
        raise FileExistsError(f"{output_dir} already holds another cluster gate: {others}")
    summary_file = source_file(source_dir, SUMMARY_FILE)
    record = source_record(summary_file)
    output_dir.mkdir(parents=True, exist_ok=True)
    with connect(output_dir, "2GB", 4) as con:
        con.execute(f"CREATE TABLE source AS SELECT * FROM {summary_scan(summary_file)}")
        total, unique = con.execute("SELECT count(*), count(DISTINCT rep_id) FROM source").fetchone()
        if total != unique:
            raise RuntimeError(f"file 2 repeats {total - unique} rep_id rows")
        con.execute(
            "CREATE TABLE clusters AS SELECT * FROM source WHERE rep_plddt > ? AND avg_plddt > ?",
            [gate.rep_plddt_gt, gate.avg_plddt_gt],
        )
        nulls = con.execute(
            "SELECT "
            + ", ".join(f"count(*) FILTER (WHERE {name} IS NULL)" for name in REQUIRED)
            + " FROM clusters"
        ).fetchone()
        missing = {name: count for name, count in zip(REQUIRED, nulls, strict=True) if count}
        if missing:
            raise RuntimeError(f"gated clusters with NULL required fields: {missing}")
        count, member_sum, dark, min_rep, min_avg, null_lca, zero_lca = con.execute(
            "SELECT count(*), sum(n_members), count(*) FILTER (WHERE is_dark = 1), min(rep_plddt), "
            "min(avg_plddt), count(*) FILTER (WHERE lca_tax_id IS NULL), "
            "count(*) FILTER (WHERE lca_tax_id = 0) FROM clusters"
        ).fetchone()
        if not count:
            raise RuntimeError("the cluster gate kept no cluster")
        copy_parquet(con, "SELECT * FROM clusters ORDER BY rep_id", clusters_path)
    summary = {
        "schema_version": "afdb.production-cluster-summary.v2",
        "created_at": utc_now(),
        "filter": gate.filter,
        "source": release_provenance(source_dir, downloaded_on, {"summary": record}),
        "source_cluster_count": total,
        "cluster_count": count,
        "unique_rep_id": count,
        "dark_cluster_count": dark,
        "n_members_sum": member_sum,
        "min_rep_plddt": min_rep,
        "min_avg_plddt": min_avg,
        "null_lca_tax_id": null_lca,
        "zero_lca_tax_id": zero_lca,
        "files": {"clusters": {"name": clusters_name, "sha256": sha256_file(clusters_path)}},
    }
    publish_json(summary_path, summary)
    return summary
