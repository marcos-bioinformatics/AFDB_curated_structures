"""Step 4: batches, slices of the universe by global_rank, each in its own directory.

afdb batch prepare cuts the slice (models.parquet) and seeds the batch state (state.sqlite, one
row per model). afdb batch run downloads the CIF files in global_rank order, parses them in chunks
of CHUNK_MODELS and completes the batch; afdb batch files and import bring CIF files obtained in
bulk. Every stage resumes from the state: after a cut, the same command goes on. A transient
download failure (anything but HTTP 404/410) keeps the batch from COMPLETE (exit 3) until afdb
batch run --retry-failed fetches it, or --accept-transient-failures accepts it.
"""

from __future__ import annotations

import gzip
import hashlib
import multiprocessing as mp
import re
import shutil
import sqlite3
import sys
import time
import zlib
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import partial
from pathlib import Path
from typing import Any

import pyarrow.dataset as ds
import pyarrow.parquet as pq

from . import dssp
from .common import (
    SCHEMAS,
    Blocked,
    IntegrityError,
    Lock,
    UsageError,
    done_before,
    durable_replace,
    fingerprint,
    open_state,
    provenance,
    read_json,
    relative,
    sha256_file,
    transaction,
    utc_now,
    write_json,
    write_parquet,
)
from .download import STOP_AFTER_429, Invalid, check_cif, download, file_url, finish_cif
from .parse import chunk_files, parse_chunk
from .universe import universe_manifest

BATCH, MODELS, STATE, LOCK = "batch.json", "models.parquet", "state.sqlite", ".lock"
CIF_DIR, PARSED_DIR, CHUNK_MODELS = "cif", "parsed", 200
# Free disk a download needs: 2 x 300 kB per pending model (a CIF is 236 kB on average), 1 GB at least.
DISK_BYTES_PER_MODEL, MIN_FREE_DISK = 600_000, 1 << 30
V4_BUCKET = "gs://public-datasets-deepmind-alphafold-v4"
BATCH_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")
CIF_NAME = re.compile(r"(?P<model_id>.+)-model_v(?P<version>[1-9][0-9]*)\.cif(?:\.gz)?")
# download: PENDING, DONE or FAILED (definitive 1: HTTP 404/410; 0: transient); parse: NULL until
# parsed, then PARSED_OK or PARSED_WITH_WARNINGS (both in the chunk files) or PARSE_FAILED.
TABLES = """CREATE TABLE models(
    model_id TEXT PRIMARY KEY, global_rank INTEGER NOT NULL UNIQUE, model_version TEXT NOT NULL,
    download TEXT NOT NULL DEFAULT 'PENDING', reason TEXT, definitive INTEGER, source TEXT,
    coordinates_version TEXT, cif_sha256 TEXT, cif_bytes INTEGER,
    parse TEXT, parse_error TEXT, chunk TEXT)"""


def cif_path(root: Path, model_id: str, version: str) -> Path:
    """Where a batch keeps a CIF file: in sha256(model_id)[:2], named by its AlphaFold DB version."""
    shard = hashlib.sha256(model_id.encode()).hexdigest()[:2]
    return root / CIF_DIR / shard / f"{model_id}-model_v{version}.cif"


def open_batch(root: Path) -> tuple[dict[str, Any], sqlite3.Connection]:
    """The manifest and the state of a prepared batch, of this version."""
    manifest = read_json(root / BATCH, "batch")
    if sha256_file(root / MODELS) != manifest["models_sha256"]:
        raise IntegrityError(f"{root / MODELS} changed since afdb batch prepare wrote it")
    con = open_state(root / STATE, "batch_state", TABLES)
    if con.execute("SELECT count(*) FROM models").fetchone()[0] != manifest["model_count"]:
        con.close()
        raise IntegrityError(
            f"{root / STATE} does not hold the {manifest['model_count']} models of the batch"
        )
    return manifest, con


def prepare(
    universe: Path,
    batch_id: str,
    rank_start: int | str,
    count: int,
    workspace_root: Path,
    *,
    dssp_enabled: bool = True,
    source_commit: str | None = None,
) -> dict[str, Any]:
    """The batch of the global_rank slice [rank_start, rank_start + count) of a universe; rank_start
    "auto" starts after every batch of workspace_root."""
    if not BATCH_ID.fullmatch(batch_id) or count < 1:
        raise UsageError("batch_id: letters, digits, '.', '_' and '-'; count: a positive integer")
    universe, workspace_root = universe.expanduser().resolve(), workspace_root.expanduser().resolve()
    document = universe_manifest(universe)
    root = workspace_root / batch_id
    parameters = {"universe_sha256": document["parquet_sha256"], "rank_start": rank_start, "count": count}
    with Lock(workspace_root / LOCK):  # one prepare at a time in a workspace
        if done := done_before(root / BATCH, "batch", {**parameters, "dssp": dssp_enabled}):
            return done
        others = [read_json(path, "batch") for path in sorted(workspace_root.glob(f"*/{BATCH}"))]
        others = [
            other for other in others if other["universe"]["parquet_sha256"] == document["parquet_sha256"]
        ]
        start = 1 + max((other["global_rank_end"] for other in others), default=0)
        start, end = (
            (start, start + count - 1) if rank_start == "auto" else (rank_start, rank_start + count - 1)
        )
        for other in others:
            if other["global_rank_start"] <= end and start <= other["global_rank_end"]:
                raise Blocked(f"ranks {start}-{end} overlap batch {other['batch_id']} of this universe")
        rank = ds.field("global_rank")
        table = ds.dataset(universe).to_table(filter=(rank >= start) & (rank <= end)).sort_by("global_rank")
        if table.column("global_rank").to_pylist() != list(range(start, end + 1)):
            total = document["universe"]["model_count"]
            raise UsageError(f"the universe has {total} models: no ranks {start}-{end}")
        root.mkdir(parents=True, exist_ok=True)
        for stale in (STATE, f"{STATE}-wal", f"{STATE}-shm"):  # of a prepare that was cut
            (root / stale).unlink(missing_ok=True)
        write_parquet(table, root / MODELS)
        ids = table.column("model_id").to_pylist()
        con = open_state(root / STATE, "batch_state", TABLES, create=True)
        with transaction(con):
            versions = map(str, table.column("model_version").to_pylist())
            con.executemany(
                "INSERT INTO models(model_id, global_rank, model_version) VALUES (?, ?, ?)",
                zip(ids, range(start, end + 1), versions, strict=True),
            )
        con.close()
        manifest = {
            "schema_version": SCHEMAS["batch"],
            "batch_id": batch_id,
            "parameters": {**parameters, "dssp": dssp_enabled},
            "created_at": utc_now(),
            "provenance": provenance(source_commit),
            "universe": {
                "parquet": relative(universe, root),
                "parquet_sha256": document["parquet_sha256"],
                "fingerprint": document["universe"],
            },
            "global_rank_start": start,
            "global_rank_end": end,
            "model_count": count,
            "models": fingerprint(ids),
            "models_sha256": sha256_file(root / MODELS),
            "options": {"dssp": dssp_enabled},
            "status": "PREPARED",
            "counts": None,
            "runs": [],
        }
        write_json(root / BATCH, manifest)
    return manifest


def files(root: Path) -> list[dict[str, Any]]:
    """Every model of a batch: its v6 file name and EBI URL, its v4 object in the Google Cloud
    bucket and its download state."""
    _, con = open_batch(root.expanduser().resolve())
    rows = con.execute("SELECT model_id, model_version, download FROM models ORDER BY global_rank").fetchall()
    con.close()
    return [
        {"model_id": m, "model_version": v, "file_name": f"{m}-model_v{v}.cif",
         "ebi_url": file_url(f"{m}-model_v{v}.cif"), "v4_bucket_object": f"{V4_BUCKET}/{m}-model_v4.cif",
         "download": state}
        for m, v, state in rows
    ]  # fmt: skip


def _copy_checked(source: Path, final: Path, version: str) -> tuple[str, int]:
    """Copy a CIF file, plain or gzip, uncompressed to final once it passes the check of a download."""
    final.parent.mkdir(parents=True, exist_ok=True)
    part, digest = final.with_name(final.name + ".part"), hashlib.sha256()
    try:
        with (
            (gzip.open if source.name.endswith(".gz") else open)(source, "rb") as handle,
            part.open("wb") as out,
        ):
            while chunk := handle.read(1 << 20):
                out.write(chunk)
                digest.update(chunk)
        check_cif(part, version=version)
        durable_replace(part, final)
    finally:
        part.unlink(missing_ok=True)
    return digest.hexdigest(), final.stat().st_size


def import_files(
    batch_root: Path, source: Path, *, allow_v4: bool = False, source_commit: str | None = None
) -> dict[str, Any]:
    """Import the CIF files under source named <model_id>-model_v<N>.cif[.gz] of the models of the
    batch not downloaded yet: N their model_version, or 4 with allow_v4 (their own version first).
    Each file is checked like a download, its content must say it is of version N, and it is
    recorded with its coordinates_version."""
    root, source = batch_root.expanduser().resolve(), source.expanduser().resolve()
    if not source.is_dir():
        raise FileNotFoundError(f"not a directory: {source}")
    with Lock(root / LOCK):
        manifest, con = open_batch(root)
        versions = dict(con.execute("SELECT model_id, model_version FROM models"))
        wanted = {
            model_id for (model_id,) in con.execute("SELECT model_id FROM models WHERE download <> 'DONE'")
        }
        found: dict[str, tuple[bool, str, Path]] = {}
        skipped: Counter[str] = Counter()
        for path in source.rglob("*.cif*"):
            match = CIF_NAME.fullmatch(path.name)
            if not match or not path.is_file():
                continue
            model_id, version = match["model_id"], match["version"]
            if model_id not in versions:
                skipped["NOT_IN_BATCH"] += 1
            elif model_id not in wanted:
                skipped["ALREADY_DOWNLOADED"] += 1
            elif version != versions[model_id] and not (version == "4" and allow_v4):
                skipped["V4_NOT_ALLOWED" if version == "4" else "OTHER_VERSION"] += 1
            else:
                candidate = (version != versions[model_id], version, path)
                found[model_id] = min(candidate, found.get(model_id, candidate))
        imported: Counter[str] = Counter()
        pending = sorted(found.items())
        if pending and manifest["status"] == "COMPLETE":  # before the state changes, so a cut leaves it so
            write_json(root / BATCH, {**manifest, "status": "INCOMPLETE"})
        for start in range(0, len(pending), 1000):
            with transaction(con):
                for model_id, (_, version, path) in pending[start : start + 1000]:
                    try:
                        sha256, size = _copy_checked(path, cif_path(root, model_id, version), version)
                    except Invalid as exc:
                        skipped[f"CONTENT_INVALID:{exc}"] += 1
                        continue
                    except (OSError, EOFError, zlib.error) as exc:
                        skipped[f"UNREADABLE:{type(exc).__name__}"] += 1
                        continue
                    con.execute(
                        "UPDATE models SET download='DONE', reason=NULL, definitive=NULL, source='IMPORT', "
                        "coordinates_version=?, cif_sha256=?, cif_bytes=?, parse=NULL, parse_error=NULL, "
                        "chunk=NULL WHERE model_id=?",
                        (version, sha256, size, model_id),
                    )
                    imported[version] += 1
        con.close()
        report = {
            "imported_by_version": dict(sorted(imported.items())),
            "skipped": dict(sorted(skipped.items())),
        }
        manifest = read_json(root / BATCH, "batch")
        manifest["runs"].append(
            {"finished_at": utc_now(), "provenance": provenance(source_commit), "import": report}
        )
        write_json(root / BATCH, manifest)
    return report


def _download(root: Path, con: sqlite3.Connection, label: str) -> dict[str, Any] | None:
    pending = con.execute(
        "SELECT model_id, model_version FROM models WHERE download='PENDING' ORDER BY global_rank"
    ).fetchall()
    if not pending:
        return None
    required, free = max(MIN_FREE_DISK, len(pending) * DISK_BYTES_PER_MODEL), shutil.disk_usage(root).free
    if free < required:
        raise Blocked(
            f"{free / 1e9:.1f} GB free, {len(pending)} models to download need {required / 1e9:.1f} GB"
        )

    def record(model_id: str, result: dict[str, Any]) -> None:
        if result["ok"]:
            con.execute(
                "UPDATE models SET download='DONE', reason=NULL, definitive=NULL, source='EBI', "
                "coordinates_version=model_version, cif_sha256=?, cif_bytes=? WHERE model_id=?",
                (result["sha256"], result["bytes"], model_id),
            )
        else:
            con.execute(
                "UPDATE models SET download='FAILED', reason=?, definitive=? WHERE model_id=?",
                (result["reason"], int(result["definitive"]), model_id),
            )

    names = [(model_id, f"{model_id}-model_v{version}.cif", version) for model_id, version in pending]
    items = [
        (m, file_url(name), cif_path(root, m, version), partial(finish_cif, version=version))
        for m, name, version in names
    ]
    return download(items, record, f"{label} download")


def _parse(root: Path, con: sqlite3.Connection, settings: dict[str, Any], workers: int, label: str) -> int:
    """Parse the downloaded models not parsed yet; returns how many."""
    directory = root / PARSED_DIR
    directory.mkdir(exist_ok=True)
    chunks = {chunk for (chunk,) in con.execute("SELECT DISTINCT chunk FROM models WHERE chunk IS NOT NULL")}
    for path in directory.iterdir():  # the files of a chunk whose outcome a cut kept from the state
        if path.name.split(".")[0] not in chunks:
            path.unlink()
    todo = con.execute(
        "SELECT model_id, coordinates_version FROM models WHERE download='DONE' AND parse IS NULL "
        "ORDER BY global_rank"
    ).fetchall()
    columns = ["model_id", "accession", "model_start", "model_end", "model_length"]
    records = {row["model_id"]: row for row in pq.read_table(root / MODELS, columns=columns).to_pylist()}
    run_id = f"{time.time_ns():x}"  # a name of its own: workers of a killed run cannot write over it
    tasks = [
        {
            "root": str(root),
            "directory": str(directory),
            "chunk": f"c{run_id}-{number:05d}",
            "dssp": settings,
            "models": [
                {**records[model_id], "path": str(cif_path(root, model_id, version))}
                for model_id, version in todo[start : start + CHUNK_MODELS]
            ],
        }
        for number, start in enumerate(range(0, len(todo), CHUNK_MODELS))
    ]
    done = 0

    def record(chunk: str, outcomes: list[tuple[str, str, str | None]]) -> None:
        nonlocal done
        with transaction(con):
            con.executemany(
                "UPDATE models SET parse=?, parse_error=?, chunk=? WHERE model_id=?",
                [(status, error, None if error else chunk, model_id) for model_id, status, error in outcomes],
            )
        done += len(outcomes)
        print(f"{label} parse: {done}/{len(todo)}", file=sys.stderr, flush=True)

    if workers <= 1 or len(tasks) <= 1:
        for task in tasks:
            record(task["chunk"], parse_chunk(task))
        return done
    context = mp.get_context("spawn")  # a fork of a process running pyarrow threads can deadlock
    with ProcessPoolExecutor(max_workers=workers, mp_context=context, max_tasks_per_child=50) as pool:
        futures = {pool.submit(parse_chunk, task): task["chunk"] for task in tasks}
        try:
            for future in as_completed(futures):
                record(futures[future], future.result())
        except BaseException:
            pool.shutdown(wait=False, cancel_futures=True)
            raise
    return done


def counts(con: sqlite3.Connection) -> dict[str, Any]:
    """The outcome of every model of a batch."""
    failed: dict[str, Counter[str]] = {"definitive": Counter(), "transient": Counter()}
    for reason, definitive in con.execute("SELECT reason, definitive FROM models WHERE download='FAILED'"):
        failed["definitive" if definitive else "transient"][reason.split(":")[0]] += 1

    def count(where: str) -> int:
        return con.execute(f"SELECT count(*) FROM models WHERE {where}").fetchone()[0]

    query = "SELECT {0}, count(*) FROM models WHERE {1} GROUP BY 1 ORDER BY 1"
    return {
        "models": count("true"),
        "pending_download": count("download='PENDING'"),
        "downloaded_by_version": dict(con.execute(query.format("coordinates_version", "download='DONE'"))),
        "download_failed": {name: dict(sorted(reasons.items())) for name, reasons in failed.items()},
        "pending_parse": count("download='DONE' AND parse IS NULL"),
        "parse": dict(con.execute(query.format("parse", "parse IS NOT NULL"))),
    }


def _repair(root: Path, con: sqlite3.Connection, retry_failed: bool) -> None:
    """Set back to pending what has to be done again: with retry_failed, the transient download
    failures and the parse failures; always, the models whose parse files or CIF file are gone (a
    power cut, a removal)."""
    with transaction(con):
        if retry_failed:
            con.execute(
                "UPDATE models SET download='PENDING', reason=NULL WHERE download='FAILED' AND definitive=0"
            )
            con.execute("UPDATE models SET parse=NULL, parse_error=NULL WHERE parse='PARSE_FAILED'")
        chunks = [
            chunk for (chunk,) in con.execute("SELECT DISTINCT chunk FROM models WHERE chunk IS NOT NULL")
        ]
        lost = [(c,) for c in chunks if not all(path.is_file() for path in chunk_files(root / PARSED_DIR, c))]
        con.executemany("UPDATE models SET parse=NULL, parse_error=NULL, chunk=NULL WHERE chunk=?", lost)
        rows = con.execute(
            "SELECT model_id, coordinates_version FROM models WHERE download='DONE' AND parse IS NULL"
        )
        gone = [(m,) for m, version in rows.fetchall() if not cif_path(root, m, version).is_file()]
        con.executemany("UPDATE models SET download='PENDING', source=NULL WHERE model_id=?", gone)


def run(
    batch_root: Path,
    *,
    retry_failed: bool = False,
    accept_transient_failures: bool = False,
    workers: int = 8,
    source_commit: str | None = None,
) -> dict[str, Any]:
    """Download, parse and complete a batch. A COMPLETE batch whose state holds nothing to do is left
    as it is; retry_failed first sets the transient download failures and the parse failures back
    to pending."""
    root = batch_root.expanduser().resolve()
    with Lock(root / LOCK):
        manifest, con = open_batch(root)
        try:
            if manifest["status"] != "PREPARED":  # before the state changes, so that a cut leaves it so
                write_json(root / BATCH, {**manifest, "status": "INCOMPLETE"})
            _repair(root, con, retry_failed)
            pending = counts(con)
            if manifest["status"] == "COMPLETE" and not (
                retry_failed or pending["pending_download"] or pending["pending_parse"]
            ):
                write_json(root / BATCH, manifest)
                return manifest
            label, started = f"batch {manifest['batch_id']}", time.monotonic()
            settings = dssp.settings(manifest["options"]["dssp"])  # no mkdssp: stop before the download
            downloaded = _download(root, con, label)
            parsed = _parse(root, con, settings, workers, label)
            manifest["runs"].append(
                {
                    "finished_at": utc_now(),
                    "provenance": provenance(source_commit),
                    "seconds": round(time.monotonic() - started, 1),
                    "retry_failed": retry_failed,
                    "download": downloaded,
                    "parsed": parsed,
                }
            )
            manifest["counts"] = outcome = counts(con)
        finally:
            con.close()
        stopped = bool(downloaded and downloaded["stopped"])
        if outcome["pending_parse"] or (outcome["pending_download"] and not stopped):
            raise IntegrityError(f"models left without an outcome: {outcome}")
        transient = sum(outcome["download_failed"]["transient"].values())
        manifest["transient_accepted"] = transient if accept_transient_failures and not stopped else 0
        complete = not outcome["pending_download"] and (accept_transient_failures or not transient)
        manifest["status"] = "COMPLETE" if complete else "INCOMPLETE"
        write_json(root / BATCH, manifest)
        if stopped:
            raise Blocked(
                f"AlphaFold DB kept answering HTTP 429: the download stopped once {STOP_AFTER_429} models in "
                f"a row spent their budget; {outcome['pending_download']} models are left: run afdb batch "
                f"run --batch-root {root} --retry-failed later"
            )
        if not complete:
            raise Blocked(
                f"{transient} transient download failures {outcome['download_failed']['transient']} do not "
                f"show the models absent from AlphaFold DB, so batch {manifest['batch_id']} is not COMPLETE: "
                f"run afdb batch run --batch-root {root} --retry-failed later, or add "
                "--accept-transient-failures"
            )
    return manifest
