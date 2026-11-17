from __future__ import annotations

import fcntl
import json
import os
import socket
import sqlite3
from collections.abc import Iterable, Iterator
from contextlib import contextmanager, nullcontext
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from .config import LockOccupied
from .versions import BACKBONE_SCHEMA_VERSION, MODEL_SCHEMA_VERSION, PARSER_VERSION

# Process lock: one per run root, held by Step 3 download and parse from preflight to the end.
LOCK_NAME = ".afdb-step3.lock"


class ProcessLock:
    """Exclusive non-blocking flock; the lock file is never removed to avoid races."""

    def __init__(self, path: Path, command: str = ""):
        self.path = Path(path).parent.resolve() / Path(path).name
        self.command = command
        self._fd: int | None = None

    def __enter__(self) -> ProcessLock:
        if self._fd is not None:
            raise RuntimeError(f"nested acquisition is not allowed: {self.path}")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        try:
            fd = os.open(self.path, os.O_RDWR | os.O_CREAT | os.O_CLOEXEC | os.O_NOFOLLOW, 0o600)
        except OSError as exc:
            raise LockOccupied(f"cannot open lock {self.path}: {exc}") from exc
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            owner = os.pread(fd, 4096, 0).decode("utf-8", "replace").strip() or "unknown"
            os.close(fd)
            raise LockOccupied(f"lock busy: {self.path}; command={self.command}; owner={owner}") from exc
        try:
            # Owner metadata is diagnostic only; the kernel flock is the exclusion.
            owner = {
                "pid": os.getpid(),
                "hostname": socket.gethostname(),
                "command": self.command,
                "started_at_utc": datetime.now(UTC).isoformat(),
            }
            os.ftruncate(fd, 0)
            os.pwrite(fd, (json.dumps(owner, sort_keys=True) + "\n").encode(), 0)
            os.fsync(fd)
        except BaseException:
            fcntl.flock(fd, fcntl.LOCK_UN)
            os.close(fd)
            raise
        self._fd = fd
        return self

    def __exit__(self, *_: object) -> None:
        fd, self._fd = self._fd, None
        if fd is not None:
            try:
                fcntl.flock(fd, fcntl.LOCK_UN)
            finally:
                os.close(fd)

    def assert_held(self, path: Path | None = None) -> None:
        if self._fd is None:
            raise RuntimeError(f"process lock is not held: {self.path}")
        if path is not None and Path(path).resolve() != self.path:
            raise RuntimeError(f"process lock path mismatch: {path} != {self.path}")


def run_lock(root: Path, command: str) -> ProcessLock:
    return ProcessLock(Path(root).resolve() / LOCK_NAME, command)


def assert_run_lock(lock: ProcessLock, root: Path) -> None:
    """Prove that an internal Step 3 helper runs under the root's outer lock."""
    lock.assert_held(Path(root).resolve() / LOCK_NAME)


# SQLite state: autocommit WAL connections; every write runs in one BEGIN IMMEDIATE transaction.
def connect(path: Path, *, readonly: bool = False) -> sqlite3.Connection:
    if readonly:
        connection = sqlite3.connect(
            f"{Path(path).resolve().as_uri()}?mode=ro", uri=True, timeout=5.0, isolation_level=None
        )
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        connection = sqlite3.connect(path, timeout=5.0, isolation_level=None)
        connection.execute("PRAGMA journal_mode=WAL")
        connection.execute("PRAGMA synchronous=FULL")
    connection.row_factory = sqlite3.Row
    return connection


@contextmanager
def transaction(connection: sqlite3.Connection) -> Iterator[sqlite3.Connection]:
    """COMMIT on success, ROLLBACK on any exception, KeyboardInterrupt included."""
    connection.execute("BEGIN IMMEDIATE")
    try:
        yield connection
    except BaseException:
        if connection.in_transaction:
            connection.execute("ROLLBACK")
        raise
    connection.execute("COMMIT")


class _State:
    """One state table keyed by model_id, in its own SQLite file."""

    TABLE = ""
    COLUMNS: list[str] = []
    SCHEMA: tuple[str, ...] = ()

    def __init__(self, path: Path, *, readonly: bool = False):
        self.path = path
        self.con = connect(path, readonly=readonly)
        try:
            if not readonly:
                with self._write():
                    for statement in self.SCHEMA:
                        self.con.execute(statement)
            observed = [row[1] for row in self.con.execute(f"PRAGMA table_info({self.TABLE})")]
            if observed != self.COLUMNS:
                raise RuntimeError(
                    f"{self.TABLE} state schema mismatch: {path}: expected={self.COLUMNS} observed={observed}"
                )
        except BaseException:
            self.con.close()
            raise

    def _write(self):
        """One transaction per call, unless the caller already holds one."""
        return nullcontext() if self.con.in_transaction else transaction(self.con)

    def get(self, model_id: str) -> dict[str, Any] | None:
        row = self.con.execute(f"SELECT * FROM {self.TABLE} WHERE model_id=?", (str(model_id),)).fetchone()
        return dict(row) if row else None

    def rows(self) -> list[dict[str, Any]]:
        return [dict(row) for row in self.con.execute(f"SELECT * FROM {self.TABLE} ORDER BY model_id")]

    def counts(self) -> dict[str, int]:
        return dict(
            self.con.execute(
                f"SELECT state,count(*) FROM {self.TABLE} GROUP BY state ORDER BY state"
            ).fetchall()
        )

    def assert_known(self, model_ids: Iterable[object]) -> None:
        """Hard failure when the state holds models outside the universe."""
        known = {str(model_id) for model_id in model_ids}
        foreign = sorted(
            row[0] for row in self.con.execute(f"SELECT model_id FROM {self.TABLE}") if row[0] not in known
        )
        if foreign:
            raise RuntimeError(
                f"state {self.path} holds {len(foreign)} model_ids outside the universe: {foreign[:5]}"
            )

    def close(self) -> None:
        self.con.close()

    def __enter__(self):
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


# Download state (Step 3B): every column is TEXT.
DOWNLOAD_COLUMNS = [
    "model_id",
    "accession",
    "model_version",
    "sample_group",
    "concurrency_block",
    "direct_url",
    "fallback_url",
    "resolution_mode",
    "state",
    "direct_attempts",
    "api_attempts",
    "fallback_attempts",
    "direct_http_status",
    "fallback_http_status",
    "bytes_stored",
    "content_length",
    "sha256",
    "content_type",
    "etag",
    "last_modified",
    "started_at",
    "completed_at",
    "direct_elapsed_seconds",
    "api_elapsed_seconds",
    "fallback_elapsed_seconds",
    "file_write_seconds",
    "light_check_seconds",
    "total_elapsed_seconds",
    "retry_after_seconds",
    "retryable_errors",
    "timeouts",
    "http_429",
    "http_5xx",
    "error_type",
    "error_message",
    "local_path",
]
# resolution_mode of a CIF file imported by afdb batch import: IMPORTED_V<its AlphaFold DB version>.
IMPORTED = "IMPORTED_V"


def coordinates_version(resolution_mode: Any, model_version: Any) -> str:
    """The AlphaFold DB version of a model's stored CIF file: that of an imported file
    (resolution_mode IMPORTED_V<n>), otherwise the model's own model_version."""
    mode = resolution_mode if isinstance(resolution_mode, str) else ""
    return mode[len(IMPORTED) :] if mode.startswith(IMPORTED) else str(model_version)


def coordinates_versions(path: Path) -> dict[str, str]:
    """model_id -> coordinates_version of every model of the download state at path ({} without
    one), read without writing anything."""
    path = Path(path).resolve()
    if not path.is_file():
        return {}
    connection = read_only(path)
    try:
        query = connection.execute("SELECT model_id, resolution_mode, model_version FROM downloads")
        return {model_id: coordinates_version(mode, version) for model_id, mode, version in query}
    finally:
        connection.close()


class DownloadState(_State):
    TABLE = "downloads"
    COLUMNS = DOWNLOAD_COLUMNS
    SCHEMA = (
        "CREATE TABLE IF NOT EXISTS downloads ("
        + ",".join(f"{x} TEXT" for x in DOWNLOAD_COLUMNS).replace(
            "model_id TEXT", "model_id TEXT PRIMARY KEY", 1
        )
        + ")",
    )

    def seed(self, rows: list[dict[str, Any]]) -> None:
        from .download import direct_version_pinned_url  # afdb.download imports this module

        values = [
            (
                str(r["model_id"]),
                str(r["accession"]),
                str(r["model_version"]),
                str(r["sample_group"]),
                str(r["concurrency_block"]),
                direct_version_pinned_url(r["model_id"], r["model_version"]),
                "PENDING",
            )
            for r in rows
        ]
        with self._write():
            self.con.executemany(
                """INSERT INTO downloads(
              model_id,accession,model_version,sample_group,concurrency_block,direct_url,state)
              VALUES(?,?,?,?,?,?,?) ON CONFLICT(model_id) DO NOTHING""",
                values,
            )

    def update(self, model_id: str, **fields) -> None:
        fields = {k: None if v is None else str(v) for k, v in fields.items()}
        if not fields:
            return
        cols = sorted(fields)
        with self._write():
            self.con.execute(
                f"UPDATE downloads SET {','.join(x + '=?' for x in cols)} WHERE model_id=?",
                [fields[x] for x in cols] + [str(model_id)],
            )

    def recover(self) -> int:
        with self._write():
            cur = self.con.execute("""UPDATE downloads SET state='DIRECT_RETRYABLE_ERROR',
              error_type='INTERRUPTED',error_message='recovered interrupted state'
              WHERE state IN ('DIRECT_DOWNLOADING','API_RESOLVING','FALLBACK_DOWNLOADING')""")
        return cur.rowcount

    def reset_failed(self) -> list[str]:
        """Permanent failures back to PENDING; returns their model_ids."""
        failed = "state = 'PERMANENT_FAILURE'"
        with self._write():
            ids = [row[0] for row in self.con.execute(f"SELECT model_id FROM downloads WHERE {failed}")]
            self.con.execute(
                f"UPDATE downloads SET state='PENDING',error_type=NULL,error_message=NULL WHERE {failed}"
            )
        return ids


# Parse state (Step 3C), with the parser versions it was written by (afdb.versions): a state of
# other versions is refused. A model ends OUTPUT_WRITTEN (parsed, with or without warnings) or
# PARSE_FAILED; both are in a model shard.
PARSE_VERSIONS = {
    "pipeline_version": PARSER_VERSION,
    "model_schema_version": str(MODEL_SCHEMA_VERSION),
    "backbone_schema_version": str(BACKBONE_SCHEMA_VERSION),
}
PARSE_OUTCOME_STATES = ("OUTPUT_WRITTEN", "PARSE_FAILED")
PARSE_COLUMNS = [
    "model_id",
    "input_path",
    "input_sha256",
    "input_size",
    "storage_format",
    "state",
    "attempts",
    "worker_pid",
    "batch_id",
    "shard_id",
    "started_at",
    "completed_at",
    "parse_elapsed_seconds",
    "error_type",
    "error_message",
    "model_output_path",
    "backbone_output_path",
]


class ParseState(_State):
    TABLE = "parses"
    COLUMNS = PARSE_COLUMNS
    # Each state database stores this CREATE TABLE text: kept byte for byte, long lines included.
    SCHEMA = (
        """CREATE TABLE IF NOT EXISTS parses(
              model_id TEXT PRIMARY KEY,input_path TEXT,input_sha256 TEXT,input_size INTEGER,storage_format TEXT,
              state TEXT NOT NULL,attempts INTEGER NOT NULL DEFAULT 0,worker_pid INTEGER,batch_id TEXT,shard_id TEXT,
              started_at TEXT,completed_at TEXT,parse_elapsed_seconds REAL,error_type TEXT,error_message TEXT,
              model_output_path TEXT,backbone_output_path TEXT)""",  # noqa: E501
        "CREATE TABLE IF NOT EXISTS parse_meta(key TEXT PRIMARY KEY,value TEXT NOT NULL)",
    )

    def __init__(self, path: Path):
        super().__init__(path)
        try:
            existing = dict(self.con.execute("SELECT key,value FROM parse_meta").fetchall())
            if existing and existing != PARSE_VERSIONS:
                raise RuntimeError(f"PARSE_STATE_SCHEMA_MISMATCH {existing}")
            with self._write():
                self.con.executemany(
                    "INSERT INTO parse_meta(key,value) VALUES(?,?) ON CONFLICT(key) DO NOTHING",
                    list(PARSE_VERSIONS.items()),
                )
        except BaseException:
            self.con.close()
            raise

    def seed(self, rows):
        vals = []
        for r in rows:
            size = r.get("file_size_bytes")
            vals.append(
                (
                    str(r["model_id"]),
                    r.get("discovered_path"),
                    r.get("file_sha256"),
                    int(size) if size is not None and size == size else None,
                    r.get("storage_format"),
                    "PENDING" if bool(r.get("file_exists")) else "FILE_MISSING",
                )
            )
        with self._write():
            self.con.executemany(
                """INSERT INTO parses(model_id,input_path,input_sha256,input_size,storage_format,state)
              VALUES(?,?,?,?,?,?) ON CONFLICT(model_id) DO UPDATE SET input_path=excluded.input_path,
              input_sha256=excluded.input_sha256,input_size=excluded.input_size,
              storage_format=excluded.storage_format,
              state=CASE WHEN parses.state IN ('OUTPUT_WRITTEN','PARSE_FAILED') THEN parses.state
              ELSE excluded.state END""",
                vals,
            )

    def recover(self):
        with self._write():
            cur = self.con.execute("UPDATE parses SET state='PENDING',worker_pid=NULL WHERE state='PARSING'")
        return cur.rowcount

    def mark_parsing(self, ids, batch_id):
        with self._write():
            self.con.executemany(
                "UPDATE parses SET state='PARSING',attempts=attempts+1,batch_id=?,"
                "started_at=datetime('now') WHERE model_id=?",
                [(batch_id, str(x)) for x in ids],
            )

    def complete(self, result):
        with self._write():
            for row in result["models"]:
                state = "PARSE_FAILED" if row.get("parse_status") == "PARSE_FAILED" else "OUTPUT_WRITTEN"
                self.con.execute(
                    """UPDATE parses SET state=?,worker_pid=?,shard_id=?,
                  completed_at=datetime('now'),parse_elapsed_seconds=?,error_type=?,error_message=?,
                  model_output_path=?,backbone_output_path=? WHERE model_id=?""",
                    (
                        state,
                        result.get("worker_pid"),
                        result["shard_id"],
                        row.get("parse_elapsed_seconds"),
                        row.get("error_type"),
                        row.get("error_message"),
                        result["model_path"],
                        result.get("backbone_path"),
                        row["model_id"],
                    ),
                )

    def eligible(self, ids, retry_failed=False):
        """Models to parse: pending or interrupted ones, plus the failed ones with retry_failed."""
        valid = {"PENDING", "PARSING", "PARSE_FAILED"} if retry_failed else {"PENDING", "PARSING"}
        return [str(mid) for mid in ids if (self.get(mid) or {"state": "PENDING"})["state"] in valid]

    def prior_outputs(self, ids) -> dict[str, set[str]]:
        """Shard paths an earlier attempt recorded for these models: {path: model_ids}."""
        wanted = {str(mid) for mid in ids}
        found: dict[str, set[str]] = {}
        for model_id, model_path, backbone_path in self.con.execute(
            "SELECT model_id,model_output_path,backbone_output_path FROM parses "
            "WHERE model_output_path IS NOT NULL OR backbone_output_path IS NOT NULL"
        ):
            if model_id in wanted:
                for path in (model_path, backbone_path):
                    if path:
                        found.setdefault(path, set()).add(model_id)
        return found


def read_only(path: Path) -> sqlite3.Connection:
    """A read-only connection to a state that creates no -wal or -shm file when it can: without
    a -wal file the database file is complete (immutable); with one, it holds commits too."""
    immutable = "" if path.with_name(path.name + "-wal").exists() else "&immutable=1"
    return sqlite3.connect(f"{Path(path).resolve().as_uri()}?mode=ro{immutable}", uri=True, timeout=5.0)


def parse_outcome_count(path: Path) -> int:
    """Models of the parse state at path that already have an outcome; 0 without a state."""
    path = Path(path).resolve()
    if not path.is_file():
        return 0
    # The caller holds the run lock, so nobody writes the state.
    connection = read_only(path)
    try:
        marks = ",".join("?" * len(PARSE_OUTCOME_STATES))
        return int(
            connection.execute(
                f"SELECT count(*) FROM parses WHERE state IN ({marks})", PARSE_OUTCOME_STATES
            ).fetchone()[0]
        )
    except sqlite3.OperationalError:
        return 0
    finally:
        connection.close()
