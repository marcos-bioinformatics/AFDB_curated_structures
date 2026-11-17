"""What every step shares: errors and exit codes, the schema versions of the files afdb reads
back, provenance, atomic writes, the SQLite states, the lock and the universe fingerprint."""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import sqlite3
import subprocess
from collections.abc import Iterable, Iterator, Mapping
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

from . import __version__


class AfdbError(Exception):
    """An expected failure, with its exit code."""

    exit_code = 5


class UsageError(AfdbError):
    exit_code = 2


class Blocked(AfdbError):  # a missing input, transient failures, a file of another version...
    exit_code = 3


class IntegrityError(AfdbError):
    exit_code = 4


class LockBusy(AfdbError):
    exit_code = 6


def exit_code(exc: BaseException) -> int | None:
    """The exit code of an expected failure (a missing input or an existing output: 3); None for an
    unexpected one, which exits with 5 and its traceback."""
    if isinstance(exc, AfdbError):
        return exc.exit_code
    return Blocked.exit_code if isinstance(exc, FileNotFoundError | FileExistsError) else None


# The schema version of every file afdb writes and reads back, in one place. A change of what one
# of them holds bumps its version; afdb then refuses the files of the old one (require_schema).
SCHEMAS = {
    "clusters": "afdb.clusters.v1",
    "universe": "afdb.universe-manifest.v1",
    "batch": "afdb.batch.v1",
    "batch_state": "afdb.batch-state.v1",
    "dataset": "afdb.dataset.v1",
    "pae_state": "afdb.pae-state.v1",
    "pae": "afdb.pae.v1",
}


def require_schema(document: Mapping[str, Any], kind: str, path: Path) -> None:
    found, expected = document.get("schema_version"), SCHEMAS[kind]
    if found != expected:
        raise Blocked(
            f"{path} was made by another version of afdb (schema {found!r}, this version reads "
            f"{expected!r}): rebuild it with this one"
        )


def source_commit() -> str | None:
    """`git describe --always --dirty` of the checkout afdb runs from (a dirty tree shows), None
    when afdb is not installed from a git checkout."""
    package = Path(__file__).resolve().parent

    def git(*args: str) -> str:
        command = ["git", "-C", str(package), *args]
        return subprocess.run(command, capture_output=True, text=True, check=True, timeout=30).stdout

    try:
        if Path(git("rev-parse", "--show-toplevel").strip()).resolve() / "src/afdb" == package:
            return git("describe", "--always", "--dirty").strip()
    except (OSError, subprocess.SubprocessError):
        pass
    return None


def provenance(commit: str | None = None) -> dict[str, Any]:
    return {"afdb_version": __version__, "source_commit": commit or source_commit()}


def utc_now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while chunk := handle.read(8 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def relative(path: Path, base: Path) -> str:
    return Path(os.path.relpath(Path(path).resolve(), Path(base).resolve())).as_posix()


@contextmanager
def replacing(path: Path) -> Iterator[Path]:
    """A temporary path next to path, synced and renamed into place when the block succeeds."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        yield temporary
        durable_replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _fsync(target: Path, flags: int = os.O_RDONLY) -> None:
    fd = os.open(target, flags)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def durable_replace(source: Path, path: Path) -> None:
    """Rename a written file into place so that a power cut leaves the old file or the whole new one."""
    _fsync(source)
    os.replace(source, path)
    _fsync(path.parent, os.O_RDONLY | os.O_DIRECTORY)


def write_json(path: Path, document: Mapping[str, Any]) -> None:
    with replacing(path) as temporary:
        temporary.write_text(json.dumps(document, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def read_json(path: Path, kind: str) -> dict[str, Any]:
    """A JSON file afdb wrote, of this version (kind: a key of SCHEMAS)."""
    if not path.is_file():
        raise FileNotFoundError(f"missing {path}")
    document = json.loads(path.read_text(encoding="utf-8"))
    require_schema(document, kind, path)
    return document


def done_before(path: Path, kind: str, parameters: dict[str, Any]) -> dict[str, Any] | None:
    """The manifest of an earlier run with these parameters, None without one; another run's
    parameters are refused (FileExistsError, exit 3)."""
    if not path.exists():
        return None
    document = read_json(path, kind)
    if document["parameters"] != parameters:
        raise FileExistsError(f"{path} was made with other parameters: {document['parameters']}")
    return document


def write_parquet(table: pa.Table, path: Path) -> None:
    with replacing(path) as temporary:
        pq.write_table(table, temporary, compression="zstd")


def open_state(path: Path, kind: str, tables: str, *, create: bool = False) -> sqlite3.Connection:
    """A SQLite state of this version; with create, a new one with its tables if there is none."""
    if not create and not path.is_file():
        raise FileNotFoundError(f"missing {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(path, timeout=10.0, isolation_level=None)
    try:
        con.execute("PRAGMA journal_mode=WAL")
        con.execute("PRAGMA synchronous=FULL")
        empty = not con.execute("SELECT count(*) FROM sqlite_master").fetchone()[0]
        if empty and not create:
            raise IntegrityError(f"{path} is empty: its tables are gone")
        if empty:
            con.executescript(
                f"BEGIN; {tables}; CREATE TABLE meta(key TEXT PRIMARY KEY, value TEXT); "
                f"INSERT INTO meta VALUES ('schema_version', '{SCHEMAS[kind]}'); COMMIT;"
            )
        try:
            meta = dict(con.execute("SELECT key, value FROM meta"))
        except sqlite3.DatabaseError:
            meta = {}
        require_schema(meta, kind, path)
    except BaseException:
        con.close()
        raise
    return con


@contextmanager
def transaction(con: sqlite3.Connection) -> Iterator[sqlite3.Connection]:
    con.execute("BEGIN IMMEDIATE")
    try:
        yield con
        con.execute("COMMIT")
    except BaseException:
        if con.in_transaction:
            con.execute("ROLLBACK")
        raise


class Lock:
    """An exclusive, non-blocking flock: one afdb process at a time per batch or PAE run."""

    def __init__(self, path: Path):
        self.path, self.fd = path, None

    def __enter__(self) -> Lock:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(self.path, os.O_RDWR | os.O_CREAT | os.O_CLOEXEC, 0o600)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            os.close(fd)
            raise LockBusy(f"{self.path} is held by another afdb process") from None
        self.fd = fd
        return self

    def __exit__(self, *_: object) -> None:
        fcntl.flock(self.fd, fcntl.LOCK_UN)
        os.close(self.fd)


# The universe fingerprint: sha256 of FINGERPRINT_VERSION and the sorted model_ids, one per line.
# It is a content hash: the same models give the same fingerprint, whatever made them.
FINGERPRINT_VERSION = "afdb.universe.v1"


def fingerprint(model_ids: Iterable[str], *, presorted: bool = False) -> dict[str, Any]:
    """The fingerprint of a non-empty set of distinct model_ids; presorted streams them."""
    digest = hashlib.sha256(FINGERPRINT_VERSION.encode() + b"\n")
    previous, count = None, 0
    for model_id in model_ids if presorted else sorted(model_ids):
        if not isinstance(model_id, str) or not model_id or (previous is not None and model_id <= previous):
            raise IntegrityError(f"model_ids must be distinct, sorted, non-empty strings: {model_id!r}")
        digest.update(model_id.encode() + b"\n")
        previous, count = model_id, count + 1
    if not count:
        raise IntegrityError("no model to fingerprint")
    return {"model_count": count, "schema_version": FINGERPRINT_VERSION, "sha256": digest.hexdigest()}
