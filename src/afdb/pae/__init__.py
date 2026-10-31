"""Optional PAE (predicted aligned error) step 4 of a batch.

prepare   afdb.pae.prepare: which step-3 models get a PAE and the download manifest
download  afdb.pae.download: download, validate and store (gzip) the AFDB PAE JSON files
parse     afdb.pae.parse: per-model metrics and per-residue arrays in Parquet shards
outputs   afdb.pae.outputs: the shard schemas and the metadata table joined with step 3
batch     afdb.pae.batch: `afdb batch pae`, the three steps on a COMPLETE batch

Each step records its identity (its inputs, its config and the sha256 of the source files it
runs) in its outputs or its SQLite state: a rerun with another identity, other code included,
is refused instead of mixing results. This module holds what the steps share.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import os
from collections.abc import Callable, Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from ..config import (
    ConfigurationError,
    IntegrityError,
    find_project_root,
    load_yaml_strict,
    temp_path,
)
from ..state import ProcessLock
from ..universe import read_universe

PACKAGE_DIR = Path(__file__).resolve().parents[1]
# One lock for the three steps of a project root: a parse never runs next to a download.
LOCK = "state/step4/pae.lock"
IDENTITY_KEY = b"afdb.pae.identity"
FILES_BASE = "https://alphafold.ebi.ac.uk/files"
SHARD_CHARACTERS = 2
VALIDATED = "PAE_DOWNLOADED_VALIDATED"
DOWNLOAD_FAILED = ("PERMANENT_FAILURE", "VALIDATION_FAILED")
# The step commands need these variables set to YES; afdb batch pae --yes approves its own run.
APPROVAL = {"download": "PAE_FULL_DOWNLOAD_APPROVED", "parse": "PAE_FULL_PARSE_APPROVED"}


def require_pae_extra() -> None:
    """Fail with the install hint when the optional "pae" extra (ijson) is missing."""
    try:
        import ijson  # noqa: F401
    except ImportError as exc:
        raise ConfigurationError(
            f"step4 (PAE) requires the optional extra: pip install 'afdb-curated-structures[pae]' "
            f"(pip install -e '.[pae]' in a checkout) ({exc})"
        ) from exc


def source_fingerprint(relative_paths: tuple[str, ...], package_dir: Path = PACKAGE_DIR) -> str:
    """sha256 over (path, sha256 of the file) of the listed afdb modules, read from the installed package.

    The paths are relative to the package directory, so the fingerprint does not depend on the
    working directory or the batch, and is the same for an editable install and a wheel.
    """
    digest = hashlib.sha256()
    for relative in sorted(relative_paths):
        path = package_dir / relative
        if not path.is_file():
            raise RuntimeError(f"source file of the PAE fingerprint missing: {relative}")
        encoded = relative.encode("utf-8")
        digest.update(len(encoded).to_bytes(4, "big"))
        digest.update(encoded)
        digest.update(hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def pae_path(root: Path, model_id: str, model_version: str | int) -> Path:
    shard = hashlib.sha256(model_id.encode()).hexdigest()[:SHARD_CHARACTERS]
    return root / shard / f"{model_id}-predicted_aligned_error_v{model_version}.json.gz"


def direct_pae_url(model_id: str, model_version: str | int) -> str:
    return f"{FILES_BASE}/{model_id}-predicted_aligned_error_v{model_version}.json"


def utc_now() -> str:
    return datetime.now(UTC).isoformat()


def load_step(config: str | Path, command: str) -> tuple[dict[str, Any], Path, Path]:
    """(config, its project root, its resolved path) of a step-4 config."""
    path = Path(config).expanduser().resolve()
    return load_yaml_strict(path, command), find_project_root(path), path


def step_lock(root: Path, command: str) -> ProcessLock:
    return ProcessLock(root / LOCK, command)


def check_identity(
    stored: Mapping[str, Any] | None, expected: Mapping[str, Any], what: str, remedy: str
) -> None:
    """Refuse a state or an output written with another identity (inputs, config or code)."""
    if stored is None:
        raise IntegrityError(f"{what} carries no PAE identity: {remedy}")
    differing = sorted(key for key in set(stored) | set(expected) if stored.get(key) != expected.get(key))
    if differing:
        first = differing[0]
        raise IntegrityError(
            f"{what} was written with another {', '.join(differing)} ({first}: "
            f"{stored.get(first)} != {expected.get(first)}): {remedy}"
        )


def bind_identity(state: Any, table: str, identity: Mapping[str, Any], what: str, remedy: str) -> None:
    """Record the identity in a new state; an existing state must hold the same one."""
    expected = {key: str(value) for key, value in identity.items()}
    stored = dict(state.con.execute(f"SELECT key,value FROM {table}").fetchall())
    if not stored:
        with state._write():
            state.con.executemany(
                f"INSERT INTO {table}(key,value) VALUES(?,?)", [*expected.items(), ("created_at", utc_now())]
            )
        return
    stored.pop("created_at", None)
    check_identity(stored, expected, what, remedy)


def table_sha256(table: pa.Table) -> str:
    """sha256 of the table's content (Arrow IPC stream), without its schema metadata."""
    sink = pa.BufferOutputStream()
    table = table.replace_schema_metadata(None)
    with pa.ipc.new_stream(sink, table.schema) as writer:
        writer.write_table(table)
    return hashlib.sha256(sink.getvalue().to_pybytes()).hexdigest()


def read_identity(path: Path) -> dict[str, Any] | None:
    raw = (pq.read_schema(path).metadata or {}).get(IDENTITY_KEY)
    return None if raw is None else json.loads(raw)


def atomic(path: Path, write: Callable[[Path], None]) -> None:
    """write(temporary) next to path, then replace path."""
    temporary = temp_path(path)
    try:
        write(temporary)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def write_parquet(path: Path, table: pa.Table, metadata: Mapping[bytes, Any]) -> None:
    """Atomically write table with exactly this schema metadata (JSON values)."""
    encoded = {key: json.dumps(value, sort_keys=True).encode() for key, value in metadata.items()}
    atomic(
        path,
        lambda temporary: pq.write_table(
            table.replace_schema_metadata(encoded), temporary, compression="zstd"
        ),
    )


def write_csv(path: Path, frame: pd.DataFrame) -> None:
    atomic(path, lambda temporary: frame.to_csv(temporary, index=False))


def raw_provenance(path: Path) -> tuple[int, str]:
    """(bytes, sha256) of the decompressed content of a stored PAE file."""
    digest, size = hashlib.sha256(), 0
    with gzip.open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
            size += len(chunk)
    return size, digest.hexdigest()


def load_manifest(path: Path, root: Path, storage_root: Path) -> tuple[pd.DataFrame, dict, dict]:
    """The download manifest of prepare-pae, its universe fingerprint and prepare's identity.

    The table must be the one prepare wrote (its content sha256 is in the identity) and every
    target path and URL the canonical one, under the PAE storage.
    """
    try:
        universe = read_universe(path)
    except RuntimeError as exc:
        raise IntegrityError(f"{path}: {exc}: rerun afdb step4 prepare-pae --overwrite") from exc
    table, identity = pq.read_table(path), read_identity(path) or {}
    if table_sha256(table) != identity.get("manifest_content_sha256"):
        raise IntegrityError(f"{path} is not the manifest prepare-pae wrote: rerun it with --overwrite")
    frame = table.to_pandas()
    for row in frame.itertuples():
        target = pae_path(storage_root, row.model_id, row.model_version)
        if (
            row.target_path != target.relative_to(root).as_posix()
            or row.shard != target.parent.name
            or row.direct_pae_url != direct_pae_url(row.model_id, row.model_version)
        ):
            raise IntegrityError(f"{path}: the target or URL of {row.model_id} is not the canonical one")
    return frame, universe, identity
