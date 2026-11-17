"""Step 6 (optional): the predicted aligned error (PAE) of the models of a dataset.

PAE[i][j] (A) is the expected position error of residue j when the prediction and the true
structure are aligned on residue i. The PAE of a model is that of the AlphaFold DB version of its
coordinates (coordinates_version in models.parquet): a v6 file is downloaded from AlphaFold DB
with the downloader of step 4, or imported (--from); a v4 one can only be imported, and without it
the model is NO_PAE_FOR_COORDINATES, never paired with the v6 PAE. A file is kept, gzip-compressed
in pae/files, once it is a square matrix of the model's length; its METRICS go to the state
(pae/state.sqlite) at once, and pae.parquet gathers them when no transient failure is left.
"""

from __future__ import annotations

import gzip
import hashlib
import io
import json
import math
import multiprocessing as mp
import re
import zlib
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from .common import (
    SCHEMAS,
    Blocked,
    IntegrityError,
    Lock,
    open_state,
    provenance,
    read_json,
    replacing,
    sha256_file,
    transaction,
    utc_now,
    write_json,
    write_parquet,
)
from .download import Definitive, Invalid, download, file_url

STATE, FILES, LOCK, TABLE, MANIFEST = "pae/state.sqlite", "pae/files", "pae/.lock", "pae.parquet", "pae.json"
PARALLEL_FROM = 64  # local files imported by worker processes from this many on
# How far (A) a value may exceed the declared max_predicted_aligned_error: a rounding margin.
MAX_PAE_TOLERANCE = 0.5
# Sequence separations s = |i - j| of the CASP ranges (as the contact columns): short 6-11,
# medium 12-23, long >= 24.
SHORT, MEDIUM, LONG_RANGE = (6, 11), (12, 23), 24
_METRICS = """pae_offdiag_mean pae_offdiag_median pae_offdiag_q90 fraction_offdiag_pae_le_5
    fraction_offdiag_pae_le_10 pae_sep_6_11_mean pae_sep_12_23_mean pae_long_range_mean
    pae_long_range_fraction_le_5 pae_long_range_fraction_le_10"""
METRICS = tuple(_METRICS.split())  # the ten metrics of docs/COLUMNS.md, each with its reason
PAE_NAME = re.compile(r"(?P<model_id>.+)-predicted_aligned_error_v(?P<version>[1-9][0-9]*)\.json(?:\.gz)?")
TABLES = (
    "CREATE TABLE models(model_id TEXT PRIMARY KEY, model_version TEXT NOT NULL, pae_version TEXT NOT NULL, "
    "expected_length INTEGER, state TEXT NOT NULL, reason TEXT, definitive INTEGER, source TEXT, "
    "json_sha256 TEXT, pae_n_res INTEGER, " + ", ".join(f"{name} REAL" for name in METRICS) + ")"
)
_TEXT = pa.string()
SCHEMA = pa.schema(
    [("model_id", _TEXT), ("pae_version", _TEXT), ("pae_status", _TEXT), ("pae_reason", _TEXT),
     ("pae_json_sha256", _TEXT), ("pae_n_res", pa.int64()), *((name, pa.float64()) for name in METRICS)]
)  # fmt: skip


def load_matrix(data: bytes, expected_length: int) -> np.ndarray:
    """The validated PAE matrix (float64, n x n) of an AlphaFold DB PAE document: a list holding
    one object, or the object itself."""
    if not data.strip():
        raise Invalid("EMPTY_RESPONSE")
    try:
        document = json.loads(data)
    except ValueError as exc:  # UnicodeDecodeError included
        raise Invalid("INVALID_JSON") from exc
    if isinstance(document, list):
        if len(document) != 1:
            raise Definitive("OFFICIAL_LIST_MUST_CONTAIN_ONE_OBJECT")
        document = document[0]
    if not isinstance(document, dict) or "predicted_aligned_error" not in document:
        raise Definitive("PAE_MATRIX_MISSING")
    declared = document.get("max_predicted_aligned_error")
    if isinstance(declared, bool) or not isinstance(declared, int | float):
        raise Definitive("MAX_PAE_MISSING")
    if not math.isfinite(declared) or declared <= 0:
        raise Definitive("MAX_PAE_INVALID")
    try:
        matrix = np.array(document["predicted_aligned_error"])
    except ValueError as exc:  # rows of different lengths
        raise Definitive("PAE_MATRIX_NOT_SQUARE") from exc
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1] or not matrix.size:
        raise Definitive("PAE_MATRIX_NOT_SQUARE")
    if matrix.dtype.kind not in "iuf":
        raise Definitive("PAE_VALUE_NOT_NUMERIC")
    matrix = matrix.astype(np.float64, copy=False)
    if not np.isfinite(matrix).all():
        raise Definitive("PAE_VALUE_NOT_FINITE")
    if (matrix < 0).any():
        raise Definitive("PAE_VALUE_NEGATIVE")
    if matrix.max() > declared + MAX_PAE_TOLERANCE:
        raise Definitive("PAE_VALUE_EXCEEDS_MAX")
    if len(matrix) != expected_length:
        raise Definitive(f"PAE_LENGTH_NOT_EXACT:{len(matrix)}!={expected_length}")
    return matrix


def _mean(values: np.ndarray) -> float | None:
    return float(values.sum()) / values.size if values.size else None


def _fraction(values: np.ndarray, threshold: float) -> float | None:
    return int(np.count_nonzero(values <= threshold)) / values.size if values.size else None


def pae_metrics(matrix: np.ndarray) -> dict[str, Any]:
    """pae_n_res and the METRICS of a PAE matrix; a metric of an empty set (no long range below
    25 residues) is None. Means are sums over counts; quantiles are numpy's (linear)."""
    index = np.arange(len(matrix))
    separation = np.abs(index[:, None] - index[None, :])
    off, long_range = matrix[separation > 0], matrix[separation >= LONG_RANGE]
    median, q90 = (float(value) for value in np.quantile(off, [0.5, 0.9])) if off.size else (None, None)
    return {
        "pae_n_res": len(matrix),
        "pae_offdiag_mean": _mean(off),
        "pae_offdiag_median": median,
        "pae_offdiag_q90": q90,
        "fraction_offdiag_pae_le_5": _fraction(off, 5),
        "fraction_offdiag_pae_le_10": _fraction(off, 10),
        "pae_sep_6_11_mean": _mean(matrix[(separation >= SHORT[0]) & (separation <= SHORT[1])]),
        "pae_sep_12_23_mean": _mean(matrix[(separation >= MEDIUM[0]) & (separation <= MEDIUM[1])]),
        "pae_long_range_mean": _mean(long_range),
        "pae_long_range_fraction_le_5": _fraction(long_range, 5),
        "pae_long_range_fraction_le_10": _fraction(long_range, 10),
    }


def pae_path(dataset: Path, model_id: str, version: str) -> Path:
    shard = hashlib.sha256(model_id.encode()).hexdigest()[:2]
    return dataset / FILES / shard / f"{model_id}-predicted_aligned_error_v{version}.json.gz"


def store(data: bytes, expected_length: int, final: Path) -> dict[str, Any]:
    """Validate a PAE document, keep it gzip-compressed (no file name, mtime 0) and return its
    metrics."""
    metrics = pae_metrics(load_matrix(data, expected_length))
    buffer = io.BytesIO()
    with gzip.GzipFile(filename="", mode="wb", compresslevel=6, mtime=0, fileobj=buffer) as packed:
        packed.write(data)
    final.parent.mkdir(parents=True, exist_ok=True)
    with replacing(final) as temporary:
        temporary.write_bytes(buffer.getvalue())
    return metrics


def import_file(source: str, expected_length: int, final: str) -> dict[str, Any] | str:
    """The metrics of a local PAE file once stored, or why it was not (a worker process)."""
    try:
        with (gzip.open if source.endswith(".gz") else open)(source, "rb") as handle:
            data = handle.read()
        return {"json_sha256": hashlib.sha256(data).hexdigest(), **store(data, expected_length, Path(final))}
    except Invalid as exc:
        return f"CONTENT_INVALID:{exc}"
    except (OSError, EOFError, zlib.error) as exc:
        return f"UNREADABLE:{type(exc).__name__}"


def _record(con, model_id: str, source: str, fields: dict[str, Any]) -> None:
    names = ["json_sha256", "pae_n_res", *METRICS]
    con.execute(
        f"UPDATE models SET state='DONE', reason=NULL, definitive=NULL, source=?, "
        f"{', '.join(f'{name}=?' for name in names)} WHERE model_id=?",
        (source, *(fields[name] for name in names), model_id),
    )


def _import(dataset: Path, con, source: Path, workers: int) -> dict[str, Any]:
    query = "SELECT model_id, pae_version, expected_length FROM models WHERE state='PENDING'"
    pending = {model_id: (version, length) for model_id, version, length in con.execute(query)}
    found, skipped = {}, Counter()
    for path in sorted(source.rglob("*.json*")):
        match = PAE_NAME.fullmatch(path.name)
        if match and match["model_id"] in pending:
            if match["version"] == pending[match["model_id"]][0]:
                found.setdefault(match["model_id"], path)
            else:
                skipped["OTHER_VERSION"] += 1
    jobs = [
        (str(path), pending[model_id][1], str(pae_path(dataset, model_id, pending[model_id][0])))
        for model_id, path in found.items()
    ]
    if workers > 1 and len(jobs) >= PARALLEL_FROM:
        with ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn")) as pool:
            results = list(pool.map(import_file, *zip(*jobs, strict=True), chunksize=16))
    else:
        results = [import_file(*job) for job in jobs]
    imported = 0
    with transaction(con):
        for model_id, result in zip(found, results, strict=True):
            if isinstance(result, str):
                skipped[result.split(":")[0]] += 1
            else:
                _record(con, model_id, "IMPORT", result)
                imported += 1
    return {"imported": imported, "skipped": dict(sorted(skipped.items()))}


def _finish(length: int, part: Path, final: Path, _: str | None) -> dict[str, Any]:
    """Store a downloaded PAE file once it is valid (the finish of afdb.download.fetch)."""
    try:
        return store(part.read_bytes(), length, final)
    finally:
        part.unlink(missing_ok=True)


def _download(dataset: Path, con) -> dict[str, Any] | None:
    # AlphaFold DB serves the PAE of each model's own version only: never another version's.
    todo = con.execute(
        "SELECT model_id, pae_version, expected_length FROM models WHERE state='PENDING' "
        "AND pae_version = model_version ORDER BY rowid"
    ).fetchall()
    if not todo:
        return None

    items = [
        (
            m,
            file_url(f"{m}-predicted_aligned_error_v{v}.json"),
            pae_path(dataset, m, v),
            partial(_finish, length),
        )
        for m, v, length in todo
    ]

    def record(model_id: str, result: dict[str, Any]) -> None:
        if result["ok"]:
            _record(con, model_id, "EBI", {**result, "json_sha256": result["sha256"]})
        else:
            # An invalid PAE file, served twice, is definitive: it would be the same the next time.
            definitive = result["definitive"] or result["reason"].startswith("CONTENT_INVALID")
            con.execute(
                "UPDATE models SET state='FAILED', reason=?, definitive=? WHERE model_id=?",
                (result["reason"], int(definitive), model_id),
            )

    return download(items, record, "PAE download")


def run(
    dataset: Path, *, source: Path | None = None, workers: int = 8, source_commit: str | None = None
) -> dict[str, Any]:
    """The PAE of the models of a dataset: import (source), download, then pae.parquet and pae.json."""
    dataset = dataset.expanduser().resolve()
    with Lock(dataset / LOCK):
        read_json(dataset / "dataset.json", "dataset")
        if (dataset / MANIFEST).exists():
            read_json(dataset / MANIFEST, "pae")  # a PAE of another version is refused
        columns = ["model_id", "model_version", "coordinates_version"]
        columns += ["cif_monomer_candidate_strict", "cif_coordinate_sequence_length"]
        models = pq.read_table(dataset / "models.parquet", columns=columns).to_pylist()
        con = open_state(dataset / STATE, "pae_state", TABLES, create=True)
        try:
            with transaction(con):
                con.executemany(
                    "INSERT INTO models(model_id, model_version, pae_version, expected_length, state) "
                    "VALUES (?, ?, ?, ?, ?) ON CONFLICT(model_id) DO NOTHING",
                    [
                        (*(str(row[name]) for name in columns[:3]), row["cif_coordinate_sequence_length"],
                         "PENDING" if row["cif_monomer_candidate_strict"] else "NOT_STRICT_MONOMER")
                        for row in models
                    ],
                )  # fmt: skip
                rows = con.execute("SELECT model_id, pae_version FROM models").fetchall()
                if set(rows) != {(row["model_id"], str(row["coordinates_version"])) for row in models}:
                    raise IntegrityError(f"{dataset / STATE} holds the models of another dataset")
                # Transient failures are tried again by every run.
                con.execute(
                    "UPDATE models SET state='PENDING', reason=NULL WHERE state='FAILED' AND definitive=0"
                )
            summary = {
                "import": _import(dataset, con, source.expanduser().resolve(), workers) if source else None,
                "download": _download(dataset, con),
            }
            query = "SELECT reason FROM models WHERE state='FAILED' AND definitive=0"
            transient = Counter(reason.split(":")[0] for (reason,) in con.execute(query))
            if transient or (summary["download"] or {}).get("stopped"):
                raise Blocked(
                    f"{sum(transient.values())} PAE downloads failed for a reason that may pass "
                    f"{dict(transient)}, or HTTP 429 stopped the download: run afdb pae again later"
                )
            status = (
                "CASE state WHEN 'DONE' THEN 'OK' WHEN 'FAILED' THEN 'DOWNLOAD_FAILED' "
                "WHEN 'PENDING' THEN 'NO_PAE_FOR_COORDINATES' ELSE state END"
            )
            table = pd.read_sql_query(
                f"SELECT model_id, pae_version, {status} AS pae_status, reason AS pae_reason, json_sha256 "
                f"AS pae_json_sha256, pae_n_res, {', '.join(METRICS)} FROM models ORDER BY rowid",
                con,
            )
        finally:
            con.close()
        write_parquet(pa.Table.from_pandas(table, schema=SCHEMA, preserve_index=False), dataset / TABLE)
        manifest = {
            "schema_version": SCHEMAS["pae"],
            "created_at": utc_now(),
            "provenance": provenance(source_commit),
            "run": summary,
            "models": len(table),
            "pae_status": table.pae_status.value_counts().sort_index().to_dict(),
            "pae_version": table.pae_version[table.pae_status.eq("OK")].value_counts().sort_index().to_dict(),
            "files": {TABLE: sha256_file(dataset / TABLE)},
        }
        write_json(dataset / MANIFEST, manifest)
    return manifest
