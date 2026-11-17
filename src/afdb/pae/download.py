"""Download, validate and store the AlphaFold DB PAE JSON of the eligible models (afdb batch pae).

Each PAE comes from its version-pinned URL. The requests follow the core download policy: one
AsyncRateLimiter for the run (paced request starts, one cooldown for every worker after an HTTP
429, max_429_retries per model) and retry_delay for transport errors, 408, 425, 5xx and empty or
unreadable bodies, up to MAX_ATTEMPTS. A body is stored only once load_matrix has validated it
(one PAE object; a square matrix of finite non-negative numbers whose size is the expected length;
a positive declared maximum, not exceeded by more than MAX_PAE_TOLERANCE), gzip-compressed without
file name and with mtime 0, through a temporary file and an atomic rename.

The SQLite state has one row per eligible model and records the batch universe it belongs to: a
model is PENDING, VALIDATED (with the size and sha256 of the stored file and the sha256 of its
JSON), FAILED (definitive: HTTP 404 or 410, or an invalid document; kept) or RETRY (any other
failure; the next run downloads it again). A resume downloads the PENDING and RETRY models and the
VALIDATED ones whose file is missing or changed size, and nothing else.

The PAE of coordinates of another version than the model's (v4, afdb batch import --allow-v4) is
never downloaded: the file imported with them is validated and recorded instead (adopt).
"""

from __future__ import annotations

import asyncio
import gzip
import hashlib
import io
import json
import math
import os
import random
import shutil
from collections import Counter
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pandas as pd
from tqdm import tqdm

from .. import USER_AGENT
from ..clusters import utc_now
from ..config import IntegrityError, PreflightBlocked, RuntimeFailure
from ..download import RATE_LIMIT_DEFAULTS, RETRYABLE_STATUS, AsyncRateLimiter, disk_requirement, retry_delay
from ..state import _State
from . import DOWNLOAD_STATE, PIPELINE_VERSION, STORAGE, pae_path, pae_url

# As the core CIF download: 2 connections, the rate limit of afdb.download, retries with backoff.
CONCURRENCY = 2
MAX_ATTEMPTS = 5
BACKOFF = {"backoff_base_seconds": 1, "backoff_max_seconds": 64}
TIMEOUT = httpx.Timeout(600, connect=15, read=300)
# How far (A) a value may exceed the declared max_predicted_aligned_error: a rounding margin.
MAX_PAE_TOLERANCE = 0.5
COMPRESSION_LEVEL = 6
PENDING, VALIDATED, FAILED, RETRY = "PENDING", "VALIDATED", "FAILED", "RETRY"
DEFINITIVE_HTTP = ("HTTP_404", "HTTP_410")
# Invalid bodies that a new request may fix (a truncated or garbled answer); other ones are definitive.
RETRYABLE_BODY = ("EMPTY_RESPONSE", "INVALID_JSON")


class PaeInvalid(ValueError):
    """A PAE document that is not stored; the message is the reason code."""


def load_matrix(data: bytes, expected_length: int) -> np.ndarray:
    """The validated PAE matrix (float64, n x n) of an AlphaFold DB PAE document: a list holding
    one object, or the object itself."""
    if not data.strip():
        raise PaeInvalid("EMPTY_RESPONSE")
    try:
        document = json.loads(data)
    except ValueError as exc:  # UnicodeDecodeError included
        raise PaeInvalid("INVALID_JSON") from exc
    if isinstance(document, list):
        if len(document) != 1:
            raise PaeInvalid("OFFICIAL_LIST_MUST_CONTAIN_ONE_OBJECT")
        document = document[0]
    if not isinstance(document, dict) or "predicted_aligned_error" not in document:
        raise PaeInvalid("PAE_MATRIX_MISSING")
    declared = document.get("max_predicted_aligned_error")
    if isinstance(declared, bool) or not isinstance(declared, int | float):
        raise PaeInvalid("MAX_PAE_MISSING")
    if not math.isfinite(declared) or declared <= 0:
        raise PaeInvalid("MAX_PAE_INVALID")
    try:
        matrix = np.array(document["predicted_aligned_error"])
    except ValueError as exc:  # rows of different lengths
        raise PaeInvalid("PAE_MATRIX_NOT_SQUARE") from exc
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1] or not matrix.size:
        raise PaeInvalid("PAE_MATRIX_NOT_SQUARE")
    if matrix.dtype.kind not in "iuf":
        raise PaeInvalid("PAE_VALUE_NOT_NUMERIC")
    matrix = matrix.astype(np.float64, copy=False)
    if not np.isfinite(matrix).all():
        raise PaeInvalid("PAE_VALUE_NOT_FINITE")
    if (matrix < 0).any():
        raise PaeInvalid("PAE_VALUE_NEGATIVE")
    if matrix.max() > declared + MAX_PAE_TOLERANCE:
        raise PaeInvalid("PAE_VALUE_EXCEEDS_MAX")
    if len(matrix) != expected_length:
        raise PaeInvalid(f"PAE_LENGTH_NOT_EXACT:{len(matrix)}!={expected_length}")
    return matrix


def store(data: bytes, final: Path, expected_length: int) -> dict[str, Any]:
    """Validate a downloaded PAE document, then store it gzip-compressed (no file name, mtime 0)
    at final, atomically; returns the size and sha256 of the stored file and the sha256 of the JSON."""
    load_matrix(data, expected_length)
    buffer = io.BytesIO()
    with gzip.GzipFile(
        filename="", mode="wb", compresslevel=COMPRESSION_LEVEL, mtime=0, fileobj=buffer
    ) as zipped:
        zipped.write(data)
    packed = buffer.getvalue()
    final.parent.mkdir(parents=True, exist_ok=True)
    part = final.with_name(f".{final.name}.part")
    try:
        with part.open("wb") as handle:
            handle.write(packed)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(part, final)
    finally:
        part.unlink(missing_ok=True)
    return {
        "gzip_bytes": len(packed),
        "gzip_sha256": hashlib.sha256(packed).hexdigest(),
        "json_sha256": hashlib.sha256(data).hexdigest(),
    }


def adopt(path: Path, expected_length: int) -> dict[str, Any]:
    """The outcome of a PAE file stored by afdb batch import: VALIDATED with its sizes and hashes,
    or FAILED and why."""
    try:
        packed = path.read_bytes()
        data = gzip.decompress(packed)
        load_matrix(data, expected_length)
    except PaeInvalid as exc:
        return {"state": FAILED, "reason": str(exc)}
    except (OSError, EOFError) as exc:
        return {"state": FAILED, "reason": f"STORED_FILE_INVALID:{type(exc).__name__}"}
    sha256 = {name: hashlib.sha256(raw).hexdigest() for name, raw in (("gzip", packed), ("json", data))}
    return {
        "state": VALIDATED,
        "gzip_bytes": len(packed),
        "gzip_sha256": sha256["gzip"],
        "json_sha256": sha256["json"],
    }


class DownloadState(_State):
    TABLE = "downloads"
    COLUMNS = ["model_id", "state", "reason", "gzip_bytes", "gzip_sha256", "json_sha256", "updated_at"]
    SCHEMA = (
        "CREATE TABLE IF NOT EXISTS downloads(model_id TEXT PRIMARY KEY, state TEXT NOT NULL, reason TEXT, "
        "gzip_bytes INTEGER, gzip_sha256 TEXT, json_sha256 TEXT, updated_at TEXT NOT NULL)",
        "CREATE TABLE IF NOT EXISTS state_meta(key TEXT PRIMARY KEY, value TEXT NOT NULL)",
    )

    def prepare(self, universe: Mapping[str, Any], model_ids: Iterable[str]) -> None:
        """Bind a new state to the batch universe (a state of another one is refused) and add the
        eligible models it does not hold yet; it must not hold any other model."""
        model_ids = set(model_ids)
        with self._write():
            meta = dict(self.con.execute("SELECT key,value FROM state_meta").fetchall())
            if not meta:
                self.con.executemany(
                    "INSERT INTO state_meta(key,value) VALUES(?,?)",
                    [
                        ("universe_sha256", universe["sha256"]),
                        ("pipeline_version", PIPELINE_VERSION),
                        ("created_at", utc_now()),
                    ],
                )
            elif meta.get("universe_sha256") != universe["sha256"]:
                raise IntegrityError(
                    f"{self.path} belongs to another batch universe: remove it and the PAE files"
                )
            foreign = [
                row[0]
                for row in self.con.execute("SELECT model_id FROM downloads")
                if row[0] not in model_ids
            ]
            if foreign:
                raise IntegrityError(
                    f"{self.path} holds {len(foreign)} models that are not eligible: {foreign[:5]}"
                )
            now = utc_now()
            self.con.executemany(
                "INSERT INTO downloads(model_id,state,updated_at) VALUES(?,?,?) "
                "ON CONFLICT(model_id) DO NOTHING",
                [(model_id, PENDING, now) for model_id in sorted(model_ids)],
            )

    def record(self, model_id: str, state: str, reason: str | None = None, **stored: Any) -> None:
        with self._write():
            self.con.execute(
                "UPDATE downloads SET state=?,reason=?,gzip_bytes=?,gzip_sha256=?,json_sha256=?,updated_at=? "
                "WHERE model_id=?",
                (
                    state,
                    reason,
                    stored.get("gzip_bytes"),
                    stored.get("gzip_sha256"),
                    stored.get("json_sha256"),
                    utc_now(),
                    model_id,
                ),
            )

    def reset(self, model_ids: Iterable[str]) -> None:
        """Back to PENDING: downloaded again by the next download."""
        for model_id in model_ids:
            self.record(model_id, PENDING)


async def _get(
    client: httpx.AsyncClient, url: str, throttle: AsyncRateLimiter, rng: random.Random, attempts: int
) -> tuple[str | None, bytes | None, int]:
    """GET url until an answer that is not retried: (None, body) after an HTTP 200, otherwise
    (reason, None), with the attempts used so far. Transport errors and retryable statuses are
    retried up to MAX_ATTEMPTS; an HTTP 429 waits out the shared cooldown, within its own budget."""
    http_429 = 0
    while True:
        await throttle.wait()
        attempts += 1
        try:
            response = await client.get(url)
        except (httpx.TransportError, httpx.DecodingError) as exc:
            if attempts >= MAX_ATTEMPTS:
                return f"TRANSPORT_ERROR:{type(exc).__name__}", None, attempts
            await throttle.sleep(retry_delay(None, attempts, BACKOFF, rng))
            continue
        throttle.observe(response)
        status = response.status_code
        if status == 200:
            return None, response.content, attempts
        if status == 429:
            attempts -= 1
            if http_429 < int(throttle.cfg["max_429_retries"]):
                http_429 += 1
                continue
        elif status in RETRYABLE_STATUS and attempts < MAX_ATTEMPTS:
            cap = float(throttle.cfg["max_cooldown_seconds"])
            await throttle.sleep(retry_delay(response, attempts, BACKOFF, rng, cap))
            continue
        return f"HTTP_{status}", None, attempts


async def _one(
    client: httpx.AsyncClient, throttle: AsyncRateLimiter, url: str, final: Path, expected: int
) -> dict[str, Any]:
    """The outcome of one model: VALIDATED and its stored file, or FAILED or RETRY and the reason."""
    rng, attempts = random.Random(url), 0
    while True:
        reason, body, attempts = await _get(client, url, throttle, rng, attempts)
        if reason is not None:
            return {"state": FAILED if reason in DEFINITIVE_HTTP else RETRY, "reason": reason}
        try:
            return {"state": VALIDATED, **await asyncio.to_thread(store, body, final, expected)}
        except PaeInvalid as exc:
            if str(exc) not in RETRYABLE_BODY:
                return {"state": FAILED, "reason": str(exc)}
            if attempts >= MAX_ATTEMPTS:
                return {"state": RETRY, "reason": str(exc)}
        await throttle.sleep(retry_delay(None, attempts, BACKOFF, rng))


async def _download_all(todo: pd.DataFrame, storage: Path, state: DownloadState) -> None:
    throttle = AsyncRateLimiter(float(RATE_LIMIT_DEFAULTS["min_interval_seconds"]), RATE_LIMIT_DEFAULTS)
    rows = iter(list(todo.itertuples(index=False)))
    progress = tqdm(total=len(todo), desc="PAE download")

    async def worker(client: httpx.AsyncClient) -> None:
        for row in rows:
            url, final = (
                pae_url(row.model_id, row.pae_version),
                pae_path(storage, row.model_id, row.pae_version),
            )
            state.record(row.model_id, **await _one(client, throttle, url, final, int(row.expected_length)))
            progress.update()

    limits = httpx.Limits(max_connections=CONCURRENCY, max_keepalive_connections=CONCURRENCY)
    try:
        async with (
            httpx.AsyncClient(
                limits=limits, timeout=TIMEOUT, follow_redirects=False, headers={"User-Agent": USER_AGENT}
            ) as client,
            asyncio.TaskGroup() as group,
        ):
            for _ in range(CONCURRENCY):
                group.create_task(worker(client))
    finally:
        progress.close()


def download(batch_root: Path, eligible: pd.DataFrame, universe: Mapping[str, Any]) -> dict[str, Any]:
    """Download the PAE of the eligible models (model_id, model_version, pae_version,
    expected_length) that the state does not hold yet; one of another version than the model's was
    imported with its coordinates and is only validated (adopt). Returns the state rows and the
    counts of this run; raises RuntimeFailure while transient failures remain, which the next run
    retries."""
    storage = batch_root / STORAGE
    versions = dict(zip(eligible.model_id, eligible.pae_version, strict=True))
    with DownloadState(batch_root / DOWNLOAD_STATE) as state:
        state.prepare(universe, eligible.model_id)

        def lost(row: Mapping[str, Any]) -> bool:
            path = pae_path(storage, row["model_id"], versions[row["model_id"]])
            return not path.is_file() or path.stat().st_size != row["gzip_bytes"]

        rows = state.rows()
        state.reset(
            row["model_id"]
            for row in rows
            if row["state"] == RETRY or (row["state"] == VALIDATED and lost(row))
        )
        pending = {row["model_id"] for row in state.rows() if row["state"] == PENDING}
        todo = eligible[eligible.model_id.isin(pending)]
        imported = todo.pae_version.ne(todo.model_version)
        for row in todo[imported].itertuples(index=False):
            path = pae_path(storage, row.model_id, row.pae_version)
            state.record(row.model_id, **adopt(path, int(row.expected_length)))
        todo = todo[~imported]
        if len(todo):
            required = disk_requirement(len(todo), None)["required_free_disk_bytes"]
            free = shutil.disk_usage(batch_root).free
            if free < required:
                raise PreflightBlocked(
                    f"{free / 1024**3:.1f} GB free, the PAE download of {len(todo)} models needs "
                    f"{required / 1024**3:.1f} GB"
                )
            try:
                asyncio.run(_download_all(todo, storage, state))
            except ExceptionGroup as group:  # of the TaskGroup: an error outside the model outcomes
                raise group.exceptions[0] from group
        rows = state.rows()
    states = Counter(row["state"] for row in rows)
    retry = Counter(row["reason"].split(":")[0] for row in rows if row["state"] == RETRY)
    if retry or states[PENDING]:
        raise RuntimeFailure(
            f"{sum(retry.values())} PAE downloads failed for a reason that may pass ({dict(retry)}): "
            "run afdb batch pae --yes again later to retry them"
        )
    downloaded = sum(row["state"] == VALIDATED for row in rows if row["model_id"] in pending)
    return {
        "rows": rows,
        "validated": states[VALIDATED],
        "downloaded_now": downloaded,
        "already_done": states[VALIDATED] - downloaded,
        "failed": states[FAILED],
        "failure_counts_by_reason": dict(
            sorted(Counter(row["reason"].split(":")[0] for row in rows if row["state"] == FAILED).items())
        ),
    }
