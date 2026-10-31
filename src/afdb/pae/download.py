"""afdb step4 download-pae: download, validate and store the PAE JSON of every manifest model.

The PAE comes from its version-pinned URL (files/<model_id>-predicted_aligned_error_v<N>.json);
after a 404, 410, a retryable status or an invalid body, the AFDB prediction API (the core
ApiFallbackResolver) must hold the exact model and version, whose paeDocUrl must be that same URL,
and it is fetched again. Requests share the core AsyncRateLimiter (paced starts, one cooldown after
an HTTP 429) and retry delays. The JSON is validated while streaming (one object, a square
matrix of finite non-negative values whose size is the expected length, a positive
max_predicted_aligned_error not exceeded by more than the tolerance) and stored gzip-compressed
(mtime 0) at its canonical path.

The SQLite state keeps each model's outcome and the step identity (manifest, config, code): a
resume re-validates every stored file and refuses another identity; --retry-failed retries the
permanent failures.
"""

from __future__ import annotations

import asyncio
import gzip
import math
import os
import random
import shutil
import time
from pathlib import Path
from typing import Any

import httpx
import ijson
import pandas as pd
import pyarrow as pa
from tqdm import tqdm

from ..config import (
    ConfigurationError,
    PreflightBlocked,
    RuntimeFailure,
    atomic_write_json,
    atomic_write_text,
    config_path,
    nested,
    sha256_file,
)
from ..download import RETRYABLE_STATUS, ApiFallbackResolver, AsyncRateLimiter, rate_limit_config, retry_delay
from ..state import _State
from ..universe import UNIVERSE_KEY
from . import (
    APPROVAL,
    DOWNLOAD_FAILED,
    IDENTITY_KEY,
    VALIDATED,
    bind_identity,
    load_manifest,
    load_step,
    raw_provenance,
    source_fingerprint,
    step_lock,
    utc_now,
    write_csv,
    write_parquet,
)

PIPELINE_VERSION = "step4b-pae-full-downloader-2.0.0"
# Relative to the installed afdb package (afdb.pae.source_fingerprint).
SOURCE_FILES = ("pae/__init__.py", "pae/download.py", "config.py", "download.py", "state.py", "universe.py")


def source_code_fingerprint() -> str:
    return source_fingerprint(SOURCE_FILES)


ACTIVE = ("DIRECT_DOWNLOADING", "API_RESOLVING", "FALLBACK_DOWNLOADING")
FALLBACK_STATUS = {404, 410, 422} | RETRYABLE_STATUS
RETRYABLE_BODY = ("EMPTY_RESPONSE", "INVALID_OR_TRUNCATED_JSON")
VALIDATION_WORKERS = 2

# The state columns are the columns of the results table.
COLUMNS = [
    "model_id",
    "accession",
    "model_version",
    "model_length",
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
    "raw_bytes",
    "gzip_bytes",
    "compression_ratio",
    "raw_sha256",
    "gzip_sha256",
    "pae_n_res",
    "pae_n_values",
    "max_pae",
    "direct_elapsed_seconds",
    "api_elapsed_seconds",
    "download_elapsed_seconds",
    "validation_elapsed_seconds",
    "compression_elapsed_seconds",
    "fsync_write_seconds",
    "total_elapsed_seconds",
    "local_path",
    "error_type",
    "error_message",
    "started_at",
    "completed_at",
]


class DownloadState(_State):
    TABLE = "downloads"
    COLUMNS = COLUMNS
    SCHEMA = (
        """CREATE TABLE IF NOT EXISTS downloads (
          model_id TEXT PRIMARY KEY, accession TEXT NOT NULL, model_version TEXT NOT NULL,
          model_length INTEGER, sample_group TEXT, concurrency_block TEXT, direct_url TEXT,
          fallback_url TEXT, resolution_mode TEXT, state TEXT NOT NULL DEFAULT 'PENDING',
          direct_attempts INTEGER DEFAULT 0, api_attempts INTEGER DEFAULT 0,
          fallback_attempts INTEGER DEFAULT 0, direct_http_status INTEGER,
          fallback_http_status INTEGER, raw_bytes INTEGER, gzip_bytes INTEGER,
          compression_ratio REAL, raw_sha256 TEXT, gzip_sha256 TEXT, pae_n_res INTEGER,
          pae_n_values INTEGER, max_pae REAL, direct_elapsed_seconds REAL,
          api_elapsed_seconds REAL, download_elapsed_seconds REAL,
          validation_elapsed_seconds REAL, compression_elapsed_seconds REAL,
          fsync_write_seconds REAL, total_elapsed_seconds REAL, local_path TEXT,
          error_type TEXT, error_message TEXT, started_at TEXT, completed_at TEXT)""",
        "CREATE TABLE IF NOT EXISTS state_meta (key TEXT PRIMARY KEY, value TEXT NOT NULL)",
    )

    def seed(self, manifest: pd.DataFrame) -> None:
        with self._write():
            self.con.executemany(
                """INSERT INTO downloads(model_id,accession,model_version,model_length,sample_group,
                concurrency_block,direct_url,state) VALUES(?,?,?,?,'FULL_ELIGIBLE','FULL',?,'PENDING')
                ON CONFLICT(model_id) DO NOTHING""",
                [
                    (
                        row.model_id,
                        str(row.accession),
                        str(row.model_version),
                        int(row.model_length),
                        row.direct_pae_url,
                    )
                    for row in manifest.itertuples()
                ],
            )

    def update(self, model_id: str, **fields: Any) -> None:
        names = sorted(fields)
        with self._write():
            self.con.execute(
                f"UPDATE downloads SET {','.join(name + '=?' for name in names)} WHERE model_id=?",
                [fields[name] for name in names] + [model_id],
            )

    def recover(self) -> int:
        with self._write():
            return self.con.execute(
                "UPDATE downloads SET state='PENDING',error_type='INTERRUPTED',"
                "error_message='reset on resume' "
                f"WHERE state IN ({','.join('?' * len(ACTIVE))})",
                ACTIVE,
            ).rowcount

    def reset_failed(self) -> int:
        with self._write():
            return self.con.execute(
                "UPDATE downloads SET state='PENDING',error_type=NULL,error_message=NULL "
                f"WHERE state IN ({','.join('?' * len(DOWNLOAD_FAILED))})",
                DOWNLOAD_FAILED,
            ).rowcount


class PaeValidationError(ValueError):
    pass


def validate_pae_stream(path: Path, expected_length: int, tolerance: float) -> dict[str, Any]:
    """Stream-validate a PAE document (plain or .gz); the matrix is never held in memory."""
    started = time.monotonic()
    opener = gzip.open if path.name.endswith((".gz", ".gz.part")) else open
    rows = values = row_width = root_objects = 0
    width: int | None = None
    maximum, declared, top, matrix_seen = -math.inf, None, None, False
    with opener(path, "rb") as handle:
        head = handle.read(256)
        if not head.strip():
            raise PaeValidationError("EMPTY_RESPONSE")
        low = head.lstrip().lower()
        if low.startswith((b"<html", b"<!doctype html")):
            raise PaeValidationError("HTML_RESPONSE")
        if low.startswith((b"<?xml", b"<xml")):
            raise PaeValidationError("XML_RESPONSE")
        handle.seek(0)
        try:
            for prefix, event, value in ijson.parse(handle):
                if top is None and prefix == "" and event in {"start_array", "start_map"}:
                    top = "OFFICIAL_LIST" if event == "start_array" else "TOP_LEVEL_OBJECT"
                item = "item." if top == "OFFICIAL_LIST" else ""
                base = item + "predicted_aligned_error"
                if item and prefix == "item" and event == "start_map":
                    root_objects += 1
                if prefix == base and event == "start_array":
                    matrix_seen = True
                elif prefix == base + ".item" and event == "start_array":
                    row_width = 0
                elif prefix == base + ".item.item":
                    if event not in {"number", "integer", "double"}:
                        raise PaeValidationError("PAE_VALUE_NOT_NUMERIC")
                    number = float(value)
                    if not math.isfinite(number):
                        raise PaeValidationError("PAE_VALUE_NOT_FINITE")
                    if number < 0:
                        raise PaeValidationError("PAE_VALUE_NEGATIVE")
                    row_width += 1
                    values += 1
                    maximum = max(maximum, number)
                elif prefix == base + ".item" and event == "end_array":
                    if width is not None and row_width != width:
                        raise PaeValidationError("PAE_RAGGED_MATRIX")
                    width = row_width
                    rows += 1
                elif prefix == item + "max_predicted_aligned_error" and event in {
                    "number",
                    "integer",
                    "double",
                }:
                    declared = float(value)
        except ijson.JSONError as exc:
            raise PaeValidationError("INVALID_OR_TRUNCATED_JSON") from exc
    if top is None:
        raise PaeValidationError("INVALID_TOP_LEVEL")
    if top == "OFFICIAL_LIST" and root_objects != 1:
        raise PaeValidationError("OFFICIAL_LIST_MUST_CONTAIN_ONE_OBJECT")
    if not matrix_seen:
        raise PaeValidationError("PAE_MATRIX_MISSING")
    if rows < 1 or not width:
        raise PaeValidationError("PAE_MATRIX_EMPTY")
    if rows != width:
        raise PaeValidationError("PAE_MATRIX_NOT_SQUARE")
    if declared is None:
        raise PaeValidationError("MAX_PAE_MISSING")
    if not math.isfinite(declared) or declared <= 0:
        raise PaeValidationError("MAX_PAE_INVALID")
    if maximum > declared + tolerance:
        raise PaeValidationError("PAE_VALUE_EXCEEDS_MAX")
    if rows != expected_length:
        raise PaeValidationError(f"PAE_LENGTH_NOT_EXACT:pae_n_res={rows}:expected_length={expected_length}")
    return {
        "pae_n_res": rows,
        "pae_n_values": values,
        "max_pae": declared,
        "validation_elapsed_seconds": time.monotonic() - started,
    }


def store(raw_part: Path, final: Path, expected_length: int, level: int, tolerance: float) -> dict[str, Any]:
    """Validate the downloaded JSON, gzip it (mtime 0), validate the gzip and move it to final."""
    gzip_part = Path(str(final) + ".part")
    try:
        raw_bytes, raw_sha256 = raw_part.stat().st_size, sha256_file(raw_part)
        validation = validate_pae_stream(raw_part, expected_length, tolerance)
        started = time.monotonic()
        with raw_part.open("rb") as source, gzip_part.open("wb") as target:
            with gzip.GzipFile(
                filename="", mode="wb", compresslevel=level, mtime=0, fileobj=target
            ) as zipped:
                shutil.copyfileobj(source, zipped, length=1 << 20)
            target.flush()
            os.fsync(target.fileno())
        if (
            validate_pae_stream(gzip_part, expected_length, tolerance)["pae_n_values"]
            != validation["pae_n_values"]
        ):
            raise PaeValidationError("GZIP_VALIDATION_MISMATCH")
        gzip_bytes, gzip_sha256 = gzip_part.stat().st_size, sha256_file(gzip_part)
        os.replace(gzip_part, final)
        return {
            **validation,
            "raw_bytes": raw_bytes,
            "raw_sha256": raw_sha256,
            "gzip_bytes": gzip_bytes,
            "gzip_sha256": gzip_sha256,
            "compression_ratio": gzip_bytes / raw_bytes if raw_bytes else None,
            "compression_elapsed_seconds": time.monotonic() - started,
        }
    finally:
        gzip_part.unlink(missing_ok=True)
        raw_part.unlink(missing_ok=True)


def stored_file_ok(record: dict[str, Any], expected_length: int, tolerance: float) -> bool:
    """A validated download whose file still has its recorded sizes and sha256 and validates."""
    path = Path(record.get("local_path") or "")
    try:
        if not path.is_file() or path.stat().st_size != int(record["gzip_bytes"]):
            return False
        if sha256_file(path) != record["gzip_sha256"]:
            return False
        if raw_provenance(path) != (int(record["raw_bytes"]), record["raw_sha256"]):
            return False
        validate_pae_stream(path, expected_length, tolerance)
    except (OSError, TypeError, ValueError, EOFError):
        return False
    return True


async def _get(
    client: httpx.AsyncClient,
    url: str,
    part: Path,
    cfg: dict[str, Any],
    throttle: AsyncRateLimiter,
    rng: random.Random,
    max_attempts: int,
) -> tuple[int, int, float]:
    """GET url into part: (HTTP status, attempts, seconds). Transport errors and retryable statuses
    are retried up to max_attempts; an HTTP 429 waits out the shared cooldown within its own budget."""
    started, attempts, http_429 = time.monotonic(), 0, 0
    while True:
        attempts += 1
        tries = attempts - http_429
        part.unlink(missing_ok=True)
        await throttle.wait()
        try:
            async with client.stream("GET", url) as response:
                throttle.observe(response)
                status = response.status_code
                if status == 200:
                    part.parent.mkdir(parents=True, exist_ok=True)
                    with part.open("wb") as handle:
                        async for chunk in response.aiter_bytes():
                            handle.write(chunk)
                        handle.flush()
                        os.fsync(handle.fileno())
                    expected, received = response.headers.get("Content-Length"), part.stat().st_size
                    if (
                        expected
                        and not response.headers.get("Content-Encoding")
                        and received != int(expected)
                    ):
                        raise httpx.RemoteProtocolError(f"TRUNCATED_BODY:{received}!={expected}")
                    return status, attempts, time.monotonic() - started
        except (httpx.TimeoutException, httpx.NetworkError, httpx.RemoteProtocolError):
            part.unlink(missing_ok=True)
            if tries >= max_attempts:
                raise
            await asyncio.sleep(retry_delay(None, tries, cfg, rng))
            continue
        if status == 429 and http_429 < int(throttle.cfg["max_429_retries"]):
            http_429 += 1
            continue
        if status in RETRYABLE_STATUS and status != 429 and tries < max_attempts:
            await asyncio.sleep(retry_delay(response, tries, cfg, rng))
            continue
        return status, attempts, time.monotonic() - started


class _ModelFailure(RuntimeError):
    pass


async def _download_all(
    manifest: pd.DataFrame, cfg: dict[str, Any], root: Path, state: DownloadState, concurrency: int
) -> dict[str, Any]:
    direct_cfg = nested(cfg, "direct_download")
    api_cfg = nested(cfg, "api_fallback")
    tolerance, level = float(nested(cfg, "max_pae_tolerance")), int(nested(cfg, "compression_level"))
    max_attempts = int(direct_cfg["max_attempts"])
    throttle = AsyncRateLimiter(float(rate_limit_config(cfg)["min_interval_seconds"]), rate_limit_config(cfg))
    slots = asyncio.Semaphore(VALIDATION_WORKERS)
    counts = dict.fromkeys(
        (
            "successes",
            "failures",
            "skipped_resume",
            "direct_successes",
            "fallback_successes",
            "raw_bytes",
            "gzip_bytes",
        ),
        0,
    )
    progress = tqdm(total=len(manifest), desc=f"PAE download C{concurrency:02d}")

    async def fetch(url: str, part: Path, final: Path, expected: int, rng: random.Random):
        attempts, seconds = 0, 0.0
        while True:
            status, used, elapsed = await _get(
                client, url, part, direct_cfg, throttle, rng, max_attempts - attempts
            )
            attempts, seconds = attempts + used, seconds + elapsed
            if status != 200:
                return None, status, attempts, seconds
            try:
                async with slots:
                    stored = await asyncio.to_thread(store, part, final, expected, level, tolerance)
                return stored, 200, attempts, seconds
            except PaeValidationError as exc:
                if not str(exc).startswith(RETRYABLE_BODY):
                    raise
                if attempts >= max_attempts:
                    return None, 422, attempts, seconds
                await asyncio.sleep(retry_delay(None, attempts, direct_cfg, rng))

    async def one(row: Any) -> str:
        model_id, expected = row.model_id, int(row.expected_length)
        current = state.get(model_id)
        if current["state"] == VALIDATED and await asyncio.to_thread(
            stored_file_ok, current, expected, tolerance
        ):
            return "skipped_resume"
        if current["state"] in DOWNLOAD_FAILED:
            return "skipped_resume"
        started = time.monotonic()
        state.update(
            model_id, state="DIRECT_DOWNLOADING", started_at=utc_now(), error_type=None, error_message=None
        )
        final = root / row.target_path
        part = final.with_name(final.name.removesuffix(".gz") + ".part")
        rng = random.Random(row.direct_pae_url)
        fields: dict[str, Any] = {
            "resolution_mode": "DIRECT",
            "fallback_url": None,
            "api_attempts": 0,
            "api_elapsed_seconds": 0.0,
            "fallback_attempts": 0,
            "fallback_http_status": None,
        }
        try:
            stored, status, attempts, seconds = await fetch(row.direct_pae_url, part, final, expected, rng)
            fields.update(direct_attempts=attempts, direct_http_status=status, direct_elapsed_seconds=seconds)
            fallback_seconds = 0.0
            if stored is None:
                if not api_cfg.get("enabled", True) or status not in FALLBACK_STATUS:
                    raise _ModelFailure(f"DIRECT_HTTP_{status}")
                state.update(model_id, state="API_RESOLVING", **fields)
                api = await resolver.resolve(
                    {"model_id": model_id, "accession": row.accession, "model_version": row.model_version}
                )
                fields.update(api_attempts=api["attempts"], api_elapsed_seconds=api["elapsed_seconds"])
                if not api["resolved"]:
                    raise _ModelFailure(api["reason"])
                if api["url"] != row.direct_pae_url:
                    raise _ModelFailure(f"API_PAE_URL_NOT_CANONICAL:{api['url']}")
                fields.update(resolution_mode="API_FALLBACK", fallback_url=api["url"])
                state.update(model_id, state="FALLBACK_DOWNLOADING", **fields)
                stored, status, attempts, fallback_seconds = await fetch(
                    api["url"], part, final, expected, rng
                )
                fields.update(fallback_attempts=attempts, fallback_http_status=status)
                if stored is None:
                    raise _ModelFailure(f"FALLBACK_HTTP_{status}")
        except (_ModelFailure, PaeValidationError, httpx.HTTPError, ValueError) as exc:
            part.unlink(missing_ok=True)
            Path(str(final) + ".part").unlink(missing_ok=True)
            state.update(
                model_id,
                state="PERMANENT_FAILURE",
                error_type=type(exc).__name__,
                error_message=str(exc)[:1000],
                completed_at=utc_now(),
                **fields,
            )
            return "failures"
        state.update(
            model_id,
            state=VALIDATED,
            local_path=str(final),
            **fields,
            **{
                key: stored[key]
                for key in (
                    "raw_bytes",
                    "gzip_bytes",
                    "compression_ratio",
                    "raw_sha256",
                    "gzip_sha256",
                    "pae_n_res",
                    "pae_n_values",
                    "max_pae",
                    "validation_elapsed_seconds",
                    "compression_elapsed_seconds",
                )
            },
            download_elapsed_seconds=fields["direct_elapsed_seconds"] + fallback_seconds,
            total_elapsed_seconds=time.monotonic() - started,
            completed_at=utc_now(),
        )
        counts["raw_bytes"] += stored["raw_bytes"]
        counts["gzip_bytes"] += stored["gzip_bytes"]
        counts["direct_successes" if fields["resolution_mode"] == "DIRECT" else "fallback_successes"] += 1
        return "successes"

    rows = iter(list(manifest.itertuples()))

    async def worker() -> None:
        for row in rows:
            counts[await one(row)] += 1
            progress.update()

    started = time.monotonic()
    limits = httpx.Limits(max_connections=concurrency, max_keepalive_connections=concurrency)
    timeout = httpx.Timeout(
        float(direct_cfg["total_timeout_seconds"]),
        connect=float(direct_cfg["connect_timeout_seconds"]),
        read=float(direct_cfg["read_timeout_seconds"]),
    )
    try:
        async with httpx.AsyncClient(
            limits=limits,
            timeout=timeout,
            follow_redirects=False,
            headers={"User-Agent": direct_cfg["user_agent"]},
        ) as client:
            resolver = ApiFallbackResolver(
                client,
                api_cfg,
                config_path(cfg, root, "api_cache_path"),
                throttle,
                url_field="paeDocUrl",
                purpose="pae",
            )
            async with asyncio.TaskGroup() as group:
                for _ in range(concurrency):
                    group.create_task(worker())
            if resolver.cache:
                resolver.save()
    finally:
        progress.close()
    return {
        **counts,
        "concurrency": concurrency,
        "models": len(manifest),
        "wall_seconds": time.monotonic() - started,
        "cooldown_seconds": throttle.cooldown_seconds,
    }


def gate(manifest: pd.DataFrame, rows: pd.DataFrame) -> dict[str, Any]:
    """PASS, PASS WITH WARNINGS (permanent failures within the limit) or FAIL."""
    limit = max(10, math.floor(len(manifest) * 0.001))
    problems = []
    if set(rows.model_id) != set(manifest.model_id):
        problems.append("MODEL_SET_MISMATCH")
    terminal = rows.state.isin([VALIDATED, *DOWNLOAD_FAILED])
    if not terminal.all():
        problems.append(f"NON_TERMINAL_ROWS:{rows.loc[~terminal, 'state'].value_counts().to_dict()}")
    failures = int(rows.state.isin(DOWNLOAD_FAILED).sum())
    if failures > limit:
        problems.append(f"PERMANENT_FAILURE_LIMIT:{failures}>{limit}")
    return {
        "status": "FAIL" if problems else "PASS WITH WARNINGS" if failures else "PASS",
        "models": len(manifest),
        "validated": int(rows.state.eq(VALIDATED).sum()),
        "permanent_failures": failures,
        "failure_limit": limit,
        "non_terminal": int((~terminal).sum()),
        "problems": problems,
    }


def run(
    config: str | Path, *, resume: bool = False, retry_failed: bool = False, approved: bool = False
) -> dict[str, Any]:
    """Download every manifest model's PAE (resuming from the state); returns the summary."""
    cfg, root, config = load_step(config, "step4_download")
    if not approved:
        raise PreflightBlocked(
            f"the PAE download needs approval: {APPROVAL['download']}=YES "
            "(afdb batch pae --yes sets it for its own run)"
        )
    concurrency = nested(cfg, "fixed_concurrency")
    if isinstance(concurrency, bool) or not isinstance(concurrency, int) or not 1 <= concurrency <= 8:
        raise ConfigurationError("fixed_concurrency must be an integer in 1..8")
    paths = {
        key: config_path(cfg, root, key)
        for key in (
            "input_manifest",
            "state_path",
            "storage_root",
            "output_results_parquet",
            "output_results_csv",
            "output_summary_json",
            "provenance_manifest",
            "output_hashes",
        )
    }
    with step_lock(root, "step4 download-pae"):
        manifest, universe, _ = load_manifest(paths["input_manifest"], root, paths["storage_root"])
        minimum = float(nested(cfg, "resources.minimum_free_disk_gb"))
        free = shutil.disk_usage(root).free / 1024**3
        if free < minimum:
            raise PreflightBlocked(f"{free:.1f} GB free, the PAE download needs {minimum:g} GB")
        if paths["state_path"].exists() and not resume:
            raise PreflightBlocked(f"{paths['state_path']} exists: pass --resume to continue it")
        identity = {
            "pipeline_version": PIPELINE_VERSION,
            "manifest_sha256": sha256_file(paths["input_manifest"]),
            "config_sha256": sha256_file(config),
            "source_code_sha256": source_code_fingerprint(),
            "universe_sha256": universe["sha256"],
        }
        with DownloadState(paths["state_path"]) as state:
            bind_identity(
                state,
                "state_meta",
                identity,
                f"download state {paths['state_path']}",
                "resume refused; remove the step-4 download state (and the PAE files) to start again",
            )
            state.assert_known(manifest.model_id)
            state.seed(manifest)
            recovered = state.recover()
            reset = state.reset_failed() if retry_failed else 0
            metrics = asyncio.run(_download_all(manifest, cfg, root, state, concurrency))
            rows = pd.DataFrame(state.rows())
        summary = {
            **gate(manifest, rows),
            "recovered_interrupted": recovered,
            "retry_failed_reset": reset,
            "metrics": metrics,
            "identity": identity,
            "universe": universe,
        }
        write_parquet(
            paths["output_results_parquet"],
            pa.Table.from_pandas(rows, preserve_index=False),
            {UNIVERSE_KEY: universe, IDENTITY_KEY: identity},
        )
        write_csv(paths["output_results_csv"], rows)
        atomic_write_json(paths["output_summary_json"], summary)
        outputs = [
            paths[key] for key in ("output_results_parquet", "output_results_csv", "output_summary_json")
        ]
        atomic_write_json(
            paths["provenance_manifest"],
            {
                "step": "4B",
                "identity": identity,
                "universe": universe,
                "gate_status": summary["status"],
                "outputs": {
                    path.relative_to(root).as_posix(): {
                        "bytes": path.stat().st_size,
                        "sha256": sha256_file(path),
                    }
                    for path in outputs
                },
            },
        )
        atomic_write_text(
            paths["output_hashes"],
            "".join(
                f"{sha256_file(path)}  {path.relative_to(root).as_posix()}\n"
                for path in sorted([*outputs, paths["provenance_manifest"]])
            ),
        )
    if summary["status"] == "FAIL":
        raise RuntimeFailure(f"PAE download gate FAIL: {summary['problems']}")
    return summary
