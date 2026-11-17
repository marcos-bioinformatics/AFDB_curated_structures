from __future__ import annotations

import asyncio
import gzip
import hashlib
import json
import logging
import math
import os
import random
import re
import resource
import shutil
import statistics
import time
import zlib
from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from functools import partial
from pathlib import Path
from typing import Any
from urllib.parse import quote, urljoin, urlparse

import duckdb
import httpx
import pandas as pd

from .config import (
    ConfigurationError,
    PreflightBlocked,
    atomic_write_json,
    atomic_write_text,
    nested,
    sha256_file,
    temp_path,
)
from .state import IMPORTED, DownloadState, ProcessLock, assert_run_lock, coordinates_version, transaction
from .universe import assert_same_universe, read_universe, universe_fingerprint, write_parquet_with_universe

# Step 3 CIF download: raw CIFs only, direct version-pinned URL first and the exact
# model/version API record as fallback. No structural parsing and no compression.
ALLOWED_HOSTS = {"alphafold.ebi.ac.uk"}
RETRYABLE_STATUS = {408, 425, 429, 500, 502, 503, 504}
ORDER_SEED = "AFDB_FULL_DOWNLOAD_20260804"
MODEL_COLUMNS = ["model_id", "accession", "model_version", "model_start", "model_end", "model_length"]
CHUNK_MODELS = 2000
# HTTP 429 policy: AFDB rate-limits even at 2 connections, so request starts are paced and
# one 429 pauses every worker. A config without the rate_limit block gets these defaults.
DEFAULT_CONCURRENCY = 2
RATE_LIMIT_DEFAULTS = {
    "min_interval_seconds": 0.5,
    "backoff_base_seconds": 5,
    "max_cooldown_seconds": 300,
    "max_429_retries": 20,
}
BACKOFF_RESET_SUCCESSES = 10
# Disk preflight: proportional to the batch. Measured on a 500-model test batch (477 CIF files
# downloaded, the reference of docs/OPERATIONS.md): a raw CIF is 236 kB on average
# (MEAN_CIF_BYTES, also the raw storage estimate of the preflight report), and each downloaded
# model adds about 50 kB of Parquet shards, CSV exports, state and final outputs.
MEAN_CIF_BYTES = 235_805
DISK_BYTES_PER_MODEL = 300_000
DISK_SAFETY_FACTOR = 2
MINIMUM_FREE_DISK_GB = 1
# Download states of a model whose CIF is stored, and of a recorded permanent failure.
DOWNLOADED_STATES = ("DOWNLOADED_UNPARSED",)
FAILED_STATES = ("PERMANENT_FAILURE",)
# State columns that a stored download takes from the result of stream_cif.
STORED_FIELDS = (
    "bytes_stored",
    "content_length",
    "sha256",
    "content_type",
    "etag",
    "last_modified",
    "file_write_seconds",
    "light_check_seconds",
    "local_path",
)
# Classes of a permanent download failure. Definitive: AlphaFold DB answered that the model, or
# that version of it, does not exist (HTTP 404 or 410 for the file; an API answer without the
# exact model or version). Transient: every other reason, which does not show the model absent
# and may succeed later: a spent HTTP 429 budget, 5xx, timeouts, transport and protocol errors,
# an unusable API answer, an invalid body or redirect.
DEFINITIVE = "definitive"
TRANSIENT = "transient"
FAILURE_CLASSES = (DEFINITIVE, TRANSIENT)
DEFINITIVE_FAILURE_REASONS = frozenset(
    {"HTTP_404", "HTTP_410", "API_EXACT_MODEL_NOT_FOUND", "VERSION_MISMATCH_NO_SUBSTITUTION"}
)
# The error_type of a failed direct or fallback download; its error_message holds the reason.
DOWNLOAD_ERROR_TYPES = ("DIRECT_FAILURE", "API_FALLBACK_FAILED")
# The CIF files sit in sha256(model_id)[:2] subdirectories; the parse reads that layout.
SHARD_CHARACTERS = 2
# Attempts of an API lookup for errors other than HTTP 429 (5xx, 408, 425, transport errors).
API_MAX_ATTEMPTS = 5
# Download report: the counts of the latest run at the top level, every run in `runs` (a resume
# that downloads nothing must not hide the HTTP 429s and cooldowns of the run that did) and the
# sums over the runs in `all_runs`.
DOWNLOAD_REPORT = "reports/step3b_full_download_result.json"
# The additive batch_metrics of a run, summed over its chunks; all but the last two also over runs.
RUN_METRICS = (
    "attempted",
    "direct_successes",
    "api_fallbacks",
    "api_fallback_successes",
    "http_429",
    "cooldown_seconds",
    "http_5xx",
    "timeouts",
    "retryable_errors",
    "retries",
    "bytes_stored",
    "wall_seconds",
    "resume_skipped",
    "permanent_failures",
)
ALL_RUNS_METRICS = RUN_METRICS[:-2]


def failure_reason(error_type: Any, error_message: Any) -> str:
    """The reason code of a permanent download failure from the error_type and error_message of
    its state: the HTTP or transport outcome of a failed direct or fallback download (HTTP_429,
    HTTP_404, DIRECT_RETRIES_EXHAUSTED...), otherwise the API reason (API_EXACT_MODEL_NOT_FOUND,
    API_HTTP_503...); the detail after ':' is dropped, UNKNOWN when nothing is recorded."""
    present = [value for value in (error_type, error_message) if isinstance(value, str) and value]
    if error_type in DOWNLOAD_ERROR_TYPES and isinstance(error_message, str) and error_message:
        reason = error_message
    else:
        reason = present[0] if present else "UNKNOWN"
    return reason.split(":", 1)[0]


def failure_class(reason: str) -> str:
    """definitive for a model absent from AlphaFold DB (DEFINITIVE_FAILURE_REASONS), else transient."""
    return DEFINITIVE if reason in DEFINITIVE_FAILURE_REASONS else TRANSIENT


def disk_requirement(model_count: int, resources: dict[str, Any] | None) -> dict[str, Any]:
    """Free bytes a batch needs.

    max(minimum_free_disk_gb, models x disk_bytes_per_model x disk_safety_factor); the three keys
    come from the `resources` block of the download config; a missing key gets its default.
    """
    resources = resources or {}
    per_model = resources.get("disk_bytes_per_model", DISK_BYTES_PER_MODEL)
    factor = resources.get("disk_safety_factor", DISK_SAFETY_FACTOR)
    floor_gb = resources.get("minimum_free_disk_gb", MINIMUM_FREE_DISK_GB)
    for key, value in (
        ("disk_bytes_per_model", per_model),
        ("disk_safety_factor", factor),
        ("minimum_free_disk_gb", floor_gb),
    ):
        if isinstance(value, bool) or not isinstance(value, (int, float)) or value < 0:
            raise ConfigurationError(f"resources.{key} must be a non-negative number: {value!r}")
    estimated = int(model_count) * int(per_model)
    floor = int(floor_gb * 1024**3)
    return {
        "model_count": int(model_count),
        "disk_bytes_per_model": int(per_model),
        "disk_safety_factor": factor,
        "minimum_free_disk_bytes": floor,
        "estimated_bytes": estimated,
        "required_free_disk_bytes": max(floor, math.ceil(estimated * factor)),
    }


def pending_download_count(counts: dict[str, int], model_count: int, *, retry_failed: bool = False) -> int:
    """Models a download run may still fetch, from the state counts: every model not downloaded
    yet, the recorded permanent failures only with retry_failed (otherwise they are skipped)."""
    done = sum(counts.get(state, 0) for state in DOWNLOADED_STATES)
    if not retry_failed:
        done += sum(counts.get(state, 0) for state in FAILED_STATES)
    return max(0, int(model_count) - done)


def disk_gate_failure(free_bytes: int, disk: dict[str, Any]) -> str | None:
    """The disk failure of the download preflight, with its numbers; None when the disk suffices."""
    if free_bytes >= disk["required_free_disk_bytes"]:
        return None
    return (
        f"insufficient disk: {free_bytes / 1e9:.3f} GB free, {disk['required_free_disk_bytes'] / 1e9:.3f} GB "
        f"required = max({disk['minimum_free_disk_bytes'] / 1e9:.3f} GB, {disk['model_count']:,} pending "
        f"models x {disk['disk_bytes_per_model']:,} bytes x {disk['disk_safety_factor']:g}) (resources block "
        "of the download config)"
    )


def storage_shard_characters(config: dict[str, Any]) -> int:
    """storage.shard_characters, which must be SHARD_CHARACTERS: the parse reads the CIF files
    from 2-character shard directories."""
    value = nested(config, "storage.shard_characters")
    if type(value) is not int or value != SHARD_CHARACTERS:
        raise ConfigurationError(
            f"storage.shard_characters must be {SHARD_CHARACTERS} (the parse reads the CIF "
            f"files from {SHARD_CHARACTERS}-character shard directories): {value!r}"
        )
    return value


def utc_now() -> str:
    return datetime.now(UTC).isoformat()


def logger_for(path: Path) -> logging.Logger:
    logger = logging.getLogger("afdb.download")
    logger.handlers.clear()
    logger.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)sZ %(levelname)s %(message)s", "%Y-%m-%dT%H:%M:%S")
    path.parent.mkdir(parents=True, exist_ok=True)
    for handler in (logging.FileHandler(path, encoding="utf-8"), logging.StreamHandler()):
        handler.setFormatter(fmt)
        logger.addHandler(handler)
    return logger


def file_identity(path: Path) -> dict[str, Any]:
    stat = path.stat()
    return {
        "path": str(path),
        "size_bytes": stat.st_size,
        "mtime_ns": stat.st_mtime_ns,
        "sha256": sha256_file(path),
    }


# URLs and canonical paths.
def direct_version_pinned_url(model_id: str, model_version: str | int) -> str:
    filename = f"{model_id}-model_v{model_version}.cif"
    return f"https://alphafold.ebi.ac.uk/files/{quote(filename, safe='-_.')}"


def api_prediction_url(base_url: str, accession: str) -> str:
    return f"{base_url.rstrip('/')}/{quote(str(accession), safe='-_')}"


def validate_url(url: str, purpose: str = "cif") -> str:
    parsed = urlparse(str(url))
    if parsed.scheme != "https" or parsed.hostname not in ALLOWED_HOSTS:
        raise ValueError("unsafe URL scheme or host")
    if purpose == "cif":
        if not parsed.path.startswith("/files/") or not parsed.path.endswith(".cif"):
            raise ValueError("CIF URL must be under /files/ and end in .cif")
    elif purpose == "api":
        if not parsed.path.startswith("/api/prediction/"):
            raise ValueError("API URL outside prediction endpoint")
    elif purpose == "pae":
        if not parsed.path.startswith("/files/") or not parsed.path.endswith(".json"):
            raise ValueError("PAE URL must be under /files/ and end in .json")
    else:
        raise ValueError("unknown URL purpose")
    return url


def raw_path(
    root: Path, model_id: str, version: str | int, shard_chars: int = 2, suffix: str = ".cif"
) -> Path:
    shard = hashlib.sha256(str(model_id).encode()).hexdigest()[:shard_chars]
    return root / shard / f"{model_id}-model_v{version}{suffix}"


# CIF validation: a light streaming check, never a structural parse.
@dataclass
class LightCifChecker:
    minimum_bytes: int = 500
    total_bytes: int = 0
    prefix: bytearray = field(default_factory=bytearray)
    atom_token_found: bool = False
    tail: bytes = b""

    def feed(self, chunk: bytes) -> None:
        self.total_bytes += len(chunk)
        if len(self.prefix) < 8192:
            self.prefix.extend(chunk[: 8192 - len(self.prefix)])
        combined = self.tail + chunk
        if b"_atom_site." in combined:
            self.atom_token_found = True
        self.tail = combined[-10:]

    def finish(self, content_type: str | None = None) -> None:
        """ValueError with its reason unless the content is a plausible CIF."""
        lower = bytes(self.prefix).lower()
        content_type = (content_type or "").lower()
        if self.total_bytes < self.minimum_bytes:
            raise ValueError("CONTENT_TOO_SMALL")
        if "html" in content_type or b"<html" in lower or b"<!doctype html" in lower:
            raise ValueError("HTML_CONTENT")
        if b"<?xml" in lower or b"<error" in lower:
            raise ValueError("XML_ERROR_CONTENT")
        significant = next(
            (
                line.strip()
                for line in bytes(self.prefix).splitlines()
                if line.strip() and not line.lstrip().startswith(b"#")
            ),
            b"",
        )
        if not significant.startswith(b"data_"):
            raise ValueError("MMCIF_DATA_BLOCK_MISSING")
        if not self.atom_token_found:
            raise ValueError("ATOM_SITE_TOKEN_MISSING")


def verify_existing(path: Path, expected_size: int, expected_hash: str, minimum_bytes: int) -> bool:
    if not path.is_file() or path.stat().st_size != int(expected_size):
        return False
    digest = hashlib.sha256()
    checker = LightCifChecker(minimum_bytes)
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
            checker.feed(chunk)
    try:
        checker.finish(None)
    except ValueError:
        return False
    return digest.hexdigest() == expected_hash


# Preparation: the manifest in a fixed hash order, the ID list and the seeded state.
def _seed_rows(frame: pd.DataFrame) -> list[dict[str, Any]]:
    return [
        {
            "model_id": row.model_id,
            "accession": row.accession,
            "model_version": row.model_version,
            "sample_group": "FULL_UNIVERSE",
            "concurrency_block": "FULL",
        }
        for row in frame.itertuples()
    ]


def sync_state(path: Path, manifest: pd.DataFrame) -> dict[str, int]:
    """Seed the download state from the manifest in one transaction; foreign IDs fail before any write."""
    with DownloadState(path) as state, transaction(state.con):
        state.assert_known(manifest.model_id)
        state.seed(_seed_rows(manifest))
        counts = state.counts()
        counts["TOTAL"] = sum(counts.values())
    return counts


def preflight(summary: dict[str, Any], free_bytes: int, config: dict[str, Any]) -> tuple[dict[str, Any], str]:
    """The preflight report (JSON document and Markdown) that prepare writes before the download starts.

    The time estimates are the floor set by the rate limiter: one request start every
    min_interval_seconds for the whole run, whatever the concurrency. HTTP 429 cooldowns,
    retries and API fallbacks add to it.
    """
    total = int(summary["universe_total"])
    pending = summary["pending"]
    concurrency = fixed_concurrency(config)
    interval = float(rate_limit_config(config)["min_interval_seconds"])
    state = config["full_state"]
    estimated_raw_gb = total * MEAN_CIF_BYTES / 1e9
    recommended_gb = estimated_raw_gb * 1.25
    disk = summary["disk_requirement"]
    whole_hours = total * interval / 3600
    pending_hours = pending * interval / 3600
    recommended_window = f"up to {max(1, math.ceil(pending_hours * 1.5))} hours"
    result = {
        **summary,
        "free_disk_bytes": free_bytes,
        "free_disk_gb": free_bytes / 1e9,
        "estimated_raw_gb": estimated_raw_gb,
        "recommended_with_margin_gb": recommended_gb,
        "required_free_disk_gb": disk["required_free_disk_bytes"] / 1e9,
        "disk_gate": "PASS" if free_bytes >= disk["required_free_disk_bytes"] else "FAIL",
        "fixed_concurrency": concurrency,
        "min_interval_seconds": interval,
        "theoretical_full_hours": whole_hours,
        "theoretical_pending_hours": pending_hours,
        "recommended_window_hours": recommended_window,
        "api_mode": "fallback-only",
    }
    lines = [
        "# Step 3 download preflight",
        "",
        "Written by the download stage of `afdb batch run` once the manifest and the state are "
        "prepared, before the download starts.",
        "",
        f"- Total model IDs: {total:,}",
        f"- Pending: {summary['pending']:,}",
        f"- Free disk: {free_bytes / 1e9:.3f} GB",
        f"- Estimated raw storage: {result['estimated_raw_gb']:.3f} GB",
        f"- Recommended storage with margin: {result['recommended_with_margin_gb']:.3f} GB",
        f"- Required free disk: {result['required_free_disk_gb']:.3f} GB = "
        f"max({disk['minimum_free_disk_bytes'] / 1e9:.3f} GB, {disk['model_count']:,} pending models x "
        f"{disk['disk_bytes_per_model']:,} bytes x {disk['disk_safety_factor']:g}) ({result['disk_gate']})",
        f"- Fixed concurrency: {concurrency} connections (`fixed_concurrency`)",
        f"- Rate limit: at most one request start every {interval:g} s "
        "(`rate_limit.min_interval_seconds`); an HTTP 429 pauses every worker",
        f"- Whole-universe time at that rate: at least {whole_hours:.3f} h",
        f"- Pending-only time at that rate: at least {pending_hours:.3f} h",
        f"- Recommended practical window: {recommended_window}",
        "- Strategy: direct-first; exact model/version API fallback only",
        "",
        "## Monitor",
        "",
        "From the batch root:",
        "",
        "```bash",
        f'sqlite3 {state} "SELECT state, COUNT(*) FROM downloads GROUP BY state ORDER BY state;"',
        "tail -f logs/step3b_fast_download.log",
        "```",
        "",
        "## Stop and resume",
        "",
        "Stop safely with `Ctrl+C`. Run the same `afdb batch run --batch-root ...` command again: the",
        "download resumes from its state and keeps the completed files. `afdb batch run --retry-failed`",
        "also retries the recorded permanent failures.",
    ]
    return result, "\n".join(lines) + "\n"


def prepare(root: Path, config: dict[str, Any], process_lock: ProcessLock) -> dict[str, Any]:
    """Write the download manifest, its ID list and summary, and seed the state. No network."""
    assert_run_lock(process_lock, root)
    shard_characters = storage_shard_characters(config)
    manifest_path = root / config["full_manifest"]
    state_path = root / config["full_state"]
    input_keys = ["model_level", "member_level", "step2_manifest"]
    initial = {key: file_identity(root / config["inputs"][key]) for key in input_keys}
    models = pd.read_parquet(root / config["inputs"]["model_level"])
    for column in MODEL_COLUMNS:
        if models[column].isna().any():
            raise RuntimeError(f"null {column}")
    if not (
        (models.model_length > 0) & (models.model_start >= 1) & (models.model_end >= models.model_start)
    ).all():
        raise RuntimeError("invalid model ranges")
    manifest = models[MODEL_COLUMNS].copy()
    manifest["model_id"] = manifest.model_id.astype(str)
    manifest["model_version"] = manifest.model_version.astype(str)
    manifest["direct_version_pinned_url"] = [
        direct_version_pinned_url(mid, version)
        for mid, version in zip(manifest.model_id, manifest.model_version, strict=True)
    ]
    storage_root = root / config["storage"]["root"]
    manifest["target_path"] = [
        str(raw_path(storage_root, mid, version, shard_characters))
        for mid, version in zip(manifest.model_id, manifest.model_version, strict=True)
    ]
    manifest["sampling_hash"] = manifest.model_id.map(
        lambda mid: hashlib.sha256(f"{ORDER_SEED}|{mid}".encode()).hexdigest()
    )
    manifest = manifest.sort_values(["sampling_hash", "model_id"]).reset_index(drop=True)
    manifest["sampling_order"] = range(1, len(manifest) + 1)
    summary = {
        "universe_total": len(manifest),
        "unique_model_ids": int(manifest.model_id.nunique()),
        "pending": len(manifest),
        "download_required": len(manifest),
        "duplicate_model_ids": int(manifest.model_id.duplicated().sum()),
        "verification_issues": [],
    }
    universe = universe_fingerprint(manifest.model_id)
    previous_summary_path = root / "data/manifests/step3_download_manifest.json"
    previous_summary = (
        json.loads(previous_summary_path.read_text()) if previous_summary_path.is_file() else None
    )
    # The state goes first: a state of another universe fails before any output is rewritten.
    counts = sync_state(state_path, manifest)
    write_parquet_with_universe(
        manifest,
        manifest_path,
        universe,
        compression=config["output"]["parquet_compression"],
    )
    tsv_path = root / config["full_ids_tsv"]
    temp = temp_path(tsv_path)
    try:
        manifest.to_csv(temp, sep="\t", index=False, encoding="utf-8", na_rep="", lineterminator="\n")
        os.replace(temp, tsv_path)
    finally:
        temp.unlink(missing_ok=True)
    summary["sqlite_counts"] = counts
    summary["universe"] = universe
    # Free disk for the models still to download (a resumed batch already holds the others).
    summary["disk_requirement"] = disk_requirement(
        pending_download_count(counts, len(manifest)), config.get("resources")
    )
    summary["idempotency_same_counts"] = (
        previous_summary is None or previous_summary.get("sqlite_counts") == counts
    )
    final = {key: file_identity(root / config["inputs"][key]) for key in input_keys}
    summary["inputs_unchanged"] = initial == final
    summary["input_initial_identities"] = initial
    summary["input_final_identities"] = final
    atomic_write_json(previous_summary_path, summary)
    pf, md = preflight(summary, shutil.disk_usage(root).free, config)
    atomic_write_json(root / "reports/step3_download_preflight.json", pf)
    atomic_write_text(root / "reports/step3_download_preflight.md", md)
    print(json.dumps(summary, indent=2))
    return summary


# Download: httpx streaming with retries, then the API fallback.
def rate_limit_config(config: dict[str, Any]) -> dict[str, Any]:
    return {**RATE_LIMIT_DEFAULTS, **(config.get("rate_limit") or {})}


def fixed_concurrency(config: dict[str, Any]) -> int:
    return int(config.get("fixed_concurrency") or 0) or DEFAULT_CONCURRENCY


class AsyncRateLimiter:
    """Minimum interval between request starts; after an HTTP 429, a cooldown that holds every
    worker sharing the limiter until pause_until. Its clock and sleep (time.monotonic and
    asyncio.sleep; virtual time in the tests) also time the retry backoffs of its users."""

    clock = staticmethod(time.monotonic)
    sleep = staticmethod(asyncio.sleep)

    def __init__(self, interval: float, cfg: dict[str, Any] = RATE_LIMIT_DEFAULTS):
        self.interval = float(interval)
        self.cfg = cfg
        self.rng = random.Random(ORDER_SEED)
        self.next_time = self.pause_until = self.cooldown_seconds = 0.0
        self.level = self.streak = 0

    async def wait(self) -> float:
        """Sleep until the next request may start; returns the seconds waited."""
        started = now = self.clock()
        while (start := max(now, self.next_time, self.pause_until)) > now:
            await self.sleep(start - now)
            now = self.clock()
        self.next_time = now + self.interval
        return now - started

    def observe(self, response: httpx.Response) -> None:
        """A 429 starts or extends the shared cooldown; a run of 200s resets the backoff."""
        if response.status_code != 429:
            self.streak += response.status_code == 200
            if self.streak >= BACKOFF_RESET_SUCCESSES:
                self.level = 0
            return
        now = self.clock()
        self.streak = 0
        cap = float(self.cfg["max_cooldown_seconds"])
        value = response.headers.get("Retry-After", "").strip()
        if value.isdigit():
            delay = min(cap, float(value))
        elif now < self.pause_until:
            return  # sent before the running cooldown began: no further escalation
        else:
            delay = min(
                cap,
                float(self.cfg["backoff_base_seconds"])
                * 2 ** min(self.level, 20)
                * (0.5 + self.rng.random()),
            )
            self.level += 1
        if now + delay > self.pause_until:
            self.cooldown_seconds += now + delay - max(now, self.pause_until)
            self.pause_until = now + delay


def retry_delay(
    response: httpx.Response | None,
    attempt: int,
    cfg: dict[str, Any],
    rng: random.Random,
    max_retry_after: float = RATE_LIMIT_DEFAULTS["max_cooldown_seconds"],
) -> float:
    """The wait before retrying a retryable error: the server's Retry-After, capped at
    max_retry_after like a 429 cooldown, otherwise exponential backoff with jitter."""
    value = None if response is None else response.headers.get("Retry-After")
    if value and value.isdigit():
        return min(float(max_retry_after), float(value))
    return min(float(cfg["backoff_max_seconds"]), float(cfg["backoff_base_seconds"]) * 2 ** (attempt - 1)) * (
        0.5 + rng.random()
    )


class UnsafeRedirect(Exception):
    """A redirect to a URL outside the allowed host and paths; status is the redirect's."""

    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status


async def stream_cif(
    client: httpx.AsyncClient,
    url: str,
    final: Path,
    cfg: dict[str, Any],
    throttle: AsyncRateLimiter | None = None,
    max_429_retries: int | None = None,
) -> dict[str, Any]:
    """max_attempts bounds the other errors (retryable statuses, transport errors such as a
    connection closed mid-body, undecodable bodies); an HTTP 429 waits out the shared cooldown
    and fails only once its own budget, max_429_retries, is spent. A redirect is followed once,
    to an allowed URL, through the same rate limiter."""
    validate_url(url, "cif")
    throttle = throttle or AsyncRateLimiter(0)
    budget = int(throttle.cfg["max_429_retries"] if max_429_retries is None else max_429_retries)
    max_retry_after = float(throttle.cfg["max_cooldown_seconds"])
    started = time.monotonic()
    history = []
    rng = random.Random(int(hashlib.sha256(url.encode()).hexdigest()[:8], 16))
    retryable_errors = timeouts = http_429 = http_5xx = 0
    retry_after_total = 0.0
    max_attempts = int(cfg["max_attempts"])
    attempt = 0

    def outcome(**fields: Any) -> dict[str, Any]:
        return {
            **fields,
            "attempts": attempt,
            "elapsed_seconds": time.monotonic() - started,
            "history": history,
            "retryable_errors": retryable_errors,
            "timeouts": timeouts,
            "http_429": http_429,
            "http_5xx": http_5xx,
            "retry_after_seconds": retry_after_total,
        }

    def failure(reason: str, status: int | None) -> dict[str, Any]:
        return outcome(success=False, failure_reason=reason, http_status=status)

    while True:
        attempt += 1
        tries = attempt - http_429
        part = Path(str(final) + ".part")
        part.unlink(missing_ok=True)
        response = None
        waited = await throttle.wait()
        if history and history[-1].get("http_status") == 429:
            history[-1]["retry_delay_seconds"] = waited
            retry_after_total += waited
        try:
            request_started = time.monotonic()
            redirected = None
            async with client.stream("GET", url, follow_redirects=False) as first:
                response = first
                if first.is_redirect:
                    redirected = urljoin(url, first.headers["location"])
                    try:
                        validate_url(redirected, "cif")
                    except ValueError as exc:
                        raise UnsafeRedirect(first.status_code, str(exc)) from exc
                else:
                    result = await consume_response(first, final, part, cfg)
            # The redirect's connection is released before the second request waits its turn.
            if redirected is not None:
                await throttle.wait()
                async with client.stream("GET", redirected, follow_redirects=False) as second:
                    response = second
                    result = await consume_response(second, final, part, cfg)
            status = response.status_code
            throttle.observe(response)
            history.append({"attempt": attempt, "http_status": status})
            if status in RETRYABLE_STATUS:
                retryable_errors += 1
                http_429 += status == 429
                http_5xx += 500 <= status < 600
                if status == 429 and http_429 <= budget:
                    continue
                if status != 429 and tries < max_attempts:
                    delay = retry_delay(response, tries, cfg, rng, max_retry_after)
                    retry_after_total += delay
                    history[-1]["retry_delay_seconds"] = delay
                    await throttle.sleep(delay)
                    continue
            if status != 200:
                part.unlink(missing_ok=True)
                return failure(f"HTTP_{status}", status)
            return outcome(
                **result,
                success=True,
                http_status=200,
                request_elapsed_seconds=time.monotonic() - request_started,
            )
        except UnsafeRedirect as exc:
            # Not retried: the server would send the same redirect again.
            part.unlink(missing_ok=True)
            history.append({"attempt": attempt, "http_status": exc.status, "error": f"UNSAFE_REDIRECT:{exc}"})
            return failure(f"UNSAFE_REDIRECT:{exc}", exc.status)
        except (httpx.TransportError, httpx.DecodingError) as exc:
            # Timeouts, connection errors and protocol errors (a peer that closes the connection
            # mid-body: RemoteProtocolError, not a NetworkError), and bodies that fail to decode.
            part.unlink(missing_ok=True)
            retryable_errors += 1
            timeouts += isinstance(exc, httpx.TimeoutException)
            history.append({"attempt": attempt, "error": type(exc).__name__})
            if tries < max_attempts:
                delay = retry_delay(None, tries, cfg, rng)
                retry_after_total += delay
                history[-1]["retry_delay_seconds"] = delay
                await throttle.sleep(delay)
                continue
            return failure("DIRECT_RETRIES_EXHAUSTED", None)
        except ValueError as exc:
            # The light CIF check of a 200 response.
            part.unlink(missing_ok=True)
            history.append({"attempt": attempt, "error": str(exc)})
            if tries < min(2, max_attempts):
                delay = retry_delay(None, tries, cfg, rng)
                retry_after_total += delay
                await throttle.sleep(delay)
                continue
            return failure(f"CONTENT_INVALID:{exc}", 200 if response is not None else None)


async def consume_response(
    response: httpx.Response, final: Path, part: Path, cfg: dict[str, Any]
) -> dict[str, Any]:
    if response.status_code != 200:
        await response.aread()
        return {}
    final.parent.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256()
    checker = LightCifChecker(int(cfg["minimum_response_bytes"]))
    write_seconds = 0.0
    with part.open("wb") as handle:
        async for chunk in response.aiter_bytes():
            if not chunk:
                continue
            tick = time.monotonic()
            handle.write(chunk)
            write_seconds += time.monotonic() - tick
            digest.update(chunk)
            checker.feed(chunk)
        tick = time.monotonic()
        handle.flush()
        os.fsync(handle.fileno())
        write_seconds += time.monotonic() - tick
    check_started = time.monotonic()
    checker.finish(response.headers.get("content-type"))
    check_seconds = time.monotonic() - check_started
    os.replace(part, final)
    return {
        "bytes_stored": final.stat().st_size,
        "sha256": digest.hexdigest(),
        "content_type": response.headers.get("content-type"),
        "content_length": response.headers.get("content-length"),
        "etag": response.headers.get("etag"),
        "last_modified": response.headers.get("last-modified"),
        "file_write_seconds": write_seconds,
        "light_check_seconds": check_seconds,
        "local_path": str(final),
    }


def match_api_record(records: list[dict[str, Any]], model_id: str) -> dict[str, Any] | None:
    """The record of model_id by its modelEntityId, otherwise by its entryId."""
    for key in ("modelEntityId", "entryId"):
        for record in records:
            if record.get(key) == model_id:
                return record
    return None


def response_json_list(response_text: str) -> list[dict[str, Any]]:
    value = json.loads(response_text)
    if not isinstance(value, list) or not all(isinstance(item, dict) for item in value):
        raise ValueError("AFDB API response must be a list of records")
    return value


class ApiFallbackResolver:
    """Exact model and version record of the AFDB prediction API; its url_field (the CIF URL, or
    the PAE one for afdb.pae.download) is validated for purpose."""

    def __init__(
        self,
        client: httpx.AsyncClient,
        config: dict[str, Any],
        cache_path: Path,
        throttle: AsyncRateLimiter | None = None,
        *,
        url_field: str = "cifUrl",
        purpose: str = "cif",
    ):
        self.client = client
        self.config = config
        self.cache_path = cache_path
        self.url_field = url_field
        self.purpose = purpose
        self.cache = self._load()
        self.locks = defaultdict(asyncio.Lock)
        self.limiter = AsyncRateLimiter(1 / float(config["requests_per_second"]))
        self.throttle = throttle or AsyncRateLimiter(0)

    def _load(self):
        if not self.cache_path.is_file():
            return {}
        with gzip.open(self.cache_path, "rt", encoding="utf-8") as handle:
            return {x["accession"]: x for line in handle if (x := json.loads(line))}

    async def _lookup(self, accession: str) -> dict[str, Any]:
        """One API lookup with its retries. `failure` names a lookup without a usable answer:
        transport errors past API_MAX_ATTEMPTS, an invalid JSON body."""
        await self.limiter.wait()
        started = time.monotonic()
        attempts = http_429 = 0
        url = api_prediction_url(self.config["base_url"], accession)
        validate_url(url, "api")
        records = []
        status = failure = None
        budget = int(self.throttle.cfg["max_429_retries"])
        while True:
            attempts += 1
            tries = attempts - http_429
            await self.throttle.wait()
            try:
                response = await self.client.get(url, follow_redirects=False)
            except (httpx.TransportError, httpx.DecodingError) as exc:
                status, failure = None, f"API_TRANSPORT_ERROR:{type(exc).__name__}"
                if tries < API_MAX_ATTEMPTS:
                    await self.throttle.sleep(min(8, 2 ** (tries - 1)))
                    continue
                break
            status, failure = response.status_code, None
            self.throttle.observe(response)
            # HTTP 429 waits out the shared cooldown and does not use the 5 attempts.
            if status == 429 and http_429 < budget:
                http_429 += 1
                continue
            if status in RETRYABLE_STATUS and status != 429 and tries < API_MAX_ATTEMPTS:
                await self.throttle.sleep(min(8, 2 ** (tries - 1)))
                continue
            if status == 200:
                try:
                    records = response_json_list(response.text)
                except ValueError:
                    failure = "API_INVALID_RESPONSE"
            break
        result = {
            "accession": accession,
            "http_status": status,
            "attempts": attempts,
            "elapsed_seconds": time.monotonic() - started,
            "records": records,
        }
        # Only a definite answer is cached; the others are asked again by the next lookup.
        if failure is None and status not in RETRYABLE_STATUS:
            self.cache[accession] = result
        else:
            self.cache.pop(accession, None)
        return {**result, "failure": failure} if failure else result

    async def resolve(self, row: dict[str, Any]) -> dict[str, Any]:
        """The exact model and version record; never raises for an unusable answer, which is an
        unresolved result with its reason."""
        accession = str(row["accession"])
        async with self.locks[accession]:
            cached = self.cache.get(accession)
            # A lookup that ended rate-limited or on another retryable status is asked again.
            if cached is None or cached["http_status"] in RETRYABLE_STATUS:
                cached = await self._lookup(accession)
        if cached.get("failure"):
            return {"resolved": False, "reason": cached["failure"], **cached}
        # A 404 is an accession without models; any other status, a 429 or 5xx whose retries are
        # spent included, is not an answer.
        if cached["http_status"] not in (200, 404):
            return {"resolved": False, "reason": f"API_HTTP_{cached['http_status']}", **cached}
        record = match_api_record(cached["records"], str(row["model_id"]))
        if record is None:
            return {"resolved": False, "reason": "API_EXACT_MODEL_NOT_FOUND", **cached}
        if str(record.get("latestVersion")) != str(row["model_version"]):
            return {"resolved": False, "reason": "VERSION_MISMATCH_NO_SUBSTITUTION", **cached}
        url = record.get(self.url_field)
        if not url:
            return {"resolved": False, "reason": f"API_{self.purpose.upper()}_URL_MISSING", **cached}
        try:
            validate_url(url, self.purpose)
        except ValueError:
            return {"resolved": False, "reason": f"API_{self.purpose.upper()}_URL_UNSAFE", **cached}
        return {"resolved": True, "url": url, "reason": "API_EXACT_VERSION_MATCH", **cached}

    def save(self):
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        temp = temp_path(self.cache_path)
        with temp.open("wb") as raw:
            with gzip.GzipFile(filename="", mode="wb", mtime=0, fileobj=raw) as gz:
                for item in sorted(self.cache.values(), key=lambda x: x["accession"]):
                    gz.write((json.dumps(item, sort_keys=True, separators=(",", ":")) + "\n").encode())
            raw.flush()
            os.fsync(raw.fileno())
        os.replace(temp, self.cache_path)


async def process_model(
    row: dict[str, Any],
    root: Path,
    config: dict[str, Any],
    state: DownloadState,
    client: httpx.AsyncClient,
    resolver: ApiFallbackResolver,
    throttle: AsyncRateLimiter,
    no_api: bool,
) -> dict[str, Any]:
    model_id = str(row["model_id"])
    current = state.get(model_id)
    direct_url = direct_version_pinned_url(model_id, row["model_version"])
    final = raw_path(
        root / config["storage"]["root"], model_id, row["model_version"], storage_shard_characters(config)
    )
    Path(str(final) + ".part").unlink(missing_ok=True)
    if (
        current
        and current["state"] == "DOWNLOADED_UNPARSED"
        and verify_existing(
            final,
            int(current["bytes_stored"]),
            current["sha256"],
            int(config["direct_download"]["minimum_response_bytes"]),
        )
    ):
        return {
            "model_id": model_id,
            "success": True,
            "resume_skipped": True,
            "resolution_mode": current["resolution_mode"],
            "bytes_stored": int(current["bytes_stored"]),
        }
    if current and current["state"] in FAILED_STATES:
        return {
            "model_id": model_id,
            "success": False,
            "permanent_skipped": True,
            "failure_reason": current["error_message"],
        }
    started = time.monotonic()

    def stored(result: dict[str, Any], resolution_mode: str) -> dict[str, Any]:
        """The state fields of a stored download."""
        return {
            **{key: result.get(key) for key in STORED_FIELDS},
            "state": "DOWNLOADED_UNPARSED",
            "resolution_mode": resolution_mode,
            "completed_at": utc_now(),
            "total_elapsed_seconds": time.monotonic() - started,
            "error_type": None,
            "error_message": None,
        }

    state.update(model_id, state="DIRECT_DOWNLOADING", started_at=utc_now())
    direct = await stream_cif(client, direct_url, final, config["direct_download"], throttle=throttle)
    common = {
        "direct_attempts": direct["attempts"],
        "direct_http_status": direct.get("http_status"),
        "direct_elapsed_seconds": direct["elapsed_seconds"],
        "retry_after_seconds": direct["retry_after_seconds"],
        "retryable_errors": direct["retryable_errors"],
        "timeouts": direct["timeouts"],
        "http_429": direct["http_429"],
        "http_5xx": direct["http_5xx"],
    }
    if direct["success"]:
        state.update(model_id, **common, **stored(direct, "DIRECT_VERSION_PINNED"))
        return {"model_id": model_id, **direct, "resolution_mode": "DIRECT_VERSION_PINNED"}
    state.update(
        model_id,
        **common,
        state="DIRECT_FAILED",
        error_type="DIRECT_FAILURE",
        error_message=direct["failure_reason"],
    )
    # A spent 429 budget is final: the API sits behind the same rate limit.
    if no_api or direct.get("http_status") == 429:
        state.update(model_id, state="PERMANENT_FAILURE", completed_at=utc_now())
        return {"model_id": model_id, **direct, "resolution_mode": "DIRECT_FAILED_NO_API"}
    state.update(model_id, state="API_RESOLVING")
    api = await resolver.resolve(row)
    state.update(model_id, api_attempts=api["attempts"], api_elapsed_seconds=api["elapsed_seconds"])
    if not api["resolved"]:
        state.update(
            model_id,
            state="PERMANENT_FAILURE",
            resolution_mode=api["reason"],
            error_type=api["reason"],
            error_message=api["reason"],
            completed_at=utc_now(),
            total_elapsed_seconds=time.monotonic() - started,
        )
        return {
            "model_id": model_id,
            **direct,
            "api_used": True,
            "api_success": False,
            "failure_reason": api["reason"],
            "resolution_mode": api["reason"],
        }
    state.update(
        model_id, state="API_RESOLVED", fallback_url=api["url"], resolution_mode="API_FALLBACK_EXACT_VERSION"
    )
    state.update(model_id, state="FALLBACK_DOWNLOADING")
    # The fallback gets what the direct download left of the model's 429 budget.
    fallback = await stream_cif(
        client,
        api["url"],
        final,
        config["direct_download"],
        throttle=throttle,
        max_429_retries=int(throttle.cfg["max_429_retries"]) - direct["http_429"],
    )
    totals = {
        "retryable_errors": direct["retryable_errors"] + fallback["retryable_errors"],
        "timeouts": direct["timeouts"] + fallback["timeouts"],
        "http_429": direct["http_429"] + fallback["http_429"],
        "http_5xx": direct["http_5xx"] + fallback["http_5xx"],
    }
    if fallback["success"]:
        state.update(
            model_id,
            **totals,
            **stored(fallback, "API_FALLBACK_EXACT_VERSION"),
            fallback_attempts=fallback["attempts"],
            fallback_http_status=fallback["http_status"],
            fallback_elapsed_seconds=fallback["elapsed_seconds"],
        )
        return {
            "model_id": model_id,
            **fallback,
            **totals,
            "api_used": True,
            "api_success": True,
            "resolution_mode": "API_FALLBACK_EXACT_VERSION",
        }
    state.update(
        model_id,
        **totals,
        fallback_attempts=fallback["attempts"],
        fallback_http_status=fallback.get("http_status"),
        state="PERMANENT_FAILURE",
        error_type="API_FALLBACK_FAILED",
        error_message=fallback["failure_reason"],
        completed_at=utc_now(),
        total_elapsed_seconds=time.monotonic() - started,
    )
    return {
        "model_id": model_id,
        **fallback,
        **totals,
        "api_used": True,
        "api_success": False,
        "resolution_mode": "API_FALLBACK_FAILED",
    }


async def run_phase(
    rows: pd.DataFrame,
    concurrency: int,
    root: Path,
    config: dict[str, Any],
    state: DownloadState,
    throttle: AsyncRateLimiter,
    no_api: bool,
) -> dict[str, Any]:
    limits = httpx.Limits(max_connections=concurrency, max_keepalive_connections=concurrency)
    timeout = httpx.Timeout(
        float(config["direct_download"]["total_timeout_seconds"]),
        connect=float(config["direct_download"]["connect_timeout_seconds"]),
        read=float(config["direct_download"]["read_timeout_seconds"]),
    )
    headers = {"User-Agent": config["direct_download"]["user_agent"], "Accept": "chemical/x-mmcif,*/*"}
    wall_started = time.monotonic()
    cpu_started = time.process_time()
    results = []
    cooldown_started = throttle.cooldown_seconds
    async with httpx.AsyncClient(timeout=timeout, headers=headers, limits=limits) as client:
        resolver = ApiFallbackResolver(
            client, config["api_fallback"], root / "state/step3b/api_fallback_cache.ndjson.gz", throttle
        )
        semaphore = asyncio.Semaphore(concurrency)

        async def guarded(item):
            async with semaphore:
                return await process_model(item, root, config, state, client, resolver, throttle, no_api)

        tasks = [asyncio.create_task(guarded(row)) for row in rows.to_dict("records")]
        try:
            for future in asyncio.as_completed(tasks):
                results.append(await future)
        except Exception:
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            raise
        resolver.save()
    wall = time.monotonic() - wall_started
    cpu = time.process_time() - cpu_started
    fresh = [x for x in results if not x.get("resume_skipped") and not x.get("permanent_skipped")]
    successes = [x for x in fresh if x.get("success")]
    times = [float(x.get("elapsed_seconds", 0)) for x in fresh]

    def q(p):
        return float(pd.Series(times).quantile(p)) if times else 0.0

    metrics = {
        "concurrency": concurrency,
        "attempted": len(fresh),
        "assigned": len(rows),
        "resume_skipped": sum(x.get("resume_skipped", False) for x in results),
        "direct_successes": sum(x.get("resolution_mode") == "DIRECT_VERSION_PINNED" for x in successes),
        "api_fallbacks": sum(x.get("api_used", False) for x in fresh),
        "api_fallback_successes": sum(x.get("api_success", False) for x in fresh),
        "permanent_failures": sum(not x.get("success") for x in fresh),
        "http_429": sum(int(x.get("http_429", 0)) for x in fresh),
        "cooldown_seconds": throttle.cooldown_seconds - cooldown_started,
        "http_5xx": sum(int(x.get("http_5xx", 0)) for x in fresh),
        "timeouts": sum(int(x.get("timeouts", 0)) for x in fresh),
        "retryable_errors": sum(int(x.get("retryable_errors", 0)) for x in fresh),
        "retries": sum(max(0, int(x.get("attempts", 1)) - 1) for x in fresh),
        "bytes_stored": sum(int(x.get("bytes_stored", 0)) for x in successes),
        "wall_seconds": wall,
        "files_per_second": len(successes) / wall if wall else 0,
        "mib_per_second": sum(int(x.get("bytes_stored", 0)) for x in successes) / 1048576 / wall
        if wall
        else 0,
        "median_seconds": statistics.median(times) if times else 0,
        "p90_seconds": q(0.90),
        "p95_seconds": q(0.95),
        "p99_seconds": q(0.99),
        "cpu_percent_approx": cpu / wall * 100 if wall else 0,
        "max_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
        "max_active_connections": min(concurrency, len(rows)),
    }
    return metrics


def input_gate(root: Path, config: dict[str, Any], *, retry_failed: bool = False) -> dict[str, Any]:
    """The inputs and the free disk of a download run. The disk requirement counts only the models
    still to download (from the state that prepare seeded): a resume, a retry or a rerun of a
    downloaded batch does not need the space of the files it already holds."""
    paths = {key: root / value for key, value in config["inputs"].items()}
    required = ("member_level", "model_level", "step2_manifest")
    missing = [str(paths[key]) for key in required if key not in paths or not paths[key].is_file()]
    if missing:
        return {"status": "FAIL", "failures": ["missing inputs"], "missing": missing}
    model = paths["model_level"]
    con = duckdb.connect()
    row = con.execute(f"""SELECT count(*),count(DISTINCT model_id),
      count(*) FILTER(WHERE model_id IS NULL),count(*) FILTER(WHERE accession IS NULL),
      count(*) FILTER(WHERE model_version IS NULL),count(*) FILTER(WHERE model_length<=0)
      FROM read_parquet('{model}')""").fetchone()
    failures = []
    if any(row[i] for i in range(2, 6)):
        failures.append("null or invalid model fields")
    pending = row[1]
    state_path = root / config["full_state"]
    if state_path.is_file():
        with DownloadState(state_path, readonly=True) as state:
            pending = pending_download_count(state.counts(), row[1], retry_failed=retry_failed)
    disk = disk_requirement(pending, config.get("resources"))
    free = shutil.disk_usage(root).free
    disk_failure = disk_gate_failure(free, disk)
    if disk_failure:
        failures.append(disk_failure)
    return {
        "status": "PASS" if not failures else "FAIL",
        "failures": failures,
        "universe_rows": row[0],
        "unique_model_ids": row[1],
        "null_model_id": row[2],
        "null_accession": row[3],
        "null_model_version": row[4],
        "invalid_model_length": row[5],
        "pending_models": pending,
        "free_disk_bytes": free,
        "disk_requirement": disk,
    }


def _run_metrics(chunks: list[dict[str, Any]]) -> dict[str, Any]:
    return {key: sum(chunk.get(key, 0) for chunk in chunks) for key in RUN_METRICS}


def previous_runs(path: Path, logger: logging.Logger | None = None) -> list[dict[str, Any]]:
    """The `runs` of an earlier download report; an unreadable report starts a new history."""
    try:
        report = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return []
    except (OSError, ValueError) as exc:
        if logger:
            logger.warning("unreadable %s, its run history is lost: %s", path, exc)
        return []
    return report["runs"] if isinstance(report, dict) and isinstance(report.get("runs"), list) else []


def download_status(scope_models: int, downloaded: int) -> str:
    """COMPLETE when every model is downloaded; FAIL_SYSTEMIC under 98%."""
    if downloaded == scope_models:
        return "COMPLETE"
    return "FAIL_SYSTEMIC" if downloaded / scope_models < 0.98 else "COMPLETE_WITH_ISOLATED_FAILURES"


def download_all(
    root: Path, config: dict[str, Any], process_lock: ProcessLock, *, retry_failed: bool = False
) -> int:
    """Download the prepared manifest; 2 under 98% of it downloaded. A failed input gate (missing
    or invalid inputs, insufficient disk) raises PreflightBlocked with its failures."""
    assert_run_lock(process_lock, root)
    started_at = utc_now()
    concurrency = fixed_concurrency(config)
    rate_limit = rate_limit_config(config)
    # One limiter for the whole run: direct, API and fallback requests share pacing and cooldown.
    throttle = AsyncRateLimiter(float(rate_limit["min_interval_seconds"]), rate_limit)
    no_api = not bool(nested(config, "api_fallback.enabled"))
    logger = logger_for(root / "logs/step3b_fast_download.log")
    logger.info("STEP3B start")
    for path in ["state/step3b", "reports"]:
        (root / path).mkdir(parents=True, exist_ok=True)
    gate = input_gate(root, config, retry_failed=retry_failed)
    atomic_write_json(root / "reports/step3b_input_gate.json", gate)
    if gate["status"] != "PASS":
        failures = [*gate["failures"], *(f"missing {path}" for path in gate.get("missing", []))]
        logger.error("input gate failed: %s", "; ".join(failures))
        raise PreflightBlocked(
            f"download input gate failed (reports/step3b_input_gate.json): {'; '.join(failures)}"
        )
    models = pd.read_parquet(root / config["inputs"]["model_level"])
    manifest_path = root / config["full_manifest"]
    scope = pd.read_parquet(manifest_path).sort_values("sampling_order").reset_index(drop=True)
    assert_same_universe(
        universe_fingerprint(models.model_id), read_universe(manifest_path), "Step 3 download manifest"
    )
    with DownloadState(root / config["full_state"]) as state:
        with transaction(state.con):
            state.assert_known(models.model_id)
            state.seed(_seed_rows(scope))
            recovered = state.recover()
            # --retry-failed: recorded permanent failures go back to PENDING and are fetched again.
            retried = state.reset_failed() if retry_failed else []
        logger.info("full state recovered=%d retried_failed=%d", recovered, len(retried))
        logger.info("concurrency=%d rate_limit=%s", concurrency, json.dumps(rate_limit, sort_keys=True))
        aggregate = []
        # One HTTP client and one API cache save per chunk.
        for start in range(0, len(scope), CHUNK_MODELS):
            batch = scope.iloc[start : start + CHUNK_MODELS]
            metrics = asyncio.run(run_phase(batch, concurrency, root, config, state, throttle, no_api))
            aggregate.append(metrics)
            logger.info("full progress=%d/%d", min(start + len(batch), len(scope)), len(scope))
        counts = state.counts()
        recovered_failed = sum(state.get(model_id)["state"] == "DOWNLOADED_UNPARSED" for model_id in retried)
    success = sum(counts.get(x, 0) for x in DOWNLOADED_STATES)
    permanent = sum(counts.get(x, 0) for x in FAILED_STATES)
    status = download_status(len(scope), success)
    report_path = root / DOWNLOAD_REPORT
    runs = [
        *previous_runs(report_path, logger),
        {
            "started_at_utc": started_at,
            "finished_at_utc": utc_now(),
            "retry_failed": retry_failed,
            "status": status,
            "downloaded_unparsed": success,
            "permanent_failures": permanent,
            "retried_failed": len(retried),
            "recovered_failed": recovered_failed,
            "metrics": _run_metrics(aggregate),
        },
    ]
    report = {
        "status": status,
        "scope_models": len(scope),
        "downloaded_unparsed": success,
        "permanent_failures": permanent,
        "concurrency": concurrency,
        "cooldown_seconds_total": throttle.cooldown_seconds,
        "retried_failed": len(retried),
        "recovered_failed": recovered_failed,
        "batch_metrics": aggregate,
        "runs": runs,
        "all_runs": {
            "runs": len(runs),
            **{key: sum(run.get("metrics", {}).get(key, 0) for run in runs) for key in ALL_RUNS_METRICS},
        },
    }
    atomic_write_json(report_path, report)
    print(json.dumps(report, indent=2))
    return 2 if status == "FAIL_SYSTEMIC" else 0


# Import: CIF files downloaded in bulk outside the pipeline (AlphaFold DB FTP archives, the Google
# Cloud bucket of v4 models), checked like a download, stored where the download stores them and
# recorded in its state, so that the download keeps them and fetches only the rest.
V4_BUCKET = "gs://public-datasets-deepmind-alphafold-v4"
IMPORT_REPORT = "reports/step3b_import_report.tsv"
IMPORT_NAME = re.compile(r"(?P<model_id>.+)-model_v(?P<version>[1-9][0-9]*)\.cif(?:\.gz)?")
# The PAE of v4 coordinates must be the v4 one too: afdb batch pae never downloads the v6 PAE for them.
V4_PAE_NAME = re.compile(r"(?P<model_id>.+)-predicted_aligned_error_v4\.json(?:\.gz)?")


def batch_files(root: Path, config: dict[str, Any]) -> pd.DataFrame:
    """Every model of the batch: its file name, EBI URL, storage path (relative to root), object
    in the Google Cloud bucket of v4 models and download state (PENDING before any run)."""
    frame = pd.read_parquet(root / config["inputs"]["model_level"], columns=["model_id", "model_version"])
    frame = frame.astype(str)
    storage, shard = root / config["storage"]["root"], storage_shard_characters(config)
    pairs = list(zip(frame.model_id, frame.model_version, strict=True))
    frame["file_name"] = [raw_path(storage, *pair, shard).name for pair in pairs]
    frame["ebi_url"] = [direct_version_pinned_url(*pair) for pair in pairs]
    frame["destination"] = [raw_path(storage, *pair, shard).relative_to(root).as_posix() for pair in pairs]
    frame["v4_bucket_object"] = V4_BUCKET + "/" + frame.model_id + "-model_v4.cif"
    states = {}
    if (root / config["full_state"]).is_file():
        with DownloadState(root / config["full_state"], readonly=True) as state:
            states = dict(state.con.execute("SELECT model_id, state FROM downloads"))
    frame["download_state"] = frame.model_id.map(states).fillna("PENDING")
    return frame


def store_local_cif(source: Path, final: Path, minimum_bytes: int, record: Callable[..., None]) -> None:
    """Copy a CIF file, plain or gzip-compressed, uncompressed to final if it passes the light
    check of a download (ValueError with its reason). record gets the state fields of the file
    before it takes its place: an interruption leaves a recorded file missing, which the download
    fetches again, never an unrecorded one, which the parse would take for the model's own."""
    part = Path(str(final) + ".part")
    final.parent.mkdir(parents=True, exist_ok=True)
    digest, checker = hashlib.sha256(), LightCifChecker(minimum_bytes)
    try:
        with (
            (gzip.open if source.name.endswith(".gz") else open)(source, "rb") as handle,
            part.open("wb") as out,
        ):
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                out.write(chunk)
                digest.update(chunk)
                checker.feed(chunk)
            out.flush()
            os.fsync(out.fileno())
        checker.finish(None)
        record(bytes_stored=part.stat().st_size, sha256=digest.hexdigest(), local_path=str(final))
        os.replace(part, final)
    finally:
        part.unlink(missing_ok=True)


def import_v4_pae(root: Path, row: dict[str, Any], source: Path, length: int) -> str:
    """Store the v4 PAE file of a model whose stored coordinates were imported from a v4 file, for
    afdb batch pae, once it is a PAE matrix of the model's length; the result for the import report."""
    from .pae import STORAGE, pae_path
    from .pae.download import PaeInvalid, store

    final = pae_path(root / STORAGE, row["model_id"], 4)
    stored = row["state"] in DOWNLOADED_STATES
    if not stored or coordinates_version(row["resolution_mode"], row["model_version"]) != "4":
        return "PAE_COORDINATES_NOT_V4"
    if final.is_file():
        return "PAE_ALREADY_IMPORTED"
    try:
        with (gzip.open if source.name.endswith(".gz") else open)(source, "rb") as handle:
            store(handle.read(), final, length)
    except PaeInvalid as exc:
        return f"PAE_INVALID:{exc}"
    except (OSError, EOFError, zlib.error) as exc:
        return f"UNREADABLE:{type(exc).__name__}"
    return "PAE_IMPORTED"


def import_files(
    root: Path, config: dict[str, Any], process_lock: ProcessLock, source: Path, *, allow_v4: bool = False
) -> dict[str, Any]:
    """Import the CIF files under source (recursively) named <model_id>-model_v<N>.cif[.gz]. The
    file of a batch model whose N is the model's version (or 4 with allow_v4; the model's own
    version first) is stored like a download and recorded DOWNLOADED_UNPARSED with resolution_mode
    IMPORTED_V<N>; a downloaded model is never replaced. With allow_v4, the v4 PAE files
    (<model_id>-predicted_aligned_error_v4.json[.gz]) of the models with v4 coordinates are stored
    too (import_v4_pae). IMPORT_REPORT gets a line per file, IMPORTED or why it was skipped, but
    for files of other models, only counted (NOT_IN_BATCH)."""
    assert_run_lock(process_lock, root)
    models = pd.read_parquet(root / config["inputs"]["model_level"])
    versions = dict(zip(models.model_id.astype(str), models.model_version.astype(str), strict=True))
    storage, shard = root / config["storage"]["root"], storage_shard_characters(config)
    minimum = int(config["direct_download"]["minimum_response_bytes"])
    sync_state(root / config["full_state"], models)
    found, pae_files = [], {}
    for path in source.rglob("*"):
        if path.is_file() and path.name.endswith((".cif", ".cif.gz")):
            match = IMPORT_NAME.fullmatch(path.name)
            model_id, version = match.group("model_id", "version") if match else (None, None)
            found.append((model_id or "", version != versions.get(model_id), str(path), model_id, version))
        elif allow_v4 and (match := V4_PAE_NAME.fullmatch(path.name)) and match["model_id"] in versions:
            pae_files[match["model_id"]] = min(path, pae_files.get(match["model_id"], path))
    imported: dict[str, int] = defaultdict(int)
    skipped: dict[str, int] = defaultdict(int)
    (root / IMPORT_REPORT).parent.mkdir(parents=True, exist_ok=True)
    started = utc_now()
    with (
        DownloadState(root / config["full_state"]) as state,
        (root / IMPORT_REPORT).open("a", encoding="utf-8") as report,
    ):
        if not report.tell():
            report.write("imported_at_utc\tsource_file\tmodel_id\tfile_version\tresult\n")
        for *_, path, model_id, version in sorted(found):
            if model_id is not None and model_id not in versions:
                skipped["NOT_IN_BATCH"] += 1
                continue
            if model_id is None:
                result = "NAME_NOT_RECOGNISED"
            elif version != versions[model_id] and not (version == "4" and allow_v4):
                result = "V4_NOT_ALLOWED" if version == "4" else "VERSION_NOT_ACCEPTED"
            elif state.get(model_id)["state"] in DOWNLOADED_STATES:
                result = "ALREADY_DOWNLOADED"
            else:
                final = raw_path(storage, model_id, versions[model_id], shard)
                previous = {key: value for key, value in state.get(model_id).items() if key != "model_id"}
                record = partial(
                    state.update,
                    model_id,
                    state="DOWNLOADED_UNPARSED",
                    resolution_mode=f"{IMPORTED}{version}",
                    completed_at=utc_now(),
                    error_type=None,
                    error_message=None,
                )
                try:
                    store_local_cif(Path(path), final, minimum, record)
                except ValueError as exc:
                    result = f"CONTENT_INVALID:{exc}"
                except (OSError, EOFError, zlib.error) as exc:
                    # Also when the file could not take its place after the record: not imported.
                    state.update(model_id, **previous)
                    result = f"UNREADABLE:{type(exc).__name__}"
                else:
                    result = "IMPORTED"
            if result == "IMPORTED":
                imported[version] += 1
            else:
                skipped[result] += 1
            report.write(f"{started}\t{path}\t{model_id or ''}\t{version or ''}\t{result}\n")
        lengths = dict(zip(models.model_id.astype(str), models.model_length.astype(int), strict=True))
        pae_imported = 0
        for model_id, path in sorted(pae_files.items()):
            result = import_v4_pae(root, state.get(model_id), path, lengths[model_id])
            pae_imported += result == "PAE_IMPORTED"
            if result != "PAE_IMPORTED":
                skipped[result] += 1
            report.write(f"{started}\t{path}\t{model_id}\t4\t{result}\n")
        counts = state.counts()
    return {
        "source": str(source),
        "cif_files": len(found),
        "imported_by_version": dict(sorted(imported.items())),
        "v4_pae_imported": pae_imported,
        "skipped_by_reason": dict(sorted(skipped.items())),
        "report": IMPORT_REPORT,
        "download_state_counts": counts,
    }
