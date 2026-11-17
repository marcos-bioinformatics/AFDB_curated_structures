"""Downloads from the AlphaFold DB file server, shared by the CIF files (step 4) and the PAE files
(step 6). Version-pinned file URLs only, CONNECTIONS connections and one rate limiter for the
run: request starts are paced, an HTTP 429 pauses every worker (for the server's Retry-After in
full, or an exponential backoff with jitter capped at 300 s), each model has its own HTTP 429
budget and the round stops when STOP_AFTER_429 models in a row spend theirs. Other errors
(timeouts, transport errors, 408, 425, 5xx) are retried with backoff. A body takes its place only
once its content check passes (finish), so an interrupted run leaves no bad file.
"""

from __future__ import annotations

import asyncio
import hashlib
import random
import re
import shlex
import sys
import time
from collections.abc import Callable
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Any
from urllib.parse import quote, urljoin, urlparse

import httpx

from . import USER_AGENT
from .common import durable_replace

FILES = "https://alphafold.ebi.ac.uk/files/"
CONNECTIONS = 2
# AlphaFold DB answers HTTP 429 even at two connections: these limits must not be loosened.
RATE_LIMIT = {
    "min_interval_seconds": 0.5,
    "backoff_base_seconds": 5,
    "max_cooldown_seconds": 300,
    "max_429_retries": 20,
}
RETRY = {"max_attempts": 5, "backoff_base_seconds": 1, "backoff_max_seconds": 32}
BACKOFF_RESET_SUCCESSES = 10
RETRYABLE_STATUS = frozenset({408, 425, 429, 500, 502, 503, 504})
TIMEOUT = httpx.Timeout(600, connect=15, read=300)
# Models in a row whose HTTP 429 budget runs out before the round stops (AlphaFold DB keeps refusing).
STOP_AFTER_429 = 3
# AlphaFold DB says the file does not exist: a definitive failure. Any other is transient.
DEFINITIVE_HTTP = ("HTTP_404", "HTTP_410")


class Invalid(ValueError):
    """A body that fails its content check; another request may give a good one."""


class Definitive(Invalid):
    """A body that fails its content check for good (a PAE matrix of another size, say)."""


def file_url(name: str) -> str:
    return validate_url(FILES + quote(name, safe="-_."))


def validate_url(url: str) -> str:
    parsed = urlparse(url)
    if (parsed.scheme, parsed.hostname) != ("https", "alphafold.ebi.ac.uk") or not (
        parsed.path.startswith("/files/") and parsed.path.endswith((".cif", ".json"))
    ):
        raise ValueError(f"not an AlphaFold DB file URL: {url}")
    return url


def cif_version(data: bytes) -> str | None:
    """The AlphaFold DB version a CIF file says it is: the last major_revision of its
    _pdbx_audit_revision_history (v4 files end at 4, v6 files at 6), a loop or a single row; None
    without one."""
    if single := re.search(
        rb"^_pdbx_audit_revision_history\.major_revision[ \t]+(\d+)[ \t]*\r?$", data, re.M
    ):
        return single[1].decode()
    loop = re.search(rb"((?:_pdbx_audit_revision_history\.\w+[ \t]*\r?\n)+)(.*?)\n#", data, re.S)
    try:
        column = [tag.split(b".")[1] for tag in loop[1].split()].index(b"major_revision")
        return str(max(int(shlex.split(row.decode())[column]) for row in loop[2].splitlines() if row.strip()))
    except (TypeError, ValueError, IndexError):
        return None


def check_cif(path: Path, content_type: str | None = None, version: str | None = None) -> None:
    """A light check of an mmCIF file, never a structural parse: Invalid with its reason. With a
    version, the file must say it is of that version (Definitive otherwise)."""
    data = path.read_bytes()
    prefix = data[:8192]
    lower = prefix.lower()
    if len(data) < 500:
        raise Invalid("CONTENT_TOO_SMALL")
    if "html" in (content_type or "").lower() or b"<html" in lower or b"<!doctype html" in lower:
        raise Invalid("HTML_CONTENT")
    if b"<?xml" in lower or b"<error" in lower:
        raise Invalid("XML_ERROR_CONTENT")
    lines = (line.strip() for line in prefix.splitlines())
    if not next((line for line in lines if line and not line.startswith(b"#")), b"").startswith(b"data_"):
        raise Invalid("MMCIF_DATA_BLOCK_MISSING")
    if b"_atom_site." not in data:
        raise Invalid("ATOM_SITE_TOKEN_MISSING")
    if version is not None and (found := cif_version(data)) != version:
        raise Definitive(f"VERSION_MISMATCH:{found}!={version}")


def finish_cif(
    part: Path, final: Path, content_type: str | None, version: str | None = None
) -> dict[str, Any]:
    check_cif(part, content_type, version)
    durable_replace(part, final)
    return {}


def retry_after(response: httpx.Response | None) -> float | None:
    """The server's Retry-After in seconds, a number or an HTTP date; None without one."""
    value = "" if response is None else response.headers.get("Retry-After", "").strip()
    if value.isdigit():
        return float(value)
    try:
        return max(0.0, (parsedate_to_datetime(value) - datetime.now(UTC)).total_seconds())
    except (TypeError, ValueError):
        return None


class AsyncRateLimiter:
    """Minimum interval between request starts; after an HTTP 429, a cooldown that holds every
    worker sharing the limiter until pause_until. Its clock and sleep (virtual time in the tests)
    also time the retry backoffs of its users."""

    clock = staticmethod(time.monotonic)
    sleep = staticmethod(asyncio.sleep)

    def __init__(self, interval: float = RATE_LIMIT["min_interval_seconds"]):
        self.interval = float(interval)
        self.rng = random.Random(0)  # backoff jitter, the same in every run
        self.next_time = self.pause_until = self.cooldown_seconds = 0.0
        self.level = self.streak = self.http_429 = 0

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
        now, cap = self.clock(), float(RATE_LIMIT["max_cooldown_seconds"])
        self.streak, self.http_429 = 0, self.http_429 + 1
        delay = retry_after(response)  # the server's wait, in full
        if delay is None and now < self.pause_until:
            return  # sent before the running cooldown began: no further escalation
        if delay is None:
            base = float(RATE_LIMIT["backoff_base_seconds"])
            delay = min(cap, base * 2 ** min(self.level, 20) * (0.5 + self.rng.random()))
            self.level += 1
        if now + delay > self.pause_until:
            self.cooldown_seconds += now + delay - max(now, self.pause_until)
            self.pause_until = now + delay


def retry_delay(response: httpx.Response | None, attempt: int, rng: random.Random) -> float:
    """The wait before retrying an error: the server's Retry-After, in full, otherwise exponential
    backoff with jitter."""
    if (delay := retry_after(response)) is not None:
        return delay
    backoff = RETRY["backoff_base_seconds"] * 2 ** (attempt - 1)
    return min(float(RETRY["backoff_max_seconds"]), float(backoff)) * (0.5 + rng.random())


class UnsafeRedirect(Exception):
    pass


async def _consume(response: httpx.Response, part: Path) -> tuple[str, int] | None:
    """Write a 200 body to part (sha256 and size); read and drop any other."""
    if response.status_code != 200:
        await response.aread()
        return None
    digest = hashlib.sha256()
    with part.open("wb") as handle:
        async for chunk in response.aiter_bytes():
            handle.write(chunk)
            digest.update(chunk)
    return digest.hexdigest(), part.stat().st_size


Finish = Callable[[Path, Path, "str | None"], dict[str, Any]]


async def fetch(
    client: httpx.AsyncClient, url: str, final: Path, finish: Finish, throttle: AsyncRateLimiter
) -> dict[str, Any]:
    """GET url into final: {"ok": True, "sha256", "bytes", **finish(...)} or {"ok": False,
    "reason", "definitive"}. finish checks the body written to the part file and puts it at final.
    A redirect is followed once, to an allowed URL, through the same rate limiter."""
    validate_url(url)
    final.parent.mkdir(parents=True, exist_ok=True)
    part = final.with_name(final.name + ".part")
    rng = random.Random(int(hashlib.sha256(url.encode()).hexdigest()[:8], 16))
    attempt = http_429 = 0

    def failure(reason: str, definitive: bool = False) -> dict[str, Any]:
        part.unlink(missing_ok=True)
        return {"ok": False, "reason": reason, "definitive": definitive or reason in DEFINITIVE_HTTP}

    while True:
        attempt += 1
        tries = attempt - http_429
        part.unlink(missing_ok=True)
        await throttle.wait()
        try:
            redirected = None
            async with client.stream("GET", url, follow_redirects=False) as response:
                if response.is_redirect:
                    redirected = urljoin(url, response.headers.get("location", ""))
                    try:
                        validate_url(redirected)
                    except ValueError as exc:
                        raise UnsafeRedirect(f"{response.status_code} to {redirected}") from exc
                else:
                    body = await _consume(response, part)
            if redirected is not None:
                await throttle.wait()
                async with client.stream("GET", redirected, follow_redirects=False) as response:
                    body = await _consume(response, part)
            status = response.status_code
            throttle.observe(response)
            if status in RETRYABLE_STATUS:
                http_429 += status == 429
                if status == 429 and http_429 <= RATE_LIMIT["max_429_retries"]:
                    continue
                if status != 429 and tries < RETRY["max_attempts"]:
                    await throttle.sleep(retry_delay(response, tries, rng))
                    continue
            if status != 200 or body is None:
                return failure(f"HTTP_{status}")
            fields = await asyncio.to_thread(finish, part, final, response.headers.get("content-type"))
            return {"ok": True, "sha256": body[0], "bytes": body[1], **fields}
        except UnsafeRedirect as exc:  # the server would send it again: not retried
            return failure(f"UNSAFE_REDIRECT:{exc}")
        except (httpx.TransportError, httpx.DecodingError) as exc:
            if tries < RETRY["max_attempts"]:
                await throttle.sleep(retry_delay(None, tries, rng))
                continue
            return failure(f"TRANSPORT_ERROR:{type(exc).__name__}")
        except Invalid as exc:
            if not isinstance(exc, Definitive) and tries < 2:
                await throttle.sleep(retry_delay(None, tries, rng))
                continue
            return failure(f"CONTENT_INVALID:{exc}", isinstance(exc, Definitive))


def client() -> httpx.AsyncClient:
    limits = httpx.Limits(max_connections=CONNECTIONS, max_keepalive_connections=CONNECTIONS)
    return httpx.AsyncClient(timeout=TIMEOUT, limits=limits, headers={"User-Agent": USER_AGENT})


def download(
    items: list[tuple[str, str, Path, Finish]],
    record: Callable[[str, dict[str, Any]], None],
    label: str,
) -> dict[str, Any]:
    """Fetch items (key, url, final, finish) in their order with CONNECTIONS workers;
    record(key, result) after each one. When STOP_AFTER_429 models in a row spend their HTTP 429
    budget, the round stops ("stopped"): the other items are left for a later run. Returns the
    counts of the run, HTTP 429s and cooldown included."""
    throttle, started = AsyncRateLimiter(), time.monotonic()
    counts = {"downloaded": 0, "failed": 0, "stopped": False}
    streak = [0]

    async def run() -> None:
        queue = iter(items)
        async with client() as session:

            async def worker() -> None:
                for key, url, final, finish in queue:
                    if counts["stopped"]:
                        return
                    result = await fetch(session, url, final, finish, throttle)
                    record(key, result)
                    counts["downloaded" if result["ok"] else "failed"] += 1
                    streak[0] = streak[0] + 1 if result.get("reason") == "HTTP_429" else 0
                    counts["stopped"] = counts["stopped"] or streak[0] >= STOP_AFTER_429
                    if (done := counts["downloaded"] + counts["failed"]) % 100 == 0 or done == len(items):
                        line = f"{done}/{len(items)}, {counts['failed']} failed, {throttle.http_429} HTTP 429"
                        print(f"{label}: {line}", file=sys.stderr, flush=True)

            await asyncio.gather(*(worker() for _ in range(CONNECTIONS)))

    asyncio.run(run())
    return {
        **counts,
        "http_429": throttle.http_429,
        "cooldown_seconds": round(throttle.cooldown_seconds, 1),
        "seconds": round(time.monotonic() - started, 1),
    }
