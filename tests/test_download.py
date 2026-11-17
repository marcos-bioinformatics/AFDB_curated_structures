"""The downloader shared by steps 4 and 6, on a mock AlphaFold DB in virtual time: the rate limit
and HTTP 429 cooldowns, retries, failure classes and the content check."""

from __future__ import annotations

import asyncio
import random
from datetime import UTC, datetime, timedelta
from email.utils import format_datetime
from functools import partial
from pathlib import Path

import httpx

from afdb import download
from afdb.download import RATE_LIMIT, AsyncRateLimiter, fetch, file_url, finish_cif, retry_delay
from conftest import cif_bytes

CIF = cif_bytes("K5DDD0")
NAMES = [f"AF-P{index}-F1-model_v6.cif" for index in range(3)]


def _fetch(afdb, tmp_path: Path, names: list[str], throttle: AsyncRateLimiter, wait_for_cooldown=False):
    """fetch each name on one client; with wait_for_cooldown, every name after the first starts
    only once the throttle holds a cooldown."""

    async def run():
        async with download.client() as client:

            async def one(index: int, name: str):
                while wait_for_cooldown and index and not throttle.pause_until:
                    await asyncio.sleep(0)
                return await fetch(client, file_url(name), tmp_path / name, finish_cif, throttle)

            return await asyncio.gather(*(one(index, name) for index, name in enumerate(names)))

    return asyncio.run(run())


def test_a_429_waits_for_the_whole_retry_after_then_succeeds(afdb, tmp_path: Path) -> None:
    an_hour = format_datetime(datetime.now(UTC) + timedelta(hours=1), usegmt=True)
    for retry_after, cooldown in (("30", 30.0), ("3600", 3600.0), (an_hour, 3600.0)):
        afdb.files[NAMES[0]], afdb.requests[:] = CIF, []
        afdb.script[NAMES[0]] = [(429, {"Retry-After": retry_after})]
        throttle = AsyncRateLimiter()
        [result] = _fetch(afdb, tmp_path, NAMES[:1], throttle)
        assert result["ok"] and result["bytes"] == len(CIF)
        waited = afdb.requests[1][0] - afdb.requests[0][0]
        assert cooldown - 5 < waited <= cooldown and throttle.http_429 == 1  # an HTTP date: to the second
        assert (tmp_path / NAMES[0]).read_bytes() == CIF


def test_one_429_pauses_every_worker(afdb, tmp_path: Path) -> None:
    afdb.files.update(dict.fromkeys(NAMES, CIF))
    afdb.script[NAMES[0]] = [(429, {"Retry-After": "30"})]
    results = _fetch(afdb, tmp_path, NAMES, AsyncRateLimiter(0), wait_for_cooldown=True)
    assert all(result["ok"] for result in results)
    # No request starts before the cooldown of the first one ends.
    assert afdb.requests[0] == (0.0, NAMES[0])
    assert sorted(afdb.requests[1:]) == [(30.0, name) for name in NAMES]


def test_a_429_storm_spends_its_budget_and_is_transient(afdb, tmp_path: Path) -> None:
    afdb.script[NAMES[0]] = [429] * 50
    [result] = _fetch(afdb, tmp_path, NAMES[:1], AsyncRateLimiter())
    assert result == {"ok": False, "reason": "HTTP_429", "definitive": False}
    assert len(afdb.requests) == RATE_LIMIT["max_429_retries"] + 1
    assert not (tmp_path / NAMES[0]).exists()


def test_404_is_definitive_and_not_retried(afdb, tmp_path: Path) -> None:
    [result] = _fetch(afdb, tmp_path, NAMES[:1], AsyncRateLimiter())
    assert result == {"ok": False, "reason": "HTTP_404", "definitive": True}
    assert len(afdb.requests) == 1


def test_5xx_and_transport_errors_are_retried_with_backoff(afdb, tmp_path: Path) -> None:
    class CutBody(httpx.AsyncByteStream):
        async def __aiter__(self):
            yield CIF[:100]
            raise httpx.RemoteProtocolError("peer closed connection")

    afdb.files[NAMES[0]] = CIF
    afdb.script[NAMES[0]] = [
        503,
        lambda: httpx.Response(200, stream=CutBody()),
        httpx.ConnectError("refused"),
    ]
    [result] = _fetch(afdb, tmp_path, NAMES[:1], AsyncRateLimiter())
    assert result["ok"] and len(afdb.requests) == 4
    assert not (tmp_path / f"{NAMES[0]}.part").exists()
    afdb.script[NAMES[1]] = [httpx.ConnectError("refused")] * 10
    [result] = _fetch(afdb, tmp_path, NAMES[1:2], AsyncRateLimiter())
    assert result == {"ok": False, "reason": "TRANSPORT_ERROR:ConnectError", "definitive": False}


def test_the_retry_after_of_a_5xx_is_honoured_in_full() -> None:
    rng = random.Random(0)
    assert retry_delay(httpx.Response(503, headers={"Retry-After": "9999"}), 1, rng) == 9999
    assert retry_delay(httpx.Response(503, headers={"Retry-After": "7"}), 1, rng) == 7
    assert 0.5 <= retry_delay(None, 1, rng) <= 1.5 and retry_delay(None, 10, rng) <= 48


def test_an_invalid_body_is_retried_once_and_never_stored(afdb, tmp_path: Path) -> None:
    html = b"<!doctype html><html>busy</html>" + b" " * 600
    afdb.script[NAMES[0]] = [lambda: httpx.Response(200, content=html)] * 2
    [result] = _fetch(afdb, tmp_path, NAMES[:1], AsyncRateLimiter())
    assert result == {"ok": False, "reason": "CONTENT_INVALID:HTML_CONTENT", "definitive": False}
    assert len(afdb.requests) == 2 and not (tmp_path / NAMES[0]).exists()


def test_redirects_are_followed_once_within_alphafold_db(afdb, tmp_path: Path) -> None:
    moved = "AF-P0-F1-model_v6-moved.cif"
    afdb.files[moved] = CIF
    afdb.script[NAMES[0]] = [lambda: httpx.Response(301, headers={"location": f"/files/{moved}"})]
    afdb.script[NAMES[1]] = [lambda: httpx.Response(302, headers={"location": "https://evil.example/x.cif"})]
    afdb.script[NAMES[2]] = [lambda: httpx.Response(302)] * 2  # no Location: a transient failure
    first, second, third = _fetch(afdb, tmp_path, NAMES, AsyncRateLimiter(0.5))
    assert first["ok"] and second["reason"].startswith("UNSAFE_REDIRECT")
    assert third == {"ok": False, "reason": "HTTP_302", "definitive": False}
    assert [name for _, name in afdb.requests].count(moved) == 1


def test_download_runs_the_items_in_order_and_records_each(afdb, tmp_path: Path) -> None:
    afdb.files.update(dict.fromkeys(NAMES[:2], CIF))
    recorded = []
    items = [(name, file_url(name), tmp_path / name, finish_cif) for name in NAMES]
    counts = download.download(items, lambda key, result: recorded.append((key, result["ok"])), "test")
    assert [name for _, name in afdb.requests] == NAMES
    assert sorted(recorded) == [(NAMES[0], True), (NAMES[1], True), (NAMES[2], False)]
    assert (counts["downloaded"], counts["failed"], counts["http_429"]) == (2, 1, 0)
    # The requests start at least min_interval_seconds apart.
    times = [at for at, _ in afdb.requests]
    assert all(
        later - earlier >= RATE_LIMIT["min_interval_seconds"]
        for earlier, later in zip(times, times[1:], strict=False)
    )


def test_a_file_of_another_version_is_a_definitive_failure(afdb, tmp_path: Path) -> None:
    afdb.files[NAMES[0]] = cif_bytes("K5DDD0", 4)

    async def run():
        async with download.client() as client:
            finish = partial(finish_cif, version="6")
            return await fetch(client, file_url(NAMES[0]), tmp_path / NAMES[0], finish, AsyncRateLimiter())

    assert asyncio.run(run()) == {
        "ok": False,
        "reason": "CONTENT_INVALID:VERSION_MISMATCH:4!=6",
        "definitive": True,
    }
    assert len(afdb.requests) == 1 and not (tmp_path / NAMES[0]).exists()


def test_the_round_stops_when_models_in_a_row_spend_their_429_budget(afdb, clock, tmp_path: Path) -> None:
    names = [f"AF-Q{index}-F1-model_v6.cif" for index in range(6)]
    afdb.files.update(dict.fromkeys(names, CIF))
    for name in names[:4]:
        afdb.script[name] = [429] * 100
    recorded = {}
    items = [(name, file_url(name), tmp_path / name, finish_cif) for name in names]
    counts = download.download(items, recorded.__setitem__, "test")
    in_flight = download.CONNECTIONS - 1  # a model already requested finishes
    assert (
        counts["stopped"] and download.STOP_AFTER_429 <= len(recorded) <= download.STOP_AFTER_429 + in_flight
    )
    assert all(result["reason"] == "HTTP_429" for result in recorded.values())
    assert not {name for _, name in afdb.requests} & set(names[4:])  # left for a later run
    assert clock.now > 0  # virtual time: hours of HTTP 429 cooldowns in no time
