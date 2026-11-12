from __future__ import annotations

import asyncio
import json
import sqlite3
from datetime import datetime
from pathlib import Path

import httpx
import pandas as pd
import pytest
import yaml

from afdb import batch
from afdb.batch import prepare_batch
from afdb.config import load_yaml_strict
from afdb.download import (
    RATE_LIMIT_DEFAULTS,
    AsyncRateLimiter,
    direct_version_pinned_url,
    download_status,
    previous_runs,
    rate_limit_config,
    stream_cif,
)

CIF = b"data_test\n#\nloop_\n_atom_site.id\n" + b"ATOM 1 N N . ALA A 1 1 0.000 0.000 0.000\n" * 20
CFG = {"max_attempts": 5, "backoff_base_seconds": 1, "backoff_max_seconds": 32, "minimum_response_bytes": 500}
MODELS = ["AF-P0-F1", "AF-P1-F1"]


def _path(model_id: str) -> str:
    return f"/files/{model_id}-model_v6.cif"


class FakeClock:
    """Virtual time for AsyncRateLimiter: sleep() moves the clock instead of waiting."""

    def __init__(self) -> None:
        self.now = 0.0

    def monotonic(self) -> float:
        return self.now

    async def sleep(self, seconds: float) -> None:
        wake = self.now + seconds
        await asyncio.sleep(0)
        self.now = max(self.now, wake)


@pytest.fixture
def clock(monkeypatch) -> FakeClock:
    fake = FakeClock()
    monkeypatch.setattr(AsyncRateLimiter, "clock", staticmethod(fake.monotonic))
    monkeypatch.setattr(AsyncRateLimiter, "sleep", staticmethod(fake.sleep))
    return fake


def _afdb(script: dict[str, list], log: list, clock: FakeClock) -> httpx.MockTransport:
    """Mock AFDB: a path serves its scripted (status, headers) first, then a valid CIF."""

    def handler(request: httpx.Request) -> httpx.Response:
        log.append((clock.now, request.url.path))
        if script.get(request.url.path):
            status, headers = script[request.url.path].pop(0)
            return httpx.Response(status, headers=headers)
        return httpx.Response(200, content=CIF, headers={"content-type": "chemical/x-mmcif"})

    return httpx.MockTransport(handler)


def _fetch(tmp_path: Path, script, log, clock, throttle, model_ids, rate_limited_first=False):
    """stream_cif for each model on one client; with rate_limited_first, every model after the
    first starts only once the throttle holds a cooldown."""

    async def run():
        async with httpx.AsyncClient(transport=_afdb(script, log, clock)) as client:

            async def fetch(index, model_id):
                while rate_limited_first and index and not throttle.pause_until:
                    await asyncio.sleep(0)
                return await stream_cif(
                    client,
                    direct_version_pinned_url(model_id, 6),
                    tmp_path / f"{model_id}.cif",
                    CFG,
                    throttle,
                )

            return await asyncio.gather(*(fetch(i, m) for i, m in enumerate(model_ids)))

    return asyncio.run(run())


@pytest.mark.parametrize(("retry_after", "cooldown"), [("30", 30.0), ("9999", 300.0)])
def test_429_with_retry_after_waits_then_succeeds(tmp_path: Path, clock, retry_after, cooldown) -> None:
    log, throttle = [], AsyncRateLimiter(0.5)
    script = {_path(MODELS[0]): [(429, {"Retry-After": retry_after})]}
    [result] = _fetch(tmp_path, script, log, clock, throttle, MODELS[:1])
    assert result["success"] and (result["attempts"], result["http_429"]) == (2, 1)
    # Retry-After, capped at max_cooldown_seconds.
    assert [at for at, _ in log] == [0.0, cooldown]
    assert result["retry_after_seconds"] == throttle.cooldown_seconds == cooldown


def test_shared_cooldown_pauses_other_workers(tmp_path: Path, clock) -> None:
    log, throttle = [], AsyncRateLimiter(0)
    models = [*MODELS, "AF-P2-F1"]
    script = {_path(models[0]): [(429, {"Retry-After": "30"})]}
    results = _fetch(tmp_path, script, log, clock, throttle, models, rate_limited_first=True)
    assert all(result["success"] for result in results)
    assert [result["http_429"] for result in results] == [1, 0, 0]
    # Only the first worker got the 429; no worker starts a request before the cooldown ends.
    assert log[0] == (0.0, _path(models[0]))
    assert sorted(log[1:]) == [(30.0, _path(model_id)) for model_id in models]
    assert throttle.cooldown_seconds == 30


def _workspace(tmp_path: Path, monkeypatch, script, log, clock, **rate_limit) -> Path:
    """A prepared two-model batch whose download client talks to the mock AFDB."""
    universe = tmp_path / "universe.parquet"
    pd.DataFrame(
        {
            "global_rank": [1, 2],
            "model_id": MODELS,
            "accession": ["P0", "P1"],
            "model_version": ["6", "6"],
            "model_start": [1, 1],
            "model_end": [40, 40],
            "model_length": [40, 40],
        }
    ).to_parquet(universe, index=False)
    prepare_batch(universe, "b000", 1, 2, tmp_path / "work")
    config = tmp_path / "work/b000/config/step3_download.yaml"
    document = yaml.safe_load(config.read_text())
    document["resources"]["minimum_free_disk_gb"] = 0
    document["rate_limit"].update(rate_limit)
    config.write_text(yaml.safe_dump(document, sort_keys=False))
    transport = _afdb(script, log, clock)

    class Client(httpx.AsyncClient):
        def __init__(self, **kwargs):
            super().__init__(transport=transport, **kwargs)

    monkeypatch.setattr(httpx, "AsyncClient", Client)
    return config


def _state(config: Path, model_id: str) -> dict:
    connection = sqlite3.connect(config.parents[1] / "state/step3b/full_download_state.sqlite")
    connection.row_factory = sqlite3.Row
    try:
        return dict(connection.execute("SELECT * FROM downloads WHERE model_id=?", (model_id,)).fetchone())
    finally:
        connection.close()


def _report(config: Path) -> dict:
    return json.loads((config.parents[1] / "reports/step3b_full_download_result.json").read_text())


def _download(config: Path, *, retry_failed: bool = False) -> str:
    """The download stage of afdb batch run on the batch of config; it always resumes."""
    root = config.parents[1]
    manifest = json.loads((root / "batch_manifest.json").read_text())
    return batch._download(root, manifest, retry_failed=retry_failed)


def test_429_storm_spends_its_budget_and_becomes_a_permanent_failure(
    tmp_path: Path, monkeypatch, clock
) -> None:
    log, storm = [], _path(MODELS[0])
    config = _workspace(tmp_path, monkeypatch, {storm: [(429, {})] * 50}, log, clock, max_429_retries=6)
    # 1 of 2 models: FAIL_SYSTEMIC, but every other model is a permanent failure, so the batch
    # (continue_on_permanent_failure) goes on with it as an exclusion.
    assert _download(config) == "1 downloaded, 1 permanent failures"
    assert _report(config)["status"] == "FAIL_SYSTEMIC"
    row = _state(config, MODELS[0])
    assert (row["state"], row["error_message"]) == ("PERMANENT_FAILURE", "HTTP_429")
    # 1 + 6 retries, beyond max_attempts (5); the spent budget skips the API lookup.
    assert row["http_429"] == row["direct_attempts"] == "7"
    assert [path for _, path in log].count(storm) == 7
    assert not [path for _, path in log if path.startswith("/api/")]
    assert _state(config, MODELS[1])["state"] == "DOWNLOADED_UNPARSED"
    report = _report(config)
    assert report["batch_metrics"][0]["http_429"] == 7 and report["cooldown_seconds_total"] > 0


def test_retry_failed_resets_and_recovers_permanent_failures(tmp_path: Path, monkeypatch, clock) -> None:
    log, storm = [], _path(MODELS[0])
    script = {storm: [(429, {})] * 50}
    config = _workspace(tmp_path, monkeypatch, script, log, clock, max_429_retries=1)
    assert _download(config) == "1 downloaded, 1 permanent failures"
    assert _state(config, MODELS[0])["state"] == "PERMANENT_FAILURE"
    sent = len(log)
    # Run again, the download resumes and keeps the failure: nothing is requested.
    assert _download(config) == "1 downloaded, 1 permanent failures" and len(log) == sent
    script[storm].clear()
    assert _download(config, retry_failed=True) == (
        "2 downloaded, 0 permanent failures (1 of 1 retried recovered)"
    )
    assert [path for _, path in log[sent:]] == [storm]
    row, report = _state(config, MODELS[0]), _report(config)
    assert (row["state"], row["error_message"]) == ("DOWNLOADED_UNPARSED", None)
    assert (report["retried_failed"], report["recovered_failed"], report["permanent_failures"]) == (1, 1, 0)


@pytest.mark.parametrize(
    ("scope", "downloaded", "status"),
    [
        (2, 2, "COMPLETE"),
        (100, 99, "COMPLETE_WITH_ISOLATED_FAILURES"),
        (100, 98, "COMPLETE_WITH_ISOLATED_FAILURES"),
        (100, 97, "FAIL_SYSTEMIC"),
        (2, 1, "FAIL_SYSTEMIC"),
    ],
)
def test_download_status_names_failures_only_when_there_are_some(scope, downloaded, status) -> None:
    assert download_status(scope, downloaded) == status


def test_report_keeps_the_counts_of_every_run(tmp_path: Path, monkeypatch, clock) -> None:
    log = []
    script = {_path(MODELS[0]): [(429, {"Retry-After": "30"})]}
    config = _workspace(tmp_path, monkeypatch, script, log, clock)
    assert _download(config) == "2 downloaded, 0 permanent failures"
    first = _report(config)
    # Every model downloaded: COMPLETE, not COMPLETE_WITH_ISOLATED_FAILURES.
    assert (first["status"], first["permanent_failures"]) == ("COMPLETE", 0)
    assert first["runs"][0]["metrics"]["http_429"] == 1 and first["cooldown_seconds_total"] == 30
    # A resume downloads nothing; the 429 and the cooldown of the first run stay in the report.
    assert _download(config) == "2 downloaded, 0 permanent failures"
    report = _report(config)
    assert (report["status"], report["batch_metrics"][0]["http_429"], report["cooldown_seconds_total"]) == (
        "COMPLETE",
        0,
        0,
    )
    assert report["runs"][0] == first["runs"][0]
    resumed = report["runs"][1]
    assert (resumed["status"], resumed["retry_failed"], resumed["downloaded_unparsed"]) == (
        "COMPLETE",
        False,
        2,
    )
    assert (resumed["metrics"]["attempted"], resumed["metrics"]["resume_skipped"]) == (0, 2)
    assert report["all_runs"] == {
        **{key: report["all_runs"][key] for key in ("bytes_stored", "wall_seconds")},
        "runs": 2,
        "attempted": 2,
        "direct_successes": 2,
        "api_fallbacks": 0,
        "api_fallback_successes": 0,
        "http_429": 1,
        "cooldown_seconds": 30,
        "http_5xx": 0,
        "timeouts": 0,
        "retryable_errors": 1,
        "retries": 1,
    }
    assert report["all_runs"]["bytes_stored"] == 2 * len(CIF)
    for run in report["runs"]:
        for key in ("started_at_utc", "finished_at_utc"):
            assert datetime.fromisoformat(run[key]).tzinfo is not None


def test_a_missing_or_unreadable_report_starts_a_new_run_history(tmp_path: Path) -> None:
    path = tmp_path / "step3b_full_download_result.json"
    assert previous_runs(path) == []
    path.write_text("{not json")
    assert previous_runs(path) == []
    path.write_text(json.dumps({"status": "COMPLETE", "runs": [{"status": "COMPLETE"}]}))
    assert previous_runs(path) == [{"status": "COMPLETE"}]


def test_old_config_without_rate_limit_loads_with_the_defaults(tmp_path: Path, monkeypatch, clock) -> None:
    log = []
    config = _workspace(tmp_path, monkeypatch, {}, log, clock)
    document = yaml.safe_load(config.read_text())
    assert (document["fixed_concurrency"], document["rate_limit"]) == (2, RATE_LIMIT_DEFAULTS)
    del document["rate_limit"], document["fixed_concurrency"]
    config.write_text(yaml.safe_dump(document, sort_keys=False))
    assert rate_limit_config(load_yaml_strict(config, "step3_download")) == RATE_LIMIT_DEFAULTS
    assert _download(config) == "2 downloaded, 0 permanent failures"
    report = _report(config)
    assert (report["concurrency"], report["cooldown_seconds_total"], report["retried_failed"]) == (2, 0, 0)
    # The default min_interval_seconds spaces the two request starts.
    assert sorted(at for at, _ in log) == [0.0, 0.5]
