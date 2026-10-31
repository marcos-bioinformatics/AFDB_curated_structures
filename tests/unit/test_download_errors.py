"""Transport errors, API fallback failures, redirects and the disk gate of the CIF downloader, on a
mock AlphaFold DB (httpx.MockTransport) and virtual time: one model's failure is that model's,
never the run's.
"""

from __future__ import annotations

import asyncio
import json
import random
from pathlib import Path

import httpx
import pytest
import yaml

from afdb import cli
from afdb.download import (
    RATE_LIMIT_DEFAULTS,
    ApiFallbackResolver,
    AsyncRateLimiter,
    direct_version_pinned_url,
    retry_delay,
    stream_cif,
)
from test_download_rate_limit import CFG, CIF, MODELS, FakeClock, _path, _report, _state, _workspace

CLIENT = httpx.AsyncClient  # before any test replaces it
PEER_CLOSED = "peer closed connection without sending complete message body"
API = "/api/prediction/P0"
ROW = {"model_id": "AF-P0-F1", "accession": "P0", "model_version": "6"}
RECORD = {
    "modelEntityId": "AF-P0-F1",
    "latestVersion": 6,
    "cifUrl": "https://alphafold.ebi.ac.uk/files/AF-P0-F1-model_v6.cif",
}


@pytest.fixture
def clock(monkeypatch) -> FakeClock:
    fake = FakeClock()
    monkeypatch.setattr(AsyncRateLimiter, "clock", staticmethod(fake.monotonic))
    monkeypatch.setattr(AsyncRateLimiter, "sleep", staticmethod(fake.sleep))
    return fake


class _CutBody(httpx.AsyncByteStream):
    """A 200 body that the server cuts after its first bytes, as EBI does under load."""

    async def __aiter__(self):
        yield CIF[:100]
        raise httpx.RemoteProtocolError(PEER_CLOSED)


def _cut() -> httpx.Response:
    return httpx.Response(200, stream=_CutBody(), headers={"content-type": "chemical/x-mmcif"})


def _mock(script: dict[str, list], log: list, clock: FakeClock) -> httpx.MockTransport:
    """Mock AFDB: a path answers its scripted items in turn (a callable makes the response, an
    exception is raised), then a valid CIF (an API path: 404)."""

    def handler(request: httpx.Request) -> httpx.Response:
        log.append((clock.now, request.url.path))
        if script.get(request.url.path):
            item = script[request.url.path].pop(0)
            if isinstance(item, Exception):
                raise item
            return item()
        if request.url.path.startswith("/api/"):
            return httpx.Response(404)
        return httpx.Response(200, content=CIF, headers={"content-type": "chemical/x-mmcif"})

    return httpx.MockTransport(handler)


def _stream(tmp_path: Path, script, log, clock, throttle=None) -> dict:
    async def run():
        async with CLIENT(transport=_mock(script, log, clock)) as client:
            return await stream_cif(
                client,
                direct_version_pinned_url(MODELS[0], 6),
                tmp_path / "model.cif",
                CFG,
                "direct",
                throttle,
            )

    return asyncio.run(run())


def test_a_body_cut_by_the_peer_and_other_transport_errors_are_retried(tmp_path: Path, clock) -> None:
    log = []
    script = {
        _path(MODELS[0]): [
            _cut,
            httpx.ConnectError("connection refused"),
            httpx.DecodingError("invalid gzip"),
        ]
    }
    result = _stream(tmp_path, script, log, clock)
    assert result["success"] and (result["attempts"], result["retryable_errors"]) == (4, 3)
    assert [item.get("error") for item in result["history"]] == [
        "RemoteProtocolError",
        "ConnectError",
        "DecodingError",
        None,
    ]
    assert (tmp_path / "model.cif").read_bytes() == CIF
    assert not (tmp_path / "model.cif.part").exists()


def test_transport_errors_past_max_attempts_fail_the_model(tmp_path: Path, clock) -> None:
    log = []
    script = {_path(MODELS[0]): [_cut] * 10}
    result = _stream(tmp_path, script, log, clock)
    assert (result["success"], result["failure_reason"], result["http_status"]) == (
        False,
        "DIRECT_RETRIES_EXHAUSTED",
        None,
    )
    assert result["attempts"] == len(log) == CFG["max_attempts"]
    assert not (tmp_path / "model.cif").exists() and not (tmp_path / "model.cif.part").exists()


def test_an_unsafe_redirect_fails_with_its_own_reason(tmp_path: Path, clock) -> None:
    log = []
    script = {
        _path(MODELS[0]): [lambda: httpx.Response(302, headers={"location": "https://evil.example/x.cif"})]
    }
    result = _stream(tmp_path, script, log, clock)
    # Not CONTENT_INVALID with HTTP 200: the redirect's status, and no second request anywhere.
    assert (result["failure_reason"], result["http_status"], result["attempts"]) == (
        "UNSAFE_REDIRECT:unsafe URL scheme or host",
        302,
        1,
    )
    assert [path for _, path in log] == [_path(MODELS[0])]


def test_the_redirected_request_waits_for_the_rate_limiter(tmp_path: Path, clock) -> None:
    log = []
    moved = "/files/AF-P0-F1-model_v6-moved.cif"
    script = {_path(MODELS[0]): [lambda: httpx.Response(301, headers={"location": moved})]}
    result = _stream(tmp_path, script, log, clock, AsyncRateLimiter(0.5))
    assert result["success"]
    assert log == [(0.0, _path(MODELS[0])), (0.5, moved)]


def test_retry_after_of_a_5xx_is_capped_like_a_429(tmp_path: Path, clock) -> None:
    rng = random.Random(0)
    response = httpx.Response(503, headers={"Retry-After": "9999"})
    assert retry_delay(response, 1, CFG, rng) == RATE_LIMIT_DEFAULTS["max_cooldown_seconds"]
    assert retry_delay(response, 1, CFG, rng, 60) == 60
    assert retry_delay(httpx.Response(503, headers={"Retry-After": "7"}), 1, CFG, rng) == 7
    log = []
    script = {_path(MODELS[0]): [lambda: httpx.Response(503, headers={"Retry-After": "9999"})]}
    throttle = AsyncRateLimiter(0, {**RATE_LIMIT_DEFAULTS, "max_cooldown_seconds": 120})
    result = _stream(tmp_path, script, log, clock, throttle)
    assert result["success"] and result["retry_after_seconds"] == 120
    assert [at for at, _ in log] == [0.0, 120.0]


def _resolve(tmp_path: Path, script, clock) -> tuple[dict, dict, list]:
    log = []

    async def run():
        async with CLIENT(transport=_mock(script, log, clock)) as client:
            resolver = ApiFallbackResolver(
                client,
                {"base_url": "https://alphafold.ebi.ac.uk/api/prediction", "requests_per_second": 1},
                tmp_path / "cache.ndjson.gz",
                AsyncRateLimiter(0),
            )
            return await resolver.resolve(ROW), resolver.cache

    result, cache = asyncio.run(run())
    return result, cache, log


def _json(body) -> callable:
    return lambda: httpx.Response(200, content=json.dumps(body).encode())


@pytest.mark.parametrize(
    ("script", "reason", "attempts", "cached"),
    [
        ([httpx.ConnectError("refused")] * 9, "API_TRANSPORT_ERROR:ConnectError", 5, False),
        ([httpx.ReadTimeout("slow")] * 9, "API_TRANSPORT_ERROR:ReadTimeout", 5, False),
        ([lambda: httpx.Response(200, content=b"<html>busy</html>")], "API_INVALID_RESPONSE", 1, False),
        ([_json({"error": "not a list"})], "API_INVALID_RESPONSE", 1, False),
        ([_json(["not a record"])], "API_INVALID_RESPONSE", 1, False),
        # Spent retries are not "not found" (M5).
        ([lambda: httpx.Response(503)] * 9, "API_HTTP_503", 5, False),
        ([lambda: httpx.Response(429)] * 30, "API_HTTP_429", 21, False),
        ([lambda: httpx.Response(403)], "API_HTTP_403", 1, True),
        ([lambda: httpx.Response(404)], "API_EXACT_MODEL_NOT_FOUND", 1, True),
        ([_json([{**RECORD, "cifUrl": "https://evil.example/files/x.cif"}])], "API_CIF_URL_UNSAFE", 1, True),
    ],
)
def test_api_lookup_failures_are_unresolved_results(
    tmp_path: Path, clock, script, reason, attempts, cached
) -> None:
    result, cache, log = _resolve(tmp_path, {API: list(script)}, clock)
    assert (result["resolved"], result["reason"], result["attempts"]) == (False, reason, attempts)
    assert len(log) == attempts
    # Only a definite answer is cached; the others are asked again by the next lookup.
    assert ("P0" in cache) is cached


def test_api_lookup_retries_a_transport_error(tmp_path: Path, clock) -> None:
    result, cache, _ = _resolve(
        tmp_path, {API: [httpx.RemoteProtocolError(PEER_CLOSED), _json([RECORD])]}, clock
    )
    assert (result["resolved"], result["url"], result["attempts"]) == (True, RECORD["cifUrl"], 2)
    assert cache["P0"]["records"] == [RECORD]


def _serve(monkeypatch, transport: httpx.MockTransport) -> None:
    class Client(CLIENT):
        def __init__(self, **kwargs):
            super().__init__(transport=transport, **kwargs)

    monkeypatch.setattr(httpx, "AsyncClient", Client)


def test_api_fallback_errors_fail_the_model_not_the_run(tmp_path: Path, monkeypatch, clock) -> None:
    log = []
    config = _workspace(tmp_path, monkeypatch, {}, log, clock)
    script = {
        _path(MODELS[0]): [lambda: httpx.Response(404)],
        "/api/prediction/P0": [httpx.ConnectError("refused")] * 9,
    }
    _serve(monkeypatch, _mock(script, log, clock))
    # 1 of 2 models downloaded: FAIL_SYSTEMIC (exit 5), but with its report and both states.
    assert cli.main(["step3", "download-cif", "--config", str(config)]) == 5
    failed = _state(config, MODELS[0])
    assert (failed["state"], failed["error_type"]) == (
        "PERMANENT_FAILURE",
        "API_TRANSPORT_ERROR:ConnectError",
    )
    assert failed["api_attempts"] == "5"
    assert _state(config, MODELS[1])["state"] == "DOWNLOADED_UNPARSED"
    report = _report(config)
    assert (report["downloaded_unparsed"], report["permanent_failures"]) == (1, 1)


def _edit(config: Path, change) -> None:
    document = yaml.safe_load(config.read_text())
    change(document)
    config.write_text(yaml.safe_dump(document, sort_keys=False))


def test_a_downloaded_batch_runs_again_without_the_disk_of_its_files(
    tmp_path: Path, monkeypatch, clock
) -> None:
    log = []
    config = _workspace(tmp_path, monkeypatch, {}, log, clock)
    argv = ["step3", "download-cif", "--config", str(config)]
    assert cli.main(argv) == 0
    # The whole batch would now need far more disk than there is; nothing is left to download.
    _edit(config, lambda d: d["resources"].update(disk_bytes_per_model=10**15))
    sent = len(log)
    assert cli.main(argv) == 0 and cli.main([*argv, "--retry-failed"]) == 0 and len(log) == sent
    gate = json.loads((config.parents[1] / "reports/step3b_input_gate.json").read_text())
    assert (gate["status"], gate["pending_models"], gate["disk_requirement"]["model_count"]) == ("PASS", 0, 0)
    preflight = json.loads((config.parents[1] / "reports/step3_download_preflight.json").read_text())
    assert preflight["disk_gate"] == "PASS"


def test_insufficient_disk_blocks_the_run_and_says_so(tmp_path: Path, monkeypatch, clock, capsys) -> None:
    log = []
    config = _workspace(tmp_path, monkeypatch, {}, log, clock)
    _edit(config, lambda d: d["resources"].update(disk_bytes_per_model=10**15))
    capsys.readouterr()
    assert cli.main(["step3", "download-cif", "--config", str(config)]) == 3
    err = capsys.readouterr().err
    assert "download input gate failed (reports/step3b_input_gate.json): insufficient disk: " in err
    assert "2 pending models x 1,000,000,000,000,000 bytes x 2" in err
    assert log == []
    # In a batch run, the download stage fails with that message and exit code 3.
    assert cli.main(["batch", "run", "--batch-root", str(config.parents[1])]) == 3
    out = capsys.readouterr().out
    assert (
        "download  FAIL  PreflightBlocked: download input gate failed" in out and "insufficient disk" in out
    )


def test_storage_shard_characters_must_be_two(tmp_path: Path, monkeypatch, clock, capsys) -> None:
    log = []
    config = _workspace(tmp_path, monkeypatch, {}, log, clock)
    _edit(config, lambda d: d["storage"].update(shard_characters=3))
    capsys.readouterr()
    assert cli.main(["step3", "download-cif", "--config", str(config)]) == 2
    assert "storage.shard_characters must be 2" in capsys.readouterr().err
    assert log == [] and not (config.parents[1] / "data/parquet/step3_download_manifest.parquet").exists()


def test_keys_without_effect_load_with_one_warning(tmp_path: Path, monkeypatch, clock, capsys) -> None:
    log = []
    config = _workspace(tmp_path, monkeypatch, {}, log, clock)

    def legacy(document: dict) -> None:
        # Keys that the download writer of earlier versions wrote and the downloader never read.
        document["scope"] = "all"
        document["direct_download"]["follow_redirects"] = True
        document["storage"]["fsync_final_file"] = True

    _edit(config, legacy)
    capsys.readouterr()
    assert cli.main(["step3", "download-cif", "--config", str(config)]) == 0
    warnings = [line for line in capsys.readouterr().err.splitlines() if line.startswith("warning:")]
    # _workspace also sets the obsolete top-level minimum_free_disk_gb.
    assert warnings == [
        f"warning: {config.resolve()}: keys without effect, ignored: scope, minimum_free_disk_gb, "
        "direct_download.follow_redirects, storage.fsync_final_file"
    ]
