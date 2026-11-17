"""Shared fixtures. Everything is offline: AlphaFold DB is an httpx.MockTransport and time is
virtual. The CIF files of tests/data are unmodified AlphaFold DB v6 models (CC BY 4.0, NOTICE)."""

from __future__ import annotations

import asyncio
import gzip
import json
import re
import shutil
from pathlib import Path

import httpx
import numpy as np
import pytest

from afdb import download
from afdb.universe import MEMBERSHIP_FILE, SUMMARY_FILE, build_universe, select

DATA = Path(__file__).resolve().parent / "data"
# The models of tests/data: accession -> length (all start at residue 1).
REAL = {"A0A6S6UDU5": 41, "A0A955ITB9": 49, "K5DDD0": 45}


def cif_bytes(accession: str, version: int = 6) -> bytes:
    """A tests/data model; with another version, its revision history ends at that version, as
    the AlphaFold DB files of that version do."""
    text = gzip.decompress((DATA / f"AF-{accession}-F1-model_v6.cif.gz").read_bytes()).decode()
    if version != 6:
        row = f'"Structure model" {version} 0 {version} 2022-09-30'
        history = r"(_pdbx_audit_revision_history\.revision_date\s*\n).*?\n#"
        text = re.sub(history, rf"\g<1>{row}\n#", text, count=1, flags=re.S)
    return text.encode()


def write_release(root: Path, summary, membership, accessions) -> Path:
    """AFDB clusters v6 files 2 (plain) and 1 (gzip) and accession_ids.csv, from rows."""
    root.mkdir(parents=True)
    (root / SUMMARY_FILE).write_text("".join("\t".join(map(str, row)) + "\n" for row in summary))
    with gzip.open(root / f"{MEMBERSHIP_FILE}.gz", "wt") as handle:
        handle.write("".join("\t".join(map(str, row)) + "\n" for row in membership))
    (root / "accession_ids.csv").write_text("".join(",".join(map(str, row)) + "\n" for row in accessions))
    return root


def real_universe(base: Path, lengths: dict[str, int] | None = None) -> Path:
    """The universe of the three tests/data models, one cluster each (lengths overrides the
    length a model has in accession_ids.csv); returns the universe Parquet."""
    lengths = {**REAL, **(lengths or {})}
    release = write_release(
        base / "release",
        [(a, 0, 1, n, float(n), 95.0, 90.0, 2) for a, n in REAL.items()],
        [(a, a, 1, 9606) for a in REAL],
        [(a, 1, lengths[a], f"AF-{a}-F1", 6) for a in REAL],
    )
    select(release, base / "universe", downloaded_on="2026-11-15")
    build_universe(base / "universe", release / "accession_ids.csv", memory_limit="256MB", threads=1)
    return base / "universe/universe.parquet"


@pytest.fixture(scope="session")
def universe_dir(tmp_path_factory) -> Path:
    base = tmp_path_factory.mktemp("real")
    real_universe(base)
    return base / "universe"


@pytest.fixture
def universe(universe_dir: Path, tmp_path: Path) -> Path:
    """A private copy of the universe of the three real models."""
    shutil.copytree(universe_dir, tmp_path / "universe")
    return tmp_path / "universe/universe.parquet"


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
    monkeypatch.setattr(download.AsyncRateLimiter, "clock", staticmethod(fake.monotonic))
    monkeypatch.setattr(download.AsyncRateLimiter, "sleep", staticmethod(fake.sleep))
    return fake


class MockAFDB:
    """AlphaFold DB: /files/<name> serves files[name] (404 without it), after the scripted
    responses of script[name] (a status, a (status, headers) pair, a callable or an exception).
    requests logs (time, name)."""

    def __init__(self, clock: FakeClock):
        self.clock, self.files, self.script, self.requests = clock, {}, {}, []

    def handler(self, request: httpx.Request) -> httpx.Response:
        name = request.url.path.removeprefix("/files/")
        self.requests.append((self.clock.now, name))
        if self.script.get(name):
            item = self.script[name].pop(0)
            if isinstance(item, BaseException):
                raise item
            if callable(item):
                return item()
            status, headers = item if isinstance(item, tuple) else (item, {})
            return httpx.Response(status, headers=headers)
        if name in self.files:
            return httpx.Response(200, content=self.files[name])
        return httpx.Response(404)


@pytest.fixture
def afdb(monkeypatch, clock: FakeClock) -> MockAFDB:
    mock = MockAFDB(clock)
    monkeypatch.setattr(
        download, "client", lambda: httpx.AsyncClient(transport=httpx.MockTransport(mock.handler))
    )
    return mock


def pae_document(length: int, seed: int = 0, maximum: float = 31.75) -> bytes:
    """An AlphaFold DB PAE file: a list with one object, integer errors, 0 on the diagonal."""
    matrix = np.random.default_rng(seed).integers(0, 30, size=(length, length))
    np.fill_diagonal(matrix, 0)
    return json.dumps(
        [{"predicted_aligned_error": matrix.tolist(), "max_predicted_aligned_error": maximum}]
    ).encode()
