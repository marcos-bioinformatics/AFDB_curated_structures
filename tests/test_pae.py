"""Step 6: the PAE of a dataset's models follows the version of their coordinates; validation,
metrics, import, download, transient failures and resume."""

from __future__ import annotations

import gzip
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import pytest

from afdb import cli, download, pae
from afdb.common import Blocked, sha256_file
from afdb.download import Definitive, Invalid
from afdb.finalize import finalize
from conftest import REAL, pae_document
from test_finalize import complete


def pae_name(accession: str, version: int = 6) -> str:
    return f"AF-{accession}-F1-predicted_aligned_error_v{version}.json"


@pytest.fixture
def dataset(universe: Path, afdb, tmp_path: Path) -> Path:
    """The dataset of the three real models, K5DDD0 with v4 coordinates."""
    roots = complete(universe, afdb, tmp_path / "work", v4=("K5DDD0",))
    finalize(roots, universe, tmp_path / "ds")
    afdb.requests.clear()
    return tmp_path / "ds"


DOCUMENT = '{{"predicted_aligned_error": {}, "max_predicted_aligned_error": 31}}'


@pytest.mark.parametrize(
    ("document", "error"),
    [
        ("", Invalid("EMPTY_RESPONSE")),
        ("{", Invalid("INVALID_JSON")),
        ("[{}, {}]", Definitive("OFFICIAL_LIST_MUST_CONTAIN_ONE_OBJECT")),
        ('{"predicted_aligned_error": [[0, 1], [1, 0]]}', Definitive("MAX_PAE_MISSING")),
        (DOCUMENT.format("[[0, 1], [1]]"), Definitive("PAE_MATRIX_NOT_SQUARE")),
        (DOCUMENT.format("[[0, -1], [1, 0]]"), Definitive("PAE_VALUE_NEGATIVE")),
        (DOCUMENT.format("[[0, 40], [1, 0]]"), Definitive("PAE_VALUE_EXCEEDS_MAX")),
        (DOCUMENT.format("[[0, 1], [1, 0]]"), Definitive("PAE_LENGTH_NOT_EXACT:2!=3")),
        (f"[{DOCUMENT.format('[[0, 1, 2], [1, 0, 2], [3, 2, 0]]')}]", None),
    ],
)
def test_pae_documents_are_validated(document: str, error: Exception | None) -> None:
    if error is None:
        assert pae.load_matrix(document.encode(), 3).shape == (3, 3)
        return
    with pytest.raises(type(error)) as raised:
        pae.load_matrix(document.encode(), 3)
    assert type(raised.value) is type(error) and str(raised.value) == str(error)


def test_the_metrics_match_a_direct_computation() -> None:
    matrix = np.array(json.loads(pae_document(60, seed=3))[0]["predicted_aligned_error"], dtype=float)
    metrics = pae.pae_metrics(matrix)
    i, j = np.indices(matrix.shape)
    off, long_range = matrix[i != j], matrix[abs(i - j) >= 24]
    assert metrics["pae_n_res"] == 60
    assert metrics["pae_offdiag_mean"] == pytest.approx(off.mean(), rel=1e-12)
    assert metrics["pae_offdiag_median"] == np.median(off) and metrics["pae_offdiag_q90"] == np.quantile(
        off, 0.9
    )
    assert metrics["fraction_offdiag_pae_le_5"] == pytest.approx((off <= 5).mean())
    assert metrics["pae_sep_6_11_mean"] == pytest.approx(
        matrix[(abs(i - j) >= 6) & (abs(i - j) <= 11)].mean()
    )
    assert metrics["pae_long_range_fraction_le_10"] == pytest.approx((long_range <= 10).mean())
    short = pae.pae_metrics(np.zeros((20, 20)))
    assert short["pae_long_range_mean"] is None and short["pae_offdiag_mean"] == 0.0
    assert set(metrics) == {"pae_n_res", *pae.METRICS} and len(pae.METRICS) == 10


def test_the_pae_follows_the_version_of_the_coordinates(dataset: Path, afdb, tmp_path: Path) -> None:
    afdb.files.update({pae_name(a): pae_document(n, seed=index) for index, (a, n) in enumerate(REAL.items())})
    local = tmp_path / "local"
    local.mkdir()
    # The v6 PAE of K5DDD0, whose coordinates are v4, is never taken, local or downloaded.
    (local / f"{pae_name('K5DDD0')}.gz").write_bytes(gzip.compress(pae_document(45)))
    summary = pae.run(dataset, source=local, workers=1)
    assert summary["pae_status"] == {"NO_PAE_FOR_COORDINATES": 1, "OK": 2}
    assert summary["run"]["import"] == {"imported": 0, "skipped": {"OTHER_VERSION": 1}}
    assert sorted(name for _, name in afdb.requests) == sorted(pae_name(a) for a in REAL if a != "K5DDD0")
    # With the v4 PAE file imported, the model gets the PAE of its coordinates.
    (local / pae_name("K5DDD0", 4)).write_bytes(pae_document(45, seed=9))
    summary = pae.run(dataset, source=local, workers=1)
    assert summary["pae_status"] == {"OK": 3} and summary["run"]["download"] is None
    assert summary["pae_version"] == {"4": 1, "6": 2} and summary["provenance"]["afdb_version"] == "1.0.0"
    assert summary["files"]["pae.parquet"] == sha256_file(dataset / "pae.parquet")
    assert json.loads((dataset / "pae.json").read_text()) == summary
    table = {row["model_id"]: row for row in pq.read_table(dataset / "pae.parquet").to_pylist()}
    assert table["AF-K5DDD0-F1"]["pae_version"] == "4" and table["AF-A0A955ITB9-F1"]["pae_version"] == "6"
    stored = pae.pae_path(dataset, "AF-K5DDD0-F1", "4")
    assert gzip.decompress(stored.read_bytes()) == pae_document(45, seed=9)
    assert table["AF-K5DDD0-F1"]["pae_n_res"] == 45 and len(afdb.requests) == 2


def test_failures_definitive_and_transient(dataset: Path, afdb, capsys) -> None:
    afdb.files[pae_name("A0A955ITB9")] = pae_document(48)  # one residue short: definitive
    afdb.script[pae_name("A0A6S6UDU5")] = [503] * 5
    afdb.files[pae_name("K5DDD0", 4)] = b"{not json" + b" " * 600  # v4: never requested
    # A transient failure: no table, exit 3, retried by the next run.
    assert cli.main(["pae", "--dataset", str(dataset)]) == 3
    assert "may pass" in capsys.readouterr().err and not (dataset / "pae.parquet").exists()
    afdb.files[pae_name("A0A6S6UDU5")] = pae_document(41)
    summary = pae.run(dataset)
    assert summary["pae_status"] == {"DOWNLOAD_FAILED": 1, "NO_PAE_FOR_COORDINATES": 1, "OK": 1}
    table = {row["model_id"]: row for row in pq.read_table(dataset / "pae.parquet").to_pylist()}
    assert table["AF-A0A955ITB9-F1"]["pae_reason"] == "CONTENT_INVALID:PAE_LENGTH_NOT_EXACT:48!=49"
    # A run after a complete one downloads nothing again.
    requests = len(afdb.requests)
    assert pae.run(dataset)["run"]["download"] is None and len(afdb.requests) == requests


def test_an_invalid_pae_file_served_twice_is_definitive(dataset: Path, afdb) -> None:
    afdb.files.update({pae_name(a): pae_document(n) for a, n in REAL.items()})
    afdb.files[pae_name("A0A955ITB9")] = b"{not json" + b" " * 600
    assert pae.run(dataset)["pae_status"] == {"DOWNLOAD_FAILED": 1, "NO_PAE_FOR_COORDINATES": 1, "OK": 1}
    assert [name for _, name in afdb.requests].count(pae_name("A0A955ITB9")) == 2
    reasons = pq.read_table(dataset / "pae.parquet", columns=["pae_reason"]).column(0).to_pylist()
    assert "CONTENT_INVALID:INVALID_JSON" in reasons


def test_many_local_files_are_imported_by_worker_processes(
    dataset: Path, tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.setattr(pae, "PARALLEL_FROM", 1)
    local = tmp_path / "local"
    local.mkdir()
    for accession, length in REAL.items():
        name = pae_name(accession, 4 if accession == "K5DDD0" else 6)
        (local / f"{name}.gz").write_bytes(gzip.compress(pae_document(length)))
    summary = pae.run(dataset, source=local, workers=2)
    assert summary["run"]["import"] == {"imported": 3, "skipped": {}} and summary["pae_status"] == {"OK": 3}


def test_http_429_that_stops_the_download_leaves_no_table(dataset: Path, afdb, monkeypatch) -> None:
    monkeypatch.setattr(download, "STOP_AFTER_429", 1)
    afdb.script[pae_name("A0A6S6UDU5")] = [429] * 100
    afdb.script[pae_name("A0A955ITB9")] = [429] * 100
    with pytest.raises(Blocked, match="HTTP 429"):
        pae.run(dataset)
    assert not (dataset / "pae.parquet").exists()


def test_a_pae_state_of_another_version_is_refused(dataset: Path, afdb) -> None:
    afdb.files.update({pae_name(a): pae_document(n) for a, n in REAL.items()})
    pae.run(dataset)
    import sqlite3

    con = sqlite3.connect(dataset / pae.STATE)
    con.execute("UPDATE meta SET value = 'afdb.pae-state.v0'")
    con.commit()
    con.close()
    with pytest.raises(Blocked, match="another version of afdb"):
        pae.run(dataset)
