"""PAE step 4 (afdb.pae): eligibility, validation before storage, download and resume, metrics and
the output table.

The network is an httpx.MockTransport (OfflineAfdb); every test runs offline.
"""

from __future__ import annotations

import gzip
import hashlib
import json
from collections import Counter
from pathlib import Path

import httpx
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pytest

from afdb.config import IntegrityError, RuntimeFailure, sha256_file
from afdb.download import RATE_LIMIT_DEFAULTS
from afdb.pae import (
    DOWNLOAD_STATE,
    METADATA_CSV,
    METADATA_PARQUET,
    STORAGE,
    download,
    metrics,
    pae_path,
    pae_url,
)
from afdb.pae.eligibility import REASONS, evaluate
from afdb.universe import read_universe, universe_fingerprint, write_parquet_with_universe


def valid_row(model_id: str = "AF-P12345-F1", length: int = 10, **changes) -> dict:
    """A step-3 metadata row of an eligible model (with a column the eligibility does not read)."""
    row = {
        "model_id": model_id,
        "model_version": "4",
        "parse_status": "PARSED_OK",
        "monomer_candidate_strict": True,
        "model_length": length,
        "coordinate_sequence_length": length,
        "plddt_mean": 90.0,
    }
    row.update(changes)
    return row


def write_step3(path: Path, rows: list[dict]) -> None:
    frame = pd.DataFrame(rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    write_parquet_with_universe(frame, path, universe_fingerprint(frame.model_id))


def matrix(n: int, seed: int = 0) -> np.ndarray:
    values = np.round(np.random.default_rng(seed).uniform(0.0, 31.0, (n, n)) * 4) / 4
    np.fill_diagonal(values, 0.0)
    return values


def pae_document(values: np.ndarray | list, *, declared: float = 31.75, official: bool = True) -> bytes:
    rows = values.tolist() if isinstance(values, np.ndarray) else values
    document = {"predicted_aligned_error": rows, "max_predicted_aligned_error": declared}
    return json.dumps([document] if official else document).encode()


class OfflineAfdb:
    """AlphaFold DB through httpx.MockTransport: PAE documents by URL, each URL first answering
    the scripted statuses or bodies of `script`, then its file (404 without one)."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.files: dict[str, bytes] = {}
        self.script: dict[str, list[int | bytes]] = {}
        self.requests: list[str] = []
        original = httpx.AsyncClient.__init__

        def init(client, *args, **kwargs):
            kwargs["transport"] = httpx.MockTransport(self.handle)
            original(client, *args, **kwargs)

        monkeypatch.setattr(httpx.AsyncClient, "__init__", init)

    def handle(self, request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        self.requests.append(url)
        if self.script.get(url):
            answer = self.script[url].pop(0)
            return httpx.Response(answer) if isinstance(answer, int) else httpx.Response(200, content=answer)
        if url in self.files:
            return httpx.Response(200, content=self.files[url])
        return httpx.Response(404)

    def serve(self, row: dict, document: bytes) -> str:
        url = pae_url(row["model_id"], row["model_version"])
        self.files[url] = document
        return url


@pytest.fixture
def fast(monkeypatch: pytest.MonkeyPatch) -> None:
    """No request pacing, no backoff and no 429 cooldown."""
    monkeypatch.setattr(
        download,
        "RATE_LIMIT_DEFAULTS",
        {**RATE_LIMIT_DEFAULTS, "min_interval_seconds": 0, "backoff_base_seconds": 0},
    )
    monkeypatch.setattr(download, "BACKOFF", {"backoff_base_seconds": 0, "backoff_max_seconds": 0})


ROWS = [valid_row("AF-PA-F1", 30), valid_row("AF-PB-F1", 4), valid_row("AF-PC-F1", 5)]
UNIVERSE = universe_fingerprint([row["model_id"] for row in ROWS])


def eligibility_of(rows: list[dict]) -> pd.DataFrame:
    return evaluate(pd.DataFrame(rows))


def downloaded(root: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[dict, OfflineAfdb]:
    """AF-PA-F1 (30 residues) and AF-PB-F1 (4) validated; AF-PC-F1 a definitive failure (HTTP 404)."""
    afdb = OfflineAfdb(monkeypatch)
    for seed, row in enumerate(ROWS[:2]):
        afdb.serve(row, pae_document(matrix(row["model_length"], seed)))
    return download.download(root, eligibility_of(ROWS), UNIVERSE), afdb


# Eligibility.
def test_eligible_models_and_their_expected_length() -> None:
    rows = [
        valid_row("AF-P2-F1", parse_status="PARSED_WITH_WARNINGS"),
        valid_row("AF-P1-F1", 1200),
        valid_row("AF-P3-F1", model_version=6),
    ]
    eligibility = eligibility_of(rows)
    assert eligibility.model_id.tolist() == ["AF-P1-F1", "AF-P2-F1", "AF-P3-F1"]
    assert eligibility.exclusion_reason.isna().all()
    assert eligibility.expected_length.tolist() == [1200, 10, 10]
    assert eligibility.model_version.tolist() == ["4", "4", "6"]


@pytest.mark.parametrize(
    ("changes", "reason"),
    [
        (
            {
                "parse_status": "FILE_MISSING",
                "monomer_candidate_strict": None,
                "model_length": 10,
                "coordinate_sequence_length": None,
            },
            "NOT_PARSED",
        ),
        ({"parse_status": "PARSE_FAILED"}, "NOT_PARSED"),
        ({"monomer_candidate_strict": False}, "NOT_STRICT_MONOMER"),
        ({"monomer_candidate_strict": None}, "NOT_STRICT_MONOMER"),
        # The first rule that fails is the reason.
        ({"monomer_candidate_strict": False, "model_length": 11}, "NOT_STRICT_MONOMER"),
        ({"model_length": 11}, "MODEL_COORDINATE_LENGTH_MISMATCH"),
        ({"model_length": 1201, "coordinate_sequence_length": 1201}, "LENGTH_GT_MAXIMUM"),
    ],
)
def test_each_excluded_model_has_the_reason_of_its_first_failed_rule(changes: dict, reason: str) -> None:
    eligibility = eligibility_of([valid_row(**changes), valid_row("AF-Q99999-F1")]).set_index("model_id")
    assert eligibility.exclusion_reason.to_dict() == {"AF-P12345-F1": reason, "AF-Q99999-F1": None}
    assert reason in REASONS


def test_coordinates_of_another_version_need_the_pae_imported_with_them() -> None:
    rows = [
        valid_row(f"AF-P{index}-F1", model_version="6", coordinates_version=v)
        for index, v in enumerate("446")
    ]
    eligibility = evaluate(pd.DataFrame(rows), imported=["AF-P1-F1"]).set_index("model_id")
    assert eligibility.exclusion_reason.to_dict() == {
        "AF-P0-F1": "NO_PAE_FOR_COORDINATES",
        "AF-P1-F1": None,
        "AF-P2-F1": None,
    }
    assert eligibility.pae_version.to_dict() == {"AF-P0-F1": "4", "AF-P1-F1": "4", "AF-P2-F1": "6"}


@pytest.mark.parametrize("changes", [{"model_version": "v4"}, {"model_id": "AF-P1/../x"}])
def test_an_unsafe_model_id_or_version_is_refused(changes: dict) -> None:
    with pytest.raises(IntegrityError, match="invalid model_id or model_version"):
        eligibility_of([valid_row(**changes)])


# Validation before storage.
@pytest.mark.parametrize(
    ("content", "expected", "error"),
    [
        (pae_document([[0, 1], [2, 0]]), 2, None),
        (pae_document([[0, 1], [2, 0]], official=False), 2, None),
        (pae_document([[0, 1, 2], [1, 0], [2, 1, 0]]), 3, "PAE_MATRIX_NOT_SQUARE"),
        (pae_document([[0, 1, 2], [1, 0, 2]]), 2, "PAE_MATRIX_NOT_SQUARE"),
        (pae_document([]), 0, "PAE_MATRIX_NOT_SQUARE"),
        (pae_document([[0, -1], [2, 0]]), 2, "PAE_VALUE_NEGATIVE"),
        (pae_document([[0, "1"], [2, 0]]), 2, "PAE_VALUE_NOT_NUMERIC"),
        (pae_document([[0, None], [2, 0]]), 2, "PAE_VALUE_NOT_NUMERIC"),
        (pae_document([[0, float("nan")], [2, 0]]), 2, "PAE_VALUE_NOT_FINITE"),
        (pae_document([[0, 31], [2, 0]], declared=10), 2, "PAE_VALUE_EXCEEDS_MAX"),
        (pae_document([[0, 10.5], [2, 0]], declared=10), 2, None),  # within the 0.5 A tolerance
        (pae_document([[0, 1], [2, 0]], declared=0), 2, "MAX_PAE_INVALID"),
        (pae_document([[0, 1], [2, 0]]), 3, "PAE_LENGTH_NOT_EXACT:2!=3"),
        (pae_document([[0, 1], [2, 0]])[:-12], 2, "INVALID_JSON"),
        (b"<html><body>busy</body></html>", 2, "INVALID_JSON"),
        (b"  ", 2, "EMPTY_RESPONSE"),
        (json.dumps([{"predicted_aligned_error": [[0]]}]).encode(), 1, "MAX_PAE_MISSING"),
        (json.dumps([{"max_predicted_aligned_error": 1}]).encode(), 1, "PAE_MATRIX_MISSING"),
        (
            json.dumps([{"predicted_aligned_error": [[0]], "max_predicted_aligned_error": 1}] * 2).encode(),
            1,
            "OFFICIAL_LIST_MUST_CONTAIN_ONE_OBJECT",
        ),
    ],
)
def test_pae_documents_are_validated(content: bytes, expected: int, error: str | None) -> None:
    if error is None:
        assert download.load_matrix(content, expected).shape == (expected, expected)
    else:
        with pytest.raises(download.PaeInvalid, match=f"^{error}$"):
            download.load_matrix(content, expected)


def test_only_a_valid_document_is_stored_and_the_gzip_is_deterministic(tmp_path: Path) -> None:
    content = pae_document(matrix(6))
    stored = [download.store(content, tmp_path / name / "x.json.gz", 6) for name in ("a", "b")]
    data = (tmp_path / "a/x.json.gz").read_bytes()
    assert data == (tmp_path / "b/x.json.gz").read_bytes()
    assert data[3] == 0 and data[4:8] == b"\0\0\0\0"  # no file name, mtime 0
    assert gzip.decompress(data) == content
    assert stored[0] == {
        "gzip_bytes": len(data),
        "gzip_sha256": sha256_file(tmp_path / "a/x.json.gz"),
        "json_sha256": hashlib.sha256(content).hexdigest(),
    }
    with pytest.raises(download.PaeInvalid, match="PAE_LENGTH_NOT_EXACT"):
        download.store(content, tmp_path / "c/x.json.gz", 7)
    assert not (tmp_path / "c").exists() or not any((tmp_path / "c").iterdir())


# Download, resume and failures.
def test_download_validates_stores_and_resumes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fast: None
) -> None:
    result, afdb = downloaded(tmp_path, monkeypatch)
    urls = {row["model_id"]: pae_url(row["model_id"], "4") for row in ROWS}
    # One request per model: a 404 is definitive, there is no API fallback.
    assert Counter(afdb.requests) == dict.fromkeys(urls.values(), 1)
    assert {key: result[key] for key in ("validated", "downloaded_now", "already_done", "failed")} == {
        "validated": 2,
        "downloaded_now": 2,
        "already_done": 0,
        "failed": 1,
    }
    assert result["failure_counts_by_reason"] == {"HTTP_404": 1}
    state = {row["model_id"]: row for row in result["rows"]}
    assert (state["AF-PC-F1"]["state"], state["AF-PC-F1"]["reason"]) == ("FAILED", "HTTP_404")
    stored = pae_path(tmp_path / STORAGE, "AF-PA-F1", "4")
    assert gzip.decompress(stored.read_bytes()) == afdb.files[urls["AF-PA-F1"]]
    assert (state["AF-PA-F1"]["gzip_bytes"], state["AF-PA-F1"]["gzip_sha256"]) == (
        stored.stat().st_size,
        sha256_file(stored),
    )
    # A resume requests nothing: the validated files are checked by size, the 404 is kept even if
    # the file appears.
    afdb.requests.clear()
    afdb.serve(ROWS[2], pae_document(matrix(5)))
    again = download.download(tmp_path, eligibility_of(ROWS), UNIVERSE)
    assert afdb.requests == [] and (again["downloaded_now"], again["already_done"]) == (0, 2)
    # A stored file that lost its size is downloaded again, and only that one.
    pae_path(tmp_path / STORAGE, "AF-PB-F1", "4").write_bytes(b"truncated")
    again = download.download(tmp_path, eligibility_of(ROWS), UNIVERSE)
    assert afdb.requests == [urls["AF-PB-F1"]] and (again["downloaded_now"], again["already_done"]) == (1, 1)


def test_transient_failures_are_retried_and_stop_the_run_until_they_pass(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fast: None
) -> None:
    afdb = OfflineAfdb(monkeypatch)
    rows = ROWS[:2]
    pa_url = afdb.serve(rows[0], pae_document(matrix(30)))
    pb_url = afdb.serve(rows[1], pae_document(matrix(4)))
    # AF-PA-F1: 503 on every attempt; AF-PB-F1: three 429s (their own budget) and a truncated body first.
    afdb.script[pa_url] = [503] * download.MAX_ATTEMPTS
    afdb.script[pb_url] = [429, 429, 429, afdb.files[pb_url][:-5]]
    universe = universe_fingerprint([row["model_id"] for row in rows])
    with pytest.raises(RuntimeFailure, match=r"1 PAE downloads failed .*\{'HTTP_503': 1\}.* again later"):
        download.download(tmp_path, eligibility_of(rows), universe)
    assert Counter(afdb.requests) == {pa_url: download.MAX_ATTEMPTS, pb_url: 5}
    afdb.requests.clear()
    result = download.download(tmp_path, eligibility_of(rows), universe)
    assert afdb.requests == [pa_url] and (result["validated"], result["failed"]) == (2, 0)


def test_a_state_of_another_universe_or_with_other_models_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fast: None
) -> None:
    downloaded(tmp_path, monkeypatch)
    with pytest.raises(IntegrityError, match="another batch universe"):
        download.download(tmp_path, eligibility_of(ROWS), universe_fingerprint(["AF-PA-F1"]))
    with pytest.raises(IntegrityError, match="1 models that are not eligible"):
        download.download(tmp_path, eligibility_of(ROWS[:2]), UNIVERSE)


# Metrics and the output table.
def test_metrics_match_a_direct_computation() -> None:
    values = matrix(30, seed=3)
    row = metrics.pae_metrics(values)
    assert set(row) == {"pae_n_res", *metrics.METRICS, *metrics.PROFILES}
    i, j = np.indices(values.shape)
    separation = abs(i - j)
    off = values[separation > 0]
    assert row["pae_n_res"] == 30
    assert row["pae_offdiag_mean"] == pytest.approx(off.mean()) and row["pae_offdiag_std"] == pytest.approx(
        off.std()
    )
    assert row["pae_offdiag_max"] == off.max()
    for name, q in metrics.QUANTILES.items():
        assert row[f"pae_offdiag_{name}"] == np.quantile(off, q)
    for z in metrics.THRESHOLDS:
        assert row[f"fraction_offdiag_pae_le_{z}"] == pytest.approx((off <= z).mean())
    assert row["pae_upper_lower_mean_difference"] == pytest.approx(
        values[j > i].mean() - values[i > j].mean()
    )
    for band, low, high in metrics.BANDS:
        selected = values[(separation >= low) & (separation <= high)]
        assert row[f"pae_{band}_mean"] == pytest.approx(selected.mean())
        assert row[f"pae_{band}_std"] == pytest.approx(selected.std())
        assert row[f"pae_{band}_fraction_le_10"] == pytest.approx((selected <= 10).mean())
    long_range = values[separation >= 24]
    assert row["pae_long_range_mean"] == pytest.approx(long_range.mean())
    assert row["pae_long_range_median"] == np.median(long_range)
    assert row["pae_long_range_fraction_le_15"] == pytest.approx((long_range <= 15).mean())
    assert row["row_mean_pae"].dtype == np.float32
    assert row["row_mean_pae"] == pytest.approx(values.mean(axis=1))
    assert row["column_mean_pae"] == pytest.approx(values.mean(axis=0))
    # Empty sets give nulls: no long range below 25 residues, nothing off the diagonal of 1 residue.
    small = metrics.pae_metrics(matrix(10))
    assert all(small[name] is None for name in metrics.METRICS if name.startswith("pae_long_range_"))
    single = metrics.pae_metrics(np.zeros((1, 1)))
    assert all(single[name] is None for name in metrics.METRICS)


def test_the_table_has_one_row_per_model_and_is_byte_reproducible(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fast: None
) -> None:
    result, _ = downloaded(tmp_path, monkeypatch)
    rows = [*ROWS, valid_row("AF-PX-F1", monomer_candidate_strict=False)]
    eligibility, universe = eligibility_of(rows), universe_fingerprint([row["model_id"] for row in rows])
    table = metrics.parse(tmp_path, eligibility, result["rows"])
    assert table.schema == metrics.SCHEMA
    frame = table.to_pandas().set_index("model_id")
    assert frame[["pae_status", "pae_reason"]].to_dict("index") == {
        "AF-PA-F1": {"pae_status": "OK", "pae_reason": None},
        "AF-PB-F1": {"pae_status": "OK", "pae_reason": None},
        "AF-PC-F1": {"pae_status": "DOWNLOAD_FAILED", "pae_reason": "HTTP_404"},
        "AF-PX-F1": {"pae_status": "EXCLUDED", "pae_reason": "NOT_STRICT_MONOMER"},
    }
    assert frame.loc["AF-PA-F1", "pae_n_res"] == 30 and len(frame.loc["AF-PA-F1", "row_mean_pae"]) == 30
    expected = metrics.pae_metrics(matrix(30, 0))
    assert frame.loc["AF-PA-F1", "pae_offdiag_median"] == expected["pae_offdiag_median"]
    stored = pae_path(tmp_path / STORAGE, "AF-PA-F1", "4")
    assert (
        frame.loc["AF-PA-F1", "pae_json_sha256"]
        == hashlib.sha256(gzip.decompress(stored.read_bytes())).hexdigest()
    )
    assert (
        frame.loc[["AF-PC-F1", "AF-PX-F1"], ["pae_n_res", "pae_offdiag_mean", "row_mean_pae"]]
        .isna()
        .all()
        .all()
    )
    # Written twice, the same bytes; the CSV holds the scalar columns; no path of this machine.
    hashes = []
    for _ in range(2):
        metrics.write_outputs(tmp_path, metrics.parse(tmp_path, eligibility, result["rows"]), universe)
        hashes.append([sha256_file(tmp_path / path) for path in (METADATA_PARQUET, METADATA_CSV)])
    assert hashes[0] == hashes[1]
    assert read_universe(tmp_path / METADATA_PARQUET) == universe
    csv = pd.read_csv(tmp_path / METADATA_CSV)
    assert csv.columns.tolist() == [name for name in metrics.SCHEMA.names if name not in metrics.PROFILES]
    assert csv.pae_n_res.tolist()[:2] == [30, 4]
    for path in (METADATA_PARQUET, METADATA_CSV):
        assert str(tmp_path).encode() not in (tmp_path / path).read_bytes()
    assert pq.read_table(tmp_path / METADATA_PARQUET).equals(table)


def test_a_stored_file_that_changed_goes_back_to_the_download(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fast: None
) -> None:
    result, afdb = downloaded(tmp_path, monkeypatch)
    stored = pae_path(tmp_path / STORAGE, "AF-PB-F1", "4")
    data = bytearray(stored.read_bytes())
    data[-9] ^= 0xFF  # same size: only the sha256 sees it
    stored.write_bytes(bytes(data))
    with pytest.raises(IntegrityError, match="1 stored PAE files changed .*AF-PB-F1: STORED_FILE_CHANGED"):
        metrics.parse(tmp_path, eligibility_of(ROWS), result["rows"])
    with download.DownloadState(tmp_path / DOWNLOAD_STATE) as state:
        assert state.get("AF-PB-F1")["state"] == "PENDING"
    afdb.requests.clear()
    result = download.download(tmp_path, eligibility_of(ROWS), UNIVERSE)
    assert afdb.requests == [pae_url("AF-PB-F1", "4")]
    assert metrics.parse(tmp_path, eligibility_of(ROWS), result["rows"]).num_rows == 3


def test_the_parse_in_worker_processes_gives_the_same_metrics(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fast: None
) -> None:
    result, _ = downloaded(tmp_path, monkeypatch)
    serial = metrics.parse(tmp_path, eligibility_of(ROWS), result["rows"])
    monkeypatch.setattr(metrics, "PARALLEL_FROM", 1)
    monkeypatch.setattr(metrics, "PARSE_WORKERS", 2)
    assert metrics.parse(tmp_path, eligibility_of(ROWS), result["rows"]).equals(serial)
