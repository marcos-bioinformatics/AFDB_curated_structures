"""afdb batch files and afdb batch import on a real batch: the three AFDB v6 models of tests/data
(CC-BY-4.0), some imported from a local directory, the rest served by a mock AlphaFold DB.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import os
import shutil
from pathlib import Path

import pandas as pd
import pytest

from afdb import cli
from afdb.batch import finalize_dataset
from afdb.download import IMPORT_REPORT, raw_path
from afdb.pae import METADATA_PARQUET, PAE_MANIFEST
from afdb.state import DownloadState, run_lock
from afdb.universe import UNIVERSE_MANIFEST
from test_batch_retry import DATA, REAL, _batch
from test_pae import matrix, pae_document

FIRST, SECOND, THIRD = sorted(REAL)


def _cif(model_id: str) -> bytes:
    return gzip.decompress((DATA / f"{model_id}-model_v6.cif.gz").read_bytes())


def _stored(root: Path, model_id: str) -> Path:
    return raw_path(root / "data/raw/afdb_cif/cif_raw", model_id, 6)


def _states(root: Path) -> dict[str, dict]:
    with DownloadState(root / "state/step3b/full_download_state.sqlite", readonly=True) as state:
        return {row["model_id"]: row for row in state.rows()}


def _import(root: Path, source: Path, capsys, *flags: str) -> dict:
    assert cli.main(["batch", "import", "--batch-root", str(root), "--from", str(source), *flags]) == 0
    return json.loads(capsys.readouterr().out)


def _run(root: Path, capsys) -> tuple[dict, pd.DataFrame]:
    """afdb batch run: the batch manifest and the exported metadata."""
    assert cli.main(["batch", "run", "--batch-root", str(root)]) == 0
    capsys.readouterr()
    manifest = json.loads((root / "batch_manifest.json").read_text())
    return manifest, pd.read_parquet(root / manifest["metadata_parquet_path"]).set_index("model_id")


def test_imported_v6_files_are_kept_and_only_the_rest_is_downloaded(tmp_path: Path, monkeypatch, capsys):
    log: list[str] = []
    root = _batch(tmp_path, monkeypatch, set(), log)
    # afdb batch files: every model, with the URL the download fetches and the path it stores.
    listing = tmp_path / "files.tsv"
    assert cli.main(["batch", "files", "--batch-root", str(root), "--out", str(listing)]) == 0
    assert json.loads(capsys.readouterr().out) == {"models": 3, "out": str(listing)}
    files = pd.read_csv(listing, sep="\t", dtype=str).set_index("model_id")
    assert sorted(files.index) == sorted(REAL) and set(files.download_state) == {"PENDING"}
    row = files.loc[FIRST]
    assert row.ebi_url == f"https://alphafold.ebi.ac.uk/files/{row.file_name}"
    assert (root / row.destination, row.file_name) == (_stored(root, FIRST), f"{FIRST}-model_v6.cif")
    assert row.v4_bucket_object == f"gs://public-datasets-deepmind-alphafold-v4/{FIRST}-model_v4.cif"

    # A bulk download: two models, gzip-compressed and plain (in a subdirectory), and files to skip.
    bulk = tmp_path / "bulk"
    (bulk / "sub").mkdir(parents=True)
    (bulk / f"{FIRST}-model_v6.cif.gz").write_bytes((DATA / f"{FIRST}-model_v6.cif.gz").read_bytes())
    (bulk / "sub" / f"{SECOND}-model_v6.cif").write_bytes(_cif(SECOND))
    for name in (
        "AF-P00000-F1-model_v6.cif",
        f"{THIRD}.cif",
        f"{THIRD}-model_v4.cif",
        f"{THIRD}-model_v3.cif",
    ):
        (bulk / name).write_bytes(_cif(THIRD))
    (bulk / "sub" / f"{THIRD}-model_v6.cif").write_text("<html>Not found</html>" * 50)
    (bulk / f"{THIRD}-model_v6.cif.gz").write_bytes(b"not gzip")
    (bulk / "notes.txt").write_text("not a CIF file")
    skipped = {
        "CONTENT_INVALID:HTML_CONTENT": 1,
        "NAME_NOT_RECOGNISED": 1,
        "NOT_IN_BATCH": 1,
        "UNREADABLE:BadGzipFile": 1,
        "V4_NOT_ALLOWED": 1,
        "VERSION_NOT_ACCEPTED": 1,
    }
    summary = _import(root, bulk, capsys)
    assert (summary["cif_files"], summary["imported_by_version"]) == (8, {"6": 2})
    assert summary["skipped_by_reason"] == skipped
    # Stored uncompressed where the download stores them, recorded with their size and SHA-256.
    states = _states(root)
    for model_id in (FIRST, SECOND):
        cif, row = _cif(model_id), states[model_id]
        assert _stored(root, model_id).read_bytes() == cif
        assert (row["state"], row["resolution_mode"]) == ("DOWNLOADED_UNPARSED", "IMPORTED_V6")
        assert (row["bytes_stored"], row["sha256"]) == (str(len(cif)), hashlib.sha256(cif).hexdigest())
    assert states[THIRD]["state"] == "PENDING"
    # One line per file but those of other models, which are only counted.
    report = pd.read_csv(root / IMPORT_REPORT, sep="\t", dtype=str)
    assert len(report) == 7 and report.result.value_counts()["IMPORTED"] == 2

    # Idempotent: nothing is stored or recorded again.
    again = _import(root, bulk, capsys)
    assert again["imported_by_version"] == {} and _states(root) == states
    assert again["skipped_by_reason"] == {**skipped, "ALREADY_DOWNLOADED": 2}

    # The run keeps the imported files, downloads only the other model and parses all three as v6.
    manifest, metadata = _run(root, capsys)
    assert log == [f"/files/{THIRD}-model_v6.cif"]
    assert (manifest["status"], manifest["active_model_count"]) == ("COMPLETE", 3)
    assert manifest["coordinates_versions"] == {"6": 3} and set(metadata.coordinates_version) == {"6"}
    assert metadata.cif_file_sha256[FIRST] == states[FIRST]["sha256"]
    assert metadata.cif_qa_global_plddt.to_dict() == {FIRST: 93.59, SECOND: 94.1, THIRD: 96.2}

    # A downloaded model is never replaced.
    other = tmp_path / "other"
    other.mkdir()
    (other / f"{THIRD}-model_v6.cif").write_bytes(_cif(SECOND))
    assert _import(root, other, capsys)["skipped_by_reason"] == {"ALREADY_DOWNLOADED": 1}
    assert _stored(root, THIRD).read_bytes() == _cif(THIRD)


def test_v4_files_need_the_flag_and_are_recorded_through_export_and_finalize(
    tmp_path: Path, monkeypatch, capsys
):
    log: list[str] = []
    root = _batch(tmp_path, monkeypatch, set(), log)
    # Exit codes: a missing directory blocks (3), a run holding the batch lock stops it (6).
    argv = ["batch", "import", "--batch-root", str(root), "--from"]
    assert cli.main([*argv, str(tmp_path / "missing")]) == 3
    with run_lock(root, "download"):
        assert cli.main([*argv, str(tmp_path)]) == 6
    assert "LockOccupied" in capsys.readouterr().err

    # A v4 file: here the v6 one with the global pLDDT of a v4 file, the per-atom mean.
    v4 = _cif(THIRD).replace(b"metric_value 96.20", b"metric_value 95.85")
    assert v4 != _cif(THIRD)
    bucket = tmp_path / "bucket"
    bucket.mkdir()
    (bucket / f"{THIRD}-model_v4.cif").write_bytes(v4)
    assert _import(root, bucket, capsys)["skipped_by_reason"] == {"V4_NOT_ALLOWED": 1}
    assert _states(root)[THIRD]["state"] == "PENDING"

    # With the flag; for a model with both, its v6 file goes first (and the v4 one is skipped).
    (bucket / f"{FIRST}-model_v4.cif").write_bytes(_cif(FIRST))
    (bucket / f"{FIRST}-model_v6.cif.gz").write_bytes((DATA / f"{FIRST}-model_v6.cif.gz").read_bytes())
    summary = _import(root, bucket, capsys, "--allow-v4")
    assert summary["imported_by_version"] == {"4": 1, "6": 1}
    assert summary["skipped_by_reason"] == {"ALREADY_DOWNLOADED": 1}
    modes = {model_id: row["resolution_mode"] for model_id, row in _states(root).items()}
    assert (modes[FIRST], modes[THIRD]) == ("IMPORTED_V6", "IMPORTED_V4")

    manifest, metadata = _run(root, capsys)
    assert log == [f"/files/{SECOND}-model_v6.cif"]
    assert metadata.coordinates_version.to_dict() == {FIRST: "6", SECOND: "6", THIRD: "4"}
    assert set(metadata.model_version) == {"6"}
    # The global pLDDT of the v4 file is the per-residue mean, as in v6; the others keep the CIF's.
    assert metadata.cif_qa_global_plddt[THIRD] == round(metadata.cif_plddt_mean[THIRD], 2) == 96.2
    assert metadata.cif_qa_global_plddt[FIRST] == 93.59
    assert manifest["coordinates_versions"] == {"4": 1, "6": 2}
    dataset = finalize_dataset(
        [root / "batch_manifest.json"],
        tmp_path / "universe" / UNIVERSE_MANIFEST,
        tmp_path / "dataset.json",
        source_commit="test",
    )
    assert (
        dataset["coordinates_versions"] == dataset["batches"][0]["coordinates_versions"] == {"4": 1, "6": 2}
    )

    # The PAE follows the coordinates: never the v6 PAE for v4 ones. Without a v4 PAE file, the
    # model has no PAE matching its coordinates.
    pae = ["batch", "pae", "--batch-root", str(root), "--yes"]
    assert cli.main(pae) == 0
    capsys.readouterr()
    assert [path for path in log if "predicted_aligned_error" in path] == [
        f"/files/{FIRST}-predicted_aligned_error_v6.json",
        f"/files/{SECOND}-predicted_aligned_error_v6.json",
    ]
    table = pd.read_parquet(root / METADATA_PARQUET).set_index("model_id")
    assert table.pae_reason.to_dict() == {
        FIRST: "HTTP_404",
        SECOND: "HTTP_404",
        THIRD: "NO_PAE_FOR_COORDINATES",
    }
    # With --allow-v4 the import stores the v4 PAE file of v4 coordinates, once it is a PAE matrix
    # of the model's length; the next PAE run takes it without a request. Not while the outputs of
    # the PAE step are there: they were built on what an import changes.
    files = tmp_path / "pae"
    files.mkdir()
    argv = ["batch", "import", "--batch-root", str(root), "--from", str(files), "--allow-v4"]
    assert cli.main(argv) == 3 and "remove pae_manifest.json, state/step4b" in capsys.readouterr().err
    (root / PAE_MANIFEST).unlink()
    shutil.rmtree(root / "state/step4b")
    (files / f"{THIRD}-predicted_aligned_error_v4.json").write_bytes(pae_document(matrix(REAL[THIRD] - 1)))
    (files / f"{SECOND}-predicted_aligned_error_v4.json").write_bytes(pae_document(matrix(REAL[SECOND])))
    assert _import(root, files, capsys)["v4_pae_imported"] == 0  # without --allow-v4: not searched
    summary = _import(root, files, capsys, "--allow-v4")
    assert summary["v4_pae_imported"] == 0
    assert summary["skipped_by_reason"] == {
        "PAE_COORDINATES_NOT_V4": 1,
        f"PAE_INVALID:PAE_LENGTH_NOT_EXACT:{REAL[THIRD] - 1}!={REAL[THIRD]}": 1,
    }
    document = pae_document(matrix(REAL[THIRD]))
    with gzip.open(files / f"{THIRD}-predicted_aligned_error_v4.json.gz", "wb") as handle:
        handle.write(document)
    (files / f"{THIRD}-predicted_aligned_error_v4.json").unlink()
    assert _import(root, files, capsys, "--allow-v4")["v4_pae_imported"] == 1
    requests = len(log)
    assert cli.main(pae) == 0
    capsys.readouterr()
    assert not any(THIRD in path for path in log[requests:])  # only the v6 PAE of v6 coordinates
    table = pd.read_parquet(root / METADATA_PARQUET).set_index("model_id")
    assert (table.pae_status[THIRD], table.pae_json_sha256[THIRD]) == (
        "OK",
        hashlib.sha256(document).hexdigest(),
    )
    assert json.loads((root / PAE_MANIFEST).read_text())["counts"]["pae_models_by_version"] == {"4": 1}


@pytest.mark.parametrize("stored", [False, True])
def test_an_interrupted_import_leaves_no_file_the_state_does_not_record(
    tmp_path: Path, monkeypatch, capsys, stored: bool
):
    # The import of a v4 file stops (Ctrl+C) just before or just after the file takes its place
    # under the model's v6 name. The file must never be there unrecorded: the parse would take it
    # for the v6 file, here after an HTTP 404 of the model's own download.
    log: list[str] = []
    root = _batch(tmp_path, monkeypatch, {THIRD}, log)
    bucket = tmp_path / "bucket"
    bucket.mkdir()
    (bucket / f"{THIRD}-model_v4.cif").write_bytes(_cif(THIRD))
    replace = os.replace

    def interrupted(source, destination):
        if str(destination).endswith("-model_v6.cif"):
            if stored:
                replace(source, destination)
            raise KeyboardInterrupt
        replace(source, destination)

    with monkeypatch.context() as patch:
        patch.setattr(os, "replace", interrupted)
        argv = ["batch", "import", "--batch-root", str(root), "--from", str(bucket), "--allow-v4"]
        assert cli.main(argv) == 130
    capsys.readouterr()
    manifest, metadata = _run(root, capsys)
    assert manifest["status"] == "COMPLETE"
    if stored:  # recorded as imported: kept, as v4
        assert metadata.coordinates_version[THIRD] == "4"
        return
    # Recorded, but missing: downloaded again (HTTP 404 here), so an exclusion. A failed row may
    # keep resolution_mode IMPORTED_V4 (here the API fallback replaced it): without a stored CIF
    # file no v4 PAE is stored for the model.
    assert THIRD not in metadata.index and log.count(f"/files/{THIRD}-model_v6.cif") == 1
    with DownloadState(root / "state/step3b/full_download_state.sqlite") as state:
        assert state.get(THIRD)["state"] == "PERMANENT_FAILURE"
        state.update(THIRD, resolution_mode="IMPORTED_V4")
    files = tmp_path / "pae"
    files.mkdir()
    (files / f"{THIRD}-predicted_aligned_error_v4.json").write_bytes(pae_document(matrix(REAL[THIRD])))
    summary = _import(root, files, capsys, "--allow-v4")
    assert (summary["v4_pae_imported"], summary["skipped_by_reason"]) == (0, {"PAE_COORDINATES_NOT_V4": 1})
    assert not (root / "data/raw/afdb_pae").exists()


def test_an_import_whose_file_cannot_take_its_place_leaves_the_state_as_it_was(
    tmp_path: Path, monkeypatch, capsys
):
    log: list[str] = []
    root = _batch(tmp_path, monkeypatch, set(), log)
    bulk = tmp_path / "bulk"
    bulk.mkdir()
    (bulk / f"{THIRD}-model_v6.cif").write_bytes(_cif(THIRD))
    replace = os.replace

    def refused(source, destination):
        if str(destination).endswith("-model_v6.cif"):
            raise PermissionError(destination)
        replace(source, destination)

    with monkeypatch.context() as patch:
        patch.setattr(os, "replace", refused)
        summary = _import(root, bulk, capsys)
    # The report and the state agree: not imported, still pending, and nothing stored.
    assert (summary["imported_by_version"], summary["skipped_by_reason"]) == (
        {},
        {"UNREADABLE:PermissionError": 1},
    )
    row = _states(root)[THIRD]
    assert (row["state"], row["resolution_mode"], row["sha256"]) == ("PENDING", None, None)
    assert not _stored(root, THIRD).exists()
    _run(root, capsys)
    assert log.count(f"/files/{THIRD}-model_v6.cif") == 1
