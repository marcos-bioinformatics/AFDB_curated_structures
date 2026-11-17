"""Step 4: prepare, download in rank order, import, parse, resume after a cut, failure classes,
retries and the lock, on the three real models and a mock AlphaFold DB."""

from __future__ import annotations

import gzip
import json
import sqlite3
from pathlib import Path

import pyarrow.parquet as pq
import pytest

from afdb import batch, cli, download
from afdb.common import Blocked, Lock, UsageError
from afdb.finalize import finalize
from afdb.universe import build_universe
from conftest import REAL, cif_bytes


def cif_name(accession: str, version: int = 6) -> str:
    return f"AF-{accession}-F1-model_v{version}.cif"


def ranked(universe: Path) -> list[str]:
    """The accessions of the universe in global_rank order."""
    return pq.read_table(universe, columns=["accession"]).column(0).to_pylist()


def state(root: Path) -> dict[str, dict]:
    con = sqlite3.connect(root / batch.STATE)
    con.row_factory = sqlite3.Row
    rows = {row["model_id"]: dict(row) for row in con.execute("SELECT * FROM models")}
    con.close()
    return rows


@pytest.fixture
def served(afdb):
    afdb.files.update({cif_name(accession): cif_bytes(accession) for accession in REAL})
    return afdb


def test_prepare_cuts_a_slice_of_the_universe(universe: Path, tmp_path: Path) -> None:
    work = tmp_path / "work"
    first = batch.prepare(universe, "b0", "auto", 2, work, source_commit="abc")
    assert (first["global_rank_start"], first["global_rank_end"], first["status"]) == (1, 2, "PREPARED")
    assert (
        first["universe"]["fingerprint"]["model_count"] == 3 and first["provenance"]["source_commit"] == "abc"
    )
    assert pq.read_table(work / "b0" / batch.MODELS).column("global_rank").to_pylist() == [1, 2]
    second = batch.prepare(universe, "b1", "auto", 1, work)
    assert second["global_rank_start"] == 3
    with pytest.raises(Blocked, match="overlap"):
        batch.prepare(universe, "b2", 2, 1, work)
    with pytest.raises(UsageError, match="no ranks"):
        batch.prepare(universe, "b3", 4, 1, work / "other")
    with pytest.raises(FileExistsError):
        batch.prepare(universe, "b0", 1, 1, work)
    assert cli.main(["batch", "prepare", "--universe", str(universe), "--workspace-root", str(work),
                     "--batch-id", "../x", "--rank-start", "1", "--count", "1"]) == 2  # fmt: skip


def test_a_batch_downloads_in_rank_order_parses_and_completes(universe: Path, served, tmp_path: Path) -> None:
    root = tmp_path / "work/b0"
    batch.prepare(universe, "b0", 1, 3, tmp_path / "work")
    manifest = batch.run(root, workers=1)
    assert manifest["status"] == "COMPLETE"
    assert [name for _, name in served.requests] == [cif_name(accession) for accession in ranked(universe)]
    assert manifest["counts"]["parse"] == {"PARSED_OK": 3}
    assert manifest["counts"]["downloaded_by_version"] == {"6": 3}
    rows = state(root)
    for model_id, row in rows.items():
        path = batch.cif_path(root, model_id, "6")
        assert path.read_bytes() == cif_bytes(model_id[3:-3]) and row["source"] == "EBI"
    # A COMPLETE batch is left as it is.
    assert batch.run(root, workers=1)["runs"] == manifest["runs"] and len(served.requests) == 3


def test_a_cut_download_and_a_cut_parse_resume(universe: Path, served, tmp_path: Path, monkeypatch) -> None:
    root = tmp_path / "work/b0"
    batch.prepare(universe, "b0", 1, 3, tmp_path / "work")
    second = cif_name(ranked(universe)[1])
    served.script[second] = [KeyboardInterrupt()]
    with pytest.raises(KeyboardInterrupt):
        batch.run(root, workers=1)
    rows = state(root).values()
    assert "PENDING" in {row["download"] for row in rows}
    assert all(
        batch.cif_path(root, row["model_id"], "6").is_file() for row in rows if row["download"] == "DONE"
    )
    # A cut after the parse wrote its chunk, before the state recorded it, then a stale chunk file.
    parse_chunk = batch.parse_chunk

    def cut(task):
        parse_chunk(task)
        raise KeyboardInterrupt

    monkeypatch.setattr(batch, "parse_chunk", cut)
    with pytest.raises(KeyboardInterrupt):
        batch.run(root, workers=1)
    assert all(row["download"] == "DONE" and row["parse"] is None for row in state(root).values())
    (root / batch.PARSED_DIR / "c-stale.metadata.parquet").write_bytes(b"stale")
    monkeypatch.setattr(batch, "parse_chunk", parse_chunk)
    manifest = batch.run(root, workers=1)
    assert manifest["status"] == "COMPLETE" and manifest["counts"]["parse"] == {"PARSED_OK": 3}
    (chunk,) = {row["chunk"] for row in state(root).values()}
    files = sorted(path.name for path in (root / batch.PARSED_DIR).iterdir())
    assert files == [f"{chunk}.backbone.parquet", f"{chunk}.metadata.parquet"]
    assert [name for _, name in served.requests].count(second) == 2


def test_definitive_and_transient_failures(universe: Path, served, tmp_path: Path, capsys) -> None:
    root = tmp_path / "work/b0"
    batch.prepare(universe, "b0", 1, 3, tmp_path / "work")
    absent, busy, _ = (cif_name(accession) for accession in ranked(universe))
    del served.files[absent]
    served.script[busy] = [503] * 5
    # A transient failure does not show the model absent: the batch is not COMPLETE (exit 3).
    assert cli.main(["batch", "run", "--batch-root", str(root), "--workers", "1"]) == 3
    assert "transient download failures" in capsys.readouterr().err
    manifest = json.loads((root / batch.BATCH).read_text())
    assert manifest["status"] == "INCOMPLETE"
    assert manifest["counts"]["download_failed"] == {
        "definitive": {"HTTP_404": 1},
        "transient": {"HTTP_503": 1},
    }
    with pytest.raises(Blocked):  # without --retry-failed nothing is downloaded again
        batch.run(root, workers=1)
    manifest = batch.run(root, retry_failed=True, workers=1)
    assert manifest["status"] == "COMPLETE" and manifest["transient_accepted"] == 0
    assert [name for _, name in served.requests].count(absent) == 1  # a 404 is not asked again
    assert manifest["counts"]["download_failed"] == {"definitive": {"HTTP_404": 1}, "transient": {}}
    assert manifest["counts"]["parse"] == {"PARSED_OK": 2}


def test_transient_failures_can_be_accepted_explicitly(universe: Path, served, tmp_path: Path) -> None:
    root = tmp_path / "work/b0"
    batch.prepare(universe, "b0", 1, 3, tmp_path / "work")
    served.script[cif_name(ranked(universe)[0])] = [500] * 5
    manifest = batch.run(root, accept_transient_failures=True, workers=1)
    assert (manifest["status"], manifest["transient_accepted"]) == ("COMPLETE", 1)


def test_import_records_the_version_of_the_coordinates(
    universe: Path, served, tmp_path: Path, capsys
) -> None:
    root = tmp_path / "work/b0"
    batch.prepare(universe, "b0", 1, 3, tmp_path / "work")
    first, second, third = ranked(universe)
    source = tmp_path / "bulk/deep"
    source.mkdir(parents=True)
    (source / f"{cif_name(first)}.gz").write_bytes(gzip.compress(cif_bytes(first)))
    (source / cif_name(second, 4)).write_bytes(cif_bytes(second, 4))
    (source / cif_name(third)).write_bytes(cif_bytes(third, 4))  # v4 content under a v6 name
    (source / cif_name("Q00000")).write_bytes(cif_bytes(third))
    (source / cif_name(third, 5)).write_bytes(cif_bytes(third))
    report = batch.import_files(root, tmp_path / "bulk")
    skipped = {"NOT_IN_BATCH": 1, "OTHER_VERSION": 1, "V4_NOT_ALLOWED": 1}
    mismatch = {"CONTENT_INVALID:VERSION_MISMATCH:4!=6": 1}
    assert report == {"imported_by_version": {"6": 1}, "skipped": {**mismatch, **skipped}}
    argv = ["batch", "import", "--batch-root", str(root), "--from", str(tmp_path / "bulk"), "--allow-v4"]
    assert cli.main(argv) == 0
    assert json.loads(capsys.readouterr().out)["imported_by_version"] == {"4": 1}
    runs = json.loads((root / batch.BATCH).read_text())["runs"]
    assert [sorted(run) for run in runs] == [["finished_at", "import", "provenance"]] * 2
    rows = {row["model_id"][3:-3]: row for row in state(root).values()}
    assert (rows[first]["coordinates_version"], rows[second]["coordinates_version"]) == ("6", "4")
    assert batch.cif_path(root, f"AF-{second}-F1", "4").is_file()
    # The run downloads only the model that was not imported.
    assert batch.run(root, workers=1)["status"] == "COMPLETE"
    assert [name for _, name in served.requests] == [cif_name(third)]
    assert cli.main(["batch", "files", "--batch-root", str(root)]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert lines[0].split("\t") == [
        "model_id",
        "model_version",
        "file_name",
        "ebi_url",
        "v4_bucket_object",
        "download",
    ]
    assert lines[1].split("\t")[4] == f"gs://public-datasets-deepmind-alphafold-v4/AF-{first}-F1-model_v4.cif"


def test_a_second_process_on_a_batch_is_refused(universe: Path, tmp_path: Path, capsys) -> None:
    root = tmp_path / "work/b0"
    batch.prepare(universe, "b0", 1, 3, tmp_path / "work")
    with Lock(root / batch.LOCK):
        assert cli.main(["batch", "run", "--batch-root", str(root)]) == 6
        assert cli.main(["batch", "import", "--batch-root", str(root), "--from", str(tmp_path)]) == 6
    assert "held by another afdb process" in capsys.readouterr().err


def test_a_batch_state_of_another_version_is_refused(universe: Path, tmp_path: Path) -> None:
    root = tmp_path / "work/b0"
    batch.prepare(universe, "b0", 1, 3, tmp_path / "work")
    con = sqlite3.connect(root / batch.STATE)
    con.execute("UPDATE meta SET value='afdb.batch-state.v0'")
    con.commit()
    con.close()
    with pytest.raises(Blocked, match="another version of afdb"):
        batch.run(root, workers=1)


def test_work_left_in_the_state_of_a_complete_batch_is_done(universe: Path, served, tmp_path: Path) -> None:
    root = tmp_path / "work/b0"
    first = batch.prepare(universe, "b0", 1, 3, tmp_path / "work")
    assert batch.prepare(universe, "b0", 1, 3, tmp_path / "work") == first  # a rerun of prepare
    absent = ranked(universe)[0]
    del served.files[cif_name(absent)]
    assert batch.run(root, workers=1)["counts"]["download_failed"]["definitive"] == {"HTTP_404": 1}
    # An import cut after its state commit, before its manifest write: the manifest still says COMPLETE.
    (tmp_path / "bulk").mkdir()
    (tmp_path / "bulk" / cif_name(absent)).write_bytes(cif_bytes(absent))
    manifest = (root / batch.BATCH).read_text()
    batch.import_files(root, tmp_path / "bulk")
    (root / batch.BATCH).write_text(manifest)
    assert batch.run(root, workers=1)["counts"]["parse"] == {"PARSED_OK": 3}
    # A downloaded file lost before its parse (a power cut, a removal) is downloaded again.
    rows = state(root)
    second = ranked(universe)[1]
    con = sqlite3.connect(root / batch.STATE)
    con.execute("UPDATE models SET parse=NULL, chunk=NULL WHERE model_id=?", (f"AF-{second}-F1",))
    con.commit()
    con.close()
    batch.cif_path(root, f"AF-{second}-F1", "6").unlink()
    served.requests.clear()
    assert batch.run(root, workers=1)["status"] == "COMPLETE"
    assert [name for _, name in served.requests] == [cif_name(second)]
    assert rows[f"AF-{second}-F1"]["cif_sha256"] == state(root)[f"AF-{second}-F1"]["cif_sha256"]
    # Its rows are now in two chunks: finalize takes those of the chunk its state names.
    assert finalize(root.parent.glob("b0"), universe, tmp_path / "ds")["counts"]["selected"] == 3


def test_lost_parse_files_are_parsed_again_and_a_broken_state_is_refused(
    universe: Path, served, tmp_path: Path, capsys
) -> None:
    root = tmp_path / "work/b0"
    batch.prepare(universe, "b0", 1, 3, tmp_path / "work")
    batch.run(root, workers=1)
    lost = next((root / batch.PARSED_DIR).glob("*.backbone.parquet"))
    lost.rename(tmp_path / "moved.parquet")
    argv = ["finalize", "--batch-root", str(root), "--universe", str(universe), "--out", str(tmp_path / "ds")]
    assert cli.main(argv) == 4
    assert batch.run(root, workers=1)["counts"]["parse"] == {"PARSED_OK": 3}
    assert cli.main(argv) == 0
    # A state that lost its models (a row, all of them) is an integrity error, never rebuilt.
    con = sqlite3.connect(root / batch.STATE)
    con.execute("DELETE FROM models WHERE global_rank = 3")
    con.commit()
    con.close()
    assert cli.main(["batch", "run", "--batch-root", str(root)]) == 4
    for suffix in ("-wal", "-shm"):
        (root / f"{batch.STATE}{suffix}").unlink(missing_ok=True)
    (root / batch.STATE).write_bytes(b"")
    assert cli.main(["batch", "run", "--batch-root", str(root)]) == 4
    assert "is empty" in capsys.readouterr().err


def test_parallel_parse_in_small_chunks(universe: Path, served, tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(batch, "CHUNK_MODELS", 1)
    root = tmp_path / "work/b0"
    batch.prepare(universe, "b0", 1, 3, tmp_path / "work")
    assert batch.run(root, workers=2)["counts"]["parse"] == {"PARSED_OK": 3}
    assert len({row["chunk"] for row in state(root).values()}) == 3
    assert finalize([root], universe, tmp_path / "ds")["counts"]["selected"] == 3


def test_auto_and_overlaps_are_per_universe(universe: Path, tmp_path: Path) -> None:
    source = json.loads(universe.with_suffix(".json").read_text())["parameters"]["inputs"]
    accessions = next(Path(path) for path in source if path.endswith("accession_ids.csv"))
    build_universe(universe.parent, accessions, min_length=42, memory_limit="256MB", threads=1)
    work = tmp_path / "work"
    batch.prepare(universe, "b0", 1, 3, work)
    other = batch.prepare(universe.parent / "universe_len42-1200.parquet", "k0", "auto", 1, work)
    assert other["global_rank_start"] == 1  # the batches of another universe do not count


def test_http_429_that_stops_the_round_leaves_the_rest_pending(
    universe: Path, served, tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.setattr(download, "STOP_AFTER_429", 1)
    root = tmp_path / "work/b0"
    batch.prepare(universe, "b0", 1, 3, tmp_path / "work")
    first, second, _ = (cif_name(accession) for accession in ranked(universe))
    served.script[first] = [429] * 100
    served.script[second] = [429] * 100
    with pytest.raises(Blocked, match="HTTP 429"):
        batch.run(root, workers=1)
    manifest = json.loads((root / batch.BATCH).read_text())
    assert manifest["status"] == "INCOMPLETE" and manifest["counts"]["pending_download"] >= 1
    assert manifest["runs"][-1]["download"]["stopped"] and manifest["runs"][-1]["provenance"]["afdb_version"]
    served.script.clear()
    assert batch.run(root, retry_failed=True, workers=1)["status"] == "COMPLETE"
