from __future__ import annotations

import json
import multiprocessing as mp
import os
import sqlite3
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq
import pytest

from afdb import parse
from afdb.config import LockOccupied
from afdb.download import sync_state
from afdb.state import (
    LOCK_NAME,
    PARSE_VERSIONS,
    DownloadState,
    ParseState,
    assert_run_lock,
    coordinates_versions,
    parse_outcome_count,
    run_lock,
    transaction,
)
from afdb.universe import (
    read_universe,
    universe_fingerprint,
    write_parquet_with_universe,
)


def models(count: int = 4, prefix: str = "AF-P") -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "model_id": f"{prefix}{index:04d}-F1",
                "accession": f"P{index:04d}",
                "model_version": "6",
                "model_start": 1,
                "model_end": 20 + index,
                "model_length": 20 + index,
            }
            for index in range(1, count + 1)
        ]
    )


def download_manifest(frame: pd.DataFrame) -> pd.DataFrame:
    return frame.copy()


def rows(path: Path, table: str) -> list[tuple]:
    connection = sqlite3.connect(path)
    try:
        return connection.execute(f"SELECT * FROM {table} ORDER BY model_id").fetchall()
    finally:
        connection.close()


# Universe fingerprint.
def test_fingerprint_ignores_row_order_and_fails_hard_on_bad_ids() -> None:
    ids = models(5).model_id
    assert universe_fingerprint(ids) == universe_fingerprint(ids[::-1])
    assert universe_fingerprint(ids)["model_count"] == 5
    assert universe_fingerprint(ids) != universe_fingerprint(ids[:4])
    with pytest.raises(RuntimeError, match="duplicate model_id: AF-P0001-F1"):
        universe_fingerprint([*ids, "AF-P0001-F1"])
    with pytest.raises(RuntimeError, match="non-empty"):
        universe_fingerprint([])
    for bad in (None, "", "AF P1-F1", 7):
        with pytest.raises(RuntimeError, match="invalid model_id"):
            universe_fingerprint([*ids, bad])


def test_parquet_fingerprint_is_checked_against_its_own_model_ids(tmp_path: Path) -> None:
    frame = models()
    path = tmp_path / "models.parquet"
    with pytest.raises(RuntimeError, match="model universe mismatch"):
        write_parquet_with_universe(frame, path, universe_fingerprint(frame.model_id[:3]))
    assert not path.exists()
    write_parquet_with_universe(frame, path, universe_fingerprint(frame.model_id))
    assert read_universe(path) == universe_fingerprint(frame.model_id)
    table = pq.read_table(path)
    pq.write_table(table.slice(0, 3).replace_schema_metadata(table.schema.metadata), path)
    with pytest.raises(RuntimeError, match="model universe mismatch"):
        read_universe(path)


# Process lock: one per run root.
def _hold(root: str, ready, release) -> None:
    with run_lock(Path(root), "download"):
        ready.set()
        release.wait(10)


def test_lock_contention_between_processes_reports_the_owner(tmp_path: Path) -> None:
    # Spawn, not fork: a fork of the test process, which runs library threads, can deadlock.
    context = mp.get_context("spawn")
    ready, release = context.Event(), context.Event()
    holder = context.Process(target=_hold, args=(str(tmp_path), ready, release))
    holder.start()
    try:
        assert ready.wait(60)
        with (
            pytest.raises(LockOccupied, match=f'lock busy: .*{LOCK_NAME}.*"pid": {holder.pid}'),
            run_lock(tmp_path, "parse"),
        ):
            pytest.fail("a contended lock was acquired")
        other = tmp_path / "other"
        with run_lock(other, "parse") as lock:
            assert_run_lock(lock, other)
            with pytest.raises(RuntimeError, match="path mismatch"):
                assert_run_lock(lock, tmp_path)
    finally:
        release.set()
        holder.join(5)
    assert holder.exitcode == 0
    with run_lock(tmp_path, "parse"):
        pass


@pytest.mark.parametrize("failure", [RuntimeError("boom"), KeyboardInterrupt()])
def test_lock_is_released_on_failure_and_never_nested(tmp_path: Path, failure: BaseException) -> None:
    lock = run_lock(tmp_path, "parse")
    with pytest.raises(type(failure)), lock:
        with pytest.raises(RuntimeError, match="nested"):
            lock.__enter__()
        raise failure
    with pytest.raises(RuntimeError, match="not held"):
        assert_run_lock(lock, tmp_path)
    with run_lock(tmp_path, "download"):
        assert json.loads((tmp_path / LOCK_NAME).read_text())["pid"] == os.getpid()


def test_symlinked_lock_file_is_refused(tmp_path: Path) -> None:
    target = tmp_path / "target"
    target.write_text("unchanged")
    (tmp_path / LOCK_NAME).symlink_to(target)
    with pytest.raises(LockOccupied, match="cannot open lock"), run_lock(tmp_path, "parse"):
        pass
    assert target.read_text() == "unchanged"


# SQLite state: transactions, resume and foreign IDs.
@pytest.mark.parametrize("failure", [RuntimeError("boom"), KeyboardInterrupt()])
def test_failed_transaction_rolls_back_every_write(tmp_path: Path, failure: BaseException) -> None:
    path = tmp_path / "download.sqlite"
    seed = [
        {**row, "sample_group": "FULL_UNIVERSE", "concurrency_block": "FULL"}
        for row in models().to_dict("records")
    ]
    with DownloadState(path) as state:
        state.seed(seed[:1])
        with pytest.raises(type(failure)), transaction(state.con):
            state.seed(seed)
            state.update(seed[0]["model_id"], state="DOWNLOADED_UNPARSED")
            raise failure
        assert not state.con.in_transaction
    assert [row[8] for row in rows(path, "downloads")] == ["PENDING"]


def test_coordinates_versions_read_the_commits_still_in_the_wal(tmp_path: Path) -> None:
    # One reader of the download state for the import, the export and the PAE step: an imported
    # v4 file is v4 even while its commit is only in the -wal file of an open writer.
    path = tmp_path / "download.sqlite"
    seed = [
        {**row, "sample_group": "FULL_UNIVERSE", "concurrency_block": "FULL"}
        for row in models().to_dict("records")
    ]
    with DownloadState(path) as state:
        state.seed(seed)
        state.update(seed[0]["model_id"], state="DOWNLOADED_UNPARSED", resolution_mode="IMPORTED_V4")
        assert path.with_name(path.name + "-wal").exists()
        versions = coordinates_versions(path)
    assert versions[seed[0]["model_id"]] == "4"
    assert {versions[row["model_id"]] for row in seed[1:]} == {str(row["model_version"]) for row in seed[1:]}
    assert coordinates_versions(tmp_path / "missing.sqlite") == {}


def test_download_sync_refuses_foreign_ids_without_writing(tmp_path: Path) -> None:
    path = tmp_path / "download.sqlite"
    counts = sync_state(path, download_manifest(models()))
    assert counts == {"PENDING": 4, "TOTAL": 4}
    with DownloadState(path) as state:
        state.update("AF-P0001-F1", state="DOWNLOADED_UNPARSED")
    before = rows(path, "downloads")
    assert sync_state(path, download_manifest(models())) == {
        "DOWNLOADED_UNPARSED": 1,
        "PENDING": 3,
        "TOTAL": 4,
    }
    with pytest.raises(RuntimeError, match="outside the universe"):
        sync_state(path, download_manifest(models(3).assign(model_id=lambda f: f.model_id + "X")))
    assert rows(path, "downloads") == before


def test_interrupted_states_resume(tmp_path: Path) -> None:
    downloads = tmp_path / "download.sqlite"
    sync_state(downloads, download_manifest(models()))
    with DownloadState(downloads) as state:
        state.update("AF-P0001-F1", state="DIRECT_DOWNLOADING")
        state.update("AF-P0002-F1", state="DOWNLOADED_UNPARSED")
        assert state.recover() == 1
        assert state.counts() == {"DIRECT_RETRYABLE_ERROR": 1, "DOWNLOADED_UNPARSED": 1, "PENDING": 2}
    inventory = [
        {"model_id": model_id, "file_exists": True, "discovered_path": f"/cif/{model_id}.cif"}
        for model_id in models().model_id
    ]
    with ParseState(tmp_path / "parse.sqlite") as state:
        state.seed(inventory)
        state.mark_parsing(["AF-P0001-F1", "AF-P0002-F1"], "shard-a")
        state.complete(
            {
                "shard_id": "shard-a",
                "model_path": "m.parquet",
                "worker_pid": 1,
                "models": [{"model_id": "AF-P0001-F1"}],
            }
        )
    # A new run recovers and reseeds: written outputs are kept, interrupted ones parse again.
    with ParseState(tmp_path / "parse.sqlite") as state:
        assert state.recover() == 1
        state.seed(inventory)
        assert state.counts() == {"OUTPUT_WRITTEN": 1, "PENDING": 3}
        assert state.eligible(models().model_id) == ["AF-P0002-F1", "AF-P0003-F1", "AF-P0004-F1"]


def test_failed_parses_are_kept_and_retried_only_on_request(tmp_path: Path) -> None:
    inventory = [
        {"model_id": model_id, "file_exists": True, "discovered_path": f"/cif/{model_id}.cif"}
        for model_id in models().model_id
    ]
    path = tmp_path / "parse.sqlite"
    assert parse_outcome_count(path) == 0
    with ParseState(path) as state:
        state.seed(inventory)
        state.mark_parsing(["AF-P0001-F1", "AF-P0002-F1"], "shard-a")
        state.complete(
            {
                "shard_id": "shard-a",
                "model_path": "m.parquet",
                "backbone_path": "b.parquet",
                "worker_pid": 1,
                "models": [
                    {"model_id": "AF-P0001-F1", "parse_status": "PARSED_WITH_WARNINGS"},
                    {"model_id": "AF-P0002-F1", "parse_status": "PARSE_FAILED", "error_type": "ValueError"},
                ],
            }
        )
    with ParseState(path) as state:
        state.recover()
        state.seed(inventory)
        assert state.counts() == {"OUTPUT_WRITTEN": 1, "PARSE_FAILED": 1, "PENDING": 2}
        assert state.eligible(models().model_id) == ["AF-P0003-F1", "AF-P0004-F1"]
        assert state.eligible(models().model_id, retry_failed=True) == [
            "AF-P0002-F1",
            "AF-P0003-F1",
            "AF-P0004-F1",
        ]
        assert state.prior_outputs(["AF-P0002-F1", "AF-P0003-F1"]) == {
            "m.parquet": {"AF-P0002-F1"},
            "b.parquet": {"AF-P0002-F1"},
        }
    assert parse_outcome_count(path) == 2


def test_parse_state_version_is_the_parser_version() -> None:
    assert PARSE_VERSIONS["pipeline_version"] == parse.PARSER_VERSION
    assert PARSE_VERSIONS["model_schema_version"] == str(parse.MODEL_SCHEMA_VERSION)
    assert PARSE_VERSIONS["backbone_schema_version"] == str(parse.BACKBONE_SCHEMA_VERSION)


def test_parse_state_refuses_other_parser_versions(tmp_path: Path) -> None:
    path = tmp_path / "parse.sqlite"
    ParseState(path).close()
    connection = sqlite3.connect(path)
    with connection:
        connection.execute("UPDATE parse_meta SET value='1' WHERE key='model_schema_version'")
    connection.close()
    with pytest.raises(RuntimeError, match="PARSE_STATE_SCHEMA_MISMATCH"):
        ParseState(path)


# Parse refuses inputs from another universe before writing anything.
def _parse_root(tmp_path: Path) -> tuple[Path, dict]:
    config = {
        "inputs": {
            "model_level": "input/models.parquet",
            "full_download_manifest": "data/parquet/step3_download_manifest.parquet",
            "full_download_state": "state/step3b/full_download_state.sqlite",
            "cif_raw_root": "data/raw/afdb_cif/cif_raw",
        }
    }
    frame = models()
    (tmp_path / "input").mkdir()
    frame.to_parquet(tmp_path / config["inputs"]["model_level"], index=False)
    manifest = download_manifest(frame)
    write_parquet_with_universe(
        manifest,
        tmp_path / config["inputs"]["full_download_manifest"],
        universe_fingerprint(manifest.model_id),
    )
    sync_state(tmp_path / config["inputs"]["full_download_state"], manifest)
    return tmp_path, config


def test_parse_inventory_matches_its_inputs(tmp_path: Path) -> None:
    root, config = _parse_root(tmp_path)
    inventory, summary = parse.build_inventory(root, config)
    assert summary["universe"] == universe_fingerprint(models().model_id)
    assert inventory.file_exists.sum() == 0


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ("ids", "model universe mismatch"),
        ("records", "canonical record mismatch for model_version"),
        ("state", "outside the universe"),
    ],
)
def test_parse_refuses_another_universe_before_any_output(tmp_path: Path, change: str, message: str) -> None:
    root, config = _parse_root(tmp_path)
    inputs = {key: root / value for key, value in config["inputs"].items()}
    frame = models()
    if change == "ids":
        frame.loc[0, "model_id"] = "AF-OTHER-F1"
    elif change == "records":
        frame.loc[0, "model_version"] = "7"
    else:
        # The state still holds a fourth model that the new inputs no longer have.
        frame = frame.iloc[:3]
        write_parquet_with_universe(
            download_manifest(frame), inputs["full_download_manifest"], universe_fingerprint(frame.model_id)
        )
    frame.to_parquet(inputs["model_level"], index=False)
    with pytest.raises(RuntimeError, match=message):
        parse.build_inventory(root, config)
    assert not (root / "data/parquet/step3c_file_inventory.parquet").exists()
    assert not (root / "reports").exists()
