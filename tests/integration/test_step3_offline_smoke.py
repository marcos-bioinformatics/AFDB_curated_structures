"""Offline smoke test of `afdb batch run` on seven synthetic models: the real downloader (its
transport copies local files and every network call fails), parser, SQLite states, export,
compaction and completion. Scenarios A-G: a clean run; a rerun and a retry that change nothing;
a download and a parse interrupted and resumed; an identity mismatch caught before any write;
lock contention; two batches with the same logical outputs.
"""

from __future__ import annotations

import hashlib
import json
import multiprocessing
import os
import signal
import socket
import sqlite3
import time
from pathlib import Path
from typing import Any

import httpx
import pandas as pd
import psutil
import pyarrow.parquet as pq
import pytest
import yaml

from afdb import batch, cli, download, parse
from afdb.batch import prepare_batch
from afdb.download import DOWNLOAD_REPORT, LightCifChecker
from afdb.export import PROVENANCE_FILE
from afdb.parse import parse_cif
from afdb.state import run_lock
from afdb.universe import (
    UNIVERSE_SCHEMA_VERSION,
    assert_same_universe,
    read_universe,
    universe_fingerprint,
    write_parquet_with_universe,
)

pytestmark = [pytest.mark.integration, pytest.mark.offline_smoke]

# The evidence of the run (artifact tree, checksums, scenario summaries) goes to tmp_path, or to
# the directory named by AFDB_SMOKE_EVIDENCE_DIR to keep it; never into the checkout.
EVIDENCE_ENV = "AFDB_SMOKE_EVIDENCE_DIR"
LENGTHS = (1, 2, 3, 5, 8, 11, 13)


def _records() -> list[dict[str, Any]]:
    return [
        {
            "model_id": f"AF-QSMK{index:04d}-F1",
            "accession": f"QSMK{index:04d}",
            "model_version": "1",
            "model_start": 1,
            "model_end": length,
            "model_length": length,
        }
        for index, length in enumerate(LENGTHS, start=1)
    ]


def _cif_text(record: dict[str, Any]) -> str:
    model_id = record["model_id"]
    accession = record["accession"]
    length = int(record["model_length"])
    sequence = "A" * length
    lines = [
        f"data_{model_id}",
        f"_entry.id {model_id}",
        f"_struct.entry_id {model_id}",
        "#",
        "loop_",
        "_entity.id",
        "_entity.type",
        "1 polymer",
        "#",
        "loop_",
        "_entity_poly.entity_id",
        "_entity_poly.type",
        "_entity_poly.pdbx_seq_one_letter_code",
        "_entity_poly.pdbx_seq_one_letter_code_can",
        f"1 'polypeptide(L)' '{sequence}' '{sequence}'",
        "#",
        "loop_",
        "_struct_asym.id",
        "_struct_asym.entity_id",
        "A 1",
        "#",
        "loop_",
        "_ma_target_ref_db_details.ordinal_id",
        "_ma_target_ref_db_details.target_entity_id",
        "_ma_target_ref_db_details.db_name",
        "_ma_target_ref_db_details.db_accession",
        "_ma_target_ref_db_details.seq_db_align_begin",
        "_ma_target_ref_db_details.seq_db_align_end",
        f"1 1 UNP {accession} 1 {length}",
        "#",
        # The global pLDDT, which the published metadata carries (cif_qa_global_plddt).
        "loop_",
        "_ma_qa_metric.id",
        "_ma_qa_metric.mode",
        "_ma_qa_metric.name",
        "_ma_qa_metric.type",
        "1 global pLDDT pLDDT",
        "#",
        "loop_",
        "_ma_qa_metric_global.metric_id",
        "_ma_qa_metric_global.metric_value",
        "_ma_qa_metric_global.model_id",
        f"1 {sum(80 + residue % 20 for residue in range(1, length + 1)) / length:.2f} 1",
        "#",
        "loop_",
        "_atom_site.group_PDB",
        "_atom_site.id",
        "_atom_site.type_symbol",
        "_atom_site.label_atom_id",
        "_atom_site.label_alt_id",
        "_atom_site.label_comp_id",
        "_atom_site.label_asym_id",
        "_atom_site.label_entity_id",
        "_atom_site.label_seq_id",
        "_atom_site.Cartn_x",
        "_atom_site.Cartn_y",
        "_atom_site.Cartn_z",
        "_atom_site.occupancy",
        "_atom_site.B_iso_or_equiv",
        "_atom_site.auth_seq_id",
        "_atom_site.auth_asym_id",
        "_atom_site.pdbx_PDB_model_num",
    ]
    atom_id = 1
    for residue in range(1, length + 1):
        base = (residue - 1) * 3.8
        for atom_name, element, dx, dy in (
            ("N", "N", 0.0, 0.0),
            ("CA", "C", 1.3, 0.2),
            ("C", "C", 2.6, 0.0),
            ("O", "O", 3.1, -0.8),
        ):
            lines.append(
                f"ATOM {atom_id} {element} {atom_name} . ALA A 1 {residue} "
                f"{base + dx:.3f} {dy:.3f} 0.000 1.00 {80 + residue % 20:.2f} "
                f"{residue} A 1"
            )
            atom_id += 1
    lines.extend(("#", ""))
    return "\n".join(lines)


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _edit(path: Path, change) -> None:
    document = yaml.safe_load(path.read_text(encoding="utf-8"))
    change(document)
    path.write_text(yaml.safe_dump(document, sort_keys=False), encoding="utf-8")


def _offline_download(config: dict[str, Any]) -> None:
    config["fixed_concurrency"] = 1
    config["resources"]["minimum_free_disk_gb"] = 0
    config["api_fallback"]["enabled"] = False
    config["direct_download"]["max_attempts"] = 1


def _one_model_per_shard(config: dict[str, Any]) -> None:
    config["parallel"].update(default_max_workers_laptop=1, models_per_output_shard=1, max_tasks_per_child=20)


def _create_batch(base: Path) -> tuple[Path, dict[str, Any]]:
    """A batch of the seven synthetic models prepared by afdb batch prepare (base/work/b000), and
    their CIF files, which the local transport serves (base/synthetic_cif_source)."""
    assert not base.exists()
    base.mkdir(parents=True)
    models = pd.DataFrame(_records())
    # The ranked universe of afdb universe: one Foldseek cluster per model.
    models.assign(
        global_rank=range(1, len(models) + 1),
        rep_id=models.model_id,
        entry_id=models.accession,
        n_members=1,
        rep_plddt=95.0,
        avg_plddt=90.0,
    ).to_parquet(base / "universe.parquet", index=False)
    prepare_batch(base / "universe.parquet", "b000", 1, len(models), base / "work")
    root = base / "work/b000"
    _edit(root / "config/step3_download.yaml", _offline_download)
    _edit(root / "config/step3_parse.yaml", _one_model_per_shard)
    fixture_root = base / "synthetic_cif_source"
    fixture_root.mkdir()
    qc = yaml.safe_load((root / "config/step3_parse.yaml").read_text(encoding="utf-8"))["qc"]
    for record in _records():
        data = _cif_text(record).encode("utf-8")
        assert len(data) >= 500
        checker = LightCifChecker(500)
        checker.feed(data)
        checker.finish("chemical/x-mmcif")  # raises unless a plausible CIF
        path = fixture_root / f"{record['model_id']}-model_v{record['model_version']}.cif"
        path.write_bytes(data)
        scalar, _ = parse_cif(path, record, qc)
        assert scalar["parse_status"] == "PARSED_OK"
    return root, universe_fingerprint(models.model_id)


def _manifest(root: Path) -> dict[str, Any]:
    return json.loads((root / "batch_manifest.json").read_text(encoding="utf-8"))


def _batch_run(root: Path, *options: str) -> int:
    return cli.main(["batch", "run", "--batch-root", str(root), *options])


class OfflineGuard:
    def __init__(self, fixture_root: Path):
        self.fixture_root = fixture_root
        self.network_attempts: list[dict[str, str]] = []
        self.copies: list[str] = []
        self.copy_delay_seconds = 0.0
        self.interrupt_after: int | None = None

    def reject(self, *args, **kwargs):
        self.network_attempts.append({"api": "socket/httpx", "args": repr(args)[:300]})
        raise AssertionError("offline smoke forbids every network attempt")

    async def copy_cif(self, client, url, final: Path, config, **_):
        del client, url
        if self.interrupt_after is not None and len(self.copies) >= self.interrupt_after:
            raise KeyboardInterrupt("deterministic interruption after committed local copies")
        if self.copy_delay_seconds:
            time.sleep(self.copy_delay_seconds)
        source = self.fixture_root / final.name
        if not source.is_file():
            raise AssertionError(f"missing synthetic transport fixture: {source}")
        data = source.read_bytes()
        checker = LightCifChecker(int(config["minimum_response_bytes"]))
        checker.feed(data)
        checker.finish("chemical/x-mmcif")
        final.parent.mkdir(parents=True, exist_ok=True)
        part = Path(str(final) + ".part")
        part.write_bytes(data)
        with part.open("rb") as handle:
            os.fsync(handle.fileno())
        os.replace(part, final)
        self.copies.append(final.name)
        return {
            "success": True,
            "http_status": 200,
            "attempts": 1,
            "elapsed_seconds": 0.0,
            "history": [{"attempt": 1, "transport": "synthetic-filesystem"}],
            "retryable_errors": 0,
            "timeouts": 0,
            "http_429": 0,
            "http_5xx": 0,
            "retry_after_seconds": 0.0,
            "request_elapsed_seconds": 0.0,
            "bytes_stored": len(data),
            "sha256": hashlib.sha256(data).hexdigest(),
            "content_type": "chemical/x-mmcif",
            "content_length": str(len(data)),
            "etag": None,
            "last_modified": None,
            "file_write_seconds": 0.0,
            "light_check_seconds": 0.0,
            "local_path": str(final),
        }


def _install_offline_guard(monkeypatch, guard: OfflineGuard) -> None:
    monkeypatch.setattr(download, "stream_cif", guard.copy_cif)
    monkeypatch.setattr(socket.socket, "connect", guard.reject)
    monkeypatch.setattr(socket.socket, "connect_ex", guard.reject)
    monkeypatch.setattr(socket, "create_connection", guard.reject)
    monkeypatch.setattr(httpx.AsyncClient, "send", guard.reject)
    monkeypatch.setattr(httpx.AsyncClient, "request", guard.reject)
    monkeypatch.setattr(httpx.AsyncClient, "get", guard.reject)
    monkeypatch.setattr(httpx.AsyncClient, "stream", guard.reject)


VOLATILE_PARQUET_COLUMNS = {
    "completed_at",
    "download_elapsed_seconds",
    "downloaded_at_utc",
    "file_mtime_ns",
    "parse_elapsed_seconds",
    "parsed_at_utc",
    "started_at",
    # The run provenance of final/provenance.parquet.
    "cif_parse_elapsed_seconds",
    "cif_parsed_at_utc",
}
VOLATILE_SQLITE_COLUMNS = {
    "completed_at",
    "parse_elapsed_seconds",
    "started_at",
    "total_elapsed_seconds",
    "updated_at",
    "worker_pid",
}


def _normalize(value: Any, root: Path) -> Any:
    if isinstance(value, dict):
        return {str(key): _normalize(item, root) for key, item in sorted(value.items())}
    if isinstance(value, (list, tuple)):
        return [_normalize(item, root) for item in value]
    if isinstance(value, Path):
        value = str(value)
    if isinstance(value, str):
        return value.replace(str(root), "<ROOT>")
    if hasattr(value, "tolist"):
        converted = value.tolist()
        if isinstance(converted, (dict, list, tuple)):
            return _normalize(converted, root)
    missing = pd.isna(value)
    if isinstance(missing, bool) and missing:
        return None
    if hasattr(value, "item"):
        return value.item()
    return value


def _identity_observation(
    artifact: str,
    path: Path,
    identity: dict[str, Any],
    expected: dict[str, Any],
    root: Path,
) -> dict[str, Any]:
    assert_same_universe(expected, identity, f"offline smoke universe {artifact}")
    assert identity["schema_version"] == UNIVERSE_SCHEMA_VERSION
    assert identity["model_count"] == 7
    return {
        "artifact": artifact,
        "path": str(path.relative_to(root)),
        "schema_version": identity["schema_version"],
        "model_count": identity["model_count"],
        "sha256": identity["sha256"],
    }


def _identity_propagation_summary(root: Path, expected: dict[str, Any]) -> dict[str, Any]:
    # The fingerprint lives in Parquet metadata and JSON manifests; SQLite state carries none.
    # Every model is active, so the active universe of the export is the batch universe too.
    def json_universe(path: Path) -> dict[str, Any]:
        return json.loads(path.read_text(encoding="utf-8"))["universe"]

    observations = []
    explicit = (
        ("batch_manifest", root / "batch_manifest.json", json_universe),
        ("step2_parquet", root / "input/step2_member_models.parquet", read_universe),
        ("step3_download_parquet", root / "data/parquet/step3_download_manifest.parquet", read_universe),
        ("step3_download_json_manifest", root / "data/manifests/step3_download_manifest.json", json_universe),
        ("step3_parse_parquet", root / "data/parquet/step3c_model_metadata.parquet", read_universe),
        ("active_metadata_parquet", root / "final/afdb_cif_only_model_metadata_full.parquet", read_universe),
    )
    explicit_paths = set()
    for artifact, path, reader in explicit:
        assert path.is_file(), path
        identity = reader(path)
        observations.append(_identity_observation(artifact, path, identity, expected, root))
        explicit_paths.add(path)

    absences = []
    candidates = []
    for directory in (
        root / "data/manifests",
        root / "reports",
        root / "provenance",
        root / "data/provenance",
    ):
        if directory.is_dir():
            candidates.extend(directory.rglob("step3*.json"))
    for path in sorted(set(candidates)):
        if path in explicit_paths:
            continue
        document = json.loads(path.read_text(encoding="utf-8"))
        identity = document.get("universe") if isinstance(document, dict) else None
        artifact = f"step3_json:{path.relative_to(root)}"
        if isinstance(identity, dict):
            observations.append(_identity_observation(artifact, path, identity, expected, root))
        else:
            absences.append(
                {
                    "artifact": artifact,
                    "path": str(path.relative_to(root)),
                    "identity_status": "NOT_PUBLISHED_BY_DESIGN",
                }
            )
    return {
        "status": "PASS",
        "artifacts_checked": observations,
        "summaries_without_identity": absences,
    }


def _logical_parquet_summary(root: Path) -> dict[str, Any]:
    result = {}
    for path in sorted(root.rglob("*.parquet")):
        relative = str(path.relative_to(root))
        frame = pd.read_parquet(path)
        excluded = sorted(set(frame.columns) & VOLATILE_PARQUET_COLUMNS)
        frame = frame.drop(columns=excluded)
        sort_columns = [name for name in ("model_id", "accession") if name in frame]
        if sort_columns:
            frame = frame.sort_values(sort_columns, kind="stable", na_position="last")
        records = _normalize(frame.to_dict("records"), root)
        encoded = json.dumps(records, sort_keys=True, separators=(",", ":"), default=str)
        result[relative] = {
            "rows": len(frame),
            "columns": list(frame.columns),
            "schema": str(pq.read_schema(path)),
            "excluded_volatile_columns": excluded,
            "logical_sha256": hashlib.sha256(encoded.encode()).hexdigest(),
        }
    return result


def _logical_sqlite_summary(root: Path) -> dict[str, Any]:
    result = {}
    for relative, table in (
        ("state/step3b/full_download_state.sqlite", "downloads"),
        ("state/step3c/parse_state.sqlite", "parses"),
    ):
        path = root / relative
        connection = sqlite3.connect(path)
        connection.row_factory = sqlite3.Row
        try:
            rows = []
            for row in connection.execute(f"SELECT * FROM {table} ORDER BY model_id"):
                rows.append(
                    _normalize(
                        {key: row[key] for key in row.keys() if key not in VOLATILE_SQLITE_COLUMNS},  # noqa: SIM118  a sqlite3.Row iterates over its values
                        root,
                    )
                )
            result[relative] = {
                "rows": len(rows),
                "state_counts": dict(
                    connection.execute(f"SELECT state,count(*) FROM {table} GROUP BY state")
                ),
                "excluded_volatile_columns": sorted(VOLATILE_SQLITE_COLUMNS),
                "logical_rows": rows,
            }
        finally:
            connection.close()
    return result


def _raw_snapshot(root: Path) -> dict[str, dict[str, Any]]:
    base = root / "data/raw/afdb_cif/cif_raw"
    return {
        str(path.relative_to(base)): {"sha256": _sha256(path), "mtime_ns": path.stat().st_mtime_ns}
        for path in sorted(base.rglob("*.cif"))
    }


def _published_files(root: Path) -> dict[str, str]:
    """sha256 of the files of final/ that two runs of the batch must write byte for byte: all but
    the run provenance."""
    final = root / "final"
    return {
        str(path.relative_to(final)): _sha256(path)
        for path in sorted(final.rglob("*"))
        if path.is_file() and path.name != PROVENANCE_FILE
    }


def _operational_snapshot(root: Path) -> dict[str, dict[str, Any]]:
    def is_step3_artifact(relative: Path) -> bool:
        value = relative.as_posix()
        return (
            (value.startswith("data/manifests/") and relative.name.startswith("step3"))
            or (value.startswith("data/parquet/") and relative.name.startswith("step3"))
            or value.startswith("data/raw/afdb_cif/")
            or (value.startswith("data/exports/") and relative.name.startswith("step3"))
            or value.startswith("state/step3b/")
            or value.startswith("state/step3c/")
            or (value.startswith("reports/") and relative.name.startswith("step3"))
            or (value.startswith("logs/") and relative.name.startswith("step3"))
        )

    return {
        str(path.relative_to(root)): {
            "exists": True,
            "size": path.stat().st_size,
            "sha256": _sha256(path),
            "mtime_ns": path.stat().st_mtime_ns,
        }
        for path in sorted(root.rglob("*"))
        if path.is_file() and path.name != ".afdb-step3.lock" and is_step3_artifact(path.relative_to(root))
    }


def _state_count(path: Path, table: str, state: str) -> int:
    if not path.is_file():
        return 0
    connection = sqlite3.connect(path)
    try:
        try:
            return int(
                connection.execute(f"SELECT count(*) FROM {table} WHERE state=?", (state,)).fetchone()[0]
            )
        except sqlite3.OperationalError:
            return 0
    finally:
        connection.close()


def _recorded_worker_pids(root: Path) -> set[int]:
    path = root / "state/step3c/parse_state.sqlite"
    if not path.is_file():
        return set()
    connection = sqlite3.connect(path)
    try:
        return {
            int(row[0])
            for row in connection.execute(
                "SELECT DISTINCT worker_pid FROM parses WHERE worker_pid IS NOT NULL"
            )
        }
    finally:
        connection.close()


def _lock_is_available(root: Path) -> bool:
    try:
        with run_lock(root, "offline-smoke-probe"):
            return True
    except Exception:
        return False


def _cli_process(argv: list[str], queue=None, *, new_session: bool = False) -> None:
    if new_session:
        os.setsid()
    exit_code = cli.main(argv)
    if queue is not None:
        queue.put(exit_code)


def _hold_lock(root: Path, ready, release) -> None:
    with run_lock(root, "offline-smoke-contention"):
        ready.set()
        release.wait(20)


def _run_clean(base: Path, monkeypatch) -> tuple[Path, dict[str, Any], OfflineGuard]:
    root, identity = _create_batch(base)
    guard = OfflineGuard(base / "synthetic_cif_source")
    _install_offline_guard(monkeypatch, guard)
    assert _batch_run(root) == 0
    manifest = _manifest(root)
    assert (manifest["status"], manifest["training_model_count"], manifest["excluded_count"]) == (
        "COMPLETE",
        7,
        0,
    )
    final_identity = read_universe(root / "data/parquet/step3c_model_metadata.parquet")
    assert_same_universe(identity, final_identity, "offline smoke Step 3C final output")
    assert len(guard.copies) == 7
    return root, identity, guard


def _write_evidence(
    evidence_root: Path,
    canonical_root: Path,
    identity: dict[str, Any],
    identity_propagation: dict[str, Any],
    network_attempts: list[dict[str, str]],
    matrix: dict[str, Any],
    interruption: dict[str, Any],
    mismatch: dict[str, Any],
    contention: dict[str, Any],
    run_a: dict[str, Any],
    run_b: dict[str, Any],
) -> None:
    evidence_root.mkdir(parents=True, exist_ok=True)
    for old in evidence_root.iterdir():
        if old.is_file():
            old.unlink()
    tree, checksums = [], []
    for path in sorted(canonical_root.rglob("*")):
        if not path.is_file() or path.name.endswith(("-wal", "-shm")):
            continue
        relative = str(path.relative_to(canonical_root))
        tree.append(f"{path.stat().st_size:10d}  {relative}")
        checksums.append(f"{_sha256(path)}  {relative}")
    (evidence_root / "artifact_tree.txt").write_text("\n".join(tree) + "\n", encoding="utf-8")
    (evidence_root / "artifact_checksums.txt").write_text("\n".join(checksums) + "\n", encoding="utf-8")
    _write_json(evidence_root / "execution_matrix.json", matrix)
    _write_json(evidence_root / "canonical_run_a.json", run_a)
    _write_json(evidence_root / "canonical_run_b.json", run_b)
    _write_json(evidence_root / "sqlite_logical_summary.json", _logical_sqlite_summary(canonical_root))
    _write_json(evidence_root / "parquet_logical_summary.json", _logical_parquet_summary(canonical_root))
    _write_json(
        evidence_root / "network_attempts.json",
        {"count": len(network_attempts), "attempts": network_attempts},
    )
    _write_json(evidence_root / "interruption_resume_summary.json", interruption)
    _write_json(evidence_root / "identity_mismatch_summary.json", mismatch)
    _write_json(evidence_root / "contention_summary.json", contention)
    _write_json(evidence_root / "identity_propagation_summary.json", identity_propagation)
    _write_json(
        evidence_root / "smoke_summary.json",
        {
            "status": "PASS",
            "scenarios_passed": list("ABCDEFG"),
            "universe_schema_version": UNIVERSE_SCHEMA_VERSION,
            "model_count": 7,
            "universe_sha256": identity["sha256"],
            "identity_artifacts_checked": len(identity_propagation["artifacts_checked"]),
            "summaries_without_identity": len(identity_propagation["summaries_without_identity"]),
            "network_attempt_count": len(network_attempts),
            "surviving_processes": 0,
            "active_locks": 0,
        },
    )


def test_batch_run_offline_smoke_matrix(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("PYTHONWARNINGS", "ignore:resource_tracker:UserWarning")
    context = multiprocessing.get_context("fork")
    matrix: dict[str, Any] = {}
    all_guards: list[OfflineGuard] = []

    # A. afdb batch run end to end: real downloader state, Parquet, Gemmi and CIF parser, export,
    # compaction and completion.
    root_a, identity, guard_a = _run_clean(tmp_path / "run_a", monkeypatch)
    all_guards.append(guard_a)
    prepared = read_universe(root_a / "data/parquet/step3_download_manifest.parquet")
    parsed = pd.read_parquet(root_a / "data/parquet/step3c_model_metadata.parquet")
    assert len(parsed) == parsed.model_id.nunique() == 7
    assert prepared == identity
    identity_propagation = _identity_propagation_summary(root_a, identity)
    assert len(identity_propagation["artifacts_checked"]) >= 7
    matrix["A_clean_end_to_end"] = {"status": "PASS", "downloaded": 7, "parsed": 7, "active": 7}

    # B. A rerun changes nothing: a COMPLETE batch is not run again, and a retry without failures
    # reuses every terminal download and parse record and writes the same outputs.
    raw_before = _raw_snapshot(root_a)
    parquet_before = _logical_parquet_summary(root_a)
    published_before = _published_files(root_a)
    copies_before = len(guard_a.copies)
    assert _batch_run(root_a) == 0
    assert _batch_run(root_a, "--retry-failed") == 0
    assert _manifest(root_a)["status"] == "COMPLETE"
    assert len(guard_a.copies) == copies_before
    assert _raw_snapshot(root_a) == raw_before
    assert _logical_parquet_summary(root_a) == parquet_before
    assert _published_files(root_a) == published_before
    retried = json.loads((root_a / DOWNLOAD_REPORT).read_text(encoding="utf-8"))["runs"][-1]
    assert (
        retried["retry_failed"],
        retried["metrics"]["attempted"],
        retried["metrics"]["resume_skipped"],
    ) == (
        True,
        0,
        7,
    )
    assert (
        _state_count(root_a / "state/step3b/full_download_state.sqlite", "downloads", "DOWNLOADED_UNPARSED")
        == 7
    )
    assert _state_count(root_a / "state/step3c/parse_state.sqlite", "parses", "OUTPUT_WRITTEN") == 7
    matrix["B_idempotent_rerun"] = {
        "status": "PASS",
        "new_copies": 0,
        "reused_downloads": 7,
        "reused_parses": 7,
    }

    # C. The download is interrupted after exactly three completed local copies; the same
    # command resumes it and completes the batch.
    base_c = tmp_path / "run_c"
    root_c, _ = _create_batch(base_c)
    guard_c = OfflineGuard(base_c / "synthetic_cif_source")
    guard_c.interrupt_after = 3
    _install_offline_guard(monkeypatch, guard_c)
    all_guards.append(guard_c)
    download_state = root_c / "state/step3b/full_download_state.sqlite"
    assert _batch_run(root_c) == 130
    assert _state_count(download_state, "downloads", "DOWNLOADED_UNPARSED") == 3
    first_three = _raw_snapshot(root_c)
    assert len(first_three) == 3 and _lock_is_available(root_c)
    assert _manifest(root_c)["status"] == "PREPARED"
    copies_at_interrupt = len(guard_c.copies)
    guard_c.interrupt_after = None
    assert _batch_run(root_c) == 0
    assert len(guard_c.copies) - copies_at_interrupt == 4 and len(_raw_snapshot(root_c)) == 7
    assert all(_raw_snapshot(root_c)[name] == value for name, value in first_three.items())
    assert _manifest(root_c)["status"] == "COMPLETE"
    matrix["C_download_interrupt_resume"] = {
        "status": "PASS",
        "completed_before_interrupt": 3,
        "reused_after_resume": 3,
    }

    # D. The parser workers of a batch run are interrupted with SIGINT after committed SQLite
    # progress; the same command resumes the parse and completes the batch.
    base_d = tmp_path / "run_d"
    root_d, _ = _create_batch(base_d)
    guard_d = OfflineGuard(base_d / "synthetic_cif_source")
    _install_offline_guard(monkeypatch, guard_d)
    all_guards.append(guard_d)
    # The download stage alone first, so that the run below spends its time in the parse.
    assert batch._download(root_d, _manifest(root_d)) == "7 downloaded, 0 permanent failures"
    original_parse_cif = parse.parse_cif

    def slow_real_parse(*args, **kwargs):
        time.sleep(0.2)
        return original_parse_cif(*args, **kwargs)

    monkeypatch.setattr(parse, "parse_cif", slow_real_parse)
    parse_process = context.Process(
        target=_cli_process,
        args=(["batch", "run", "--batch-root", str(root_d)],),
        kwargs={"new_session": True},
    )
    parse_process.start()
    parse_state = root_d / "state/step3c/parse_state.sqlite"
    deadline = time.monotonic() + 20
    committed_before_interrupt = 0
    while time.monotonic() < deadline:
        committed_before_interrupt = _state_count(parse_state, "parses", "OUTPUT_WRITTEN")
        if committed_before_interrupt >= 2:
            break
        time.sleep(0.05)
    assert 2 <= committed_before_interrupt < 7
    os.killpg(parse_process.pid, signal.SIGINT)
    time.sleep(0.02)
    if parse_process.is_alive():
        os.killpg(parse_process.pid, signal.SIGTERM)
    parse_process.join(15)
    if parse_process.is_alive():
        parse_process.terminate()
        parse_process.join(5)
    assert not parse_process.is_alive() and _lock_is_available(root_d)
    connection = sqlite3.connect(parse_state)
    confirmed_paths = []
    interrupted_worker_pids = set()
    try:
        confirmed_rows = connection.execute(
            "SELECT model_output_path,backbone_output_path,worker_pid FROM parses "
            "WHERE state='OUTPUT_WRITTEN'"
        ).fetchall()
        for model_path, backbone_path, worker_pid in confirmed_rows:
            assert model_path and backbone_path
            confirmed_paths.extend((Path(model_path), Path(backbone_path)))
            if worker_pid:
                interrupted_worker_pids.add(int(worker_pid))
    finally:
        connection.close()
    terminal_after_interrupt = len(confirmed_rows)
    assert committed_before_interrupt <= terminal_after_interrupt < 7
    assert _manifest(root_d)["status"] == "PREPARED"
    prior_shards = {
        str(path.relative_to(root_d)): {
            "sha256": _sha256(path),
            "mtime_ns": path.stat().st_mtime_ns,
        }
        for path in confirmed_paths
    }
    assert len(prior_shards) == terminal_after_interrupt * 2
    monkeypatch.setattr(parse, "parse_cif", original_parse_cif)
    assert _batch_run(root_d) == 0
    assert _state_count(parse_state, "parses", "OUTPUT_WRITTEN") == 7
    assert _manifest(root_d)["status"] == "COMPLETE"
    assert all(not psutil.pid_exists(pid) for pid in interrupted_worker_pids)
    for relative, value in prior_shards.items():
        path = root_d / relative
        assert _sha256(path) == value["sha256"] and path.stat().st_mtime_ns == value["mtime_ns"]
    matrix["D_parse_interrupt_resume"] = {
        "status": "PASS",
        "signal": "SIGINT followed by SIGTERM to stop executor cleanup",
        "committed_before_interrupt": terminal_after_interrupt,
        "reused_after_resume": terminal_after_interrupt,
    }

    # E. Same IDs but changed record metadata: the parse stage fails before any operational
    # write.
    operational_before = _operational_snapshot(root_a)
    changed_models = pd.DataFrame(_records())
    changed_models.loc[0, "model_version"] = "2"
    changed_identity = universe_fingerprint(changed_models.model_id)
    assert changed_identity == identity
    write_parquet_with_universe(
        changed_models, root_a / "input/step2_member_models.parquet", changed_identity
    )
    with pytest.raises(RuntimeError, match="canonical record mismatch for model_version") as mismatch_error:
        batch._parse(root_a, _manifest(root_a))
    assert _operational_snapshot(root_a) == operational_before
    matrix["E_identity_mismatch"] = {
        "status": "PASS",
        "error": f"{mismatch_error.type.__name__}: {mismatch_error.value}",
        "universe_equal": True,
        "records_equal": False,
    }

    # F. A separate process owns the real lock; the batch run fails at its download stage before
    # any write, with the lock exit code.
    base_f = tmp_path / "run_f"
    root_f, _ = _create_batch(base_f)
    guard_f = OfflineGuard(base_f / "synthetic_cif_source")
    _install_offline_guard(monkeypatch, guard_f)
    all_guards.append(guard_f)
    ready, release = context.Event(), context.Event()
    lock_process = context.Process(target=_hold_lock, args=(root_f, ready, release))
    lock_process.start()
    assert ready.wait(10)
    before_contention = _operational_snapshot(root_f)
    contention_exit = _batch_run(root_f)
    assert contention_exit == 6 and _operational_snapshot(root_f) == before_contention
    release.set()
    lock_process.join(10)
    assert not lock_process.is_alive() and _lock_is_available(root_f)
    assert _batch_run(root_f) == 0
    matrix["F_integrated_contention"] = {"status": "PASS", "contender_exit": 6, "post_release_exit": 0}

    # G. Two clean batches produce equivalent normalized logical state and the same published
    # files.
    root_g1, identity_g1, guard_g1 = _run_clean(tmp_path / "run_g1", monkeypatch)
    root_g2, identity_g2, guard_g2 = _run_clean(tmp_path / "run_g2", monkeypatch)
    all_guards.extend((guard_g1, guard_g2))
    raw_g1 = {name: value["sha256"] for name, value in _raw_snapshot(root_g1).items()}
    raw_g2 = {name: value["sha256"] for name, value in _raw_snapshot(root_g2).items()}
    parquet_g1, parquet_g2 = _logical_parquet_summary(root_g1), _logical_parquet_summary(root_g2)
    sqlite_g1, sqlite_g2 = _logical_sqlite_summary(root_g1), _logical_sqlite_summary(root_g2)
    assert identity_g1 == identity_g2 and raw_g1 == raw_g2
    assert parquet_g1 == parquet_g2 and sqlite_g1 == sqlite_g2
    assert _published_files(root_g1) == _published_files(root_g2)
    matrix["G_cross_root_reproducibility"] = {
        "status": "PASS",
        "roots_compared": 2,
        "volatile_parquet_columns": sorted(VOLATILE_PARQUET_COLUMNS),
        "volatile_sqlite_columns": sorted(VOLATILE_SQLITE_COLUMNS),
        "absolute_paths": "replaced with <ROOT>",
        "published_files": "byte-identical, except final/provenance.parquet",
    }

    assert all(not guard.network_attempts for guard in all_guards)
    roots = (root_a, root_c, root_d, root_f, root_g1, root_g2)
    assert all(_lock_is_available(root) for root in roots)
    assert not parse_process.is_alive() and not lock_process.is_alive()
    recorded_worker_pids = set().union(*(_recorded_worker_pids(root) for root in roots))
    assert all(not psutil.pid_exists(pid) for pid in recorded_worker_pids)
    interruption = {
        "status": "PASS",
        "download": {
            "mechanism": "KeyboardInterrupt injected by the local transport after the third committed copy",
            "completed": 3,
            "reused": 3,
        },
        "parse": {
            "mechanism": "SIGINT to the process group of an isolated afdb batch run, "
            "followed by SIGTERM to stop executor cleanup",
            "committed": terminal_after_interrupt,
            "reused": terminal_after_interrupt,
            "orphan_workers": 0,
        },
    }
    mismatch = {"status": "PASS", **matrix["E_identity_mismatch"], "operational_outputs_unchanged": True}
    contention = {"status": "PASS", **matrix["F_integrated_contention"], "outputs_before_preflight": 0}
    run_a = {
        "status": "PASS",
        "identity": identity_g1,
        "raw_sha256": raw_g1,
        "parquet": parquet_g1,
        "sqlite": sqlite_g1,
    }
    run_b = {
        "status": "PASS",
        "identity": identity_g2,
        "raw_sha256": raw_g2,
        "parquet": parquet_g2,
        "sqlite": sqlite_g2,
    }
    network_attempts = [attempt for guard in all_guards for attempt in guard.network_attempts]
    _write_evidence(
        Path(os.environ.get(EVIDENCE_ENV) or tmp_path / "evidence"),
        root_g1,
        identity,
        identity_propagation,
        network_attempts,
        matrix,
        interruption,
        mismatch,
        contention,
        run_a,
        run_b,
    )
