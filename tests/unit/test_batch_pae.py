"""afdb batch pae: the dry run, approval, the run offline, the no-op, resume and the core batch untouched."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from afdb import cli
from afdb.batch import prepare_batch
from afdb.config import sha256_file
from afdb.pae import METADATA_CSV, METADATA_PARQUET, PAE_MANIFEST, pae_url
from test_pae import OfflineAfdb, fast, matrix, pae_document, valid_row, write_step3  # noqa: F401
from test_production_tools import _universe

PAE_ROW = valid_row("AF-P0-F1", 40)
OUTPUTS = (METADATA_PARQUET, METADATA_CSV, PAE_MANIFEST)


def _complete_batch(tmp_path: Path, status: str = "COMPLETE", step3: list[dict] | None = None) -> Path:
    tmp_path.mkdir(parents=True, exist_ok=True)
    universe_path = tmp_path / "universe.parquet"
    _universe(universe_path, 2)
    prepare_batch(universe_path, "b000", 1, 2, tmp_path / "work")
    root = (tmp_path / "work/b000").resolve()
    manifest = root / "batch_manifest.json"
    manifest.write_text(manifest.read_text().replace('"PREPARED"', f'"{status}"'))
    # Step 3C metadata of the batch's two models: one PAE-eligible, one with two chains.
    write_step3(
        root / "data/parquet/step3c_model_metadata.parquet",
        step3 or [PAE_ROW, valid_row("AF-P1-F1", 40, monomer_candidate_strict=False)],
    )
    return root


def _snapshot(root: Path) -> dict:
    return {path: (path.stat().st_size, path.stat().st_mtime_ns) for path in root.rglob("*")}


def _run(root: Path, *options: str) -> int:
    return cli.main(["batch", "pae", "--batch-root", str(root), *options])


def test_batch_pae_dry_run_writes_nothing_and_reports_the_plan(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys
) -> None:
    root = _complete_batch(tmp_path)
    afdb = OfflineAfdb(monkeypatch)
    before = _snapshot(root)
    assert _run(root, "--dry-run") == 0
    assert _snapshot(root) == before and afdb.requests == []
    assert capsys.readouterr().out.splitlines() == [
        "batch b000 PAE: dry run, nothing written and no network",
        "  eligible  1/2 models eligible, excluded {'NOT_STRICT_MONOMER': 1}",
        "  download  1 PAE files to download, 0 already validated, 0 imported with their coordinates "
        "(concurrency 2)",
        "  parse     1 models",
        "  approval  missing: the real run needs --yes",
    ]


def test_batch_pae_needs_a_complete_batch_of_its_own_and_explicit_approval(tmp_path: Path, capsys) -> None:
    prepared = _complete_batch(tmp_path / "a", status="PREPARED")
    assert _run(prepared, "--dry-run") == 3
    assert "not COMPLETE: run afdb batch run first" in capsys.readouterr().out
    root = _complete_batch(tmp_path / "b")
    before = _snapshot(root)
    assert _run(root) == 2
    assert "pass --yes to approve" in capsys.readouterr().out
    assert _snapshot(root) == before
    # Step-3 metadata of other models than the batch's is refused (universe fingerprint).
    other = _complete_batch(tmp_path / "c", step3=[PAE_ROW, valid_row("AF-P9-F1")])
    assert _run(other, "--yes") == 4
    assert "does not hold the models of the batch" in capsys.readouterr().out


@pytest.mark.usefixtures("fast")
def test_batch_pae_runs_offline_is_a_noop_when_complete_and_resumes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys
) -> None:
    root = _complete_batch(tmp_path)
    afdb = OfflineAfdb(monkeypatch)
    afdb.serve(PAE_ROW, pae_document(matrix(40)))
    core = {path: sha256_file(path) for path in root.rglob("*") if path.is_file()}
    assert _run(root, "--yes") == 0
    assert capsys.readouterr().out.splitlines() == [
        "batch b000 PAE: COMPLETE",
        "  eligible  1/2 models eligible, excluded {'NOT_STRICT_MONOMER': 1}",
        "  download  PASS  1 validated (1 downloaded now, 0 already done), 0 failed",
        "  parse     PASS  1 models with PAE metrics",
        f"  outputs   {METADATA_PARQUET}",
        f"            {METADATA_CSV}",
        f"  manifest  {PAE_MANIFEST}",
    ]
    assert afdb.requests == [pae_url("AF-P0-F1", "4")]
    document = json.loads((root / PAE_MANIFEST).read_text())
    assert (document["status"], document["batch_id"], document["afdb_version"]) == (
        "COMPLETE",
        "b000",
        "0.2.0",
    )
    assert document["counts"] == {
        "input_models": 2,
        "eligible_models": 1,
        "excluded_models": 1,
        "exclusion_counts_by_reason": {"NOT_STRICT_MONOMER": 1},
        "pae_models": 1,
        "pae_models_by_version": {"4": 1},
        "download_failed": 0,
        "download_failure_counts_by_reason": {},
    }
    assert document["pae_universe"]["model_count"] == 1
    assert document["parameters"]["max_model_length"] == 1200
    assert document["hashes"] == {
        "pae_metadata_parquet": sha256_file(root / METADATA_PARQUET),
        "pae_metadata_csv": sha256_file(root / METADATA_CSV),
    }
    table = pd.read_parquet(root / METADATA_PARQUET)
    assert table.pae_status.tolist() == ["OK", "EXCLUDED"]
    assert all(sha256_file(path) == digest for path, digest in core.items())  # the core batch is only read
    outputs = {path: sha256_file(root / path) for path in OUTPUTS[:2]}
    # A COMPLETE PAE step is not run again.
    assert _run(root, "--yes") == 0
    assert capsys.readouterr().out.splitlines()[:2] == [
        "batch b000 PAE: already COMPLETE",
        "  counts    1 eligible, 1 with PAE metrics, 0 download failures",
    ]
    # Without pae_manifest.json the dry run reads the download state, and the run resumes: nothing
    # is downloaded, the same tables are written.
    (root / PAE_MANIFEST).unlink()
    before = _snapshot(root)
    assert _run(root, "--dry-run") == 0
    assert "0 PAE files to download, 1 already validated" in capsys.readouterr().out
    assert _snapshot(root) == before
    assert _run(root, "--yes") == 0
    assert (
        "download  PASS  1 validated (0 downloaded now, 1 already done), 0 failed" in capsys.readouterr().out
    )
    assert len(afdb.requests) == 1
    assert {path: sha256_file(root / path) for path in OUTPUTS[:2]} == outputs
    assert all(sha256_file(path) == digest for path, digest in core.items())


@pytest.mark.usefixtures("fast")
def test_batch_pae_stops_on_transient_failures_and_the_next_run_completes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys
) -> None:
    root = _complete_batch(tmp_path)
    afdb = OfflineAfdb(monkeypatch)
    url = afdb.serve(PAE_ROW, pae_document(matrix(40)))
    afdb.script[url] = [503] * 5
    assert _run(root, "--yes") == 5
    out = capsys.readouterr().out
    assert "batch b000 PAE: FAIL (exit 5)" in out
    assert "download  FAIL  RuntimeFailure: 1 PAE downloads failed for a reason that may pass" in out
    assert not any((root / path).exists() for path in OUTPUTS)
    assert _run(root, "--yes") == 0
    assert (
        "download  PASS  1 validated (1 downloaded now, 0 already done), 0 failed" in capsys.readouterr().out
    )
    assert all((root / path).is_file() for path in OUTPUTS)
