"""afdb batch pae: the configs it writes, the dry run, approval, the three steps offline and resume."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
import yaml

from afdb import cli
from afdb.batch import prepare_batch
from afdb.config import ConfigurationError, RuntimeFailure, load_yaml_strict, sha256_file
from afdb.pae import batch as pae_batch
from afdb.pae import direct_pae_url, download, parse, prepare
from test_pae import OfflineAfdb, matrix, pae_document, valid_row, write_step3
from test_production_tools import _universe

ROOT = Path(__file__).resolve().parents[2]
PAE_ROW = valid_row("AF-P0-F1", 40)


def _complete_batch(tmp_path: Path, status: str = "COMPLETE") -> Path:
    tmp_path.mkdir(parents=True, exist_ok=True)
    universe_path = tmp_path / "universe.parquet"
    _universe(universe_path, 2)
    prepare_batch(universe_path, "b000", 1, 2, tmp_path / "work")
    root = (tmp_path / "work/b000").resolve()
    manifest = root / "batch_manifest.json"
    manifest.write_text(manifest.read_text().replace('"PREPARED"', f'"{status}"'))
    # Step 3C metadata: one PAE-eligible model and one with two chains.
    write_step3(
        root / "data/parquet/step3c_model_metadata.parquet",
        [PAE_ROW, valid_row("AF-P1-F1", 40, n_polymer_chains=2, monomer_candidate_strict=False)],
    )
    return root


def _configs(root: Path) -> dict:
    return pae_batch.step4_configs(root, json.loads((root / "batch_manifest.json").read_text()))


def _snapshot(root: Path) -> dict:
    return {path: (path.stat().st_size, path.stat().st_mtime_ns) for path in root.rglob("*")}


def test_batch_pae_configs_are_the_templates_with_the_batch_paths(tmp_path: Path) -> None:
    root = _complete_batch(tmp_path)
    configs = _configs(root)
    assert {stage: path for stage, (path, _) in configs.items()} == {
        "prepare": root / "config/step4_prepare_pae.yaml",
        "download": root / "config/step4_download.yaml",
        "parse": root / "config/step4_parse.yaml",
    }
    # Only the root and the free-disk floor (sized like the CIF download: 1 GB for 2 models) differ.
    for path, document in configs.values():
        template = yaml.safe_load((ROOT / "config/production" / path.name).read_text())
        template["project_root"] = ".."
        if "resources" in template:
            template["resources"]["minimum_free_disk_gb"] = 1
        assert document == template
    assert pae_batch._write_configs(configs, pae_batch.config_states(configs)) == "3 written, 0 unchanged"
    for stage, command in (
        ("prepare", "step4_prepare"),
        ("download", "step4_download"),
        ("parse", "step4_parse"),
    ):
        load_yaml_strict(configs[stage][0], command)
    assert prepare.settings(configs["prepare"][1]) == (
        ("PARSED_OK", "PARSED_WITH_WARNINGS"),
        1200,
        "allow_subset",
    )
    assert pae_batch.config_states(_configs(root)) == dict.fromkeys(configs, "unchanged")
    # A changed config is refused rather than resumed with another identity.
    configs["parse"][0].write_text("# edited\n" + configs["parse"][0].read_text())
    with pytest.raises(ConfigurationError, match="differs from the config"):
        pae_batch.config_states(configs)


def test_batch_pae_dry_run_writes_nothing_and_reports_the_plan(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys
) -> None:
    root = _complete_batch(tmp_path)
    afdb = OfflineAfdb(monkeypatch)
    before = _snapshot(root)
    assert cli.main(["batch", "pae", "--batch-root", str(root), "--dry-run"]) == 0
    assert _snapshot(root) == before and afdb.requests == []
    out = capsys.readouterr().out
    assert "batch b000 PAE: dry run, nothing written and no network" in out
    assert "config/step4_download.yaml (new)" in out
    assert "1/2 models eligible, excluded {'N_POLYMER_CHAINS_NOT_ONE': 1}" in out
    assert "1 PAE files to download, 0 already validated (concurrency 2)" in out
    assert "missing: the real run needs --yes" in out


def test_batch_pae_needs_a_complete_batch_and_explicit_approval(tmp_path: Path, capsys) -> None:
    prepared = _complete_batch(tmp_path / "a", status="PREPARED")
    assert cli.main(["batch", "pae", "--batch-root", str(prepared), "--dry-run"]) == 3
    assert "not COMPLETE: run afdb batch run first" in capsys.readouterr().out
    root = _complete_batch(tmp_path / "b")
    before = _snapshot(root)
    assert cli.main(["batch", "pae", "--batch-root", str(root)]) == 2
    assert "pass --yes to approve" in capsys.readouterr().out
    assert _snapshot(root) == before


def test_batch_pae_without_ijson_points_to_the_extra(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys
) -> None:
    root = _complete_batch(tmp_path)
    monkeypatch.setitem(sys.modules, "ijson", None)
    assert cli.main(["batch", "pae", "--batch-root", str(root), "--dry-run"]) == 2
    assert "pip install 'afdb-curated-structures[pae]'" in capsys.readouterr().out
    config = root / "config/step4_prepare_pae.yaml"
    config.write_text("project_root: ..\n")
    assert cli.main(["step4", "prepare-pae", "--config", str(config), "--dry-run"]) == 2
    assert "pip install 'afdb-curated-structures[pae]'" in capsys.readouterr().err


def test_batch_pae_runs_the_three_steps_offline_and_resumes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys
) -> None:
    root = _complete_batch(tmp_path)
    afdb = OfflineAfdb(monkeypatch)
    afdb.serve(PAE_ROW, pae_document(matrix(40)))
    core = {path: sha256_file(path) for path in root.rglob("*") if path.is_file()}
    assert cli.main(["batch", "pae", "--batch-root", str(root), "--yes"]) == 0
    out = capsys.readouterr().out
    assert out.startswith("batch b000 PAE: COMPLETE\n  configs   PASS  3 written, 0 unchanged\n")
    assert "prepare   PASS  1/2 models eligible, excluded {'N_POLYMER_CHAINS_NOT_ONE': 1} (created)" in out
    assert "download  PASS  1 validated (1 downloaded now, 0 already done), 0 permanent failures" in out
    assert "parse     PASS  1 models with PAE metrics, 0 unavailable, 0 failed" in out
    assert "outputs   data/parquet/step4c_pae_metadata.parquet" in out
    assert afdb.requests == [direct_pae_url("AF-P0-F1", "4")]
    document = json.loads((root / pae_batch.PAE_MANIFEST).read_text())
    assert document["status"] == "COMPLETE" and document["batch_id"] == "b000"
    assert document["counts"] == {
        "input_models": 2,
        "eligible_models": 1,
        "excluded_models": 1,
        "exclusion_counts_by_reason": {"N_POLYMER_CHAINS_NOT_ONE": 1},
        "download_status": "PASS",
        "pae_validated": 1,
        "pae_permanent_failures": 0,
        "parse_status": "PASS",
        "pae_output_written": 1,
        "pae_input_unavailable": 0,
        "pae_parse_failed": 0,
    }
    assert document["pae_universe"]["model_count"] == 1
    assert document["hashes"]["pae_metadata_parquet"] == sha256_file(
        root / pae_batch.OUTPUTS["pae_metadata_parquet"]
    )
    assert all(sha256_file(path) == digest for path, digest in core.items())  # the core batch is only read
    # A COMPLETE PAE step is not run again; without pae_manifest.json every step resumes from its state.
    assert cli.main(["batch", "pae", "--batch-root", str(root), "--yes"]) == 0
    assert "batch b000 PAE: already COMPLETE" in capsys.readouterr().out
    (root / pae_batch.PAE_MANIFEST).unlink()
    assert cli.main(["batch", "pae", "--batch-root", str(root), "--yes"]) == 0
    out = capsys.readouterr().out
    assert (
        "configs   PASS  0 written, 3 unchanged" in out and "models eligible" in out and "(unchanged)" in out
    )
    assert "download  PASS  1 validated (0 downloaded now, 1 already done)" in out
    assert len(afdb.requests) == 1


def test_batch_pae_stops_at_a_failed_step_and_resumes_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys
) -> None:
    root = _complete_batch(tmp_path)
    calls: list = []

    def fake(name: str, report: dict, fail: bool = False):
        def run(config, **kwargs):
            calls.append((name, Path(config).name, kwargs))
            if fail:
                raise RuntimeFailure("PAE download gate FAIL")
            return report

        return run

    eligibility = {
        "input_model_count": 2,
        "eligible_model_count": 1,
        "excluded_model_count": 1,
        "exclusion_counts_by_reason": {"N_POLYMER_CHAINS_NOT_ONE": 1},
    }
    monkeypatch.setattr(
        prepare, "run", fake("prepare", {"action": "CREATED", "step4_eligibility": eligibility})
    )
    monkeypatch.setattr(download, "run", fake("download", {}, fail=True))
    assert cli.main(["batch", "pae", "--batch-root", str(root), "--yes"]) == 5
    assert calls == [
        ("prepare", "step4_prepare_pae.yaml", {}),
        ("download", "step4_download.yaml", {"resume": True, "approved": True}),
    ]
    assert "download  FAIL  RuntimeFailure: PAE download gate FAIL" in capsys.readouterr().out
    assert not (root / pae_batch.PAE_MANIFEST).exists()
    monkeypatch.setattr(
        download,
        "run",
        fake(
            "download",
            {
                "status": "PASS",
                "validated": 1,
                "permanent_failures": 0,
                "metrics": {"successes": 1, "skipped_resume": 0},
            },
        ),
    )
    monkeypatch.setattr(
        parse,
        "run",
        fake(
            "parse",
            {
                "status": "PASS",
                "output_written": 1,
                "input_unavailable": 0,
                "parse_failed": 0,
                "pae_universe": {"model_count": 1},
            },
        ),
    )
    for relative in pae_batch.OUTPUTS.values():
        (root / relative).parent.mkdir(parents=True, exist_ok=True)
        (root / relative).write_bytes(b"output")
    assert cli.main(["batch", "pae", "--batch-root", str(root), "--yes"]) == 0
    assert [call[0] for call in calls] == ["prepare", "download", "prepare", "download", "parse"]
    assert calls[-1][2] == {"resume": True, "approved": True}
    assert "configs   PASS  0 written, 3 unchanged" in capsys.readouterr().out
