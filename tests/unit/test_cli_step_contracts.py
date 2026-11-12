from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def test_mmcif_semicolon_fix_is_preserved() -> None:
    from afdb.geometry import normalize_sequence

    assert normalize_sequence(";\nABC\n;") == "ABC"
    assert normalize_sequence("A;B") == "A;B"


def test_canonical_step4_contract_paths() -> None:
    prepare = (ROOT / "config/production/step4_prepare_pae.yaml").read_text()
    download = (ROOT / "config/production/step4_download.yaml").read_text()
    parse = (ROOT / "config/production/step4_parse.yaml").read_text()
    assert "data/parquet/step4b_pre_pae_eligible_models.parquet" in prepare
    assert all(
        "data/manifests/step4b_pae_full_manifest.parquet" in text for text in (prepare, download, parse)
    )
    assert "data/parquet/step4b_pae_full_download_results.parquet" in download
    assert "data/parquet/step4b_pae_full_download_results.parquet" in parse


def test_production_yamls_have_one_relative_root() -> None:
    # No Step 3 configs: afdb batch prepare writes them into each batch (afdb.batch).
    yamls = sorted((ROOT / "config/production").glob("*.yaml"))
    assert [p.name for p in yamls] == [
        "cif_only_template.yaml",
        "step4_download.yaml",
        "step4_parse.yaml",
        "step4_prepare_pae.yaml",
    ]
    template = ROOT / "config/production/cif_only_template.yaml"
    assert "project_root:" not in template.read_text()
    for path in yamls:
        if path == template:
            continue
        text = path.read_text()
        assert text.count("project_root:") == 1
        assert "project_root: ../.." in text
        assert not any(token in text for token in ["AFDB" + "_" + "PILOT", "afdb" + "_" + "pilot"])
