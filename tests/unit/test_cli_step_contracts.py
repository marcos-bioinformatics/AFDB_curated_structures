from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def test_mmcif_semicolon_fix_is_preserved() -> None:
    from afdb.geometry import normalize_sequence

    assert normalize_sequence(";\nABC\n;") == "ABC"
    assert normalize_sequence("A;B") == "A;B"


def test_production_yamls_have_one_relative_root() -> None:
    # No Step 3 configs: afdb batch prepare writes them into each batch (afdb.batch).
    yamls = sorted((ROOT / "config/production").glob("*.yaml"))
    assert [p.name for p in yamls] == [
        "cif_only_template.yaml",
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
