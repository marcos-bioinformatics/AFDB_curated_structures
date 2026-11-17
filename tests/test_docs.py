"""The command line, the documentation and the examples agree with the code."""

from __future__ import annotations

import json
import re
import subprocess
import tomllib
from pathlib import Path

import pyarrow.parquet as pq
import pytest

from afdb import cli, pae
from afdb.common import SCHEMAS
from afdb.parse import BACKBONE
from conftest import REAL, pae_document
from test_finalize import complete
from test_pae import pae_name

ROOT = Path(__file__).resolve().parents[1]
ABOUT = """> **About this project.** afdb-curated-structures is an independent, personal
> project. The idea was inspired by the AlphaFold DB clusters paper
> (Barrio-Hernández et al., 2023). After reading it, I began exploring
> AlphaFold DB v6 and its Foldseek cluster manifests in R. That exploration
> led to the first concrete plan: work with a sensible number of Foldseek
> clusters, filter them, and take representatives from the filtered clusters,
> keeping only high-quality models. The idea grew over the summer of 2026.
> I then implemented it as a fuller version ready to share,
> with added features such as PAE extraction. The curation decisions are
> mine and draw on my experience preparing data to train models. Each change was
> checked against fixed
> reference runs and a test suite, so that the code does what the design asks."""


def documented() -> dict[str, set[str]]:
    """The column names in the first cell of every table row of docs/COLUMNS.md, by section."""
    sections: dict[str, set[str]] = {}
    for line in (ROOT / "docs/COLUMNS.md").read_text().splitlines():
        if line.startswith("#"):
            current = sections.setdefault(line.lstrip("# "), set())
        elif line.startswith("| `"):
            current.update(re.findall(r"`([A-Za-z0-9_]+)`", line.split(" | ")[0]))
    return sections


def test_the_help_lists_the_six_steps(capsys) -> None:
    with pytest.raises(SystemExit):
        cli.main(["--help"])
    text = capsys.readouterr().out
    for step in ("afdb select", "afdb universe", "afdb batch prepare", "afdb finalize", "afdb pae"):
        assert step in text
    assert "6 lock held" in text
    listed = re.findall(r"^    (\w+) ", text, re.M)
    assert listed == ["select", "universe", "batch", "finalize", "pae"]
    with pytest.raises(SystemExit) as usage:
        cli.main(["batch", "run"])
    assert usage.value.code == 2


def test_columns_md_documents_every_column(universe: Path, afdb, tmp_path: Path) -> None:
    from afdb.finalize import finalize

    finalize(complete(universe, afdb, tmp_path / "work"), universe, tmp_path / "ds")
    afdb.files.update({pae_name(a): pae_document(n) for a, n in REAL.items()})
    pae.run(tmp_path / "ds")
    sections = documented()
    universe_columns = set(pq.read_schema(universe).names)
    assert sections["Universe"] == universe_columns
    quality = set().union(*(sections[name] for name in ("Integrity", "Confidence", "Shape and packing",
                                                         "Secondary structure")))  # fmt: skip
    models = set(pq.read_schema(tmp_path / "ds/models.parquet").names)
    assert sections["Dataset"] | quality == models - universe_columns and not sections["Dataset"] & quality
    assert sections["Backbones"] == set(BACKBONE.names)
    assert sections["PAE table"] == set(pq.read_schema(tmp_path / "ds/pae.parquet").names)


def test_the_readme_keeps_its_about_paragraph_and_the_citations() -> None:
    readme = (ROOT / "README.md").read_text()
    assert ABOUT in readme and len(readme.splitlines()) <= 230
    assert len((ROOT / "docs/OPERATIONS.md").read_text().splitlines()) <= 210
    for path in ("README.md", "NOTICE", "CITATION.cff"):
        text = (ROOT / path).read_text()
        assert "Foldseek" in text and "Barrio-Hern" in text, path
    project = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
    dependencies = " ".join(project["dependencies"]).lower() + (ROOT / "environment.yml").read_text().lower()
    assert "foldseek" not in dependencies and "mmseqs" not in dependencies
    assert project["dynamic"] == ["version"] and project["scripts"] == {"afdb": "afdb.cli:main"}


def test_the_examples_are_files_of_this_version(universe: Path, afdb, tmp_path: Path) -> None:
    from afdb.finalize import finalize

    examples = ROOT / "examples"
    files = [path for path in examples.rglob("*") if path.is_file()]
    assert sum(path.stat().st_size for path in files) < 2_000_000
    assert all(b"/home/" not in path.read_bytes() for path in files)
    for path, kind in (
        ("b000/batch.json", "batch"),
        ("dataset/dataset.json", "dataset"),
        ("dataset/pae.json", "pae"),
    ):
        document = json.loads((examples / path).read_text())
        assert document["schema_version"] == SCHEMAS[kind] and "dirty" not in json.dumps(document)
    finalize(complete(universe, afdb, tmp_path / "work"), universe, tmp_path / "ds")
    for name in ("models.parquet", "backbones/part-00000.parquet"):
        sample = (
            examples / "dataset" / name.replace(".parquet", ".first20.parquet" if "/" in name else ".parquet")
        )
        assert pq.read_schema(sample).names == pq.read_schema(tmp_path / "ds" / name).names
    assert pq.read_schema(examples / "dataset/pae.parquet").names == pae.SCHEMA.names


def test_exit_codes_130_and_5_and_the_default_provenance(monkeypatch, capsys) -> None:
    from afdb import universe
    from afdb.common import provenance

    def interrupted(*args, **kwargs):
        raise KeyboardInterrupt

    def broken(*args, **kwargs):
        raise RuntimeError("boom")

    argv = ["select", "--source-dir", "a", "--output-dir", "b", "--downloaded-on", "2026-11-15"]
    for handler, code in ((interrupted, 130), (broken, 5)):
        monkeypatch.setattr(universe, "select", handler)
        assert cli.main(argv) == code
    assert "Traceback" in capsys.readouterr().err  # an unexpected failure shows where it was
    described = subprocess.run(
        ["git", "describe", "--always", "--dirty"], cwd=ROOT, capture_output=True, text=True
    )
    if described.returncode:
        pytest.skip("not a git checkout")
    assert provenance() == {"afdb_version": "1.0.0", "source_commit": described.stdout.strip()}
    assert provenance("abc")["source_commit"] == "abc"
