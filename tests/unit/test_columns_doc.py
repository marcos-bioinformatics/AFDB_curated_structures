"""docs/COLUMNS.md documents every column of the model metadata and of the backbone rows, and
nothing else. The real models are the AFDB v6 fixtures of tests/data (CC-BY-4.0).
"""

from __future__ import annotations

import re
from pathlib import Path

import pyarrow.parquet as pq

from afdb.export import COMPACT_COLUMNS, PARSE_FAILURE_COLUMNS, PROVENANCE_COLUMNS
from afdb.parse import derive_model_fields, parse_batch, read_shards
from afdb.universe import MODEL_RECORD_FIELDS

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "tests/data"
REAL = {"AF-A0A6S6UDU5-F1": 41, "AF-A0A955ITB9-F1": 49, "AF-K5DDD0-F1": 45}
QC = {"ca_contact_cutoff_angstrom": 8.0, "ca_contact_min_sequence_separation": 3}


def _documented() -> dict[str, set[str]]:
    """The column names of the first cell of every table row, by section."""
    sections: dict[str, set[str]] = {}
    current: set[str] | None = None
    for line in (ROOT / "docs/COLUMNS.md").read_text(encoding="utf-8").splitlines():
        if line.startswith("## "):
            current = sections.setdefault(line[3:], set())
        elif line.startswith("| `") and current is not None:
            current.update(re.findall(r"`([A-Za-z0-9_]+)`", line.split(" | ")[0]))
    return sections


def _record(model_id: str, length: int, path: Path) -> dict:
    """A file inventory row: the model record and the inventory columns of afdb.parse."""
    return {
        "model_id": model_id,
        "accession": model_id[3:-3],
        "model_version": "6",
        "model_start": 1,
        "model_end": length,
        "model_length": length,
        "expected_raw_path": str(path),
        "discovered_path": str(path),
        "storage_format": "cif",
        "file_exists": True,
        "file_size_bytes": path.stat().st_size,
        "file_sha256": "0" * 64,
        "download_state": "DOWNLOADED_UNPARSED",
    }


def test_columns_md_documents_every_column(tmp_path: Path) -> None:
    broken = tmp_path / "AF-QBROKEN-F1-model_v6.cif"
    broken.write_text("data_broken\n#\n", encoding="utf-8")
    rows = [_record(m, n, DATA / f"{m}-model_v6.cif.gz") for m, n in REAL.items()]
    rows.append(_record("AF-QBROKEN-F1", 4, broken))
    result = parse_batch({"root": str(tmp_path), "rows": rows, "qc": QC, "shard_id": "doc"})
    assert (result["ok"], result["fail"]) == (3, 1)
    step3 = set(derive_model_fields(read_shards([result["model_path"]])).columns)
    # The inventory columns that the parse state and the run metrics read stay out of it.
    assert not {"storage_format", "file_size_bytes"} & step3

    sections = _documented()
    backbone = sections.pop("Backbone rows")
    step3_only = sections.pop("Step 3 metadata only")
    sections.pop("Not in the metadata")
    published = set().union(*sections.values())
    assert step3_only == {*PROVENANCE_COLUMNS, *PARSE_FAILURE_COLUMNS} and step3_only <= step3
    # Every published step-3 column, prefixed but for the model record, and nothing else.
    expected = {name if name in MODEL_RECORD_FIELDS else f"cif_{name}" for name in step3 - step3_only}
    assert expected <= published
    assert {name for name in published if name.startswith("cif_")} == {
        name for name in expected if name.startswith("cif_")
    }
    assert set(COMPACT_COLUMNS) <= published and {"final_status", "warnings"} <= published
    assert backbone == set(pq.read_schema(result["backbone_path"]).names)
