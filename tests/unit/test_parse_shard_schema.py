"""Model and backbone shards keep the columns of every model, whatever model comes first (A19).

pa.Table.from_pylist takes its columns from the first row only: a shard whose first model failed
to parse lost the metric columns of all its other models. The real models are the AFDB v6
fixtures of tests/data (CC-BY-4.0).
"""

from __future__ import annotations

import gzip
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from afdb import dssp
from afdb.parse import atomic_parquet, parse_batch, read_shards
from afdb.versions import MODEL_SCHEMA_VERSION

DATA = Path(__file__).resolve().parents[1] / "data"
QC = {"ca_contact_cutoff_angstrom": 8.0, "ca_contact_min_sequence_separation": 3}
# The tests/data models: model_id -> length (= seq_db_align_end, all start at 1).
REAL = {"AF-A0A6S6UDU5-F1": 41, "AF-A0A955ITB9-F1": 49, "AF-K5DDD0-F1": 45}
PARSED = sorted(REAL)
FAILING = "AF-QBROKEN-F1"
FAILURE_ONLY = ["error_type", "error_message"]
VOLATILE = {"parse_elapsed_seconds", "parsed_at_utc"}


@pytest.fixture(scope="module")
def records(tmp_path_factory) -> dict[str, dict]:
    """Parse task rows of the three real models and of a broken CIF, by model_id."""
    directory = tmp_path_factory.mktemp("cif")
    out = {}
    for model_id, length in {**REAL, FAILING: 4}.items():
        path = directory / f"{model_id}-model_v6.cif"
        if model_id == FAILING:
            path.write_text("data_broken\n#\n", encoding="utf-8")
        else:
            path.write_bytes(gzip.decompress((DATA / f"{model_id}-model_v6.cif.gz").read_bytes()))
        out[model_id] = {
            "model_id": model_id,
            "accession": model_id[3:-3],
            "model_version": "6",
            "model_start": 1,
            "model_end": length,
            "model_length": length,
            "discovered_path": str(path),
            "file_size_bytes": path.stat().st_size,
        }
    return out


@pytest.fixture(scope="module")
def mkdssp() -> dict:
    return dssp.settings({})


def _parse(
    root: Path, records: dict, order: list[str], settings: dict | None = None, shard: str = "a19"
) -> dict:
    return parse_batch(
        {
            "root": str(root),
            "rows": [records[m] for m in order],
            "qc": QC,
            "shard_id": shard,
            "dssp": settings,
        }
    )


def _same_values(observed: dict, expected: dict) -> None:
    for name, value in expected.items():
        if name not in VOLATILE:  # repr, since NaN != NaN
            assert repr(observed[name]) == repr(value), (expected["model_id"], name)


def test_a_failed_first_model_keeps_every_metric_column_of_the_others(
    tmp_path: Path, records: dict, mkdssp: dict
) -> None:
    reference = _parse(tmp_path / "ok", records, PARSED, mkdssp)
    result = _parse(tmp_path / "mixed", records, [FAILING, *PARSED], mkdssp)
    assert (result["ok"], result["fail"]) == (3, 1)
    expected, models = pq.read_table(reference["model_path"]), pq.read_table(result["model_path"])

    # The parsed models' columns, in their order and with their types, then the failure-only ones.
    assert models.column_names == expected.column_names + FAILURE_ONLY
    for field in expected.schema:
        assert models.schema.field(field.name).type == field.type, field.name
    rows = {row["model_id"]: row for row in models.to_pylist()}
    for row in expected.to_pylist():
        _same_values(rows[row["model_id"]], row)
        assert row["plddt_mean"] is not None and row["dssp_status"] == "OK"
        assert sum(row[f"dssp_fraction_{x}"] for x in ("helix", "strand", "coil")) == pytest.approx(1)
        assert rows[row["model_id"]]["error_type"] is None
    failed = rows[FAILING]
    assert failed["parse_status"] == "PARSE_FAILED" and failed["error_type"] and failed["error_message"]
    assert failed["plddt_mean"] is None and failed["dssp_status"] is None

    # The failed model has no backbone row; the others' backbone shard is unchanged.
    expected = pq.read_table(reference["backbone_path"])
    backbones = pq.read_table(result["backbone_path"])
    assert backbones.schema == expected.schema
    for observed, row in zip(backbones.to_pylist(), expected.to_pylist(), strict=True):
        _same_values(observed, row)


def test_shard_schemas_do_not_depend_on_the_row_order(tmp_path: Path, records: dict) -> None:
    def schemas(name: str, order: list[str]) -> tuple[pa.Schema, pa.Schema]:
        result = _parse(tmp_path / name, records, order)
        return pq.read_schema(result["model_path"]), pq.read_schema(result["backbone_path"])

    mixed = [
        schemas(f"mixed-{index}", order)
        for index, order in enumerate(
            ([FAILING, *PARSED], [PARSED[0], FAILING, *PARSED[1:]], [*PARSED[::-1], FAILING])
        )
    ]
    assert all(schema == mixed[0] for schema in mixed[1:])
    parsed = [schemas("ok", PARSED), schemas("reversed", PARSED[::-1])]
    assert parsed[1] == parsed[0]
    assert mixed[0][0].names == parsed[0][0].names + FAILURE_ONLY
    assert mixed[0][1] == parsed[0][1]


def test_a_metric_only_later_models_have_is_kept(tmp_path: Path) -> None:
    # A global QA alias is a key only of the models whose CIF has that metric (ipTM and pDockQ
    # of 4 of the 200 models of a golden batch shard, none of them its first model).
    def row(model_id: str, **qa: float) -> dict:
        return {
            "model_id": model_id,
            "qa_global_plddt": 90.0,
            **qa,
            "parse_status": "PARSED_OK",
            "model_schema_version": MODEL_SCHEMA_VERSION,
        }

    rows = [row("AF-QA-F1"), row("AF-QB-F1", qa_global_iptm=0.81, qa_global_pdockq=0.42), row("AF-QC-F1")]
    tables = []
    for name, order in (("first", rows), ("reversed", rows[::-1])):
        atomic_parquet(order, tmp_path / f"part-{name}.parquet")
        tables.append(pq.read_table(tmp_path / f"part-{name}.parquet").sort_by("model_id"))
    assert tables[0].schema == tables[1].schema
    assert tables[0].column_names == list(rows[1])
    assert tables[0].column("qa_global_iptm").to_pylist() == [None, 0.81, None]
    assert tables[1].column("qa_global_pdockq").to_pylist() == [None, 0.42, None]


def test_consolidated_columns_do_not_depend_on_the_shard_order(tmp_path: Path, records: dict) -> None:
    # A retry of failures can write a shard of failed models only, which may sort first.
    failed = _parse(tmp_path, records, [FAILING], shard="a-failed")["model_path"]
    parsed = _parse(tmp_path, records, PARSED, shard="b-parsed")["model_path"]
    first, last = read_shards([failed, parsed]), read_shards([parsed, failed])
    assert list(first.columns) == list(last.columns) == pq.read_schema(parsed).names + FAILURE_ONLY
    assert first.model_id.tolist() == [FAILING, *PARSED]
    assert first.set_index("model_id").loc[PARSED].plddt_mean.notna().all()
