from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from afdb.config import ConfigurationError
from afdb.geometry import plddt_summary
from afdb.parse import (
    BACKBONE_PLDDT_ARROW_TYPE,
    BACKBONE_SCHEMA_VERSION,
    COORDINATE_FIELDS,
    MODEL_SCHEMA_VERSION,
    atomic_parquet,
    parse_batch,
    read_shards,
)
from afdb.universe import UNIVERSE_SCHEMA_VERSION, universe_fingerprint

EXPECTED_PLDDT = [12.34567, 56.78901, 98.76543]


def _modelcif_with_local_plddt() -> str:
    lines = [
        "data_AF-QFLOAT-F1",
        "_entry.id AF-QFLOAT-F1",
        "_struct.entry_id AF-QFLOAT-F1",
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
        "1 'polypeptide(L)' AAA AAA",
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
        "1 1 UNP QFLOAT 1 3",
        "#",
        "loop_",
        "_ma_qa_metric.id",
        "_ma_qa_metric.name",
        "_ma_qa_metric.type",
        "_ma_qa_metric.mode",
        "1 pLDDT pLDDT local",
        "#",
        "loop_",
        "_ma_qa_metric_local.ordinal_id",
        "_ma_qa_metric_local.model_id",
        "_ma_qa_metric_local.label_asym_id",
        "_ma_qa_metric_local.label_seq_id",
        "_ma_qa_metric_local.metric_id",
        "_ma_qa_metric_local.metric_value",
    ]
    for index, value in enumerate(EXPECTED_PLDDT, start=1):
        lines.append(f"{index} 1 A {index} 1 {value}")
    lines.extend(
        [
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
    )
    atom_id = 1
    for residue in range(1, 4):
        base = (residue - 1) * 3.8
        for atom_name, element, dx, dy in (
            ("N", "N", 0.0, 0.0),
            ("CA", "C", 1.3, 0.2),
            ("C", "C", 2.6, 0.0),
            ("O", "O", 3.1, -0.8),
        ):
            lines.append(
                f"ATOM {atom_id} {element} {atom_name} . ALA A 1 {residue} "
                f"{base + dx:.3f} {dy:.3f} 0.000 1.00 1.00 {residue} A 1"
            )
            atom_id += 1
    lines.extend(["#", ""])
    return "\n".join(lines)


def test_modelcif_local_plddt_is_written_as_ordered_float32_list(tmp_path: Path) -> None:
    cif_path = tmp_path / "AF-QFLOAT-F1-model_v6.cif"
    cif_path.write_text(_modelcif_with_local_plddt(), encoding="utf-8")
    record = {
        "model_id": "AF-QFLOAT-F1",
        "accession": "QFLOAT",
        "model_version": "6",
        "model_start": 1,
        "model_end": 3,
        "model_length": 3,
        "discovered_path": str(cif_path),
        "file_size_bytes": cif_path.stat().st_size,
    }
    result = parse_batch(
        {
            "root": str(tmp_path),
            "rows": [record],
            "qc": {
                "ca_contact_cutoff_angstrom": 8.0,
                "ca_contact_min_sequence_separation": 3,
            },
            "shard_id": "float32",
        }
    )

    backbone_path = Path(result["backbone_path"])
    schema = pq.read_schema(backbone_path)
    assert BACKBONE_SCHEMA_VERSION == 4
    assert schema.field("plddt").type == pa.list_(pa.float32())
    assert schema.field("plddt").type == BACKBONE_PLDDT_ARROW_TYPE

    backbone = pd.read_parquet(backbone_path).iloc[0]
    model = pd.read_parquet(result["model_path"]).iloc[0]
    observed = np.asarray(backbone.plddt, dtype=np.float32)
    assert backbone.backbone_schema_version == BACKBONE_SCHEMA_VERSION
    assert model.model_schema_version == MODEL_SCHEMA_VERSION
    assert len(observed) == record["model_length"]
    assert backbone.label_seq_ids.tolist() == [1, 2, 3]
    assert np.all((observed >= 0) & (observed <= 100))
    # The B-factors are 1.00: these are the local pLDDT values of the ModelCIF QA metrics.
    np.testing.assert_allclose(observed, EXPECTED_PLDDT, rtol=0, atol=1e-5)

    reconstructed = plddt_summary(observed, backbone.chain_ids.tolist())
    for field in (
        "plddt_mean",
        "plddt_median",
        "plddt_min",
        "plddt_q05",
        "plddt_q10",
        "fraction_plddt_ge_90",
        "fraction_plddt_70_90",
        "fraction_plddt_50_70",
        "fraction_plddt_lt_50",
    ):
        assert abs(float(reconstructed[field]) - float(model[field])) <= 1e-4

    canonical = pd.DataFrame(
        [
            {
                key: record[key]
                for key in (
                    "model_id",
                    "accession",
                    "model_version",
                    "model_start",
                    "model_end",
                    "model_length",
                )
            }
        ]
    )
    before = universe_fingerprint(canonical.model_id)
    after = universe_fingerprint(canonical.copy().model_id)
    assert before == after
    assert before["schema_version"] == UNIVERSE_SCHEMA_VERSION


def _parse_into(root: Path, cif_path: Path, coordinate_dtype: str | None) -> dict:
    record = {
        "model_id": "AF-QFLOAT-F1",
        "accession": "QFLOAT",
        "model_version": "6",
        "model_start": 1,
        "model_end": 3,
        "model_length": 3,
        "discovered_path": str(cif_path),
        "file_size_bytes": cif_path.stat().st_size,
    }
    task = {
        "root": str(root),
        "rows": [record],
        "shard_id": "coords",
        "qc": {"ca_contact_cutoff_angstrom": 8.0, "ca_contact_min_sequence_separation": 3},
    }
    if coordinate_dtype is not None:
        task["coordinate_dtype"] = coordinate_dtype
    return parse_batch(task)


@pytest.mark.parametrize(
    ("dtype", "arrow"), [(None, pa.float32()), ("float32", pa.float32()), ("float64", pa.float64())]
)
def test_backbone_coordinates_follow_the_configured_dtype(tmp_path: Path, dtype, arrow) -> None:
    cif_path = tmp_path / "AF-QFLOAT-F1-model_v6.cif"
    cif_path.write_text(_modelcif_with_local_plddt(), encoding="utf-8")
    schema = pq.read_schema(_parse_into(tmp_path, cif_path, dtype)["backbone_path"])
    for name in COORDINATE_FIELDS:
        assert schema.field(name).type == pa.list_(pa.list_(arrow))
    # Torsions stay float64 and pLDDT float32 whatever the coordinate dtype.
    assert schema.field("psi").type == pa.list_(pa.float64())
    assert schema.field("plddt").type == BACKBONE_PLDDT_ARROW_TYPE


def test_float32_coordinates_leave_the_metrics_unchanged(tmp_path: Path) -> None:
    cif_path = tmp_path / "AF-QFLOAT-F1-model_v6.cif"
    cif_path.write_text(_modelcif_with_local_plddt(), encoding="utf-8")
    single = _parse_into(tmp_path / "f32", cif_path, "float32")
    double = _parse_into(tmp_path / "f64", cif_path, "float64")
    volatile = ["parse_elapsed_seconds", "parsed_at_utc"]
    pd.testing.assert_frame_equal(
        pd.read_parquet(single["model_path"]).drop(columns=volatile),
        pd.read_parquet(double["model_path"]).drop(columns=volatile),
    )
    a, b = pq.read_table(single["backbone_path"]), pq.read_table(double["backbone_path"])
    for name in a.column_names:
        if name not in COORDINATE_FIELDS:  # repr, since NaN != NaN
            assert repr(a.column(name).to_pylist()) == repr(b.column(name).to_pylist()), name
    for name in COORDINATE_FIELDS:
        coords32 = np.asarray(a.column(name).to_pylist()[0], dtype=np.float32)
        coords64 = np.asarray(b.column(name).to_pylist()[0], dtype=np.float64)
        np.testing.assert_array_equal(coords32, coords64.astype(np.float32))
        assert np.max(np.abs(coords32 - coords64)) < 1e-3


def test_writer_refuses_an_unknown_dtype_and_mixed_coordinate_shards(tmp_path: Path) -> None:
    row = {
        "model_id": "AF-QMIX-F1",
        "model_schema_version": MODEL_SCHEMA_VERSION,
        "backbone_schema_version": BACKBONE_SCHEMA_VERSION,
        "plddt": [90.0],
        "ca_coords": [[1.25, 2.5, 3.75]],
    }
    with pytest.raises(ConfigurationError, match="coordinate_dtype"):
        atomic_parquet([row], tmp_path / "part-bad.parquet", coordinate_dtype="float16")
    path = tmp_path / "part-mix.parquet"
    atomic_parquet([row], path)
    with pytest.raises(RuntimeError, match="REFUSE_TO_MIX_OLD_COORDINATE_DTYPE_SHARD"):
        atomic_parquet([row], path, coordinate_dtype="float64")
    assert pq.read_table(path, columns=["ca_coords"]).column(0).to_pylist() == [[[1.25, 2.5, 3.75]]]


def test_float32_writer_preserves_null_plddt_values(tmp_path: Path) -> None:
    path = tmp_path / "part-null.parquet"
    atomic_parquet(
        [
            {
                "model_id": "AF-QNULL-F1",
                "model_schema_version": MODEL_SCHEMA_VERSION,
                "backbone_schema_version": BACKBONE_SCHEMA_VERSION,
                "plddt": [90.0, None, 70.0],
            }
        ],
        path,
    )
    assert pq.read_schema(path).field("plddt").type == pa.list_(pa.float32())
    assert pq.read_table(path, columns=["plddt"]).column(0).to_pylist() == [[90.0, None, 70.0]]


def test_reader_remains_compatible_with_historical_double_shard(tmp_path: Path) -> None:
    path = tmp_path / "part-historical.parquet"
    pq.write_table(
        pa.table(
            {
                "model_id": ["AF-QOLD-F1"],
                "plddt": pa.array([[10.25, 20.5]], type=pa.list_(pa.float64())),
            }
        ),
        path,
    )
    observed = read_shards([path])
    assert observed.iloc[0].plddt.tolist() == [10.25, 20.5]
