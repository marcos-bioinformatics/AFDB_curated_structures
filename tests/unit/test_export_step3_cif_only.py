from __future__ import annotations

import gzip
import json
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from afdb import export as MODULE
from afdb.universe import read_universe, universe_fingerprint, write_parquet_with_universe
from afdb.versions import BACKBONE_SCHEMA_VERSION


def _metric_values(status: str, index: int) -> dict:
    return {
        "download_state": "PERMANENT_FAILURE" if status == "FILE_MISSING" else "DOWNLOADED_UNPARSED",
        "parse_status": status,
        "parse_warning_count": int(status == "PARSED_WITH_WARNINGS"),
        "parse_reason_codes": "OK" if status == "PARSED_OK" else status,
        "n_polymer_residues": 2,
        "n_coordinate_residues": 2,
        "n_chains": 1,
        "structural_scope_class": "SINGLE_POLYMER_CHAIN",
        "backbone_complete_fraction": 1.0,
        "has_intrachain_breaks": False,
        "n_intrachain_breaks_union": 0,
        "fraction_in_largest_segment": 1.0,
        "exact_coordinate_length_match": True,
        "exact_canonical_length_match": True,
        "coordinate_nan_count": 0,
        "coordinate_inf_count": 0,
        "qa_global_plddt": 85.0,
        "plddt_mean": 85.0,
        "plddt_median": 85.0,
        "plddt_min": 80.0,
        "plddt_q05": 80.5,
        "plddt_q10": 81.0,
        "fraction_plddt_ge_90": 0.5,
        "fraction_plddt_70_90": 0.5,
        "fraction_plddt_50_70": 0.0,
        "fraction_plddt_lt_50": 0.0,
        "longest_plddt_lt_50_span": 0,
        "longest_plddt_lt_70_span": 0,
        "internal_plddt_lt_50_span_count": 0,
        "n_terminal_plddt_lt_50_tail_length": 0,
        "c_terminal_plddt_lt_50_tail_length": 0,
        "ca_radius_of_gyration": 1.0,
        "ca_max_pairwise_distance": 2.0,
        "ca_contact_density": 0.5,
        "short_range_contact_density": 0.0,
        "medium_range_contact_density": 0.0,
        "long_range_contact_density": 0.0,
        "ca_rg_normalized": 0.8,
        # The parser writes the DSSP fields for every parsed model (null when DSSP fails).
        "dssp_fraction_helix": 0.5,
        "dssp_fraction_strand": 0.0,
        "dssp_fraction_coil": 0.5,
        "dssp_status": "OK",
        "dssp_version": "4.4.10",
        "coordinate_sequence_length": 2,
        "extra_model_scalar": index,
    }


FLOAT32 = pa.float32()


def _write_backbone(
    path: Path,
    model_ids: list[str],
    *,
    version: int = BACKBONE_SCHEMA_VERSION,
    lengths: list[int] | None = None,
    plddt_type: pa.DataType = FLOAT32,
) -> None:
    lengths = lengths or [2] * len(model_ids)
    table = pa.table(
        {
            "model_id": pa.array(model_ids, type=pa.string()),
            "backbone_schema_version": pa.array([version] * len(model_ids), type=pa.int64()),
            "plddt": pa.array([[80.0] * length for length in lengths], type=pa.list_(plddt_type)),
        }
    )
    pq.write_table(table, path)


def _inputs(
    tmp_path: Path, statuses: list[str], plddt_means: list[float] | None = None
) -> tuple[Path, Path, Path, dict]:
    rows = []
    models = []
    for index, status in enumerate(statuses, 1):
        model_id = f"AF-P{index}-F1"
        canonical = {
            "model_id": model_id,
            "accession": f"P{index}",
            "model_version": "6",
            "model_start": 1,
            "model_end": 2,
            "model_length": 2,
        }
        rows.append(
            {
                "selection_order": index,
                "length_bin": "20-49",
                "rep_id": f"REP{index}",
                "entry_id": f"P{index}",
                **canonical,
                "is_representative": True,
                "is_dark": False,
                "n_members": 3,
                "rep_length": 2,
                "avg_length": 2.0,
                "rep_plddt": 95.0,
                "avg_plddt": 90.0,
                "member_tax_id": 0,
                "cluster_lca_tax_id": None,
            }
        )
        models.append({**canonical, **_metric_values(status, index)})
        if plddt_means is not None:
            models[-1]["plddt_mean"] = plddt_means[index - 1]
    selection = pd.DataFrame(rows)
    selection_path = tmp_path / "selection.parquet"
    selection.to_parquet(selection_path, index=False)
    model_frame = pd.DataFrame(models)
    parent = universe_fingerprint(model_frame.model_id)
    model_path = tmp_path / "step3c_model_metadata.parquet"
    write_parquet_with_universe(model_frame, model_path, parent)
    backbone_dir = tmp_path / "step3c/backbone_shards"
    backbone_dir.mkdir(parents=True)
    with_backbone = [
        f"AF-P{i}-F1"
        for i, status in enumerate(statuses, 1)
        if status in {"PARSED_OK", "PARSED_WITH_WARNINGS"}
    ]
    if with_backbone:
        _write_backbone(backbone_dir / "part-test.parquet", with_backbone)
    return selection_path, model_path, backbone_dir, parent


def _export(tmp_path: Path, statuses: list[str]):
    selection, models, backbone, parent = _inputs(tmp_path, statuses)
    output = tmp_path / "final"
    result = MODULE.export_cif_only(selection, models, backbone, output)
    contract = json.loads((output / "cif_only_export_contract.json").read_text())
    return result, output, contract, parent


def test_ten_requested_ten_ok_active_equals_parent(tmp_path: Path) -> None:
    result, output, contract, parent = _export(tmp_path, ["PARSED_OK"] * 10)
    assert result["model_count"] == 10
    assert contract["parent_and_active_universe_equal"] is True
    assert read_universe(Path(result["full_parquet"])) == parent
    assert read_universe(Path(result["full_parquet"]), parent=True) == parent


def test_download_failure_is_excluded_and_reconciled(tmp_path: Path) -> None:
    result, output, contract, _ = _export(tmp_path, ["PARSED_OK"] * 9 + ["FILE_MISSING"])
    exclusions = pd.read_parquet(output / "cif_only_exclusions.parquet")
    assert (result["model_count"], result["excluded_model_count"]) == (9, 1)
    assert contract["requested_model_count"] == 10
    assert exclusions.iloc[0].exclusion_stage == "download"
    assert contract["parent_and_active_universe_equal"] is False


def test_warnings_are_excluded_by_training_policy(tmp_path: Path) -> None:
    result, output, contract, _ = _export(tmp_path, ["PARSED_OK"] * 8 + ["PARSED_WITH_WARNINGS"] * 2)
    exclusions = pd.read_parquet(output / "cif_only_exclusions.parquet")
    assert result["model_count"] == 8
    assert set(exclusions.exclusion_stage) == {"training_policy"}
    assert contract["parsed_with_warnings_count"] == 2


def test_excluded_warning_backbone_length_does_not_block_active_export(tmp_path: Path) -> None:
    selection, models, backbone, _ = _inputs(tmp_path, ["PARSED_OK", "PARSED_WITH_WARNINGS"])
    _write_backbone(backbone / "part-test.parquet", ["AF-P1-F1", "AF-P2-F1"], lengths=[2, 1])
    result = MODULE.export_cif_only(selection, models, backbone, tmp_path / "final")
    assert result["model_count"] == 1


def test_mixed_exclusions_reconcile_exactly(tmp_path: Path) -> None:
    statuses = ["PARSED_OK"] * 7 + ["FILE_MISSING", "PARSE_FAILED", "PARSED_WITH_WARNINGS"]
    result, output, contract, _ = _export(tmp_path, statuses)
    exclusions = pd.read_parquet(output / "cif_only_exclusions.parquet")
    assert len(exclusions) == 3
    assert len(statuses) == result["model_count"] + len(exclusions)
    assert set(exclusions.exclusion_stage) == {"download", "parse", "training_policy"}
    assert contract["training_eligible_count"] == 7


def test_duplicate_backbone_model_id_fails(tmp_path: Path) -> None:
    selection, models, backbone, _ = _inputs(tmp_path, ["PARSED_OK"])
    _write_backbone(backbone / "part-duplicate.parquet", ["AF-P1-F1"])
    with pytest.raises(RuntimeError, match="duplicate model_id in backbone"):
        MODULE.export_cif_only(selection, models, backbone, tmp_path / "final")


def test_duplicate_model_metadata_fails(tmp_path: Path) -> None:
    selection, models, backbone, _ = _inputs(tmp_path, ["PARSED_OK"])
    table = pq.read_table(models)
    duplicated = pa.concat_tables([table, table])
    pq.write_table(duplicated, models)
    with pytest.raises(RuntimeError, match="model metadata: duplicate model_id"):
        MODULE.export_cif_only(selection, models, backbone, tmp_path / "final")


def test_changed_canonical_record_fails(tmp_path: Path) -> None:
    selection, models, backbone, _ = _inputs(tmp_path, ["PARSED_OK"])
    frame = pd.read_parquet(selection)
    frame.loc[0, "model_end"] = 3
    frame.to_parquet(selection, index=False)
    with pytest.raises(RuntimeError, match="canonical|logical hash mismatch"):
        MODULE.export_cif_only(selection, models, backbone, tmp_path / "final")


@pytest.mark.parametrize(
    ("version", "lengths", "plddt_type", "message"),
    [
        (BACKBONE_SCHEMA_VERSION, [1], pa.float32(), "length mismatch"),
        (BACKBONE_SCHEMA_VERSION - 1, [2], pa.float32(), "schema version"),
        (BACKBONE_SCHEMA_VERSION, [2], pa.float64(), "list<float32>"),
    ],
)
def test_backbone_contract_failures(
    tmp_path: Path,
    version: int,
    lengths: list[int],
    plddt_type: pa.DataType,
    message: str,
) -> None:
    selection, models, backbone, _ = _inputs(tmp_path, ["PARSED_OK"])
    _write_backbone(
        backbone / "part-test.parquet", ["AF-P1-F1"], version=version, lengths=lengths, plddt_type=plddt_type
    )
    with pytest.raises(RuntimeError, match=message):
        MODULE.export_cif_only(selection, models, backbone, tmp_path / "final")


def test_failed_export_publishes_no_final_outputs(tmp_path: Path) -> None:
    selection, models, backbone, _ = _inputs(tmp_path, ["PARSED_OK"])
    _write_backbone(backbone / "part-test.parquet", ["AF-P1-F1"], lengths=[1])
    output = tmp_path / "final"
    with pytest.raises(RuntimeError):
        MODULE.export_cif_only(selection, models, backbone, output)
    assert not list(output.glob("*")) if output.exists() else True


def test_outputs_contain_only_active_ids_and_identities(tmp_path: Path) -> None:
    result, output, contract, parent = _export(
        tmp_path, ["PARSED_OK", "PARSED_WITH_WARNINGS", "FILE_MISSING"]
    )
    full = pd.read_parquet(result["full_parquet"])
    compact = pd.read_csv(result["compact_csv_gz"])
    exclusions = pd.read_parquet(output / "cif_only_exclusions.parquet")
    assert full.model_id.tolist() == compact.model_id.tolist() == ["AF-P1-F1"]
    assert set(exclusions.model_id) == {"AF-P2-F1", "AF-P3-F1"}
    active = read_universe(Path(result["full_parquet"]))
    assert active == universe_fingerprint(full.model_id) == contract["active_universe"]
    assert read_universe(Path(result["full_parquet"]), parent=True) == parent == contract["parent_universe"]
    assert not list(output.glob("*identity*.json"))
    assert contract["outputs"]["compact_csv_gz"]["rows"] == 1
    assert not any(column.lower().startswith("pae_") for column in full.columns)
    assert not any(column.lower().startswith("pae_") for column in compact.columns)
    with gzip.open(output / "cif_only_exclusions.tsv.gz", "rt") as handle:
        assert sum(1 for _ in handle) - 1 == 2


def test_the_active_metadata_leaves_out_the_failure_columns(tmp_path: Path) -> None:
    # The parse writes error_type and error_message for its failures only: null for active models.
    selection, models, backbone, _ = _inputs(tmp_path, ["PARSED_OK", "PARSE_FAILED"])
    frame = pd.read_parquet(models)
    frame["error_type"] = [None, "ValueError"]
    frame["error_message"] = [None, "ATOM_SITE_MISSING"]
    write_parquet_with_universe(frame, models, read_universe(models))
    result = MODULE.export_cif_only(selection, models, backbone, tmp_path / "final")
    full = pq.read_schema(result["full_parquet"]).names
    assert not {f"cif_{name}" for name in MODULE.PARSE_FAILURE_COLUMNS} & set(full)
    assert "cif_extra_model_scalar" in full
    exclusions = pd.read_parquet(tmp_path / "final/cif_only_exclusions.parquet")
    assert exclusions.model_id.tolist() == ["AF-P2-F1"] and exclusions.exclusion_stage.tolist() == ["parse"]


@pytest.mark.parametrize(
    "statuses",
    [["PARSED_OK"] * 2, ["PARSED_OK", "FILE_MISSING"], ["PARSED_OK", "PARSED_WITH_WARNINGS", "PARSE_FAILED"]],
)
def test_exclusions_have_the_declared_schema_empty_or_not(tmp_path: Path, statuses: list[str]) -> None:
    _, output, contract, _ = _export(tmp_path, statuses)
    table = pq.read_table(output / "cif_only_exclusions.parquet")
    assert table.num_rows == sum(status != "PARSED_OK" for status in statuses)
    # No Arrow null column: the text columns are strings even when empty or all null.
    assert table.schema.remove_metadata().equals(MODULE.EXCLUSION_SCHEMA)
    # The TSV is tab-separated, with the same columns and values.
    path = output / "cif_only_exclusions.tsv.gz"
    with gzip.open(path, "rt") as handle:
        assert handle.readline() == "\t".join(MODULE.EXCLUSION_SCHEMA.names) + "\n"
    tsv = pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False, na_values=[""])
    parquet = table.to_pandas()
    pd.testing.assert_frame_equal(
        tsv.astype(object).where(tsv.notna(), None),
        parquet.astype(str).where(parquet.notna(), None).astype(object),
    )
    assert contract["outputs"]["exclusions_tsv_gz"]["rows"] == table.num_rows


def test_compact_csv_columns_are_a_subset_of_the_full_metadata(tmp_path: Path) -> None:
    result, _, _, _ = _export(tmp_path, ["PARSED_OK", "PARSED_OK", "PARSED_WITH_WARNINGS"])
    full = pd.read_parquet(result["full_parquet"])
    compact = pd.read_csv(result["compact_csv_gz"])
    assert list(compact.columns) == MODULE.COMPACT_COLUMNS
    assert set(compact.columns) <= set(full.columns)
    dssp = [
        "cif_dssp_fraction_helix",
        "cif_dssp_fraction_strand",
        "cif_dssp_fraction_coil",
        "cif_dssp_status",
    ]
    assert set(dssp) <= set(compact.columns)
    pd.testing.assert_frame_equal(compact[dssp], full[dssp])


def test_missing_required_compact_metric_fails_without_publication(tmp_path: Path) -> None:
    selection, models, backbone, parent = _inputs(tmp_path, ["PARSED_OK"])
    frame = pd.read_parquet(models).drop(columns=["plddt_q05"])
    write_parquet_with_universe(frame, models, universe_fingerprint(frame.model_id))
    output = tmp_path / "final"
    with pytest.raises(RuntimeError, match="cif_plddt_q05"):
        MODULE.export_cif_only(selection, models, backbone, output)
    assert not list(output.glob("*")) if output.exists() else True


def test_exporter_has_no_step4_dependency_and_no_full_backbone_concat() -> None:
    source = Path(MODULE.__file__).read_text(encoding="utf-8")
    assert "step4" not in source.lower()
    assert "read_shards" not in source
    assert "drop_duplicates" not in source
    assert 'columns=["model_id", "backbone_schema_version", "plddt"]' in source


def test_residue_plddt_float32_supports_dynamic_masks(tmp_path: Path) -> None:
    _, _, backbone, _ = _inputs(tmp_path, ["PARSED_OK"])
    values = pq.read_table(backbone / "part-test.parquet", columns=["plddt"])["plddt"][0].as_py()
    plddt = np.asarray(values, dtype=np.float32)
    np.testing.assert_allclose(plddt / np.float32(100), [0.8, 0.8])
    assert (plddt >= 80).tolist() == [True, True]


# Training policy: minimum mean pLDDT per model (B3).
PLDDT_STATUSES = ["PARSED_OK"] * 4 + ["PARSED_WITH_WARNINGS", "FILE_MISSING"]
PLDDT_MEANS = [69.99, 70.0, 85.0, 50.0, 40.0, 85.0]


def _exclusions(output: Path) -> pd.DataFrame:
    return pd.read_parquet(output / "cif_only_exclusions.parquet").set_index("model_id")


def test_models_below_the_mean_plddt_threshold_leave_training(tmp_path: Path) -> None:
    selection, models, backbone, _ = _inputs(tmp_path, PLDDT_STATUSES, PLDDT_MEANS)
    output = tmp_path / "final"
    result = MODULE.export_cif_only(selection, models, backbone, output)
    contract = json.loads((output / "cif_only_export_contract.json").read_text())
    # The boundary: 70.0 stays, 69.99 goes; only PARSED_OK models are tested against it.
    full = pd.read_parquet(result["full_parquet"])
    assert full.model_id.tolist() == ["AF-P2-F1", "AF-P3-F1"]
    exclusions = _exclusions(output)
    low = exclusions.loc[["AF-P1-F1", "AF-P4-F1"]]
    assert low.exclusion_stage.eq("training_policy").all()
    assert low.exclusion_reason.eq(MODULE.LOW_MODEL_PLDDT).all()
    assert low.cif_parse_status.eq("PARSED_OK").all()
    # Models excluded for another reason keep it, whatever their pLDDT.
    assert exclusions.loc["AF-P5-F1", "exclusion_reason"] == "PARSED_WITH_WARNINGS"
    assert exclusions.loc["AF-P6-F1", "exclusion_stage"] == "download"
    assert len(full) + len(exclusions) == len(PLDDT_STATUSES)
    assert contract["min_model_plddt"] == result["min_model_plddt"] == MODULE.DEFAULT_MIN_MODEL_PLDDT == 70.0
    assert contract["low_model_plddt_count"] == 2 and contract["training_eligible_count"] == 2
    assert contract["schema_version"] == "afdb.cif-only-export.contract.v2"
    # The quality metrics of the excluded models stay in the Step 3 metadata.
    assert pd.read_parquet(models).set_index("model_id").plddt_mean["AF-P1-F1"] == 69.99


@pytest.mark.parametrize(
    ("threshold", "active"),
    [
        (0.0, ["AF-P1-F1", "AF-P2-F1", "AF-P3-F1", "AF-P4-F1"]),
        (69.99, ["AF-P1-F1", "AF-P2-F1", "AF-P3-F1"]),
        (80, ["AF-P3-F1"]),
    ],
)
def test_the_mean_plddt_threshold_is_configurable(tmp_path: Path, threshold: float, active: list) -> None:
    selection, models, backbone, _ = _inputs(tmp_path, PLDDT_STATUSES, PLDDT_MEANS)
    result = MODULE.export_cif_only(
        selection, models, backbone, tmp_path / "final", min_model_plddt=threshold
    )
    assert pd.read_parquet(result["full_parquet"]).model_id.tolist() == active
    assert result["min_model_plddt"] == float(threshold)
    assert result["low_model_plddt_count"] == 4 - len(active)


@pytest.mark.parametrize("threshold", [-1, 100, "70", None, True])
def test_invalid_mean_plddt_thresholds_fail(tmp_path: Path, threshold) -> None:
    selection, models, backbone, _ = _inputs(tmp_path, ["PARSED_OK"])
    with pytest.raises(ValueError, match="min_model_plddt"):
        MODULE.export_cif_only(selection, models, backbone, tmp_path / "final", min_model_plddt=threshold)


def test_parsed_ok_model_without_mean_plddt_fails(tmp_path: Path) -> None:
    selection, models, backbone, _ = _inputs(tmp_path, ["PARSED_OK", "PARSED_OK"], [np.nan, 85.0])
    with pytest.raises(RuntimeError, match="PARSED_OK models without plddt_mean"):
        MODULE.export_cif_only(selection, models, backbone, tmp_path / "final")


def test_cli_min_model_plddt(tmp_path: Path) -> None:
    from afdb import cli

    selection, models, backbone, _ = _inputs(tmp_path, PLDDT_STATUSES, PLDDT_MEANS)
    argv = [
        "export",
        "--selection",
        str(selection),
        "--model-metadata",
        str(models),
        "--backbone-dir",
        str(backbone),
    ]
    assert cli.main([*argv, "--output-dir", str(tmp_path / "default")]) == 0
    assert (
        json.loads((tmp_path / "default/cif_only_export_contract.json").read_text())["min_model_plddt"]
        == 70.0
    )
    assert cli.main([*argv, "--output-dir", str(tmp_path / "x80"), "--min-model-plddt", "80"]) == 0
    assert _exclusions(tmp_path / "x80").exclusion_reason.value_counts()[MODULE.LOW_MODEL_PLDDT] == 3
    assert json.loads((tmp_path / "x80/cif_only_export_contract.json").read_text())["min_model_plddt"] == 80.0
    with pytest.raises(SystemExit):
        cli.main([*argv, "--output-dir", str(tmp_path / "bad"), "--min-model-plddt", "100"])
    # The CLI default is the exporter's.
    args = cli.build_parser().parse_args([*argv, "--output-dir", "out"])
    assert args.min_model_plddt == MODULE.DEFAULT_MIN_MODEL_PLDDT


def _state_table(path: Path, table: str, rows: list[tuple]) -> None:
    """The columns of the download and parse states that the export reads."""
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path)
    try:
        connection.execute(
            f"CREATE TABLE {table} (model_id TEXT, state TEXT, error_type TEXT, error_message TEXT)"
        )
        connection.executemany(f"INSERT INTO {table} VALUES (?, ?, ?, ?)", rows)
        connection.commit()
    finally:
        connection.close()


def _batch_with_states(root: Path) -> tuple[Path, Path, Path]:
    root.mkdir(parents=True)
    selection, models, backbone, _ = _inputs(root, ["PARSED_OK", "FILE_MISSING", "PARSE_FAILED"])
    _state_table(
        root / MODULE.DOWNLOAD_STATE,
        "downloads",
        [
            ("AF-P1-F1", "DOWNLOADED_UNPARSED", None, None),
            ("AF-P2-F1", "PERMANENT_FAILURE", "API_HTTP_503", "API_HTTP_503"),
            ("AF-P3-F1", "DOWNLOADED_UNPARSED", None, None),
        ],
    )
    _state_table(
        root / MODULE.PARSE_STATE,
        "parses",
        [("AF-P1-F1", "OUTPUT_WRITTEN", None, None), ("AF-P3-F1", "PARSE_FAILED", "ValueError", "broken")],
    )
    return selection, models, backbone


def test_states_are_read_from_the_given_batch_root(tmp_path: Path) -> None:
    # '?', '#' and '%' in the path: a hand-built SQLite URI (file:{path}?mode=ro) would cut it.
    root = tmp_path / "batch ?#%41"
    selection, models, backbone = _batch_with_states(root)
    MODULE.export_cif_only(selection, models, backbone, root / "final", batch_root=root)
    reasons = _exclusions(root / "final").exclusion_reason.to_dict()
    assert reasons == {"AF-P2-F1": "API_HTTP_503", "AF-P3-F1": "ValueError"}
    # Without a batch root nor state paths no state is read: the reasons of the metadata.
    MODULE.export_cif_only(selection, models, backbone, root / "plain")
    assert _exclusions(root / "plain").exclusion_reason.to_dict() == {
        "AF-P2-F1": "FILE_MISSING",
        "AF-P3-F1": "PARSE_FAILED",
    }


def test_a_named_state_must_exist(tmp_path: Path) -> None:
    root = tmp_path / "b000"
    selection, models, backbone = _batch_with_states(root)
    (root / MODULE.PARSE_STATE).unlink()
    with pytest.raises(
        FileNotFoundError, match="state for the exclusion reasons not found: .*parse_state.sqlite"
    ):
        MODULE.export_cif_only(selection, models, backbone, root / "final", batch_root=root)
    with pytest.raises(FileNotFoundError, match="missing.sqlite"):
        MODULE.export_cif_only(
            selection, models, backbone, root / "final", download_state_path=root / "missing.sqlite"
        )
    assert not (root / "final").exists()


def test_cli_export_reads_the_states_of_its_batch(tmp_path: Path, capsys) -> None:
    from afdb import cli

    root = tmp_path / "b000"
    selection, models, backbone = _batch_with_states(root)
    argv = ["export", "--selection", str(selection), "--model-metadata", str(models), "--backbone-dir"]
    argv.append(str(backbone))
    assert cli.main([*argv, "--output-dir", str(root / "a"), "--batch-root", str(root)]) == 0
    # Outside a marked workspace and without --batch-root: the metadata reasons, with a warning.
    capsys.readouterr()
    assert cli.main([*argv, "--output-dir", str(root / "b")]) == 0
    assert "warning: afdb export: no batch root" in capsys.readouterr().err
    # The marked workspace that holds the model metadata is the default batch root.
    (root / ".afdb-workspace.json").write_text(json.dumps({"schema_version": "afdb.workspace.v1"}))
    assert cli.main([*argv, "--output-dir", str(root / "c")]) == 0
    assert "warning" not in capsys.readouterr().err
    assert _exclusions(root / "a").exclusion_reason.to_dict()["AF-P2-F1"] == "API_HTTP_503"
    assert _exclusions(root / "b").exclusion_reason.to_dict()["AF-P2-F1"] == "FILE_MISSING"
    assert _exclusions(root / "c").exclusion_reason.to_dict()["AF-P2-F1"] == "API_HTTP_503"


def _with_run_provenance(model_path: Path, root: Path, run: int) -> None:
    """Add the run provenance the parse writes: times and absolute CIF paths under root."""
    frame = pd.read_parquet(model_path)
    cif = [root / f"data/raw/afdb_cif/cif_raw/{model_id}-model_v6.cif" for model_id in frame.model_id]
    frame["parsed_at_utc"] = f"2026-10-30T0{run}:00:00+00:00"
    frame["parse_elapsed_seconds"] = [0.5 * run + index for index in range(len(frame))]
    frame["discovered_path"] = [
        None if state == "PERMANENT_FAILURE" else str(path)
        for path, state in zip(cif, frame.download_state, strict=True)
    ]
    frame["expected_raw_path"] = [str(path) for path in cif]
    # The gzip CIF path that the parse of earlier versions recorded too.
    frame["expected_gzip_path"] = [str(path).replace("cif_raw", "cif_gz") + ".gz" for path in cif]
    write_parquet_with_universe(frame, model_path, read_universe(model_path))


def test_published_outputs_are_reproducible_and_the_run_provenance_is_apart(tmp_path: Path) -> None:
    statuses = ["PARSED_OK", "PARSED_OK", "PARSED_WITH_WARNINGS", "FILE_MISSING"]
    published = [
        "afdb_cif_only_model_metadata_full.parquet",
        "afdb_cif_only_model_metadata_compact.csv.gz",
        "cif_only_exclusions.parquet",
        "cif_only_exclusions.tsv.gz",
        "cif_only_export_contract.json",
    ]
    runs = []
    for run in (1, 2):
        # Two runs of the same batch in two directories, at other times.
        root = tmp_path / f"run{run}"
        root.mkdir()
        selection, models, backbone, _ = _inputs(root, statuses)
        _with_run_provenance(models, root, run)
        # Without batch_root, the CIF paths are relative to the parent of the output directory.
        MODULE.export_cif_only(selection, models, backbone, root / "final")
        runs.append(root / "final")
    for name in published:
        assert (runs[0] / name).read_bytes() == (runs[1] / name).read_bytes(), name
    for name in ("afdb_cif_only_model_metadata_compact.csv.gz", "cif_only_exclusions.tsv.gz"):
        header = (runs[0] / name).read_bytes()[:10]
        # No FNAME flag (no file name) and mtime 0 in the gzip header.
        assert header[3] & 0x08 == 0 and header[4:8] == b"\0\0\0\0", name
    full = pq.read_schema(runs[0] / "afdb_cif_only_model_metadata_full.parquet").names
    assert not {f"cif_{name}" for name in MODULE.PROVENANCE_COLUMNS} & set(full)
    assert "cif_expected_gzip_path" not in full
    provenance = pq.read_table(runs[1] / MODULE.PROVENANCE_FILE)
    assert provenance.schema.remove_metadata().equals(MODULE.PROVENANCE_SCHEMA)
    rows = provenance.to_pandas().set_index("model_id")
    assert rows.index.tolist() == [f"AF-P{index}-F1" for index in range(1, 5)]
    assert rows.loc["AF-P1-F1", "cif_discovered_path"] == "data/raw/afdb_cif/cif_raw/AF-P1-F1-model_v6.cif"
    assert rows.loc["AF-P4-F1", "cif_discovered_path"] is None
    assert rows.cif_expected_raw_path.str.startswith("data/raw/afdb_cif/cif_raw/").all()
    assert set(rows.cif_parsed_at_utc) == {"2026-10-30T02:00:00+00:00"}
    assert rows.cif_parse_elapsed_seconds.tolist() == [1.0, 2.0, 3.0, 4.0]
    contract = json.loads((runs[0] / "cif_only_export_contract.json").read_text())
    assert contract["provenance"]["rows"] == 4 and "sha256" not in contract["provenance"]
