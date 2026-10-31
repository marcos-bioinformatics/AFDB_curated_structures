from __future__ import annotations

import hashlib
from pathlib import Path

import pandas as pd
import pytest

from afdb import parse
from afdb.parse import (
    backbone_shards_dir,
    exports_dir,
    full_model_metadata_path,
    model_shards_dir,
    require_backbone_shards,
    require_model_shards,
)
from afdb.universe import read_universe, universe_fingerprint
from afdb.versions import BACKBONE_SCHEMA_VERSION, MODEL_SCHEMA_VERSION


def test_parse_batch_writes_both_shard_types_to_canonical_layout(tmp_path, monkeypatch):
    source = tmp_path / "input.cif"
    source.write_text("data_test\n")
    writes = []

    def fake_parse_cif(path, local, qc, dssp=None):
        return (
            {
                **local,
                "parse_status": "PARSED_OK",
                "parse_elapsed_seconds": 0.01,
                "n_atoms": 4,
                "n_coordinate_residues": 1,
            },
            {"model_id": local["model_id"], "backbone_schema_version": BACKBONE_SCHEMA_VERSION},
        )

    monkeypatch.setattr(parse, "parse_cif", fake_parse_cif)
    monkeypatch.setattr(
        parse,
        "atomic_parquet",
        lambda rows, path, compression, *coordinate_dtype: writes.append(Path(path)),
    )

    result = parse.parse_batch(
        {
            "root": str(tmp_path),
            "rows": [
                {
                    "model_id": "AF-X-F1-model_v4",
                    "discovered_path": str(source),
                    "file_size_bytes": source.stat().st_size,
                }
            ],
            "qc": {},
            "shard_id": "unit",
        }
    )

    assert writes == [
        model_shards_dir(tmp_path) / "part-unit.parquet",
        backbone_shards_dir(tmp_path) / "part-unit.parquet",
    ]
    assert Path(result["model_path"]) == writes[0]
    assert Path(result["backbone_path"]) == writes[1]


def test_consolidate_full_consumes_canonical_shards(tmp_path, monkeypatch):
    model_path = model_shards_dir(tmp_path) / "part-full.parquet"
    backbone_path = backbone_shards_dir(tmp_path) / "part-full.parquet"
    model_path.parent.mkdir(parents=True)
    backbone_path.parent.mkdir(parents=True)
    model_path.touch()
    backbone_path.touch()
    observed = []

    models = pd.DataFrame(
        [
            {
                "model_id": "AF-X-F1-model_v4",
                "parse_status": "PARSED_OK",
                "model_schema_version": MODEL_SCHEMA_VERSION,
            }
        ]
    )

    def fake_read(paths):
        observed.append(("models", list(paths)))
        return models.copy()

    def fake_scan(paths):
        # The backbone shards are validated shard by shard, never read whole.
        observed.append(("backbones", list(paths)))
        return {"rows": 1, "schema_versions": {BACKBONE_SCHEMA_VERSION}}

    monkeypatch.setattr(parse, "read_shards", fake_read)
    monkeypatch.setattr(parse, "scan_backbone_shards", fake_scan)
    monkeypatch.setattr(parse, "derive_model_fields", lambda frame: frame)
    monkeypatch.setattr(parse, "assert_same_records", lambda *args, **kwargs: None)
    monkeypatch.setattr(parse, "write_parquet_with_universe", lambda *args: None)
    monkeypatch.setattr(parse, "atomic_csv", lambda *args: None)

    inventory = pd.DataFrame([{"model_id": "AF-X-F1-model_v4", "file_exists": True}])
    result = parse.consolidate_full(tmp_path, inventory, {})

    assert observed == [("models", [model_path]), ("backbones", [backbone_path])]
    assert result["rows"] == 1
    assert result["backbone_rows"] == 1


def test_canonical_metadata_and_export_paths(tmp_path):
    assert full_model_metadata_path(tmp_path) == tmp_path / "data/parquet/step3c_model_metadata.parquet"
    assert exports_dir(tmp_path) == tmp_path / "data/exports"


def test_missing_model_shards_has_explicit_runtime_error(tmp_path):
    with pytest.raises(RuntimeError) as exc_info:
        require_model_shards(tmp_path)

    message = str(exc_info.value)
    assert "artifact_type=model_shards" in message
    assert str(model_shards_dir(tmp_path)) in message
    assert "cause=no model shards found" in message


def test_backbone_shards_may_be_empty_only_when_none_expected(tmp_path):
    assert require_backbone_shards(tmp_path, expected_count=0) == []
    with pytest.raises(RuntimeError, match="cause=no backbone shards found"):
        require_backbone_shards(tmp_path, expected_count=1)


def test_consolidate_full_accepts_no_backbone_shard_when_none_expected(tmp_path, monkeypatch):
    model_path = model_shards_dir(tmp_path) / "part-failed.parquet"
    model_path.parent.mkdir(parents=True)
    model_path.touch()
    models = pd.DataFrame(
        [
            {
                "model_id": "AF-X-F1-model_v4",
                "parse_status": "PARSE_FAILED",
                "model_schema_version": MODEL_SCHEMA_VERSION,
            }
        ]
    )

    monkeypatch.setattr(parse, "read_shards", lambda paths: models.copy())
    monkeypatch.setattr(parse, "derive_model_fields", lambda frame: frame)
    monkeypatch.setattr(parse, "assert_same_records", lambda *args, **kwargs: None)
    monkeypatch.setattr(parse, "validate_backbone", lambda frame: None)
    monkeypatch.setattr(parse, "write_parquet_with_universe", lambda *args: None)
    monkeypatch.setattr(parse, "atomic_csv", lambda *args: None)

    inventory = pd.DataFrame([{"model_id": "AF-X-F1-model_v4", "file_exists": True}])
    result = parse.consolidate_full(tmp_path, inventory, {})

    assert result["backbone_rows"] == 0


def _identity_fixture(model_version: str = "6"):
    record = {
        "model_id": "AF-QTEST-F1",
        "accession": "QTEST",
        "model_version": model_version,
        "model_start": 1,
        "model_end": 20,
        "model_length": 20,
    }
    return record, universe_fingerprint([record["model_id"]])


def test_consolidate_full_rebuilds_missing_identity_without_touching_shards(
    tmp_path: Path, monkeypatch
) -> None:
    record, expected_identity = _identity_fixture()
    shard = model_shards_dir(tmp_path) / "part-full-unit.parquet"
    shard.parent.mkdir(parents=True)
    models = pd.DataFrame(
        [
            {
                **record,
                "parse_status": "PARSE_FAILED",
                "model_schema_version": MODEL_SCHEMA_VERSION,
            }
        ]
    )
    models.to_parquet(shard, index=False)
    final = full_model_metadata_path(tmp_path)
    final.parent.mkdir(parents=True, exist_ok=True)
    models.to_parquet(final, index=False)
    shard_before = (hashlib.sha256(shard.read_bytes()).hexdigest(), shard.stat().st_mtime_ns)
    monkeypatch.setattr(parse, "derive_model_fields", lambda frame: frame)
    monkeypatch.setattr(parse, "atomic_csv", lambda *args: None)

    result = parse.consolidate_full(
        tmp_path,
        pd.DataFrame([{**record, "file_exists": True}]),
        expected_identity,
        refresh_companion_outputs=False,
    )

    assert read_universe(final) == expected_identity
    assert result["final_parquet_rebuilt"] is True
    assert len(pd.read_parquet(final)) == 1
    assert shard_before == (
        hashlib.sha256(shard.read_bytes()).hexdigest(),
        shard.stat().st_mtime_ns,
    )


def test_consolidate_full_mismatch_does_not_replace_existing_final(tmp_path: Path, monkeypatch) -> None:
    record, expected_identity = _identity_fixture()
    shard = model_shards_dir(tmp_path) / "part-full-unit.parquet"
    shard.parent.mkdir(parents=True)
    pd.DataFrame(
        [
            {
                **record,
                "model_version": "7",
                "parse_status": "PARSE_FAILED",
                "model_schema_version": MODEL_SCHEMA_VERSION,
            }
        ]
    ).to_parquet(shard, index=False)
    final = full_model_metadata_path(tmp_path)
    final.parent.mkdir(parents=True, exist_ok=True)
    final.write_bytes(b"unchanged-final")
    monkeypatch.setattr(parse, "derive_model_fields", lambda frame: frame)

    with pytest.raises(RuntimeError, match="canonical record mismatch for model_version"):
        parse.consolidate_full(
            tmp_path,
            pd.DataFrame([{**record, "file_exists": True}]),
            expected_identity,
        )

    assert final.read_bytes() == b"unchanged-final"
