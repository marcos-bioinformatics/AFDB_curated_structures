from __future__ import annotations

import ast
import inspect
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from afdb import export
from afdb.export import TrainingBackboneCompactionError, compact_training_backbones
from afdb.universe import universe_fingerprint, write_parquet_with_universe
from afdb.versions import BACKBONE_SCHEMA_VERSION


def _rank(index: int, count: int) -> int:
    # A deterministic shuffle: global_rank order is not model_id order.
    return (index * 7 + 3) % count + 1 if count % 7 else count - index


def _records(count: int) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "global_rank": [_rank(index, count) for index in range(count)],
            "model_id": [f"AF-P{index:08d}-F1" for index in range(count)],
            "accession": [f"P{index:08d}" for index in range(count)],
            "model_version": ["6"] * count,
            "model_start": [1] * count,
            "model_end": [2] * count,
            "model_length": [2] * count,
        }
    )


def _rank_ordered(ids: list[str], count: int) -> list[str]:
    ranks = dict(zip(_records(count).model_id, _records(count).global_rank, strict=True))
    return sorted(ids, key=ranks.__getitem__)


def _backbone_table(model_ids: list[str]) -> pa.Table:
    size = len(model_ids)
    return pa.table(
        {
            "model_id": pa.array(model_ids, type=pa.string()),
            "backbone_schema_version": pa.array([BACKBONE_SCHEMA_VERSION] * size, type=pa.int64()),
            "plddt": pa.array([[80.0, 90.0]] * size, type=pa.list_(pa.float32())),
            "n": pa.array(
                [[[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]] * size, type=pa.list_(pa.list_(pa.float32(), 3))
            ),
            "ca": pa.array(
                [[[2.0, 3.0, 4.0], [5.0, 6.0, 7.0]]] * size, type=pa.list_(pa.list_(pa.float32(), 3))
            ),
            "atom_mask": pa.array([[True, False]] * size, type=pa.list_(pa.bool_())),
        }
    )


def _fixture(
    tmp_path: Path,
    statuses: list[str],
    *,
    rows_per_canonical_shard: int = 1_000,
) -> tuple[Path, Path, Path, dict, dict, list[str]]:
    requested = _records(len(statuses))
    active = requested.loc[[status == "PARSED_OK" for status in statuses]].reset_index(drop=True)
    parent = universe_fingerprint(requested.model_id)
    active_identity = universe_fingerprint(active.model_id)
    active_path = tmp_path / "active.parquet"
    write_parquet_with_universe(active, active_path, active_identity, parent=parent)

    excluded = requested.loc[[status != "PARSED_OK" for status in statuses], ["model_id"]].reset_index(
        drop=True
    )
    exclusions_path = tmp_path / "exclusions.parquet"
    pq.write_table(pa.Table.from_pandas(excluded, preserve_index=False), exclusions_path)
    backbone_ids = [
        model_id
        for model_id, status in zip(requested.model_id, statuses, strict=True)
        if status in {"PARSED_OK", "PARSED_WITH_WARNINGS"}
    ]
    canonical_dir = tmp_path / "canonical"
    canonical_dir.mkdir()
    for number, start in enumerate(range(0, len(backbone_ids), rows_per_canonical_shard)):
        pq.write_table(
            _backbone_table(backbone_ids[start : start + rows_per_canonical_shard]),
            canonical_dir / f"part-{number:05d}.parquet",
        )
    return active_path, exclusions_path, canonical_dir, active_identity, parent, backbone_ids


def _run(tmp_path: Path, statuses: list[str], *, shard_size: int = 5_000):
    active, exclusions, canonical, active_identity, parent, backbone_ids = _fixture(tmp_path, statuses)
    output = tmp_path / "final"
    manifest = compact_training_backbones(
        active,
        canonical,
        output,
        exclusions_path=exclusions,
        training_models_per_backbone_shard=shard_size,
    )
    return manifest, output, active_identity, parent, backbone_ids


def test_12000_active_models_compact_to_5000_5000_2000(tmp_path: Path) -> None:
    manifest, _, _, _, _ = _run(tmp_path, ["PARSED_OK"] * 12_000)
    assert [item["row_count"] for item in manifest["shards"]] == [5_000, 5_000, 2_000]
    assert manifest["total_rows"] == manifest["unique_model_ids"] == 12_000


def test_warnings_and_download_failures_never_enter_training(tmp_path: Path) -> None:
    statuses = ["PARSED_OK", "PARSED_WITH_WARNINGS", "FILE_MISSING", "PARSED_OK"]
    manifest, output, _, _, _ = _run(tmp_path, statuses, shard_size=10)
    ids = pq.read_table(output / manifest["shards"][0]["path"], columns=["model_id"])[0].to_pylist()
    assert (
        ids
        == _rank_ordered(["AF-P00000000-F1", "AF-P00000003-F1"], 4)
        == ["AF-P00000003-F1", "AF-P00000000-F1"]
    )


def test_duplicate_model_id_across_canonical_shards_fails(tmp_path: Path) -> None:
    active, exclusions, canonical, _, _, _ = _fixture(tmp_path, ["PARSED_OK"])
    pq.write_table(_backbone_table(["AF-P00000000-F1"]), canonical / "part-extra.parquet")
    with pytest.raises(TrainingBackboneCompactionError, match="duplicate model_id"):
        compact_training_backbones(active, canonical, tmp_path / "final", exclusions_path=exclusions)


def test_missing_active_model_fails(tmp_path: Path) -> None:
    active, exclusions, canonical, _, _, _ = _fixture(tmp_path, ["PARSED_OK", "PARSED_OK"])
    for path in canonical.glob("*.parquet"):
        path.unlink()
    pq.write_table(_backbone_table(["AF-P00000000-F1"]), canonical / "part-one.parquet")
    with pytest.raises(TrainingBackboneCompactionError, match="missing"):
        compact_training_backbones(active, canonical, tmp_path / "final", exclusions_path=exclusions)


def test_extra_inactive_model_outside_parent_fails(tmp_path: Path) -> None:
    active, exclusions, canonical, _, _, _ = _fixture(tmp_path, ["PARSED_OK"])
    pq.write_table(_backbone_table(["AF-FOREIGN-F1"]), canonical / "part-foreign.parquet")
    with pytest.raises(TrainingBackboneCompactionError, match="outside parent"):
        compact_training_backbones(active, canonical, tmp_path / "final", exclusions_path=exclusions)


def test_active_plus_exclusions_must_be_the_parent_universe(tmp_path: Path) -> None:
    active, exclusions, canonical, _, _, _ = _fixture(tmp_path, ["PARSED_OK", "PARSED_WITH_WARNINGS"])
    for excluded, message in (
        ([], "model universe mismatch"),
        (["AF-P00000000-F1", "AF-P00000001-F1"], "duplicate model_id: AF-P00000000-F1"),
    ):
        pq.write_table(pa.table({"model_id": pa.array(excluded, type=pa.string())}), exclusions)
        with pytest.raises(TrainingBackboneCompactionError, match=message):
            compact_training_backbones(active, canonical, tmp_path / "final", exclusions_path=exclusions)


def test_plddt_coordinates_and_masks_are_unchanged(tmp_path: Path) -> None:
    manifest, output, _, _, _ = _run(tmp_path, ["PARSED_OK"] * 3, shard_size=2)
    combined = pa.concat_tables([pq.read_table(output / item["path"]) for item in manifest["shards"]])
    assert combined.schema.field("plddt").type == pa.list_(pa.float32())
    assert combined.column("plddt").to_pylist() == [[80.0, 90.0]] * 3
    assert combined.column("n").to_pylist() == _backbone_table(["a", "b", "c"]).column("n").to_pylist()
    assert combined.column("atom_mask").to_pylist() == [[True, False]] * 3


def test_active_and_parent_identities_are_propagated(tmp_path: Path) -> None:
    manifest, _, active, parent, _ = _run(tmp_path, ["PARSED_OK", "PARSED_WITH_WARNINGS"])
    assert manifest["active_universe"] == active
    assert manifest["parent_universe"] == parent
    assert active["model_count"] == 1 and parent["model_count"] == 2


def test_publication_is_atomic_on_write_failure(tmp_path: Path, monkeypatch) -> None:
    active, exclusions, canonical, _, _, _ = _fixture(tmp_path, ["PARSED_OK"] * 3)
    original = pq.write_table
    calls = 0

    def fail_second(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise OSError("synthetic write failure")
        return original(*args, **kwargs)

    monkeypatch.setattr("afdb.export.pq.write_table", fail_second)
    output = tmp_path / "final"
    with pytest.raises(OSError, match="synthetic"):
        compact_training_backbones(
            active,
            canonical,
            output,
            exclusions_path=exclusions,
            training_models_per_backbone_shard=2,
        )
    assert not (output / "training_backbone_shards").exists()
    assert not (output / "training_backbone_manifest.json").exists()
    assert not list(output.glob("*.tmp"))


def test_shard_membership_and_order_are_deterministic(tmp_path: Path) -> None:
    statuses = ["PARSED_OK"] * 12
    first = tmp_path / "first"
    second = tmp_path / "second"
    first.mkdir()
    second.mkdir()
    manifest_a, output_a, _, _, _ = _run(first, statuses, shard_size=5)
    active, exclusions, canonical, _, _, _ = _fixture(second, statuses, rows_per_canonical_shard=4)
    for path in canonical.glob("*.parquet"):
        table = pq.read_table(path)
        pq.write_table(table.take(pa.array(list(reversed(range(table.num_rows))))), path)
    output_b = second / "final"
    manifest_b = compact_training_backbones(
        active,
        canonical,
        output_b,
        exclusions_path=exclusions,
        training_models_per_backbone_shard=5,
    )
    for item_a, item_b in zip(manifest_a["shards"], manifest_b["shards"], strict=True):
        ids_a = pq.read_table(output_a / item_a["path"], columns=["model_id"])[0].to_pylist()
        ids_b = pq.read_table(output_b / item_b["path"], columns=["model_id"])[0].to_pylist()
        assert ids_a == ids_b == _rank_ordered(ids_a, 12)


def test_training_shards_follow_global_rank_across_shards(tmp_path: Path) -> None:
    manifest, output, _, _, _ = _run(tmp_path, ["PARSED_OK"] * 12, shard_size=5)
    records = _records(12).set_index("model_id")
    ranks = [
        int(records.global_rank[model_id])
        for item in manifest["shards"]
        for model_id in pq.read_table(output / item["path"], columns=["model_id"])[0].to_pylist()
    ]
    assert ranks == list(range(1, 13)) and sorted(records.index) != _rank_ordered(list(records.index), 12)
    assert [item["row_count"] for item in manifest["shards"]] == [5, 5, 2]
    assert [(item["global_rank_first"], item["global_rank_last"]) for item in manifest["shards"]] == [
        (1, 5),
        (6, 10),
        (11, 12),
    ]
    assert manifest["order_column"] == "global_rank"
    assert manifest["canonical_order"].startswith("global_rank ASC")


def test_active_metadata_without_global_rank_fails(tmp_path: Path) -> None:
    active, exclusions, canonical, identity, parent, _ = _fixture(tmp_path, ["PARSED_OK"])
    frame = pd.read_parquet(active).drop(columns=["global_rank"])
    write_parquet_with_universe(frame, active, identity, parent=parent)
    with pytest.raises(TrainingBackboneCompactionError, match="lacks global_rank"):
        compact_training_backbones(active, canonical, tmp_path / "final", exclusions_path=exclusions)


def test_invalid_plddt_length_fails(tmp_path: Path) -> None:
    active, exclusions, canonical, _, _, _ = _fixture(tmp_path, ["PARSED_OK"])
    bad = _backbone_table(["AF-P00000000-F1"]).set_column(
        2, "plddt", pa.array([[80.0]], type=pa.list_(pa.float32()))
    )
    pq.write_table(bad, next(canonical.glob("*.parquet")))
    with pytest.raises(TrainingBackboneCompactionError, match="length mismatch"):
        compact_training_backbones(active, canonical, tmp_path / "final", exclusions_path=exclusions)


def test_no_pae_dependency() -> None:
    # export.py also holds the CIF-only export, which rejects pae_ columns by name.
    functions = (export._load_active_and_parent, export._locate_backbones, compact_training_backbones)
    source = "".join(inspect.getsource(function) for function in functions)
    assert "step4" not in source.lower()
    assert "pae" not in source.lower()
    imported = [
        node.module or ""
        for node in ast.walk(ast.parse(inspect.getsource(export)))
        if isinstance(node, ast.ImportFrom)
    ]
    assert not any("step4" in name or "pae" in name for name in imported)
