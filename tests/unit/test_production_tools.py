from __future__ import annotations

import json
import os
import shutil
import time
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import yaml

from afdb import batch, cli, download, split
from afdb.batch import complete_batch, finalize_dataset, next_rank_start, prepare_batch, run_batch
from afdb.config import (
    ConfigurationError,
    IntegrityError,
    PreflightBlocked,
    RuntimeFailure,
    find_project_root,
    ignored_keys,
    load_yaml_strict,
    sha256_file,
)
from afdb.download import DISK_BYTES_PER_MODEL, DISK_SAFETY_FACTOR, MINIMUM_FREE_DISK_GB, disk_requirement
from afdb.export import EXCLUSION_SCHEMA, TRAINING_ORDER, TrainingBackboneCompactionError
from afdb.universe import (
    UNIVERSE,
    UNIVERSE_MANIFEST,
    read_universe,
    stored_universe,
    universe_fingerprint,
    write_parquet_with_universe,
)
from test_production_universe import ACCESSIONS, build

ROOT = Path(__file__).resolve().parents[2]


def _universe(path: Path, count: int = 8) -> pd.DataFrame:
    frame = pd.DataFrame(
        {
            "global_rank": list(range(1, count + 1)),
            "rep_id": [f"R{i}" for i in range(count)],
            "entry_id": [f"P{i}" for i in range(count)],
            "model_id": [f"AF-P{i}-F1" for i in range(count)],
            "accession": [f"P{i}" for i in range(count)],
            "model_version": ["6"] * count,
            "model_start": [1] * count,
            "model_end": [40] * count,
            "model_length": [40] * count,
            "length_bin": ["40-49"] * count,
            "is_representative": [True] * count,
            "is_dark": [False] * count,
            "n_members": [2] * count,
            "rep_length": [40] * count,
            "avg_length": [40.0] * count,
            "rep_plddt": [95.0] * count,
            "avg_plddt": [86.0] * count,
            "member_tax_id": pd.Series([None] * count, dtype="Int64"),
            "cluster_lca_tax_id": pd.Series([0] * count, dtype="Int64"),
        }
    )
    frame.to_parquet(path, index=False)
    return frame


def test_prepare_batch_exact_slice_identity_and_workspace(tmp_path: Path) -> None:
    universe_path = tmp_path / "universe.parquet"
    universe = _universe(universe_path)
    manifest = prepare_batch(universe_path, "batch000", 2, 4, tmp_path / "work")
    root = tmp_path / "work/batch000"
    selection = pd.read_parquet(root / "batch_selection.parquet")
    assert selection.global_rank.tolist() == [2, 3, 4, 5]
    assert selection.model_id.tolist() == universe.iloc[1:5].model_id.tolist()
    identity = read_universe(root / "input/step2_member_models.parquet")
    assert identity == manifest["universe"] == universe_fingerprint(selection.model_id)
    assert identity["model_count"] == 4
    assert not (root / "parent_identity.json").exists()
    assert find_project_root(root / "config/step3_download.yaml") == root
    # The configs hold paths relative to the batch, none of this machine.
    config = (root / "config/step3_download.yaml").read_text()
    assert str(tmp_path) not in config and str(Path.home()) not in config


def test_prepare_batch_is_deterministic_and_rejects_bad_slice(tmp_path: Path) -> None:
    universe_path = tmp_path / "universe.parquet"
    _universe(universe_path)
    first = prepare_batch(universe_path, "a", 1, 3, tmp_path / "one")
    second = prepare_batch(universe_path, "a", 1, 3, tmp_path / "two")
    assert first["universe"] == second["universe"]
    assert first["hashes"]["selection"] == second["hashes"]["selection"]
    with pytest.raises(RuntimeError, match="cardinality"):
        prepare_batch(universe_path, "bad", 7, 3, tmp_path / "three")


def test_prepare_batch_verifies_a_stored_fingerprint_and_warns_without_one(tmp_path: Path, capsys) -> None:
    universe_path = tmp_path / "universe.parquet"
    frame = _universe(universe_path)
    # A legacy universe has no afdb.universe key: one warning line, and the batch is prepared.
    prepare_batch(universe_path, "legacy", 1, 2, tmp_path / "work")
    warning = capsys.readouterr().err
    assert warning.startswith("warning:") and "afdb.universe" in warning
    assert warning.count("\n") == 1
    write_parquet_with_universe(frame, universe_path, universe_fingerprint(frame.model_id))
    prepare_batch(universe_path, "verified", 1, 2, tmp_path / "work")
    assert capsys.readouterr().err == ""
    # A stored fingerprint that does not match the model_id column fails before any write.
    table = pa.Table.from_pandas(frame, preserve_index=False)
    wrong = json.dumps(universe_fingerprint(frame.model_id[:-1]), sort_keys=True).encode()
    pq.write_table(
        table.replace_schema_metadata({**table.schema.metadata, b"afdb.universe": wrong}), universe_path
    )
    with pytest.raises(RuntimeError, match="model universe mismatch"):
        prepare_batch(universe_path, "tampered", 1, 2, tmp_path / "work")
    assert not (tmp_path / "work/tampered").exists()


def test_streaming_fingerprint_matches_in_memory_bit_for_bit() -> None:
    ids = [f"AF-P{i}-F1" for i in range(37)]
    assert universe_fingerprint(iter(sorted(ids)), presorted=True) == universe_fingerprint(ids[::-1])
    with pytest.raises(RuntimeError, match="not sorted"):
        universe_fingerprint(iter(sorted(ids)[::-1]), presorted=True)


def _production_universe(tmp_path: Path) -> Path:
    """A production universe built by afdb select, members and universe (the fixture release of
    test_production_universe): the directory with its Parquet and its manifest."""
    return build(tmp_path, "production")


def _complete_batch(
    root: Path,
    batch_id: str,
    rank_start: int,
    records: pd.DataFrame,
    min_model_plddt: float | None = 70.0,
    *,
    universe: Path,
) -> Path:
    """A COMPLETE batch manifest and artifacts, prepared (like afdb batch prepare records it) from
    the production universe Parquet `universe`."""
    root.mkdir(parents=True)
    parent = universe_fingerprint(records.model_id)
    active = universe_fingerprint(records.model_id)
    metadata = root / "final/metadata.parquet"
    metadata.parent.mkdir()
    write_parquet_with_universe(records.sort_values("model_id"), metadata, active)
    compact = root / "final/compact.csv.gz"
    compact.write_bytes(b"compact")
    exclusions = root / "final/exclusions.parquet"
    exclusions.write_bytes(b"excluded")
    shard_dir = root / "final/training_backbone_shards"
    shard_dir.mkdir()
    shard = shard_dir / "backbone-00000.parquet"
    shard.write_bytes(b"shard")
    training = root / "final/training_backbone_manifest.json"
    training.write_text(
        json.dumps(
            {
                "active_universe": active,
                "shards": [
                    {
                        "path": "training_backbone_shards/backbone-00000.parquet",
                        "row_count": len(records),
                        "file_size_bytes": shard.stat().st_size,
                        "sha256": sha256_file(shard),
                    }
                ],
            }
        )
    )
    manifest = {
        "schema_version": "afdb.production-batch.manifest.v1",
        "batch_id": batch_id,
        "global_rank_start": rank_start,
        "global_rank_end": rank_start + len(records) - 1,
        "requested_count": len(records),
        "universe": parent,
        "status": "COMPLETE",
        "active_universe": active,
        "excluded_count": 0,
        "training_model_count": len(records),
        "min_model_plddt": min_model_plddt,
        "production_universe": stored_universe(universe),
        "production_universe_sha256": sha256_file(universe),
        "metadata_parquet_path": "final/metadata.parquet",
        "compact_csv_path": "final/compact.csv.gz",
        "exclusions_path": "final/exclusions.parquet",
        "training_backbone_manifest_path": "final/training_backbone_manifest.json",
        "hashes": {
            "metadata_parquet": sha256_file(metadata),
            "compact_csv": sha256_file(compact),
            "exclusions": sha256_file(exclusions),
            "training_backbone_manifest": sha256_file(training),
        },
    }
    path = root / "batch_manifest.json"
    path.write_text(json.dumps(manifest))
    return path


def _records(start: int, count: int) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "model_id": f"AF-P{i}-F1",
                "accession": f"P{i}",
                "model_version": "6",
                "model_start": 1,
                "model_end": 40,
                "model_length": 40,
            }
            for i in range(start, start + count)
        ]
    )


def test_finalize_two_batches_global_identity(tmp_path: Path) -> None:
    production = _production_universe(tmp_path)
    one = _complete_batch(tmp_path / "b1", "b1", 1, _records(0, 2), universe=production / UNIVERSE)
    two = _complete_batch(tmp_path / "b2", "b2", 3, _records(2, 2), universe=production / UNIVERSE)
    universe = production / UNIVERSE_MANIFEST
    result = finalize_dataset([one, two], universe, tmp_path / "dataset.json", source_commit="abc")
    expected = universe_fingerprint(pd.concat([_records(0, 2), _records(2, 2)]).model_id)
    assert result["batch_count"] == 2
    assert result["active_total"] == 4
    assert result["global_active_universe"] == expected
    assert result["min_model_plddt"] == 70.0
    assert [item["min_model_plddt"] for item in result["batches"]] == [70.0, 70.0]
    document = json.loads(universe.read_text())
    # Every path is relative to the directory of the dataset manifest.
    assert result["production_universe_manifest"] == {
        "path": Path(os.path.relpath(universe, tmp_path)).as_posix(),
        "sha256": sha256_file(universe),
        "model_count": document["model_count"],
        "universe": document["universe"],
        "model_universe_sha256": document["files"]["model_universe"]["sha256"],
    }


def test_finalize_writes_paths_relative_to_the_manifest_and_survives_a_move(tmp_path: Path) -> None:
    site = tmp_path / "site"
    production = _production_universe(site)
    work = site / "work"
    one = _complete_batch(work / "b1", "b1", 1, _records(0, 2), universe=production / UNIVERSE)
    universe = production / UNIVERSE_MANIFEST
    result = finalize_dataset([one], universe, work / "dataset.json", source_commit="abc")
    assert str(tmp_path) not in (work / "dataset.json").read_text()
    assert result["batches"][0]["batch_root"] == "b1"
    assert result["training_shards"][0]["path"] == "b1/final/training_backbone_shards/backbone-00000.parquet"
    assert result["production_universe_manifest"]["path"] == Path(os.path.relpath(universe, work)).as_posix()
    # The whole tree copied elsewhere: afdb split --dataset-manifest still finds the batch, by its
    # batch_root or, in a manifest without it, by the training shard.
    moved = tmp_path / "moved"
    shutil.copytree(site, moved)
    assert split.dataset_batch_roots(moved / "work/dataset.json") == [(moved / "work/b1").resolve()]
    document = json.loads((moved / "work/dataset.json").read_text())
    for item in document["batches"]:
        del item["batch_root"]
    (moved / "work/dataset.json").write_text(json.dumps(document))
    assert split.dataset_batch_roots(moved / "work/dataset.json") == [(moved / "work/b1").resolve()]


@pytest.mark.parametrize("other", [80.0, None])
def test_finalize_rejects_batches_of_another_training_policy(tmp_path: Path, other) -> None:
    production = _production_universe(tmp_path)
    universe = production / UNIVERSE_MANIFEST
    one = _complete_batch(tmp_path / "b1", "b1", 1, _records(0, 2), universe=production / UNIVERSE)
    two = _complete_batch(
        tmp_path / "b2", "b2", 3, _records(2, 2), min_model_plddt=other, universe=production / UNIVERSE
    )
    with pytest.raises(RuntimeError, match="different min_model_plddt"):
        finalize_dataset([one, two], universe, tmp_path / "dataset.json", source_commit="abc")


def test_finalize_rejects_overlap_duplicate_and_bad_hash(tmp_path: Path) -> None:
    production = _production_universe(tmp_path)
    universe = production / UNIVERSE_MANIFEST
    one = _complete_batch(tmp_path / "b1", "b1", 1, _records(0, 2), universe=production / UNIVERSE)
    overlap = _complete_batch(tmp_path / "b2", "b2", 2, _records(2, 2), universe=production / UNIVERSE)
    with pytest.raises(RuntimeError, match="overlapping"):
        finalize_dataset([one, overlap], universe, tmp_path / "x.json", source_commit="x")
    duplicate = _complete_batch(tmp_path / "b3", "b3", 3, _records(0, 1), universe=production / UNIVERSE)
    with pytest.raises(RuntimeError, match="duplicate model_id: AF-P0-F1"):
        finalize_dataset([one, duplicate], universe, tmp_path / "y.json", source_commit="x")
    document = json.loads(one.read_text())
    document["hashes"]["metadata_parquet"] = "0" * 64
    one.write_text(json.dumps(document))
    with pytest.raises(RuntimeError, match="bad metadata hash"):
        finalize_dataset([one], universe, tmp_path / "z.json", source_commit="x")


@pytest.mark.parametrize(
    ("error_type", "message", "reason", "kind"),
    [
        ("DIRECT_FAILURE", "HTTP_404", "HTTP_404", "definitive"),
        ("API_FALLBACK_FAILED", "HTTP_410", "HTTP_410", "definitive"),
        ("API_EXACT_MODEL_NOT_FOUND", "API_EXACT_MODEL_NOT_FOUND", "API_EXACT_MODEL_NOT_FOUND", "definitive"),
        ("VERSION_MISMATCH_NO_SUBSTITUTION", None, "VERSION_MISMATCH_NO_SUBSTITUTION", "definitive"),
        ("DIRECT_FAILURE", "HTTP_429", "HTTP_429", "transient"),
        ("API_FALLBACK_FAILED", "HTTP_429", "HTTP_429", "transient"),
        ("DIRECT_FAILURE", "HTTP_503", "HTTP_503", "transient"),
        ("DIRECT_FAILURE", "DIRECT_RETRIES_EXHAUSTED", "DIRECT_RETRIES_EXHAUSTED", "transient"),
        ("API_HTTP_503", "API_HTTP_503", "API_HTTP_503", "transient"),
        ("API_TRANSPORT_ERROR:ReadTimeout", None, "API_TRANSPORT_ERROR", "transient"),
        ("DIRECT_FAILURE", "UNSAFE_REDIRECT:https://example.org/x", "UNSAFE_REDIRECT", "transient"),
        ("DIRECT_FAILURE", "CONTENT_INVALID:too short", "CONTENT_INVALID", "transient"),
        (None, None, "UNKNOWN", "transient"),
    ],
)
def test_download_failures_are_definitive_only_when_the_model_is_absent(error_type, message, reason, kind):
    assert download.failure_reason(error_type, message) == reason
    assert download.failure_class(reason) == kind


def test_download_failure_classes_count_the_download_exclusions(tmp_path: Path) -> None:
    record = {"accession": "P", "model_version": "6", "model_start": 1, "model_end": 40, "model_length": 40}
    rows = [
        ("download", "API_FALLBACK_FAILED", "HTTP_429"),
        ("download", "DIRECT_FAILURE", "HTTP_429"),
        ("download", "API_EXACT_MODEL_NOT_FOUND", "API_EXACT_MODEL_NOT_FOUND"),
        ("download", "API_HTTP_503", "API_HTTP_503"),
        # Not download failures: a parse failure and a training-policy exclusion.
        ("parse", None, None),
        ("training_policy", None, None),
    ]
    table = pa.Table.from_pylist(
        [
            {
                "model_id": f"AF-P{index}-F1",
                **record,
                "exclusion_stage": stage,
                "download_error_type": error_type,
                "download_error_message": message,
            }
            for index, (stage, error_type, message) in enumerate(rows)
        ],
        schema=EXCLUSION_SCHEMA,
    )
    pq.write_table(table, tmp_path / "exclusions.parquet")
    assert batch.download_failure_classes(tmp_path / "exclusions.parquet") == {
        "definitive": {"count": 1, "reasons": {"API_EXACT_MODEL_NOT_FOUND": 1}},
        "transient": {"count": 3, "reasons": {"API_HTTP_503": 1, "HTTP_429": 2}},
    }


def test_finalize_refuses_unaccepted_transient_download_failures(tmp_path: Path, capsys) -> None:
    production = _production_universe(tmp_path)
    universe = production / UNIVERSE_MANIFEST
    one = _complete_batch(tmp_path / "b1", "b1", 1, _records(0, 2), universe=production / UNIVERSE)
    document = json.loads(one.read_text())
    classes = {
        "definitive": {"count": 1, "reasons": {"HTTP_404": 1}},
        "transient": {"count": 2, "reasons": {"HTTP_429": 2}},
    }
    failures = {
        "download": 3,
        "parse": 0,
        "total": 3,
        "download_classes": classes,
        "transient_accepted": False,
    }
    one.write_text(json.dumps({**document, "permanent_failures": failures}))
    with pytest.raises(
        PreflightBlocked, match=r"2 transient download failures \(HTTP_429: 2\) were not accepted"
    ):
        finalize_dataset([one], universe, tmp_path / "dataset.json", source_commit="x")
    argv = ["batch", "finalize", "--batch-manifest", str(one), "--production-universe-manifest"]
    argv += [str(universe), "--output", str(tmp_path / "dataset.json"), "--source-commit", "x"]
    assert cli.main(argv) == 3 and "--retry-failed" in capsys.readouterr().err
    assert not (tmp_path / "dataset.json").exists()
    # Accepted: the dataset manifest records them with the definitive ones.
    one.write_text(json.dumps({**document, "permanent_failures": {**failures, "transient_accepted": True}}))
    result = finalize_dataset([one], universe, tmp_path / "dataset.json", source_commit="x")
    assert result["download_failures"] == {"definitive": 1, "transient_accepted": 2}
    assert result["batches_with_accepted_transient_failures"] == ["b1"]
    assert result["batches"][0]["download_failures"] == {
        "definitive": 1,
        "transient_accepted": 2,
        "reasons": {"definitive": {"HTTP_404": 1}, "transient": {"HTTP_429": 2}},
    }
    # Only definitive failures: nothing to accept.
    definitive_only = {**failures, "download": 1, "total": 1}
    definitive_only["download_classes"] = {**classes, "transient": {"count": 0, "reasons": {}}}
    one.write_text(json.dumps({**document, "permanent_failures": definitive_only}))
    result = finalize_dataset([one], universe, tmp_path / "dataset2.json", source_commit="x")
    assert result["batches_with_accepted_transient_failures"] == []
    # A batch completed before the classes, with download failures, must be classified first.
    one.write_text(json.dumps({**document, "permanent_failures": {"download": 3, "parse": 0, "total": 3}}))
    with pytest.raises(PreflightBlocked, match="without their class"):
        finalize_dataset([one], universe, tmp_path / "dataset3.json", source_commit="x")


def test_prepare_batch_records_its_production_universe(tmp_path: Path) -> None:
    production = _production_universe(tmp_path)
    manifest = prepare_batch(production / UNIVERSE, "b000", 1, 2, tmp_path / "work")
    document = json.loads((production / UNIVERSE_MANIFEST).read_text())
    # The fingerprint and the Parquet sha256 that afdb universe recorded in its manifest.
    assert manifest["production_universe"] == document["universe"] == read_universe(production / UNIVERSE)
    assert manifest["production_universe_sha256"] == document["files"]["model_universe"]["sha256"]
    # A legacy universe Parquet without its fingerprint: nothing to match with a manifest.
    legacy = tmp_path / "legacy.parquet"
    _universe(legacy)
    assert prepare_batch(legacy, "b001", 1, 2, tmp_path / "work")["production_universe"] is None


def test_finalize_refuses_batches_of_another_universe_or_without_one(tmp_path: Path, capsys) -> None:
    production = _production_universe(tmp_path)
    universe = production / UNIVERSE_MANIFEST
    one = _complete_batch(tmp_path / "b1", "b1", 1, _records(0, 2), universe=production / UNIVERSE)
    # A batch of another universe (here without AF-R1-F1): the rank intervals are not comparable.
    other = build(tmp_path, "other", accessions=ACCESSIONS[1:])
    foreign = _complete_batch(tmp_path / "b2", "b2", 3, _records(2, 2), universe=other / UNIVERSE)
    with pytest.raises(IntegrityError, match="b2/batch_manifest.json: the batch was prepared from another"):
        finalize_dataset([one, foreign], universe, tmp_path / "x.json", source_commit="x")
    # The same models in another universe Parquet (another gate or cap file, say).
    document = json.loads(one.read_text())
    one.write_text(json.dumps({**document, "production_universe_sha256": "0" * 64}))
    with pytest.raises(IntegrityError, match="prepared from another production universe"):
        finalize_dataset([one], universe, tmp_path / "x.json", source_commit="x")
    # A batch prepared before the binding is refused, through the CLI with exit code 4.
    legacy = {k: v for k, v in document.items() if not k.startswith("production_universe")}
    one.write_text(json.dumps(legacy))
    argv = ["batch", "finalize", "--batch-manifest", str(one), "--production-universe-manifest"]
    argv += [str(universe), "--output", str(tmp_path / "x.json"), "--source-commit", "x"]
    assert cli.main(argv) == 4
    err = capsys.readouterr().err
    assert "the batch records no production universe" in err and "prepare and run it again" in err
    assert not (tmp_path / "x.json").exists()
    # The universe manifest must be one of afdb universe.
    one.write_text(json.dumps(document))
    fake = tmp_path / "fake_manifest.json"
    fake.write_text(json.dumps({"model_count": 4}))
    with pytest.raises(IntegrityError, match="is not a production universe manifest"):
        finalize_dataset([one], fake, tmp_path / "x.json", source_commit="x")


def test_finalize_matches_a_universe_without_fingerprint_by_its_sha256(tmp_path: Path) -> None:
    # A universe written before the fingerprints: no afdb.universe metadata in the Parquet, and a
    # manifest (schema v1) that records only the Parquet sha256.
    legacy = tmp_path / "legacy.parquet"
    _universe(legacy)
    manifest = tmp_path / "production_universe_manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "schema_version": "afdb.production-universe.manifest.v1",
                "model_count": 8,
                "files": {"model_universe": {"name": legacy.name, "sha256": sha256_file(legacy)}},
            }
        )
    )
    one = _complete_batch(tmp_path / "b1", "b1", 1, _records(0, 2), universe=legacy)
    assert json.loads(one.read_text())["production_universe"] is None
    result = finalize_dataset([one], manifest, tmp_path / "dataset.json", source_commit="x")
    assert result["production_universe_manifest"]["universe"] is None
    assert result["production_universe_manifest"]["model_universe_sha256"] == sha256_file(legacy)
    # A batch of a fingerprinted universe is not a slice of it.
    production = _production_universe(tmp_path)
    two = _complete_batch(tmp_path / "b2", "b2", 3, _records(2, 2), universe=production / UNIVERSE)
    with pytest.raises(
        IntegrityError, match=r"models sha256=.*\), not from that of the manifest \(no fingerprint"
    ):
        finalize_dataset([one, two], manifest, tmp_path / "dataset.json", source_commit="x")


def _exported_batch(tmp_path: Path, **contract_changes) -> Path:
    tmp_path.mkdir(parents=True, exist_ok=True)
    universe_path = tmp_path / "universe.parquet"
    _universe(universe_path, 2)
    prepare_batch(universe_path, "batch000", 1, 2, tmp_path / "work")
    root = tmp_path / "work/batch000"
    prepared = json.loads((root / "batch_manifest.json").read_text())
    final = root / "final"
    final.mkdir()
    records = pd.read_parquet(root / "input/step2_member_models.parquet")
    active = universe_fingerprint(records.model_id)
    write_parquet_with_universe(
        records.sort_values("model_id"),
        final / "afdb_cif_only_model_metadata_full.parquet",
        active,
    )
    (final / "afdb_cif_only_model_metadata_compact.csv.gz").write_bytes(b"compact")
    (final / "cif_only_exclusions.parquet").write_bytes(b"excluded")
    (final / "provenance.parquet").write_bytes(b"provenance")
    training = {"active_universe": active, "shards": [{"row_count": 2}]}
    (final / "training_backbone_manifest.json").write_text(json.dumps(training))
    contract = {
        "active_universe": active,
        "parent_universe": prepared["universe"],
        "excluded_model_count": 0,
        "download_success_count": 2,
        "download_failure_count": 0,
        "parse_output_written_count": 2,
        "parsed_ok_count": 2,
        "parsed_with_warnings_count": 0,
        "parse_failure_count": 0,
        **contract_changes,
    }
    (final / "cif_only_export_contract.json").write_text(json.dumps(contract))
    return root


def test_complete_batch_updates_prepared_manifest(tmp_path: Path) -> None:
    completed = complete_batch(_exported_batch(tmp_path, min_model_plddt=70.0))
    assert completed["status"] == "COMPLETE"
    assert completed["training_model_count"] == 2
    assert completed["active_universe"] == completed["universe"]
    assert completed["min_model_plddt"] == 70.0
    assert completed["permanent_failures"] == {
        "download": 0,
        "parse": 0,
        "total": 0,
        "download_classes": {
            "definitive": {"count": 0, "reasons": {}},
            "transient": {"count": 0, "reasons": {}},
        },
        "transient_accepted": False,
    }


def test_complete_batch_refuses_another_universe_and_unreconciled_counts(tmp_path: Path) -> None:
    foreign = universe_fingerprint(["AF-P0-F1", "AF-OTHER-F1"])
    other = _exported_batch(tmp_path / "other", parent_universe=foreign)
    with pytest.raises(RuntimeError, match="prepared/exported batch universe: model universe mismatch"):
        complete_batch(other)
    unreconciled = _exported_batch(tmp_path / "unreconciled", excluded_model_count=1)
    with pytest.raises(RuntimeError, match="requested/active/excluded reconciliation failed"):
        complete_batch(unreconciled)
    assert json.loads((unreconciled / "batch_manifest.json").read_text())["status"] == "PREPARED"


def test_batch_compact_refuses_training_shards_of_another_size_or_order(tmp_path: Path) -> None:
    root = _exported_batch(tmp_path)
    manifest = json.loads((root / "batch_manifest.json").read_text())
    training = root / "final/training_backbone_manifest.json"
    document = {
        **json.loads(training.read_text()),
        "training_models_per_backbone_shard": 5_000,
        "canonical_order": TRAINING_ORDER,
    }
    training.write_text(json.dumps(document))
    assert batch._compact(root, manifest) == "already compacted"
    for change in (
        {"training_models_per_backbone_shard": 2_000},
        {"canonical_order": "model_id ASC using Unicode code-point order"},
    ):
        training.write_text(json.dumps({**document, **change}))
        with pytest.raises(ConfigurationError, match="remove final/training_backbone_shards"):
            batch._compact(root, manifest)


def _prepared_batch(tmp_path: Path) -> Path:
    universe_path = tmp_path / "universe.parquet"
    _universe(universe_path, 2)
    prepare_batch(universe_path, "b000", 1, 2, tmp_path / "work")
    return (tmp_path / "work/b000").resolve()


def _fake_stages(monkeypatch, root: Path, calls: list, *, downloaded: int) -> None:
    from afdb.steps import step3_download_cif, step3_parse_cif

    def download(config, **kwargs):
        calls.append(("download", kwargs))
        report = root / "reports/step3b_full_download_result.json"
        report.parent.mkdir(exist_ok=True)
        previous = report.stat().st_mtime_ns if report.is_file() else 0
        report.write_text(
            json.dumps(
                {
                    "status": "FAIL_SYSTEMIC",
                    "scope_models": 2,
                    "downloaded_unparsed": downloaded,
                    "permanent_failures": 1,
                    "retried_failed": int(kwargs.get("retry_failed", False)),
                    "recovered_failed": 0,
                }
            )
        )
        # A new mtime, as a real run (longer than the file system's timestamp step) leaves.
        stamp = max(time.time_ns(), previous + 1)
        os.utime(report, ns=(stamp, stamp))
        raise RuntimeFailure("the internal runner exited with code 2")

    def parse(config, **kwargs):
        calls.append(("parse", kwargs))
        (root / "reports/step3c_full_parse_summary.json").write_text(
            json.dumps({"status_counts": {"FILE_MISSING": 1, "PARSED_OK": 1}})
        )

    monkeypatch.setattr(step3_download_cif, "run", download)
    monkeypatch.setattr(step3_parse_cif, "run", parse)
    monkeypatch.setattr(
        batch,
        "export_cif_only",
        lambda *args, **kwargs: (
            calls.append(("export", (*args, kwargs)))
            or {
                "model_count": 1,
                "excluded_model_count": 1,
                "low_model_plddt_count": 0,
                "min_model_plddt": kwargs["min_model_plddt"],
            }
        ),
    )
    monkeypatch.setattr(
        batch,
        "compact_training_backbones",
        lambda *args, **kwargs: calls.append(("compact", kwargs)) or {"shard_count": 1, "total_rows": 1},
    )
    no_failures = {"download_classes": batch.download_failure_classes(None)}
    monkeypatch.setattr(
        batch,
        "complete_batch",
        lambda path, **kwargs: (
            calls.append(("complete", path)) or {"status": "COMPLETE", "permanent_failures": no_failures}
        ),
    )


def test_batch_run_continues_past_permanent_download_failures(tmp_path: Path, monkeypatch, capsys) -> None:
    root = _prepared_batch(tmp_path)
    calls = []
    _fake_stages(monkeypatch, root, calls, downloaded=1)
    assert cli.main(["batch", "run", "--batch-root", str(root)]) == 0
    assert [name for name, _ in calls] == ["download", "parse", "export", "compact", "complete"]
    assert calls[0][1] == calls[1][1] == {"resume": True, "retry_failed": False}
    assert calls[2][1] == (
        root / "batch_selection.parquet",
        root / "data/parquet/step3c_model_metadata.parquet",
        root / "data/parquet/step3c/backbone_shards",
        root / "final",
        # The batch root is passed, not deduced from the metadata path.
        {"min_model_plddt": 70.0, "batch_root": root},
    )
    assert calls[3][1] == {
        "exclusions_path": root / "final/cif_only_exclusions.parquet",
        "training_models_per_backbone_shard": 5_000,
    }
    out = capsys.readouterr().out
    assert "1 downloaded, 1 permanent failures" in out
    assert "1 training, 1 excluded (0 with mean pLDDT < 70)" in out
    manifest = root / "batch_manifest.json"
    manifest.write_text(manifest.read_text().replace('"PREPARED"', '"COMPLETE"'))
    assert run_batch(root) == 0
    assert len(calls) == 5


def test_batch_export_takes_min_model_plddt_from_its_config(tmp_path: Path, monkeypatch) -> None:
    root = _prepared_batch(tmp_path)
    config = root / "config/cif_only_export.yaml"
    document = yaml.safe_load(config.read_text())
    assert document["min_model_plddt"] == 70.0
    manifest = json.loads((root / "batch_manifest.json").read_text())
    calls = []
    _fake_stages(monkeypatch, root, calls, downloaded=1)
    config.write_text(yaml.safe_dump({**document, "min_model_plddt": 80}))
    assert batch._export(root, manifest) == "1 training, 1 excluded (0 with mean pLDDT < 80)"
    assert calls[-1][1][-1] == {"min_model_plddt": 80.0, "batch_root": root}
    # A config written before the policy gets the default.
    config.write_text(yaml.safe_dump({k: v for k, v in document.items() if k != "min_model_plddt"}))
    batch._export(root, manifest)
    assert calls[-1][1][-1] == {"min_model_plddt": 70.0, "batch_root": root}
    config.write_text(yaml.safe_dump({**document, "min_model_plddt": 100}))
    with pytest.raises(ConfigurationError, match="min_model_plddt"):
        batch._export(root, manifest)


@pytest.mark.parametrize(("downloaded", "continue_flag"), [(0, "true"), (1, "false")])
def test_batch_run_stops_at_the_first_real_failure(
    tmp_path: Path, monkeypatch, capsys, downloaded: int, continue_flag: str
) -> None:
    root = _prepared_batch(tmp_path)
    config = root / "config/step3_download.yaml"
    config.write_text(
        config.read_text().replace(
            "continue_on_permanent_failure: true", f"continue_on_permanent_failure: {continue_flag}"
        )
    )
    calls = []
    _fake_stages(monkeypatch, root, calls, downloaded=downloaded)
    assert run_batch(root) == 5
    assert [name for name, _ in calls] == ["download"]
    assert "download  FAIL  RuntimeFailure" in capsys.readouterr().out


def _set_status(root: Path, status: str, **fields) -> None:
    path = root / "batch_manifest.json"
    path.write_text(json.dumps({**json.loads(path.read_text()), "status": status, **fields}))


def test_batch_run_retry_failed_reopens_a_complete_batch(tmp_path: Path, monkeypatch, capsys) -> None:
    from afdb.steps import step3_download_cif

    root = _prepared_batch(tmp_path)
    calls, statuses = [], []
    _fake_stages(monkeypatch, root, calls, downloaded=1)
    fake_download = step3_download_cif.run

    def download(config, **kwargs):
        statuses.append(json.loads((root / "batch_manifest.json").read_text())["status"])
        return fake_download(config, **kwargs)

    monkeypatch.setattr(step3_download_cif, "run", download)
    _set_status(root, "COMPLETE", permanent_failures={"download": 1, "parse": 0, "total": 1})
    # By default a COMPLETE batch is not run again; the run says that a retry is possible.
    assert run_batch(root) == 0 and not calls
    out = capsys.readouterr().out
    assert out.startswith("batch b000: already COMPLETE\n")
    assert "1 permanent failures (1 download, 0 parse) are exclusions: afdb batch run --retry-failed" in out

    assert cli.main(["batch", "run", "--batch-root", str(root), "--retry-failed"]) == 0
    assert [name for name, _ in calls] == ["download", "parse", "export", "compact", "complete"]
    assert calls[0][1] == calls[1][1] == {"resume": True, "retry_failed": True}
    # The batch is RETRYING from the first stage until complete marks it COMPLETE again.
    assert statuses == ["RETRYING"]
    out = capsys.readouterr().out
    assert "retry     PASS  COMPLETE batch reopened, RETRYING until it is complete again" in out
    assert "download  PASS  1 downloaded, 1 permanent failures (0 of 1 retried recovered)" in out

    # The fake complete stage left it RETRYING, like a retry stopped part-way: the next run,
    # with or without the flag, goes on retrying.
    calls.clear()
    assert run_batch(root) == 0
    assert calls[0][1] == {"resume": True, "retry_failed": True} and statuses[-1] == "RETRYING"
    assert "retry     PASS  RETRYING batch" in capsys.readouterr().out

    # Once the PAE step 4 has read the core outputs, a retry is refused before any stage.
    (root / "pae_manifest.json").write_text("{}")
    calls.clear()
    assert run_batch(root, retry_failed=True) == 3 and not calls
    assert "retry     FAIL  PreflightBlocked: the PAE step 4 was built on" in capsys.readouterr().out


def test_batch_compact_of_a_retry_replaces_the_shards_of_other_active_models(
    tmp_path: Path, monkeypatch
) -> None:
    root = _exported_batch(tmp_path)
    manifest = json.loads((root / "batch_manifest.json").read_text())
    final = root / "final"
    training, shards = final / "training_backbone_manifest.json", final / "training_backbone_shards"
    # Shards of an earlier export with one active model.
    old = {"active_universe": universe_fingerprint(["AF-P0-F1"]), "active_model_count": 1, "shards": []}
    training.write_text(json.dumps(old))
    shards.mkdir()
    (shards / "backbone-00000.parquet").write_bytes(b"old shard")
    attempts = []

    def compact(*args, **kwargs):
        attempts.append(training.exists() or shards.exists())
        if len(attempts) == 1:
            raise TrainingBackboneCompactionError("simulated failure")
        shards.mkdir()
        training.write_text("{}")
        return {"shard_count": 1, "total_rows": 2}

    monkeypatch.setattr(batch, "compact_training_backbones", compact)
    # A failed rebuild puts the old shards back.
    with pytest.raises(TrainingBackboneCompactionError, match="simulated"):
        batch._compact(root, manifest, retry_failed=True)
    assert json.loads(training.read_text()) == old
    assert (shards / "backbone-00000.parquet").read_bytes() == b"old shard"
    assert batch._compact(root, manifest, retry_failed=True) == (
        "1 shards, 2 rows (replaced the shards of 1 models)"
    )
    # The compaction always started without the old shards, which are gone now.
    assert attempts == [False, False]
    assert not (shards / "backbone-00000.parquet").exists()
    assert not (final / ".training-backbone-replaced").exists()


def test_config_writers_hold_no_obsolete_keys_and_match_the_template(tmp_path: Path) -> None:
    root = _prepared_batch(tmp_path)
    parse_config = yaml.safe_load((root / "config/step3_parse.yaml").read_text())
    download_config = yaml.safe_load((root / "config/step3_download.yaml").read_text())
    export_config = yaml.safe_load((root / "config/cif_only_export.yaml").read_text())
    assert "models_per_batch" not in parse_config["parallel"] and "benchmark" not in parse_config
    # Neither the writers nor the production configs hold a key that the code does not read.
    assert ignored_keys(parse_config, "step3_parse") == []
    assert ignored_keys(download_config, "step3_download") == []
    for name, command in (("step3_parse.yaml", "step3_parse"), ("step3_download.yaml", "step3_download")):
        production = yaml.safe_load((ROOT / "config/production" / name).read_text())
        assert ignored_keys(production, command) == []
        # The same keys and values as the batch configs, but for the input paths and the root.
        written = download_config if command == "step3_download" else parse_config
        assert {k: v for k, v in production.items() if k not in ("project_root", "inputs")} == {
            k: v for k, v in written.items() if k not in ("project_root", "inputs")
        }
    assert "minimum_free_disk_gb" not in download_config
    assert download_config["resources"] == {
        "disk_bytes_per_model": DISK_BYTES_PER_MODEL,
        "disk_safety_factor": DISK_SAFETY_FACTOR,
        "minimum_free_disk_gb": MINIMUM_FREE_DISK_GB,
    }
    template = yaml.safe_load((ROOT / "config/production/cif_only_template.yaml").read_text())
    assert template["parse"] == {
        "workers": parse_config["parallel"]["default_max_workers_laptop"],
        "models_per_output_shard": parse_config["parallel"]["models_per_output_shard"],
        "coordinate_dtype": parse_config["output"]["coordinate_dtype"],
        "dssp": parse_config["dssp"],
    }
    assert (
        template["training_export"]["training_models_per_backbone_shard"]
        == export_config["training_models_per_backbone_shard"]
    )
    assert template["training_export"]["min_model_plddt"] == export_config["min_model_plddt"]


def test_disk_requirement_is_proportional_to_the_batch(tmp_path: Path, monkeypatch) -> None:
    root = _prepared_batch(tmp_path)
    config = load_yaml_strict(root / "config/step3_download.yaml", "step3_download")
    small, large = (disk_requirement(count, config["resources"]) for count in (10, 100_000))
    assert small["required_free_disk_bytes"] == 1024**3  # the floor
    assert large["required_free_disk_bytes"] == 100_000 * 300_000 * 2
    # Older configs get the defaults; their minimum_free_disk_gb is still the floor.
    assert disk_requirement(10, None) == small
    assert disk_requirement(10, {"minimum_free_disk_gb": 60})["required_free_disk_bytes"] == 60 * 1024**3
    with pytest.raises(ConfigurationError, match="disk_safety_factor"):
        disk_requirement(10, {"disk_safety_factor": -1})
    free = 2 * 1024**3
    monkeypatch.setattr(download.shutil, "disk_usage", lambda path: SimpleNamespace(free=free))
    gate = download.input_gate(root, config)
    assert gate["status"] == "PASS" and gate["disk_requirement"]["model_count"] == 2
    config["resources"]["disk_bytes_per_model"] = free
    [failure] = download.input_gate(root, config)["failures"]
    # The failure says how much is free and how much the pending models need.
    assert failure.startswith("insufficient disk: 2.147 GB free, 8.590 GB required = max(1.074 GB, 2 pending")


def test_disk_gate_counts_only_the_models_still_to_download(tmp_path: Path, monkeypatch) -> None:
    from afdb.state import DownloadState, transaction

    root = _prepared_batch(tmp_path)
    config = load_yaml_strict(root / "config/step3_download.yaml", "step3_download")
    config["resources"] = {"disk_bytes_per_model": 10**12, "minimum_free_disk_gb": 1}
    monkeypatch.setattr(download.shutil, "disk_usage", lambda path: SimpleNamespace(free=2 * 1024**3))
    models = pd.read_parquet(root / "input/step2_member_models.parquet")
    ids = models.model_id.tolist()
    # The state as afdb.download.prepare seeds it.
    with DownloadState(root / config["full_state"]) as state, transaction(state.con):
        state.seed(download._seed_rows(models))
    assert download.input_gate(root, config)["pending_models"] == 2
    assert download.input_gate(root, config)["status"] == "FAIL"
    # One model downloaded, one a permanent failure: nothing left to fetch, only the floor counts,
    # unless --retry-failed fetches the failure again.
    with DownloadState(root / config["full_state"]) as state:
        state.update(ids[0], state="DOWNLOADED_UNPARSED")
        state.update(ids[1], state="PERMANENT_FAILURE")
    gate = download.input_gate(root, config)
    assert (gate["status"], gate["pending_models"], gate["disk_requirement"]["required_free_disk_bytes"]) == (
        "PASS",
        0,
        1024**3,
    )
    retry = download.input_gate(root, config, retry_failed=True)
    assert (retry["status"], retry["pending_models"]) == ("FAIL", 1)


def test_prepare_rank_start_auto_follows_complete_batches(tmp_path: Path, capsys) -> None:
    universe_path = tmp_path / "universe.parquet"
    _universe(universe_path)
    work = tmp_path / "work"
    assert next_rank_start(work, "b1", 3) == 1
    prepare_batch(universe_path, "b1", 1, 3, work)
    manifest = work / "b1/batch_manifest.json"
    manifest.write_text(manifest.read_text().replace('"PREPARED"', '"COMPLETE"'))
    argv = [
        "batch",
        "prepare",
        "--universe",
        str(universe_path),
        "--rank-start",
        "auto",
        "--count",
        "2",
        "--workspace-root",
        str(work),
    ]
    assert cli.main([*argv, "--batch-id", "b2"]) == 0
    assert pd.read_parquet(work / "b2/batch_selection.parquet").global_rank.tolist() == [4, 5]
    # b2 is only PREPARED, so the next automatic slice would start at 4 again: a runtime failure
    # with its message, without a traceback.
    capsys.readouterr()
    assert cli.main([*argv, "--batch-id", "b3"]) == 5
    err = capsys.readouterr().err
    assert err == "afdb batch prepare: RuntimeError: overlapping global_rank intervals: b2 and b3\n"
    # An existing batch is an output that would be overwritten: a blocked preflight.
    assert cli.main([*argv, "--batch-id", "b2", "--rank-start", "6"]) == 3
    assert capsys.readouterr().err.startswith("afdb batch prepare: FileExistsError: ")
