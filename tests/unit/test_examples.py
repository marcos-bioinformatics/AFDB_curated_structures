"""The sample outputs of examples/ (see examples/README.md): every file is present and parses,
has the schema the code writes, agrees with the manifests of the demonstration run, and holds no
absolute path of the machine that ran it.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import re
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from afdb import split
from afdb.batch import BATCH_MANIFEST_SCHEMA, DATASET_SCHEMA_VERSION
from afdb.config import sha256_file
from afdb.export import (
    COMPACT_COLUMNS,
    EXCLUSION_SCHEMA,
    MANIFEST_SCHEMA_VERSION,
    PROVENANCE_FILE,
    PROVENANCE_SCHEMA,
    _build_exclusions,
    _validate_backbone_schema,
)
from afdb.pae import outputs as pae_outputs
from afdb.parse import BACKBONE_SCHEMA_VERSION
from afdb.universe import MODEL_RECORD_FIELDS

EXAMPLES = Path(__file__).resolve().parents[2] / "examples"
FINAL = EXAMPLES / "b000" / "final"
BATCH_MANIFEST = EXAMPLES / "b000" / "batch_manifest.json"
COMPACT_CSV = FINAL / "afdb_cif_only_model_metadata_compact.csv"
EXCLUSIONS = FINAL / "cif_only_exclusions.parquet"
PROVENANCE = FINAL / PROVENANCE_FILE
TRAINING_MANIFEST = FINAL / "training_backbone_manifest.json"
TRAINING_SAMPLE = FINAL / "training_backbone_shards" / "backbone-00000.first20.parquet"
DATASET_MANIFEST = EXAMPLES / "dataset_manifest.json"
MODEL_SPLIT = EXAMPLES / "split" / split.MODEL_SPLIT
SPLIT_MANIFEST = EXAMPLES / "split" / split.MANIFEST
LEAKAGE_PAIRS = EXAMPLES / "split" / split.LEAKAGE_PAIRS
PAE_METADATA = EXAMPLES / "pae" / "step4c_pae_metadata.csv"
PAE_MATRIX = EXAMPLES / "pae" / "AF-A0A401H930-F1-predicted_aligned_error_v6.json.gz"
FILES = [
    EXAMPLES / "README.md",
    EXAMPLES / "run_demo.sh",
    BATCH_MANIFEST,
    COMPACT_CSV,
    EXCLUSIONS,
    PROVENANCE,
    TRAINING_MANIFEST,
    TRAINING_SAMPLE,
    DATASET_MANIFEST,
    MODEL_SPLIT,
    SPLIT_MANIFEST,
    LEAKAGE_PAIRS,
    PAE_METADATA,
    PAE_MATRIX,
]
# Home directories (Linux, macOS, Windows, WSL mounts) and the root account's.
HOME_PATH = re.compile(r"/home/|/Users/|/root/|/mnt/[a-z]/|[A-Za-z]:\\+Users")


def _json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def batch() -> dict:
    return _json(BATCH_MANIFEST)


@pytest.fixture(scope="module")
def compact() -> pd.DataFrame:
    return pd.read_csv(COMPACT_CSV, keep_default_na=False, na_values=[""])


def test_example_files_exist_and_stay_small():
    missing = [str(path.relative_to(EXAMPLES)) for path in FILES if not path.is_file()]
    assert not missing
    total = sum(path.stat().st_size for path in EXAMPLES.rglob("*") if path.is_file())
    assert total <= 5 * 1024 * 1024


def test_batch_manifest_is_a_complete_reconciled_batch(batch, compact):
    assert batch["schema_version"] == BATCH_MANIFEST_SCHEMA
    assert batch["status"] == "COMPLETE"
    assert batch["requested_count"] == batch["global_rank_end"] - batch["global_rank_start"] + 1
    assert batch["requested_count"] == batch["active_universe"]["model_count"] + batch["excluded_count"]
    assert batch["training_model_count"] == batch["active_universe"]["model_count"] == len(compact)
    # No permanent failure: no definitive and no transient download failure to accept.
    failures = batch["permanent_failures"]
    assert failures["total"] == failures["download"] + failures["parse"] == 0
    assert {name: entry["count"] for name, entry in failures["download_classes"].items()} == {
        "definitive": 0,
        "transient": 0,
    }
    assert failures["transient_accepted"] is False
    assert batch["provenance_path"] == f"final/{PROVENANCE_FILE}"
    assert not Path(batch["production_universe_path"]).is_absolute()


def test_provenance_holds_the_run_provenance_with_relative_paths(batch, compact):
    table = pq.read_table(PROVENANCE)
    assert table.schema.remove_metadata().equals(PROVENANCE_SCHEMA)
    # The file of the run, unchanged, with one row per requested model.
    assert sha256_file(PROVENANCE) == batch["hashes"]["provenance"]
    rows = table.to_pandas()
    assert len(rows) == batch["requested_count"] and rows.model_id.tolist() == compact.model_id.tolist()
    assert rows.cif_discovered_path.str.startswith("data/raw/afdb_cif/cif_raw/").all()
    assert rows.cif_expected_raw_path.str.startswith("data/raw/afdb_cif/cif_raw/").all()
    assert (rows.cif_parse_elapsed_seconds > 0).all() and rows.cif_parsed_at_utc.notna().all()
    # The published tables leave these columns out.
    assert not set(PROVENANCE_SCHEMA.names[1:]) & set(compact.columns)


def test_compact_csv_has_the_export_columns(batch, compact):
    assert list(compact.columns) == COMPACT_COLUMNS
    assert compact.model_id.is_unique and compact.model_id.is_monotonic_increasing
    assert set(compact.cif_parse_status) == {"PARSED_OK"}
    assert set(compact.final_status) == {"COMPLETE"}
    assert (compact.cif_plddt_mean >= batch["min_model_plddt"]).all()


def test_exclusions_have_the_export_columns(batch, compact):
    # The columns _build_exclusions writes, from a one-model request with a parse warning.
    request = pd.DataFrame(
        [
            {
                "model_id": "AF-X-F1",
                "accession": "X",
                "model_version": "v6",
                "model_start": 1,
                "model_end": 10,
                "model_length": 10,
                "cif_download_state": "DOWNLOADED_UNPARSED",
                "cif_parse_status": "PARSED_WITH_WARNINGS",
                "cif_parse_reason_codes": "W",
            }
        ]
    )
    expected = list(_build_exclusions(request, pd.DataFrame(), pd.DataFrame()).columns)
    assert expected == EXCLUSION_SCHEMA.names
    exclusions = pq.read_table(EXCLUSIONS).to_pandas()
    assert list(exclusions.columns) == expected
    assert expected[: len(MODEL_RECORD_FIELDS)] == list(MODEL_RECORD_FIELDS)
    # The file of the run, unchanged: its hash is the one recorded by afdb batch complete.
    assert sha256_file(EXCLUSIONS) == batch["hashes"]["exclusions"]
    assert len(exclusions) == batch["excluded_count"]
    assert not set(exclusions.model_id) & set(compact.model_id)
    assert set(exclusions.exclusion_stage) <= {"download", "parse", "training_policy"}
    assert exclusions.exclusion_reason.notna().all()


def test_training_sample_is_a_truncated_training_shard(batch, compact):
    manifest = _json(TRAINING_MANIFEST)
    assert manifest["schema_version"] == MANIFEST_SCHEMA_VERSION
    assert sha256_file(TRAINING_MANIFEST) == batch["hashes"]["training_backbone_manifest"]
    assert manifest["active_universe"] == batch["active_universe"]
    assert sum(shard["row_count"] for shard in manifest["shards"]) == len(compact)
    sample = pq.read_table(TRAINING_SAMPLE)
    _validate_backbone_schema(sample.schema, TRAINING_SAMPLE)
    assert sample.num_rows == 20
    rows = sample.select(["model_id", "backbone_schema_version", "plddt"]).to_pylist()
    lengths = compact.set_index("model_id").model_length
    for row in rows:
        assert row["backbone_schema_version"] == BACKBONE_SCHEMA_VERSION
        assert len(row["plddt"]) == lengths[row["model_id"]]


def test_dataset_manifest_finalizes_the_batch(batch):
    dataset = _json(DATASET_MANIFEST)
    assert dataset["dataset_schema_version"] == DATASET_SCHEMA_VERSION
    assert dataset["batch_count"] == 1 and dataset["batches"][0]["batch_id"] == batch["batch_id"]
    assert dataset["requested_total"] == batch["requested_count"]
    assert dataset["active_total"] == batch["active_universe"]["model_count"]
    assert dataset["excluded_total"] == batch["excluded_count"]
    assert dataset["global_active_universe"] == batch["active_universe"]
    assert dataset["download_failures"] == {"definitive": 0, "transient_accepted": 0}
    assert dataset["batches_with_accepted_transient_failures"] == []
    # Paths relative to the manifest's directory: the training shard of b000, as in this folder.
    assert dataset["batches"][0]["batch_root"] == batch["batch_id"]
    shard = dataset["training_shards"][0]["path"]
    assert shard == f"{batch['batch_id']}/final/training_backbone_shards/backbone-00000.parquet"
    assert (EXAMPLES / shard).parent == TRAINING_SAMPLE.parent


def test_split_outputs_have_the_split_schemas(compact):
    manifest = _json(SPLIT_MANIFEST)
    assert manifest["schema_version"] == split.SCHEMA_VERSION
    assert manifest["status"] == "AUDITED"
    models = pq.read_table(MODEL_SPLIT).to_pandas()
    assert list(models.columns) == [
        "model_id",
        "rep_id",
        "split",
        "initial_split",
        "in_universe",
        "batch_id",
        "batch_root",
        *split.SIMILARITY_COLUMNS,
        "val_tier",
        "test_tier",
        "tier_provisional",
    ]
    # One batch audited with --batch-root: the tiers are provisional, relative to the universe.
    tiers = manifest["tiers"]
    assert (tiers["scope"], tiers["provisional"]) == ("audited_batches", True)
    coverage = tiers["train_coverage"]
    assert coverage["audited_train_models"] == int((models.split == "train").sum())
    assert coverage["audited_train_fraction"] == coverage["universe_train_model_fraction"] < 0.001
    assert models.tier_provisional[models.split != "train"].all()
    assert tiers["fold_novel_search"] == "exhaustive" and tiers["fold_novel_check"]["ran"]
    assert set(models.struct_best_search.dropna()) <= {"prefilter", "exhaustive"}
    # Every active model of the batch is audited once.
    assert models.model_id.tolist() == compact.model_id.tolist()
    assert set(models.split) <= set(split.SPLITS)
    final = {name: count for name, count in manifest["counts"]["audited"]["models"]["final"].items() if count}
    assert models.split.value_counts().to_dict() == final
    for name in split.HELD_OUT:
        tiers = models.loc[models.split == name, f"{name}_tier"]
        assert set(tiers) <= set(split.TIERS)
    pairs = pd.read_csv(LEAKAGE_PAIRS, sep="\t")
    assert list(pairs.columns) == split.PAIR_COLUMNS
    assert len(pairs) == sum(manifest["audit"]["leak_pairs"].values())
    assert (
        set(pairs.search) <= {"prefilter", "exhaustive"}
        and not pairs.enforced[pairs.search == "exhaustive"].any()
    )
    # The files of the run, unchanged; batch_root relative to split/.
    for path in (MODEL_SPLIT, LEAKAGE_PAIRS):
        assert sha256_file(path) == manifest["outputs"][path.name]
    assert (
        set(models.batch_root)
        == {"../b000"}
        == {batch["batch_root"] for batch in manifest["audit"]["batches"]}
    )


def test_pae_sample_has_the_step4_metadata_columns():
    # _base names the download and parse columns; the model shard columns follow, without the
    # ones the base already has.
    data = pd.DataFrame(
        columns=[
            "model_id",
            "model_version",
            "expected_length",
            "local_path",
            "gzip_bytes",
            "gzip_sha256",
            "raw_bytes",
            "raw_sha256",
            "pae_n_res",
            "pae_n_values",
            "max_pae",
            "state",
        ]
    )
    state = pd.DataFrame(
        columns=["model_id", "state", "generation_id", "error_code", "error_message", "elapsed"]
    )
    expected = list(pae_outputs._base(data, state).columns) + [
        name
        for name in pae_outputs.MODEL_SCHEMA.names
        if name not in pae_outputs._BASE_DUPLICATES + pae_outputs.RUN_COLUMNS
    ]
    metadata = pd.read_csv(PAE_METADATA)
    assert list(metadata.columns) == expected
    # No run-dependent values: no parse times, paths relative to the batch root.
    assert not [name for name in metadata.columns if "elapsed" in name]
    assert metadata.step4b_local_path.str.startswith("data/raw/afdb_pae/json_gz/").all()
    assert len(metadata) == 10 and metadata.model_id.is_unique
    assert set(metadata.pae_parse_state) == {"OUTPUT_WRITTEN"}
    assert set(metadata.model_schema_fingerprint) == {pae_outputs.MODEL_SCHEMA_FINGERPRINT}
    assert set(metadata.residue_schema_fingerprint) == {pae_outputs.RESIDUE_SCHEMA_FINGERPRINT}
    row = metadata.set_index("model_id").loc[PAE_MATRIX.name.split("-predicted")[0]]
    assert PAE_MATRIX.name == Path(row.step4b_local_path).name
    # The AFDB file as downloaded, gzip-compressed by download-pae.
    with gzip.open(PAE_MATRIX, "rb") as handle:
        raw = handle.read()
    assert hashlib.sha256(raw).hexdigest() == row.step4b_raw_sha256
    document = json.loads(raw)
    record = document[0] if isinstance(document, list) else document
    matrix = record["predicted_aligned_error"]
    assert len(matrix) == row.pae_n_res and all(len(line) == row.pae_n_res for line in matrix)
    assert max(map(max, matrix)) == row.pae_max_observed


def _strings(path: Path) -> list[str]:
    if path.suffix == ".parquet":
        table = pq.read_table(path)
        texts = [key.decode() + value.decode() for key, value in (table.schema.metadata or {}).items()]
        for column in table.columns:
            if pa.types.is_string(column.type) or pa.types.is_large_string(column.type):
                texts += [value for value in column.to_pylist() if value]
        return texts
    if path.suffix == ".gz":
        with gzip.open(path, "rt", encoding="utf-8") as handle:
            return [handle.read()]
    return [path.read_text(encoding="utf-8")]


def test_examples_hold_no_absolute_home_path():
    leaks = [
        f"{path.relative_to(EXAMPLES)}: {match.group(0)}"
        for path in sorted(EXAMPLES.rglob("*"))
        if path.is_file()
        for text in _strings(path)
        for match in [HOME_PATH.search(text)]
        if match
    ]
    assert not leaks
