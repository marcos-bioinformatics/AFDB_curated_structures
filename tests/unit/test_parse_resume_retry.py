from __future__ import annotations

import hashlib
import json
import re
import sqlite3
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import yaml

from afdb import batch, parse
from afdb.batch import prepare_batch
from afdb.config import PreflightBlocked, load_yaml_strict
from afdb.download import prepare as prepare_download
from afdb.download import raw_path
from afdb.parse import COORDINATE_FIELDS, PARSER_VERSION, backbone_shards_dir, model_shards_dir
from afdb.state import run_lock

LENGTHS = (4, 5, 6, 7, 8)
FAILING = "AF-QRETRY0001-F1"
PILOT_COLUMNS = {"worker_level", "sample_hash", "sample_input_sha256"}


def _universe(path: Path) -> pd.DataFrame:
    frame = pd.DataFrame(
        {
            "global_rank": [5, 3, 1, 4, 2],
            "model_id": [f"AF-QRETRY{index:04d}-F1" for index in range(1, len(LENGTHS) + 1)],
            "accession": [f"QRETRY{index:04d}" for index in range(1, len(LENGTHS) + 1)],
            "model_version": ["6"] * len(LENGTHS),
            "model_start": [1] * len(LENGTHS),
            "model_end": list(LENGTHS),
            "model_length": list(LENGTHS),
        }
    ).sort_values("global_rank")
    frame.to_parquet(path, index=False)
    return frame


def _cif(model_id: str, accession: str, length: int) -> str:
    lines = [
        f"data_{model_id}",
        f"_entry.id {model_id}",
        f"_struct.entry_id {model_id}",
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
        f"1 'polypeptide(L)' {'A' * length} {'A' * length}",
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
        f"1 1 UNP {accession} 1 {length}",
        "#",
        "loop_",
    ]
    lines += [
        f"_atom_site.{tag}"
        for tag in (
            "group_PDB",
            "id",
            "type_symbol",
            "label_atom_id",
            "label_alt_id",
            "label_comp_id",
            "label_asym_id",
            "label_entity_id",
            "label_seq_id",
            "Cartn_x",
            "Cartn_y",
            "Cartn_z",
            "occupancy",
            "B_iso_or_equiv",
            "auth_seq_id",
            "auth_asym_id",
            "pdbx_PDB_model_num",
        )
    ]
    atom_id = 1
    for residue in range(1, length + 1):
        base = (residue - 1) * 3.8
        for atom, element, dx, dy in (
            ("N", "N", 0.0, 0.0),
            ("CA", "C", 1.3, 0.2),
            ("C", "C", 2.6, 0.0),
            ("O", "O", 3.1, -0.8),
        ):
            lines.append(
                f"ATOM {atom_id} {element} {atom} . ALA A 1 {residue} {base + dx:.3f} "
                f"{dy:.3f} 0.000 1.00 {80 + residue:.2f} {residue} A 1"
            )
            atom_id += 1
    return "\n".join([*lines, "#", ""])


def _workspace(tmp_path: Path) -> tuple[Path, Path, dict[str, Path]]:
    """A prepared batch with its download manifest and five local CIFs; the first one is broken."""
    frame = _universe(tmp_path / "universe.parquet")
    prepare_batch(tmp_path / "universe.parquet", "b000", 1, len(frame), tmp_path / "work")
    root = tmp_path / "work/b000"
    with run_lock(root, "download") as lock:
        prepare_download(root, load_yaml_strict(root / "config/step3_download.yaml", "step3_download"), lock)
    cifs = {}
    for row in frame.itertuples():
        path = raw_path(root / "data/raw/afdb_cif/cif_raw", row.model_id, row.model_version)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            "data_broken\n#\n"
            if row.model_id == FAILING
            else _cif(row.model_id, row.accession, row.model_length),
            encoding="utf-8",
        )
        cifs[row.model_id] = path
    config = root / "config/step3_parse.yaml"
    document = yaml.safe_load(config.read_text())
    document["parallel"]["default_max_workers_laptop"] = 1
    document["parallel"]["models_per_output_shard"] = 2
    config.write_text(yaml.safe_dump(document, sort_keys=False))
    return root, config, cifs


def _parse(root: Path, *, retry_failed: bool = False) -> str:
    """The parse stage of afdb batch run (it always resumes): the parse status counts of its
    summary line, without the count of models without DSSP (which depends on the mkdssp build)."""
    manifest = json.loads((root / "batch_manifest.json").read_text())
    return re.sub(r", \d+ without DSSP$", "", batch._parse(root, manifest, retry_failed=retry_failed))


def _states(root: Path) -> dict[str, str]:
    connection = sqlite3.connect(root / "state/step3c/parse_state.sqlite")
    try:
        return dict(connection.execute("SELECT model_id, state FROM parses ORDER BY model_id"))
    finally:
        connection.close()


def _shards(directory: Path) -> dict[str, list[str]]:
    return {
        path.name: pq.read_table(path, columns=["model_id"]).column(0).to_pylist()
        for path in sorted(directory.glob("part-*.parquet"))
    }


def _fingerprint(directory: Path) -> dict[str, tuple[str, int]]:
    return {
        path.name: (hashlib.sha256(path.read_bytes()).hexdigest(), path.stat().st_mtime_ns)
        for path in sorted(directory.glob("part-*.parquet"))
    }


def _metadata(root: Path) -> pd.DataFrame:
    return pd.read_parquet(root / "data/parquet/step3c_model_metadata.parquet").set_index("model_id")


def test_parse_writes_shards_of_models_per_output_shard_without_pilot_artefacts(tmp_path: Path) -> None:
    root, _, _ = _workspace(tmp_path)
    assert _parse(root) == "4 PARSED_OK, 1 PARSE_FAILED"
    # A9: 5 models in model_id order, 2 per canonical shard.
    model_shards = _shards(model_shards_dir(root))
    assert sorted(len(ids) for ids in model_shards.values()) == [1, 2, 2]
    assert sorted(sum(model_shards.values(), [])) == sorted(_metadata(root).index)
    # A6: float32 coordinates in the canonical backbone shards.
    for path in backbone_shards_dir(root).glob("part-*.parquet"):
        schema = pq.read_schema(path)
        assert all(schema.field(name).type == pa.list_(pa.list_(pa.float32())) for name in COORDINATE_FIELDS)
    # A18: no pilot columns or benchmark-named artefacts; the run metrics are parse_metrics.json.
    metadata = _metadata(root)
    assert not PILOT_COLUMNS & set(metadata.columns)
    assert set(metadata.pipeline_version) == {PARSER_VERSION}
    metrics = json.loads((root / "state/step3c/parse_metrics.json").read_text())
    assert (metrics["models"], metrics["parsed_ok"], metrics["parse_failed"]) == (5, 4, 1)
    leftovers = [
        *root.rglob("benchmark_metrics_direct.json"),
        *root.rglob("step3c_cif_*_inventory.csv"),
        *root.rglob("step3c_cif_schema_inventory.md"),
    ]
    assert leftovers == []


def test_resume_skips_parsed_models_and_retry_failed_parses_the_failures_again(tmp_path: Path) -> None:
    root, config, cifs = _workspace(tmp_path)
    assert _parse(root) == "4 PARSED_OK, 1 PARSE_FAILED"
    states = _states(root)
    assert states.pop(FAILING) == "PARSE_FAILED" and set(states.values()) == {"OUTPUT_WRITTEN"}
    assert _metadata(root).parse_status[FAILING] == "PARSE_FAILED"
    before = _fingerprint(model_shards_dir(root))

    # parse_all refuses, unless it resumes, a state that already holds parsed models (exit 3).
    with run_lock(root, "parse") as lock, pytest.raises(PreflightBlocked, match="5 parsed models"):
        parse.parse_all(root, load_yaml_strict(config, "step3_parse"), lock, 1, 2)
    assert _fingerprint(model_shards_dir(root)) == before

    # The CIF is fixed (a transient failure, say). The stage resumes: it skips every parsed model,
    # failures included.
    cifs[FAILING].write_text(_cif(FAILING, "QRETRY0001", 4), encoding="utf-8")
    assert _parse(root) == "4 PARSED_OK, 1 PARSE_FAILED"
    assert _states(root)[FAILING] == "PARSE_FAILED"
    assert _fingerprint(model_shards_dir(root)) == before
    assert _metadata(root).parse_status[FAILING] == "PARSE_FAILED"

    # retry_failed (afdb batch run --retry-failed) parses only the failure again; its old row
    # leaves the shard it shared.
    assert _parse(root, retry_failed=True) == "5 PARSED_OK"
    assert set(_states(root).values()) == {"OUTPUT_WRITTEN"}
    model_shards = _shards(model_shards_dir(root))
    ids = sum(model_shards.values(), [])
    assert sorted(ids) == sorted(cifs) and len(ids) == len(set(ids))
    assert sorted(len(shard) for shard in model_shards.values()) == [1, 1, 1, 2]
    after = _fingerprint(model_shards_dir(root))
    untouched = [
        name
        for name, ids in model_shards.items()
        if ids in (["AF-QRETRY0003-F1", "AF-QRETRY0004-F1"], ["AF-QRETRY0005-F1"])
    ]
    assert len(untouched) == 2 and all(after[name] == before[name] for name in untouched)
    rewritten = next(name for name, ids in model_shards.items() if ids == ["AF-QRETRY0002-F1"])
    assert rewritten in before and after[rewritten] != before[rewritten]
    metadata = _metadata(root)
    assert metadata.parse_status[FAILING] == "PARSED_OK" and metadata.parse_status.eq("PARSED_OK").all()
    backbone_ids = sum(_shards(backbone_shards_dir(root)).values(), [])
    assert sorted(backbone_ids) == sorted(cifs)
    # Nothing is left to retry: a second retry parses nothing and changes nothing.
    final = (root / "data/parquet/step3c_model_metadata.parquet").stat().st_mtime_ns
    assert _parse(root, retry_failed=True) == "5 PARSED_OK"
    assert _fingerprint(model_shards_dir(root)) == after
    assert (root / "data/parquet/step3c_model_metadata.parquet").stat().st_mtime_ns == final
