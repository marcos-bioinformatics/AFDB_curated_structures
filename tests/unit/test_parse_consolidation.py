"""The parse consolidation validates the backbone shards one record batch at a time, refuses a
model in two backbone shards, cancels the queued shards on Ctrl+C, and the qc block of the parse
config sets the intrachain break ranges. The real models are the AFDB v6 fixtures of tests/data
(CC-BY-4.0).
"""

from __future__ import annotations

import concurrent.futures
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pytest
import yaml

from afdb import cli, parse
from afdb.batch import prepare_batch
from afdb.config import ConfigurationError
from afdb.parse import atomic_parquet, parse_cif, qc_settings, scan_backbone_shards, validate_backbone
from afdb.versions import BACKBONE_SCHEMA_VERSION

DATA = Path(__file__).resolve().parents[1] / "data"
# model_id -> length (= model_end, all start at 1).
REAL = {"AF-A0A6S6UDU5-F1": 41, "AF-A0A955ITB9-F1": 49, "AF-K5DDD0-F1": 45}
PRODUCTION = Path(__file__).resolve().parents[2] / "config/production/step3_parse.yaml"
PRODUCTION_QC = yaml.safe_load(PRODUCTION.read_text())["qc"]


def _record(model_id: str) -> dict:
    return {
        "model_id": model_id,
        "accession": model_id[3:-3],
        "model_version": "6",
        "model_start": 1,
        "model_end": REAL[model_id],
        "model_length": REAL[model_id],
    }


def _parsed(model_id: str, qc: dict) -> tuple[dict, dict]:
    return parse_cif(DATA / f"{model_id}-model_v6.cif.gz", _record(model_id), qc)


@pytest.fixture(scope="module")
def backbones() -> dict[str, dict]:
    return {model_id: _parsed(model_id, PRODUCTION_QC)[1] for model_id in REAL}


def test_qc_ranges_set_the_intrachain_breaks_and_default_to_the_previous_values() -> None:
    model_id = "AF-A0A6S6UDU5-F1"
    default, default_backbone = _parsed(model_id, {})
    production, production_backbone = _parsed(model_id, PRODUCTION_QC)
    # The written defaults are the values that were hard-coded: the same outputs.
    for name, value in default.items():
        if name != "parse_elapsed_seconds":
            assert repr(production[name]) == repr(value), name
    assert repr(production_backbone) == repr(default_backbone)
    assert (
        default["n_intrachain_breaks_union"] == 0 and "INTRACHAIN_BREAKS" not in default["parse_reason_codes"]
    )
    # A CA-CA range below the 3.8 A of a peptide bond breaks every link.
    strict, strict_backbone = _parsed(model_id, {**PRODUCTION_QC, "ca_ca_max_warning": 3.0})
    assert strict["n_intrachain_ca_ca_breaks"] == REAL[model_id] - 1
    assert strict["ca_ca_warning_outlier_count"] == REAL[model_id] - 1
    assert "INTRACHAIN_BREAKS" in strict["parse_reason_codes"]
    assert strict["parse_status"] == "PARSED_WITH_WARNINGS"
    assert len(set(strict_backbone["segment_ids"])) == REAL[model_id]
    loose_cn, _ = _parsed(model_id, {**PRODUCTION_QC, "c_n_min_warning": 1.5})
    assert loose_cn["n_intrachain_c_n_breaks"] == REAL[model_id] - 1


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"ca_ca_min_warning": 4.5}, "qc.ca_ca_min_warning .* must be below qc.ca_ca_max_warning"),
        ({"c_n_max_warning": 0.5}, "qc.c_n_min_warning .* must be below qc.c_n_max_warning"),
        ({"ca_ca_max_warning": -1}, "qc.ca_ca_max_warning must be a non-negative number"),
        ({"c_n_min_warning": True}, "qc.c_n_min_warning must be a non-negative number"),
        ({"ca_ca_min_warning": "2.5"}, "qc.ca_ca_min_warning must be a non-negative number"),
        ({"ca_ca_max_warning": float("inf")}, "qc.ca_ca_max_warning must be a non-negative number"),
    ],
)
def test_qc_ranges_are_checked(change: dict, message: str) -> None:
    assert qc_settings({"qc": PRODUCTION_QC}) == PRODUCTION_QC
    assert qc_settings({}) == {}
    with pytest.raises(ConfigurationError, match=message):
        qc_settings({"qc": {**PRODUCTION_QC, **change}})


def _shard(path: Path, rows: list[dict]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    return atomic_parquet(rows, path)


def test_backbone_shards_are_validated_shard_by_shard(tmp_path: Path, backbones: dict, monkeypatch) -> None:
    ids = sorted(REAL)
    first = _shard(tmp_path / "part-a.parquet", [backbones[ids[0]], backbones[ids[1]]])
    second = _shard(tmp_path / "part-b.parquet", [backbones[ids[2]]])
    # One record batch of at most one row at a time.
    monkeypatch.setattr(parse, "BACKBONE_SCAN_BATCH_ROWS", 1)
    seen = []
    real = parse.validate_backbone
    monkeypatch.setattr(parse, "validate_backbone", lambda batch: seen.append(batch.num_rows) or real(batch))
    assert scan_backbone_shards([first, second]) == {"rows": 3, "schema_versions": {BACKBONE_SCHEMA_VERSION}}
    assert seen == [1, 1, 1]
    # A model in two backbone shards fails, as it does in the export (it was silently dropped).
    duplicate = _shard(tmp_path / "part-c.parquet", [backbones[ids[0]]])
    with pytest.raises(RuntimeError, match=f"duplicate model_id in backbone shards: {ids[0]}"):
        scan_backbone_shards([first, second, duplicate])


def _broken(backbone: dict, name: str) -> dict:
    row = dict(backbone)
    if name == "arrays":
        row["phi"] = row["phi"][:-1]
    elif name == "sequence":
        row["residue_letters_1"] = row["residue_letters_1"][:-1]
    elif name == "dssp":
        row["dssp_ss8"] = "H" * (len(row["chain_ids"]) + 1)
    elif name == "coordinates":
        row["ca_coords"] = [*row["ca_coords"][:-1], row["ca_coords"][-1][:2]]
    elif name == "masks":
        row["atom_masks"] = [*row["atom_masks"][:-1], [1, 1, 1]]
    return row


@pytest.mark.parametrize(
    ("name", "message"),
    [
        ("arrays", "BACKBONE_ARRAY_LENGTH_MISMATCH AF-K5DDD0-F1"),
        ("sequence", "BACKBONE_SEQUENCE_LENGTH_MISMATCH"),
        ("dssp", "BACKBONE_DSSP_LENGTH_MISMATCH AF-K5DDD0-F1"),
        ("coordinates", "COORDINATE_WIDTH_MISMATCH"),
        ("masks", "MASK_WIDTH_MISMATCH"),
    ],
)
def test_backbone_row_checks(tmp_path: Path, backbones: dict, name: str, message: str) -> None:
    ids = sorted(REAL)
    rows = [backbones[ids[0]], backbones[ids[1]], _broken(backbones[ids[2]], name)]
    path = _shard(tmp_path / "part-x.parquet", rows)
    with pytest.raises(ValueError, match=f"^{message}$"):
        scan_backbone_shards([path])
    # The same checks on an in-memory table: the valid rows pass, the broken one fails.
    assert validate_backbone(pa.Table.from_pylist(rows[:2]))
    with pytest.raises(ValueError, match=f"^{message}$"):
        validate_backbone(pa.Table.from_pylist(rows))


class _Pool:
    """ProcessPoolExecutor stand-in: the first submitted shard is done, the others stay queued."""

    instances: list[_Pool] = []

    def __init__(self, **kwargs) -> None:
        self.futures: list[concurrent.futures.Future] = []
        self.cancel_futures: list[bool] = []
        _Pool.instances.append(self)

    def __enter__(self) -> _Pool:
        return self

    def __exit__(self, *exc) -> None:
        self.shutdown()

    def submit(self, function, task: dict) -> concurrent.futures.Future:
        future = concurrent.futures.Future()
        if not self.futures:
            future.set_result({"shard_id": task["shard_id"], "models": []})
        self.futures.append(future)
        return future

    def shutdown(self, wait: bool = True, *, cancel_futures: bool = False) -> None:
        self.cancel_futures.append(cancel_futures)
        for future in self.futures if cancel_futures else ():
            future.cancel()


class _InterruptedState:
    """A parse state on which Ctrl+C arrives while the first shard is recorded."""

    def eligible(self, ids, retry_failed=False):
        return ids

    def mark_parsing(self, ids, shard):
        pass

    def prior_outputs(self, ids):
        return {}

    def complete(self, result):
        raise KeyboardInterrupt


def test_ctrl_c_cancels_the_queued_shards(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(parse, "ProcessPoolExecutor", _Pool)
    _Pool.instances.clear()
    frame = pd.DataFrame([_record(model_id) for model_id in sorted(REAL)])
    config = {"output": {"parquet_compression": "zstd"}, "qc": PRODUCTION_QC, "parallel": {}}
    with pytest.raises(KeyboardInterrupt):
        parse.run_level(tmp_path, frame, 2, 1, config, _InterruptedState())
    [pool] = _Pool.instances
    # Cancelled before the pool waits: the two queued shards never start.
    assert pool.cancel_futures[0] is True
    assert [future.cancelled() for future in pool.futures] == [False, True, True]


def test_a_legacy_parse_config_loads_with_one_warning(tmp_path: Path, capsys) -> None:
    pd.DataFrame(
        {
            "global_rank": [1],
            "model_id": ["AF-P0-F1"],
            "accession": ["P0"],
            "model_version": ["6"],
            "model_start": [1],
            "model_end": [40],
            "model_length": [40],
        }
    ).to_parquet(tmp_path / "universe.parquet", index=False)
    prepare_batch(tmp_path / "universe.parquet", "b000", 1, 1, tmp_path / "work")
    root = tmp_path / "work/b000"
    config = root / "config/step3_parse.yaml"
    document = yaml.safe_load(config.read_text())
    # Keys that the parse writer of earlier versions wrote and the parser never read.
    document["schema"] = {"pipeline_version": "step3c-parser-0.4.0"}
    document["parallel"]["memory_safety_limit_gb"] = 48
    document["qc"]["plddt_thresholds"] = {"low": 70}
    document["output"]["metric_float_dtype"] = "float32"
    config.write_text(yaml.safe_dump(document, sort_keys=False))
    for path in ("data/parquet/step3_download_manifest.parquet", "state/step3b/full_download_state.sqlite"):
        (root / path).parent.mkdir(parents=True, exist_ok=True)
        (root / path).touch()
    (root / "data/raw/afdb_cif/cif_raw").mkdir(parents=True)
    capsys.readouterr()
    assert cli.main(["step3", "parse-cif", "--config", str(config), "--dry-run"]) == 0
    warnings = [line for line in capsys.readouterr().err.splitlines() if line.startswith("warning:")]
    ignored = "schema, parallel.memory_safety_limit_gb, qc.plddt_thresholds, output.metric_float_dtype"
    assert warnings == [f"warning: {config.resolve()}: keys without effect, ignored: {ignored}"]
    # The dry run checks the qc ranges.
    document["qc"]["ca_ca_min_warning"] = 5.0
    config.write_text(yaml.safe_dump(document, sort_keys=False))
    assert cli.main(["step3", "parse-cif", "--config", str(config), "--dry-run"]) == 2
    assert "qc.ca_ca_min_warning (5.0) must be below qc.ca_ca_max_warning (4.5)" in capsys.readouterr().err
