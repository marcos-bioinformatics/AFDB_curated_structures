"""Step 5: every model of the batches ends selected or with the first declared filter it fails;
the dataset holds the metadata and the backbones of the selected models, in rank order."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pyarrow.compute as pc
import pyarrow.parquet as pq
import pytest

from afdb import batch, cli, pae
from afdb.common import Blocked, IntegrityError, Lock
from afdb.finalize import FILTERS, finalize
from afdb.parse import METADATA
from afdb.universe import build_universe
from conftest import REAL, cif_bytes, pae_document, real_universe
from test_batch import cif_name


def complete(universe: Path, afdb, work: Path, *, absent=(), v4=()) -> list[Path]:
    """Two COMPLETE batches of the universe (ranks 1-2 and 3): absent models answer 404, the v4
    ones are imported as v4 files."""
    afdb.files.update({cif_name(a): cif_bytes(a) for a in REAL if a not in absent})
    roots = [work / "b0", work / "b1"]
    batch.prepare(universe, "b0", 1, 2, work)
    batch.prepare(universe, "b1", 3, 1, work)
    for accession in v4:
        source = work.parent / "v4"
        source.mkdir(exist_ok=True)
        (source / cif_name(accession, 4)).write_bytes(cif_bytes(accession, 4))
    for root in roots:
        if v4:
            batch.import_files(root, work.parent / "v4", allow_v4=True)
        assert batch.run(root, workers=1)["status"] == "COMPLETE"
    return roots


def test_the_dataset_of_two_batches(universe: Path, afdb, tmp_path: Path) -> None:
    roots = complete(universe, afdb, tmp_path / "work")
    manifest = finalize(roots, universe, tmp_path / "ds", min_model_plddt=94, source_commit="abc")
    assert manifest["counts"]["models"] == 3 and manifest["counts"]["selected"] == 2
    assert manifest["counts"]["excluded_by_filter"] == {
        **dict.fromkeys(FILTERS, 0),
        "plddt_below_threshold": 1,
    }
    assert [b["batch_id"] for b in manifest["batches"]] == ["b0", "b1"]
    models = pq.read_table(tmp_path / "ds/models.parquet")
    assert sorted(models.column("accession").to_pylist()) == ["A0A955ITB9", "K5DDD0"]
    assert models.column("global_rank").to_pylist() == sorted(models.column("global_rank").to_pylist())
    names = models.schema.names
    assert names[names.index("model_version") + 1] == "coordinates_version"
    assert {f"cif_{name}" for name in METADATA.names[1:]} - set(names) == {
        "cif_parse_status", "cif_parse_warning_count", "cif_parse_reason_codes"}  # fmt: skip
    assert models.schema.field("cif_n_models").type == METADATA.field("n_models").type
    # Each model's backbone is the row backbone_row of backbone_file.
    for row in models.to_pylist():
        backbone = pq.read_table(tmp_path / "ds" / row["backbone_file"]).slice(row["backbone_row"], 1)
        assert backbone.column("model_id")[0].as_py() == row["model_id"]
        assert pc.list_value_length(backbone.column("plddt"))[0].as_py() == row["model_length"]
    files = manifest["files"]
    assert files["backbones"][0]["models"] == 2 and manifest["provenance"]["source_commit"] == "abc"
    # The same command again returns the dataset; other parameters are refused.
    assert finalize(roots, universe, tmp_path / "ds", min_model_plddt=94, source_commit="abc") == manifest
    with pytest.raises(FileExistsError):
        finalize(roots, universe, tmp_path / "ds", min_model_plddt=70)
    shorter = finalize(roots, universe, tmp_path / "ds2", max_length=44)["counts"]
    assert (shorter["selected"], shorter["excluded_by_filter"]["length_out_of_bounds"]) == (1, 2)


def test_every_model_ends_with_one_reason(tmp_path: Path, afdb) -> None:
    # A0A955ITB9 has 50 residues in accession_ids.csv but 49 in its CIF: parse warnings.
    universe = real_universe(tmp_path, lengths={"A0A955ITB9": 50})
    roots = complete(universe, afdb, tmp_path / "work", absent=("A0A6S6UDU5",))
    counts = finalize(roots, universe, tmp_path / "ds", min_length=45)["counts"]
    assert counts["excluded_by_filter"] == {
        **dict.fromkeys(FILTERS, 0), "download_failed_definitive": 1, "parse_warnings": 1}  # fmt: skip
    assert counts["parse_warning_codes"] == {"COORDINATE_LENGTH_MISMATCH": 1, "SEQUENCE_RANGE_MISMATCH": 1}
    assert counts["selected"] == 1  # K5DDD0, 45 residues: the bounds include their ends
    # With nothing selected there is no dataset.
    with pytest.raises(Blocked, match="no model"):
        finalize(roots, universe, tmp_path / "none", max_length=44)


def test_v4_coordinates_are_recorded_and_their_global_plddt_recomputed(
    universe: Path, afdb, tmp_path: Path
) -> None:
    roots = complete(universe, afdb, tmp_path / "work", v4=("K5DDD0",))
    manifest = finalize(roots, universe, tmp_path / "ds")
    assert manifest["counts"]["selected_by_coordinates_version"] == {"4": 1, "6": 2}
    rows = {row["accession"]: row for row in pq.read_table(tmp_path / "ds/models.parquet").to_pylist()}
    assert rows["K5DDD0"]["coordinates_version"] == "4"
    assert rows["K5DDD0"]["cif_qa_global_plddt"] == round(rows["K5DDD0"]["cif_plddt_mean"], 2) == 96.2
    assert rows["A0A6S6UDU5"]["cif_qa_global_plddt"] == 93.59


def test_finalize_refuses_incomplete_overlapping_and_foreign_batches(
    universe: Path, afdb, tmp_path: Path, capsys
) -> None:
    roots = complete(universe, afdb, tmp_path / "work")
    argv = ["finalize", "--universe", str(universe), "--out", str(tmp_path / "ds")]
    # A batch of another universe (exit 4).
    other = real_universe(tmp_path / "other", lengths={"K5DDD0": 46})
    batch.prepare(other, "x0", 1, 3, tmp_path / "other/work")
    assert cli.main([*argv, "--batch-root", str(tmp_path / "other/work/x0")]) == 4
    # An incomplete batch (exit 3).
    batch.prepare(universe, "b2", 1, 1, tmp_path / "work2")
    assert cli.main([*argv, "--batch-root", str(tmp_path / "work2/b2")]) == 3
    # Overlapping batches (exit 4).
    afdb.requests.clear()
    assert batch.run(tmp_path / "work2/b2", workers=1)["status"] == "COMPLETE"
    assert cli.main([*argv, "--batch-root", str(roots[0]), "--batch-root", str(tmp_path / "work2/b2")]) == 4
    assert "overlap" in capsys.readouterr().err
    assert not (tmp_path / "ds").exists()
    # A batch that is no longer COMPLETE (a retry or an import), then one whose slice changed.
    manifest = json.loads((roots[1] / batch.BATCH).read_text())
    (roots[1] / batch.BATCH).write_text(json.dumps({**manifest, "status": "INCOMPLETE"}))
    with pytest.raises(Blocked):
        finalize(roots, universe, tmp_path / "ds")
    (roots[1] / batch.MODELS).write_bytes(b"changed")
    with pytest.raises(IntegrityError):
        finalize(roots, universe, tmp_path / "ds")


def test_a_cut_finalize_starts_over_and_every_manifest_checks_its_schema(
    universe: Path, afdb, tmp_path: Path
) -> None:
    roots = complete(universe, afdb, tmp_path / "work")
    (tmp_path / ".ds.partial/backbones").mkdir(parents=True)  # left by a finalize that was cut
    finalize(roots, universe, tmp_path / "ds")
    assert not (tmp_path / ".ds.partial").exists() and (tmp_path / "ds/dataset.json").is_file()
    afdb.files.update(
        {f"AF-{a}-F1-predicted_aligned_error_v6.json": pae_document(n) for a, n in REAL.items()}
    )
    pae.run(tmp_path / "ds")
    for path, call in (
        (tmp_path / "ds/pae.json", lambda: pae.run(tmp_path / "ds")),
        (tmp_path / "ds/dataset.json", lambda: pae.run(tmp_path / "ds")),
        (roots[0] / batch.BATCH, lambda: batch.run(roots[0])),
        (universe.with_suffix(".json"), lambda: batch.prepare(universe, "b9", 1, 1, tmp_path / "other")),
        (
            universe.parent / "clusters.json",
            lambda: build_universe(universe.parent, tmp_path / "accessions.csv"),
        ),
    ):
        document = json.loads(path.read_text())
        path.write_text(json.dumps({**document, "schema_version": "afdb.old.v0"}))
        with pytest.raises(Blocked, match="another version of afdb"):
            call()
        path.write_text(json.dumps(document))


def test_a_flagged_model_is_excluded_and_counted_and_nothing_is_selected_unexplained(
    universe: Path, afdb, tmp_path: Path
) -> None:
    text = cif_bytes("K5DDD0").decode()
    afdb.files[cif_name("K5DDD0")] = text.replace(
        "ATOM 2   C CA  . MET A 1 1  ? -8.139 ", "ATOM 2   C CA  . MET A 1 1  ? ?      "
    ).encode()
    afdb.files.update({cif_name(a): cif_bytes(a) for a in REAL if a != "K5DDD0"})
    roots = [tmp_path / "work/b0"]
    batch.prepare(universe, "b0", 1, 3, tmp_path / "work")
    batch.run(roots[0], workers=1)
    counts = finalize(roots, universe, tmp_path / "ds")["counts"]
    assert (counts["selected"], counts["excluded_by_filter"]["parse_warnings"]) == (2, 1)
    assert counts["parse_warning_codes"] == {"COORDINATES_NOT_FINITE": 1}
    # A model whose state matches no filter and is not parsed is never selected.
    con = sqlite3.connect(roots[0] / batch.STATE)
    con.execute("UPDATE models SET download='FAILED', definitive=NULL WHERE model_id='AF-A0A955ITB9-F1'")
    con.commit()
    con.close()
    with pytest.raises(IntegrityError, match="without a parsed outcome"):
        finalize(roots, universe, tmp_path / "ds2")
    # One finalize at a time per --out.
    with Lock(tmp_path / ".ds3.lock"):
        argv = [
            "finalize",
            "--batch-root",
            str(roots[0]),
            "--universe",
            str(universe),
            "--out",
            str(tmp_path / "ds3"),
        ]
        assert cli.main(argv) == 6
