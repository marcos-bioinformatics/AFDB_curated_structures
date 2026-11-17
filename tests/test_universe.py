"""Steps 1-3: the cluster filter, the universe rules, the rank, the cap and the fingerprint."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pyarrow.parquet as pq
import pytest

from afdb import cli
from afdb.batch import prepare
from afdb.common import SCHEMAS, Blocked, IntegrityError, fingerprint
from afdb.universe import build_universe, select
from conftest import write_release

# File 2: repId isDark nMem repLen avgLen repPlddt avgPlddt LCAtaxId. R2 and R3 sit exactly on the
# thresholds 90 and 85: the filter is strict, so R1, R4 and R5 pass.
SUMMARY = [
    ("R1", 0, 3, 100, 100.0, 95.0, 90.0, 2),
    ("R2", 0, 2, 100, 100.0, 90.0, 95.0, 2),
    ("R3", 1, 2, 100, 100.0, 95.0, 85.0, 2),
    ("R4", 1, 2, 100, 100.0, 90.01, 85.01, ""),
    ("R5", 0, 5, 100, 100.0, 99.0, 99.0, 0),
]
# File 1: repId entryId cluFlag taxId. A repeats exactly; B and E are MMseqs2-only (cluFlag 2);
# C is a member of R1 and R5, so its cluster is ambiguous.
MEMBERSHIP = [
    ("R1", "R1", 1, 9606),
    ("R1", "A", 1, 9606),
    ("R1", "A", 1, 9606),
    ("R1", "B", 2, 9606),
    ("R1", "C", 1, 0),
    ("R2", "R2", 1, 1),
    ("R4", "R4", 1, 7),
    ("R4", "D", 1, 7),
    ("R4", "E", 2, 7),
    ("R5", "X", 1, 5),
    ("R5", "C", 1, 0),
]
# accession_ids.csv: accession, model_start, model_end, model_id, model_version.
ACCESSIONS = [
    ("R1", 1, 100, "AF-R1-F1", 6),
    ("A", 1, 40, "AF-A-F1", 6),
    ("A", 1, 40, "AF-A-F1", 6),  # a repeated row
    ("A", 1, 40, "AF-A-F9", 5),  # the same range, a lower version
    ("A", 1, 40, "AF-123-F1", 6),  # another model ID class
    ("A", 2, 1201, "AF-A-F2", 6),  # 1,200 residues: in
    ("A", 1, 1201, "AF-A-F3", 6),  # 1,201: out
    ("B", 1, 100, "AF-B-F1", 6),
    ("C", 1, 100, "AF-C-F1", 6),
    ("R4", 1, 39, "AF-R4-F1", 6),  # 39: out
    ("R4", 0, 50, "AF-R4-F2", 6),  # invalid start
    ("D", 10, 5, "AF-D-F1", 6),  # invalid range
    ("D", 1, 50, "AF-D-F2", 0),  # invalid version
    ("D", 1, 70, "AF-D-F4", 4),
    ("X", 1, 60, "AF-X-F1", 6),
]
EXPECTED = ["AF-A-F1", "AF-A-F2", "AF-D-F4", "AF-R1-F1", "AF-X-F1"]


def build(tmp_path: Path, *, accessions=ACCESSIONS, **options) -> tuple[Path, dict]:
    release = write_release(tmp_path / "release", SUMMARY, MEMBERSHIP, accessions)
    select(release, tmp_path / "out", downloaded_on="2026-10-30")
    manifest = build_universe(
        tmp_path / "out", release / "accession_ids.csv", memory_limit="256MB", threads=1, **options
    )
    return tmp_path / "out", manifest


def rows(path: Path) -> list[dict]:
    return pq.read_table(path).to_pylist()


def test_the_cluster_filter_is_strict(tmp_path: Path) -> None:
    release = write_release(tmp_path / "release", SUMMARY, MEMBERSHIP, ACCESSIONS)
    manifest = select(release, tmp_path / "out", downloaded_on="2026-10-30")
    assert [row["rep_id"] for row in rows(tmp_path / "out/clusters.parquet")] == ["R1", "R4", "R5"]
    assert manifest["counts"] == {"source_clusters": 5, "clusters": 3, "dark_clusters": 1}
    # Cluster files downloaded before the cluFlag correction are refused (exit 3).
    with pytest.raises(Blocked, match="cluFlag correction"):
        select(release, tmp_path / "old", downloaded_on="2026-08-03")
    other = select(release, tmp_path / "other", downloaded_on="2026-10-30", rep_plddt_gt=95, avg_plddt_gt=90)
    assert [row["rep_id"] for row in rows(tmp_path / "other/clusters.parquet")] == ["R5"]
    assert other["parameters"]["rep_plddt_gt"] == 95.0


def test_the_universe_rules(tmp_path: Path) -> None:
    out, manifest = build(tmp_path)
    universe = rows(out / "universe.parquet")
    assert sorted(row["model_id"] for row in universe) == EXPECTED
    # cluFlag 1 members only (not B), no ambiguous entry (C), valid models of 40-1,200 residues,
    # once per model_id, one AF-<accession>-F<n> model per range (AF-A-F1, not F9 nor AF-123-F1).
    assert manifest["counts"]["ambiguous_entries"] == 1
    assert manifest["counts"]["exact_duplicate_member_rows"] == 1
    lengths = {row["model_id"]: row["model_length"] for row in universe}
    assert lengths["AF-A-F2"] == 1200 and lengths["AF-A-F1"] == 40
    sizes = {row["model_id"]: row["cluster_universe_size"] for row in universe}
    assert sizes == {"AF-A-F1": 3, "AF-A-F2": 3, "AF-R1-F1": 3, "AF-D-F4": 1, "AF-X-F1": 1}
    assert {row["model_id"]: row["is_representative"] for row in universe}["AF-R1-F1"] is True
    assert {row["model_id"]: row["length_bin"] for row in universe}["AF-D-F4"] == "50-99"


def test_global_rank_and_fingerprint_are_content_hashes(tmp_path: Path) -> None:
    out, manifest = build(tmp_path)
    universe = rows(out / "universe.parquet")
    assert [row["global_rank"] for row in universe] == list(range(1, 6))
    order = sorted(EXPECTED, key=lambda m: (hashlib.sha256(f"20260809\t{m}".encode()).hexdigest(), m))
    assert [row["model_id"] for row in universe] == order
    digest = hashlib.sha256(b"afdb.universe.v1\n" + "".join(f"{m}\n" for m in EXPECTED).encode())
    assert manifest["universe"] == {
        "model_count": 5,
        "schema_version": "afdb.universe.v1",
        "sha256": digest.hexdigest(),
    }
    assert fingerprint(reversed(EXPECTED)) == manifest["universe"]
    # The same release in another order gives the same universe.
    other = tmp_path / "other"
    other.mkdir()
    _, again = build(other, accessions=ACCESSIONS[::-1])
    assert again["universe"] == manifest["universe"]
    assert pq.read_table(other / "out/universe.parquet").equals(pq.read_table(out / "universe.parquet"))


@pytest.mark.parametrize("cap", [1, 2])
def test_the_cap_keeps_the_representative_first_then_cap_order(tmp_path: Path, cap: int) -> None:
    out, manifest = build(tmp_path, max_members_per_cluster=cap)
    kept = {row["model_id"] for row in rows(out / f"universe_k{cap}.parquet")}
    others = sorted(
        ["AF-A-F1", "AF-A-F2"], key=lambda m: hashlib.sha256(f"20260809\tcap\t{m}".encode()).hexdigest()
    )
    assert kept == {"AF-R1-F1", "AF-D-F4", "AF-X-F1", *others[: cap - 1]}
    assert manifest["uncapped_universe"]["model_count"] == 5
    assert manifest["cap_order"].startswith("is_representative DESC, SHA256('20260809\\tcap\\t'")
    ranks = [row["global_rank"] for row in rows(out / f"universe_k{cap}.parquet")]
    assert ranks == list(range(1, len(kept) + 1))


def test_a_rerun_returns_the_manifest_and_other_parameters_are_refused(tmp_path: Path) -> None:
    out, manifest = build(tmp_path)
    release = tmp_path / "release"
    assert build_universe(out, release / "accession_ids.csv", memory_limit="256MB", threads=1) == manifest
    with pytest.raises(FileExistsError):
        select(release, out, downloaded_on="2026-10-30", avg_plddt_gt=80)
    build_universe(out, release / "accession_ids.csv", min_length=50, threads=1)
    assert (out / "universe_len50-1200.parquet").exists()
    # A changed input is not taken for the one already read.
    with (release / "accession_ids.csv").open("a") as handle:
        handle.write("Z,1,50,AF-Z-F1,6\n")
    with pytest.raises(FileExistsError, match="other parameters"):
        build_universe(out, release / "accession_ids.csv", memory_limit="256MB", threads=1)


def test_batches_read_the_universe_with_its_manifest(tmp_path: Path) -> None:
    out, _ = build(tmp_path)
    manifest = json.loads((out / "universe.json").read_text())
    (out / "universe.json").write_text(
        json.dumps({**manifest, "schema_version": "afdb.universe-manifest.v0"})
    )
    with pytest.raises(Blocked, match="another version of afdb"):
        prepare(out / "universe.parquet", "b0", 1, 2, tmp_path / "work")
    (out / "universe.json").write_text(json.dumps(manifest))
    (out / "universe.parquet").write_bytes((out / "universe.parquet").read_bytes() + b"\0")
    with pytest.raises(IntegrityError, match="changed"):
        prepare(out / "universe.parquet", "b0", 1, 2, tmp_path / "work")
    assert SCHEMAS["universe"] == manifest["schema_version"]


def test_the_cli_builds_the_universe(tmp_path: Path, capsys) -> None:
    release = write_release(tmp_path / "release", SUMMARY, MEMBERSHIP, ACCESSIONS)
    out = str(tmp_path / "out")
    assert (
        cli.main(
            ["select", "--source-dir", str(release), "--output-dir", out, "--downloaded-on", "2026-10-30"]
        )
        == 0
    )
    capsys.readouterr()
    argv = ["universe", "--output-dir", out, "--accessions", str(release / "accession_ids.csv")]
    assert cli.main([*argv, "--threads", "1", "--memory-limit", "256MB", "--source-commit", "abc"]) == 0
    manifest = json.loads(capsys.readouterr().out)
    assert manifest["provenance"] == {"afdb_version": "1.0.0", "source_commit": "abc"}
    assert (
        cli.main(["select", "--source-dir", str(release), "--output-dir", out, "--downloaded-on", "x"]) == 2
    )
    assert cli.main(["universe", "--output-dir", str(tmp_path / "none"), "--accessions", "a.csv"]) == 3
