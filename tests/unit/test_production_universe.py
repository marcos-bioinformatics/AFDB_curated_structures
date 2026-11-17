from __future__ import annotations

import gzip
import hashlib
import json
import re
from pathlib import Path

import pyarrow.parquet as pq
import pytest

from afdb import cli
from afdb.batch import prepare_batch
from afdb.clusters import CLUSTERS, SUMMARY_FILE, ClusterGate, select_clusters
from afdb.config import PreflightBlocked, sha256_file
from afdb.members import AMBIGUOUS, MEMBER_SUMMARY, MEMBERS, MEMBERSHIP_FILE, expand_members
from afdb.universe import (
    CAP_DEFINITION,
    CAP_KEY,
    MODEL_ID_CLASS_EXCLUSIONS,
    SAME_RANGE_DUPLICATES,
    UNIVERSE,
    UNIVERSE_KEY,
    UNIVERSE_MANIFEST,
    materialize,
    read_universe,
    universe_files,
)

# File 2: repId isDark nMem repLen avgLen repPlddt avgPlddt LCAtaxId. Only R1, R4 and R5 pass
# the strict gate: R2 and R3 sit exactly on rep_plddt 90 and avg_plddt 85.
SUMMARY = [
    ("R1", 0, 3, 100, 100.0, 95.0, 90.0, 2),
    ("R2", 0, 2, 100, 100.0, 90.0, 95.0, 2),
    ("R3", 1, 2, 100, 100.0, 95.0, 85.0, 2),
    ("R4", 1, 2, 100, 100.0, 90.01, 85.01, ""),
    ("R5", 0, 5, 100, 100.0, 99.0, 99.0, 0),
]
# File 1: repId entryId cluFlag taxId. A repeats exactly; C is a member of R1 and R5.
MEMBERSHIP = [
    ("R1", "R1", 1, 9606),
    ("R1", "A", 1, 9606),
    ("R1", "A", 1, 9606),
    ("R1", "B", 2, 9606),
    ("R1", "C", 1, 0),
    ("R2", "R2", 1, 1),
    ("R2", "Q", 1, 1),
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
    ("A", 1, 40, "AF-A-F1", 6),
    ("A", 2, 1201, "AF-A-F2", 6),
    ("A", 1, 1201, "AF-A-F3", 6),
    ("C", 1, 100, "AF-C-F1", 6),
    ("R4", 1, 39, "AF-R4-F1", 6),
    ("R4", 0, 50, "AF-R4-F2", 6),
    ("D", 10, 5, "AF-D-F1", 6),
    ("D", 1, 50, "AF-D-F2", 0),
    ("D", 1, 50, "AF-D-F3", "x"),
    ("D", 1, 60, "", 6),
    ("D", 1, 70, "AF-D-F4", 4),
    ("Q", 1, 100, "AF-Q-F1", 6),
]


def _lines(rows, separator: str) -> str:
    return "".join(separator.join(map(str, row)) + "\n" for row in rows)


def release(root: Path, *, summary=SUMMARY, membership=MEMBERSHIP, accessions=ACCESSIONS) -> Path:
    root.mkdir(parents=True)
    (root / SUMMARY_FILE).write_text(_lines(summary, "\t"))
    with gzip.open(root / f"{MEMBERSHIP_FILE}.gz", "wt") as handle:
        handle.write(_lines(membership, "\t"))
    (root / "accession_ids.csv").write_text(_lines(accessions, ","))
    return root


def build(
    tmp_path: Path, name: str = "out", *, downloaded_on: str = "2026-10-30", caps: tuple = (None,), **rows
) -> Path:
    source = release(tmp_path / f"{name}_release", **rows)
    output = tmp_path / name
    select_clusters(source, output, downloaded_on=downloaded_on)
    expand_members(source, output, memory_limit="256MB", threads=1)
    for cap in caps:
        materialize(
            output,
            source / "accession_ids.csv",
            source_commit="test",
            memory_limit="256MB",
            threads=1,
            max_members_per_cluster=cap,
        )
    return output


def read(path: Path) -> list[dict]:
    return pq.read_table(path).to_pylist()


def test_cli_builds_the_universe_in_three_stages(tmp_path: Path, capsys) -> None:
    source, output = release(tmp_path / "release"), tmp_path / "out"
    assert (
        cli.main(
            [
                "select",
                "--source-dir",
                str(source),
                "--output-dir",
                str(output),
                "--downloaded-on",
                "2026-10-30",
            ]
        )
        == 0
    )
    assert (
        cli.main(
            [
                "members",
                "--source-dir",
                str(source),
                "--output-dir",
                str(output),
                "--memory-limit",
                "256MB",
                "--threads",
                "1",
            ]
        )
        == 0
    )
    capsys.readouterr()
    assert (
        cli.main(
            [
                "universe",
                "--output-dir",
                str(output),
                "--accessions",
                str(source / "accession_ids.csv"),
                "--source-commit",
                "test",
                "--memory-limit",
                "256MB",
                "--threads",
                "1",
            ]
        )
        == 0
    )
    manifest = json.loads(capsys.readouterr().out)
    assert manifest == json.loads((output / UNIVERSE_MANIFEST).read_text())
    assert manifest["model_count"] == 4


def test_cluster_gate_is_strict(tmp_path: Path) -> None:
    output = tmp_path / "out"
    summary = select_clusters(release(tmp_path / "release"), output, downloaded_on="2026-10-30")
    assert [row["rep_id"] for row in read(output / CLUSTERS)] == ["R1", "R4", "R5"]
    assert (summary["source_cluster_count"], summary["cluster_count"]) == (5, 3)
    assert (summary["dark_cluster_count"], summary["n_members_sum"]) == (1, 10)
    assert summary["filter"] == {"rep_plddt": ">90", "avg_plddt": ">85"}


def names(tag: str) -> list[str]:
    return sorted(
        [
            f"afdb_clusters_{tag}.parquet",
            f"afdb_clusters_{tag}_summary.json",
            f"afdb_cluster_members_{tag}.parquet",
            f"afdb_cluster_members_{tag}_summary.json",
            f"ambiguous_entry_ids_{tag}.tsv.gz",
            f"afdb_production_model_universe_{tag}.parquet",
            "production_universe_manifest.json",
            f"same_range_duplicates_{tag}.tsv.gz",
            f"model_id_class_exclusions_{tag}.tsv.gz",
        ]
    )


def cli_build(source: Path, output: Path, *gate: str) -> dict:
    assert (
        cli.main(
            [
                "select",
                "--source-dir",
                str(source),
                "--output-dir",
                str(output),
                "--downloaded-on",
                "2026-10-30",
                *gate,
            ]
        )
        == 0
    )
    assert (
        cli.main(
            [
                "members",
                "--source-dir",
                str(source),
                "--output-dir",
                str(output),
                "--memory-limit",
                "256MB",
                "--threads",
                "1",
            ]
        )
        == 0
    )
    assert (
        cli.main(
            [
                "universe",
                "--output-dir",
                str(output),
                "--accessions",
                str(source / "accession_ids.csv"),
                "--source-commit",
                "test",
                "--memory-limit",
                "256MB",
                "--threads",
                "1",
            ]
        )
        == 0
    )
    return json.loads((output / UNIVERSE_MANIFEST).read_text())


def test_default_gate_keeps_the_historical_names(tmp_path: Path, capsys) -> None:
    output = tmp_path / "out"
    manifest = cli_build(release(tmp_path / "release"), output)
    assert sorted(path.name for path in output.iterdir()) == names("avgplddt_gt85")
    assert (CLUSTERS, MEMBERS, MEMBER_SUMMARY, AMBIGUOUS, UNIVERSE) == (
        "afdb_clusters_avgplddt_gt85.parquet",
        "afdb_cluster_members_avgplddt_gt85.parquet",
        "afdb_cluster_members_avgplddt_gt85_summary.json",
        "ambiguous_entry_ids_avgplddt_gt85.tsv.gz",
        "afdb_production_model_universe_avgplddt_gt85.parquet",
    )
    assert manifest["cluster_filter"] == {"rep_plddt": ">90", "avg_plddt": ">85"}
    assert {item["name"] for item in manifest["files"].values()} <= set(names("avgplddt_gt85"))
    assert ClusterGate().tag == ClusterGate(90, 85).tag == "avgplddt_gt85"
    # The universe of `afdb universe` carries its fingerprint, which batch prepare verifies.
    capsys.readouterr()
    prepare_batch(output / UNIVERSE, "b000", 1, 4, tmp_path / "work")
    assert "warning" not in capsys.readouterr().err


def test_non_default_gate_changes_the_clusters_and_the_names(tmp_path: Path) -> None:
    # R3 (avg_plddt 85) passes avg_plddt > 80 and brings its member and model to the universe.
    source = release(
        tmp_path / "release",
        membership=MEMBERSHIP + [("R3", "R3", 1, 3)],
        accessions=ACCESSIONS + [("R3", 1, 100, "AF-R3-F1", 6)],
    )
    default = build(
        tmp_path,
        "default",
        membership=MEMBERSHIP + [("R3", "R3", 1, 3)],
        accessions=ACCESSIONS + [("R3", 1, 100, "AF-R3-F1", 6)],
    )
    output = tmp_path / "out"
    manifest = cli_build(source, output, "--avg-plddt-gt", "80")
    assert sorted(path.name for path in output.iterdir()) == names("rep90_avg80")
    assert [row["rep_id"] for row in read(output / "afdb_clusters_rep90_avg80.parquet")] == [
        "R1",
        "R3",
        "R4",
        "R5",
    ]
    assert [row["rep_id"] for row in read(default / CLUSTERS)] == ["R1", "R4", "R5"]
    summary = json.loads((output / "afdb_clusters_rep90_avg80_summary.json").read_text())
    assert summary["filter"] == manifest["cluster_filter"] == {"rep_plddt": ">90", "avg_plddt": ">80"}
    universe = read(output / "afdb_production_model_universe_rep90_avg80.parquet")
    assert "AF-R3-F1" in {row["model_id"] for row in universe}
    assert "AF-R3-F1" not in {row["model_id"] for row in read(default / UNIVERSE)}
    assert manifest["cluster_count"] == 4 and manifest["model_count"] == 5


@pytest.mark.parametrize(
    ("rep", "avg", "tag", "kept"),
    [
        (90, 85, "avgplddt_gt85", ["R1", "R4", "R5"]),
        (95, 90, "rep95_avg90", ["R5"]),
        (90.01, 85.01, "rep90p01_avg85p01", ["R1", "R5"]),
    ],
)
def test_gate_is_strict_at_any_threshold(tmp_path: Path, rep, avg, tag, kept) -> None:
    # R1 sits on 95/90 and R4 on 90.01/85.01: a cluster on the threshold is left out.
    output = tmp_path / "out"
    summary = select_clusters(
        release(tmp_path / "release"), output, downloaded_on="2026-10-30", rep_plddt_gt=rep, avg_plddt_gt=avg
    )
    assert [row["rep_id"] for row in read(output / f"afdb_clusters_{tag}.parquet")] == kept
    assert summary["filter"] == {"rep_plddt": f">{rep:g}", "avg_plddt": f">{avg:g}"}
    assert ClusterGate.from_filter(summary["filter"]) == ClusterGate(rep, avg)


def test_gate_values_are_checked(tmp_path: Path) -> None:
    source, output = release(tmp_path / "release"), tmp_path / "out"
    for bad in ("100", "-1", "nan"):
        with pytest.raises(SystemExit):
            cli.main(
                [
                    "select",
                    "--source-dir",
                    str(source),
                    "--output-dir",
                    str(output),
                    "--downloaded-on",
                    "2026-10-30",
                    "--rep-plddt-gt",
                    bad,
                ]
            )
    with pytest.raises(ValueError, match="avg_plddt_gt"):
        select_clusters(source, output, downloaded_on="2026-10-30", avg_plddt_gt=100)
    for recorded in (
        {"rep_plddt": ">90"},
        {"rep_plddt": "90", "avg_plddt": ">85"},
        {"rep_plddt": ">90.0", "avg_plddt": ">85"},
    ):
        with pytest.raises(RuntimeError, match="invalid cluster filter"):
            ClusterGate.from_filter(recorded)
    # One gate per output directory: members and universe read it from its one summary.
    select_clusters(source, output, downloaded_on="2026-10-30")
    with pytest.raises(FileExistsError, match="another cluster gate"):
        select_clusters(source, output, downloaded_on="2026-10-30", avg_plddt_gt=80)
    assert not (output / "afdb_clusters_rep90_avg80.parquet").exists()


def test_repeated_rep_id_fails(tmp_path: Path) -> None:
    source = release(tmp_path / "release", summary=SUMMARY + [SUMMARY[0]])
    with pytest.raises(RuntimeError, match="repeats 1 rep_id"):
        select_clusters(source, tmp_path / "out", downloaded_on="2026-10-30")


def test_members_are_cluflag_1_rows_and_nmem_is_only_audited(tmp_path: Path) -> None:
    output = build(tmp_path)
    members = read(output / MEMBERS)
    assert [(row["rep_id"], row["entry_id"]) for row in members] == [
        ("R1", "R1"),
        ("R1", "A"),
        ("R1", "C"),
        ("R4", "R4"),
        ("R4", "D"),
        ("R5", "C"),
        ("R5", "X"),
    ]
    assert {row["cluster_flag"] for row in members} == {1}
    assert [row["is_representative"] for row in members] == [True, False, False, True, False, False, False]
    summary = json.loads((output / MEMBER_SUMMARY).read_text())
    assert summary["cluster_flag_rows"] == {"1": 8, "2": 2}
    assert summary["exact_duplicate_rows"] == 1
    assert summary["clusters_with_representative_member"] == 2
    audit = summary["nmem_audit"]
    # R1: 4 rows (A twice) for nMem 3, R4 matches, R5: 2 rows for nMem 5.
    assert audit["flag1_rows"] == {"equal": 1, "above_nmem": 1, "below_nmem": 1, "sum": 8}
    assert audit["distinct_members"] == {"equal": 2, "above_nmem": 0, "below_nmem": 1, "sum": 7}
    assert (audit["clusters"], audit["nmem_sum"], audit["clusters_flag1_rows_ne_nmem"]) == (3, 10, 2)
    manifest = json.loads((output / UNIVERSE_MANIFEST).read_text())
    assert manifest["nmem_audit"] == audit
    assert (manifest["member_count"], manifest["exact_duplicate_membership_count"]) == (7, 1)


@pytest.mark.parametrize(
    ("extra", "message"),
    [
        (("R1", "Z", 3, 1), "cluFlag values outside"),
        (("R4", "D", 1, 8), "conflicting taxId"),
    ],
)
def test_bad_membership_rows_fail(tmp_path: Path, extra, message) -> None:
    source, output = release(tmp_path / "release", membership=MEMBERSHIP + [extra]), tmp_path / "out"
    select_clusters(source, output, downloaded_on="2026-10-30")
    with pytest.raises(RuntimeError, match=message):
        expand_members(source, output, memory_limit="256MB", threads=1)


def test_accession_join_and_model_ranges(tmp_path: Path) -> None:
    output = build(tmp_path)
    universe = read(output / UNIVERSE)
    assert sorted(row["model_id"] for row in universe) == ["AF-A-F1", "AF-A-F2", "AF-D-F4", "AF-R1-F1"]
    assert {row["model_id"]: row["model_length"] for row in universe}["AF-A-F2"] == 1200
    assert all(row["model_length"] == row["model_end"] - row["model_start"] + 1 for row in universe)
    manifest = json.loads((output / UNIVERSE_MANIFEST).read_text())
    assert manifest["accession_join"] == {
        "unambiguous_member_entries": 5,
        "entries_with_accession_rows": 4,
        "entries_without_accession_rows": 1,
        "accession_rows": 12,
        "invalid_model_rows": 5,
        "out_of_length_range_rows": 2,
        "entries_with_models": 3,
    }
    assert (manifest["duplicate_model_id_count"], manifest["conflicting_model_id_count"]) == (1, 0)


def test_ambiguous_entries_are_reported_and_excluded(tmp_path: Path) -> None:
    output = build(tmp_path)
    with gzip.open(output / AMBIGUOUS, "rt") as handle:
        assert handle.read() == "entry_id\trep_id_count\nC\t2\n"
    assert "C" not in {row["entry_id"] for row in read(output / UNIVERSE)}
    assert json.loads((output / UNIVERSE_MANIFEST).read_text())["ambiguous_entry_id_count"] == 1


def test_ranking_is_deterministic(tmp_path: Path) -> None:
    first = build(tmp_path, "a")
    second = build(
        tmp_path, "b", summary=SUMMARY[::-1], membership=MEMBERSHIP[::-1], accessions=ACCESSIONS[::-1]
    )
    universe = read(first / UNIVERSE)
    assert [row["global_rank"] for row in universe] == [1, 2, 3, 4]
    assert [row["model_id"] for row in universe] == sorted(
        (row["model_id"] for row in universe),
        key=lambda model_id: (hashlib.sha256(f"20260809\t{model_id}".encode()).hexdigest(), model_id),
    )
    assert pq.read_table(first / UNIVERSE).equals(pq.read_table(second / UNIVERSE))
    manifest = json.loads((first / UNIVERSE_MANIFEST).read_text())
    assert read_universe(first / UNIVERSE) == manifest["universe"]
    assert manifest["universe"]["model_count"] == manifest["model_count"] == 4


def test_provenance_records_the_release(tmp_path: Path) -> None:
    output = build(tmp_path, downloaded_on="2026-08-03")
    manifest = json.loads((output / UNIVERSE_MANIFEST).read_text())
    release_doc = manifest["sources"]["afdbclusters"]
    assert release_doc["downloaded_on"] == "2026-08-03"
    assert release_doc["cluflag_correction"]["date"] == "2026-08-10"
    assert release_doc["cluflag_correction"]["source_predates_correction"] is True
    source = tmp_path / "out_release"
    assert release_doc["files"]["summary"]["sha256"] == sha256_file(source / SUMMARY_FILE)
    assert release_doc["files"]["membership"]["sha256"] == sha256_file(source / f"{MEMBERSHIP_FILE}.gz")
    assert manifest["sources"]["accession_ids"]["sha256"] == sha256_file(source / "accession_ids.csv")
    for item in manifest["files"].values():
        assert sha256_file(output / item["name"]) == item["sha256"]
    # Data only: the rules are stated in docs/OPERATIONS.md, not in the manifest or the summaries.
    summaries = [json.loads(path.read_text()) for path in sorted(output.glob("*_summary.json"))]
    assert len(summaries) == 2 and not prose([manifest, *summaries])


def prose(node) -> list[str]:
    """The string values of a JSON document that read as sentences (more than five words)."""
    if isinstance(node, dict):
        node = list(node.values())
    if isinstance(node, list):
        return [text for value in node for text in prose(value)]
    words = (
        [word for word in node.split() if re.fullmatch(r"[a-z]+[,.;:]?", word)]
        if isinstance(node, str)
        else []
    )
    return [node] if len(words) > 5 else []


def test_stages_check_their_inputs(tmp_path: Path) -> None:
    source, output = release(tmp_path / "release"), tmp_path / "out"
    (source / "SHA256SUMS.txt").write_text(f"{'0' * 64}  {SUMMARY_FILE}\n")
    with pytest.raises(RuntimeError, match="differs from"):
        select_clusters(source, output, downloaded_on="2026-10-30")
    (source / "SHA256SUMS.txt").unlink()
    select_clusters(source, output, downloaded_on="2026-10-30")
    with pytest.raises(FileExistsError):
        select_clusters(source, output, downloaded_on="2026-10-30")
    other = release(tmp_path / "other")
    with pytest.raises(RuntimeError, match="selected from"):
        expand_members(other, output, memory_limit="256MB", threads=1)
    expand_members(source, output, memory_limit="256MB", threads=1)
    members = output / MEMBERS
    members.write_bytes(members.read_bytes() + b"\0")
    with pytest.raises(RuntimeError, match="changed since it was written"):
        materialize(
            output, source / "accession_ids.csv", source_commit="test", memory_limit="256MB", threads=1
        )
    assert not (output / UNIVERSE).exists()


# The universe of the base fixture as `afdb universe` wrote it before the same-range rule, the
# cluster cap, the model ID class rule and their columns (commit 58b5527); without duplicate ranges,
# other model ID classes or a cap it is unchanged.
BASELINE_COLUMNS = [
    "global_rank",
    "rep_id",
    "entry_id",
    "model_id",
    "accession",
    "model_version",
    "model_start",
    "model_end",
    "model_length",
    "length_bin",
    "is_representative",
    "is_dark",
    "n_members",
    "rep_length",
    "avg_length",
    "rep_plddt",
    "avg_plddt",
    "member_tax_id",
    "cluster_lca_tax_id",
]
BASELINE_TYPES = [
    "int64",
    "string",
    "string",
    "string",
    "string",
    "string",
    "int64",
    "int64",
    "int64",
    "string",
    "bool",
    "int8",
    "int64",
    "int32",
    "double",
    "double",
    "double",
    "int64",
    "int64",
]
BASELINE_ROWS = [
    (
        1,
        "R1",
        "A",
        "AF-A-F2",
        "A",
        "6",
        2,
        1201,
        1200,
        "800-1200",
        False,
        0,
        3,
        100,
        100.0,
        95.0,
        90.0,
        9606,
        2,
    ),
    (2, "R4", "D", "AF-D-F4", "D", "4", 1, 70, 70, "50-99", False, 1, 2, 100, 100.0, 90.01, 85.01, 7, None),
    (
        3,
        "R1",
        "R1",
        "AF-R1-F1",
        "R1",
        "6",
        1,
        100,
        100,
        "100-199",
        True,
        0,
        3,
        100,
        100.0,
        95.0,
        90.0,
        9606,
        2,
    ),
    (4, "R1", "A", "AF-A-F1", "A", "6", 1, 40, 40, "40-49", False, 0, 3, 100, 100.0, 95.0, 90.0, 9606, 2),
]
BASELINE_UNIVERSE = {
    "model_count": 4,
    "schema_version": "afdb.universe.v1",
    "sha256": "078a9120b9c2c8b218cb8c14b8c3872265336d7892dd7dbf31b6af90b25da8a0",
}
NEW_COLUMNS = ["cluster_universe_size"]
DUPLICATES_HEADER = (
    "model_id\taccession\tmodel_version\tmodel_start\tmodel_end\trep_id\t"
    "kept_model_id\tkept_model_version\treason\n"
)
ID_CLASS_HEADER = "model_id\taccession\tmodel_version\tmodel_start\tmodel_end\trep_id\treason\n"


def rank_key(model_id: str) -> tuple[str, str]:
    return hashlib.sha256(f"20260809\t{model_id}".encode()).hexdigest(), model_id


def cap_key(model_id: str) -> tuple[str, str]:
    return hashlib.sha256(f"20260809\tcap\t{model_id}".encode()).hexdigest(), model_id


def manifest_of(output: Path, cap=None) -> dict:
    return json.loads((output / universe_files("avgplddt_gt85", cap)[1]).read_text())


def test_without_duplicates_or_cap_the_universe_is_unchanged(tmp_path: Path) -> None:
    output = build(tmp_path, caps=(None, 100))
    table = pq.read_table(output / UNIVERSE)
    assert table.schema.names == BASELINE_COLUMNS + NEW_COLUMNS
    assert [str(field.type) for field in table.schema][: len(BASELINE_COLUMNS)] == BASELINE_TYPES
    assert [tuple(row[name] for name in BASELINE_COLUMNS) for row in table.to_pylist()] == BASELINE_ROWS
    manifest = manifest_of(output)
    assert manifest["universe"] == read_universe(output / UNIVERSE) == BASELINE_UNIVERSE
    assert manifest["max_members_per_cluster"] is None
    assert manifest["cluster_cap"]["uncapped_universe"] == BASELINE_UNIVERSE
    assert (
        manifest["cluster_cap"]["clusters_over_cap"],
        manifest["cluster_cap"]["models_dropped_by_cap"],
    ) == (0, 0)
    assert manifest["same_range_duplicates"]["dropped_model_count"] == 0
    assert manifest["model_id_class"]["excluded_model_count"] == 0
    assert manifest["model_id_class"]["other_class_model_count"] == 0
    for name, header in (
        (SAME_RANGE_DUPLICATES, DUPLICATES_HEADER),
        (MODEL_ID_CLASS_EXCLUSIONS, ID_CLASS_HEADER),
    ):
        with gzip.open(output / name, "rt") as handle:
            assert handle.read() == header
    # A cap that no cluster reaches keeps the same models, ranks and values, under its own names.
    capped_name, capped_manifest, capped_duplicates, capped_id_class = universe_files("avgplddt_gt85", 100)
    assert (capped_name, capped_manifest, capped_duplicates, capped_id_class) == (
        "afdb_production_model_universe_avgplddt_gt85_k100.parquet",
        "production_universe_manifest_k100.json",
        "same_range_duplicates_avgplddt_gt85_k100.tsv.gz",
        "model_id_class_exclusions_avgplddt_gt85_k100.tsv.gz",
    )
    assert pq.read_table(output / capped_name).equals(table)
    assert manifest_of(output, 100)["universe"] == BASELINE_UNIVERSE
    assert manifest_of(output, 100)["max_members_per_cluster"] == 100


def test_same_range_duplicates_keep_one_uniprot_model_per_range(tmp_path: Path) -> None:
    # R1 and D carry older or equal model versions of their range under other IDs, R1 also an older
    # AF-R1-F2; A gets a newer AF-<number> model, which is of another ID class and cannot win its range.
    output = build(
        tmp_path,
        accessions=ACCESSIONS
        + [
            ("R1", 1, 100, "AF-0000000000000001", 1),
            ("R1", 1, 100, "AF-0000000000000002", 1),
            ("R1", 1, 100, "AF-R1-F2", 5),
            ("D", 1, 70, "AF-0000000000000003", 4),
            ("A", 1, 40, "AF-0000000000000004", 7),
        ],
    )
    table = pq.read_table(output / UNIVERSE)
    assert [tuple(row[name] for name in BASELINE_COLUMNS) for row in table.to_pylist()] == BASELINE_ROWS
    with gzip.open(output / SAME_RANGE_DUPLICATES, "rt") as handle:
        assert handle.read() == DUPLICATES_HEADER + (
            "AF-0000000000000001\tR1\t1\t1\t100\tR1\tAF-R1-F1\t6\tolder_model_version\n"
            "AF-0000000000000002\tR1\t1\t1\t100\tR1\tAF-R1-F1\t6\tolder_model_version\n"
            "AF-0000000000000003\tD\t4\t1\t70\tR4\tAF-D-F4\t4\tsame_model_version\n"
            "AF-R1-F2\tR1\t5\t1\t100\tR1\tAF-R1-F1\t6\tolder_model_version\n"
        )
    with gzip.open(output / MODEL_ID_CLASS_EXCLUSIONS, "rt") as handle:
        assert (
            handle.read()
            == ID_CLASS_HEADER + "AF-0000000000000004\tA\t7\t1\t40\tR1\tnon_uniprot_model_id_class\n"
        )
    manifest = manifest_of(output)
    assert manifest["universe"] == BASELINE_UNIVERSE
    assert manifest["same_range_duplicates"] == {
        "ranges_with_duplicates": 2,
        "dropped_model_count": 4,
        "dropped_by_reason": {"older_model_version": 3, "same_model_version": 1},
    }
    assert manifest["model_id_class"] == {
        "excluded_model_count": 1,
        "excluded_by_reason": {"non_uniprot_model_id_class": 1, "model_id_accession_mismatch": 0},
        "other_class_model_count": 4,
        "other_class_in_same_range_duplicates": 3,
    }
    assert (manifest["model_count"], manifest["duplicate_model_id_count"]) == (4, 1)
    assert manifest["files"]["same_range_duplicates"] == {
        "name": SAME_RANGE_DUPLICATES,
        "sha256": sha256_file(output / SAME_RANGE_DUPLICATES),
    }
    assert manifest["files"]["model_id_class_exclusions"] == {
        "name": MODEL_ID_CLASS_EXCLUSIONS,
        "sha256": sha256_file(output / MODEL_ID_CLASS_EXCLUSIONS),
    }


def test_only_uniprot_model_ids_enter_the_universe(tmp_path: Path) -> None:
    # X (cluster R5) mixes two fragments, AF-<number> models on its F1 range and on another range,
    # and the AF-<accession>-F<n> ID of another accession; Y (also R5) has only an AF-<number> model.
    output = build(
        tmp_path,
        caps=(None, 1),
        membership=MEMBERSHIP + [("R5", "Y", 1, 5)],
        accessions=ACCESSIONS
        + [
            ("X", 1, 300, "AF-X-F1", 6),
            ("X", 201, 500, "AF-X-F2", 6),
            ("X", 1, 300, "AF-0000000000000006", 1),
            ("X", 1, 280, "AF-0000000000000005", 1),
            ("X", 1, 120, "AF-P00001-F1", 6),
            ("Y", 1, 100, "AF-0000000000000007", 1),
        ],
    )
    universe = {row["model_id"]: row for row in read(output / UNIVERSE)}
    assert sorted(universe) == ["AF-A-F1", "AF-A-F2", "AF-D-F4", "AF-R1-F1", "AF-X-F1", "AF-X-F2"]
    assert "accession_multi_range" not in universe["AF-X-F1"]
    assert {model_id: row["cluster_universe_size"] for model_id, row in universe.items()} == {
        "AF-X-F1": 2,
        "AF-X-F2": 2,
        "AF-A-F1": 3,
        "AF-A-F2": 3,
        "AF-R1-F1": 3,
        "AF-D-F4": 1,
    }
    with gzip.open(output / MODEL_ID_CLASS_EXCLUSIONS, "rt") as handle:
        assert handle.read() == ID_CLASS_HEADER + (
            "AF-0000000000000005\tX\t1\t1\t280\tR5\tnon_uniprot_model_id_class\n"
            "AF-0000000000000007\tY\t1\t1\t100\tR5\tnon_uniprot_model_id_class\n"
            "AF-P00001-F1\tX\t6\t1\t120\tR5\tmodel_id_accession_mismatch\n"
        )
    # The AF-<number> model on the F1 range stays a same-range duplicate, and is not counted again.
    with gzip.open(output / SAME_RANGE_DUPLICATES, "rt") as handle:
        assert handle.read() == DUPLICATES_HEADER + (
            "AF-0000000000000006\tX\t1\t1\t300\tR5\tAF-X-F1\t6\tolder_model_version\n"
        )
    manifest = manifest_of(output)
    # Each of the 10 unique models has one outcome: 6 universe, 1 same-range duplicate, 3 class exclusions.
    assert (
        manifest["model_count"],
        manifest["same_range_duplicates"]["dropped_model_count"],
        manifest["model_id_class"]["excluded_model_count"],
    ) == (6, 1, 3)
    assert manifest["model_id_class"]["excluded_by_reason"] == {
        "non_uniprot_model_id_class": 2,
        "model_id_accession_mismatch": 1,
    }
    assert (
        manifest["model_id_class"]["other_class_model_count"],
        manifest["model_id_class"]["other_class_in_same_range_duplicates"],
    ) == (4, 1)
    assert manifest["multi_range_accessions"] == {"accession_count": 2, "model_count": 4}
    assert manifest["accession_join"]["entries_with_models"] == 4
    # A capped universe audits the same exclusions, made before the cap.
    for full, capped in zip(
        universe_files("avgplddt_gt85")[2:], universe_files("avgplddt_gt85", 1)[2:], strict=True
    ):
        assert gzip.decompress((output / capped).read_bytes()) == gzip.decompress(
            (output / full).read_bytes()
        )
    assert manifest_of(output, 1)["model_id_class"] == manifest["model_id_class"]


# Cluster T1: its representative T1 (two models) and M1..M5; cluster U1: its representative has no
# model, N1..N3 have one each.
CAP_SUMMARY = [("T1", 0, 6, 100, 100.0, 95.0, 90.0, 2), ("U1", 0, 4, 100, 100.0, 95.0, 90.0, 2)]
CAP_MEMBERSHIP = (
    [("T1", "T1", 1, 1)]
    + [("T1", f"M{index}", 1, 1) for index in range(1, 6)]
    + [("U1", "U1", 1, 1)]
    + [("U1", f"N{index}", 1, 1) for index in range(1, 4)]
)
CAP_ACCESSIONS = (
    [("T1", 1, 100, "AF-T1-F1", 6), ("T1", 101, 200, "AF-T1-F2", 6)]
    + [(f"M{index}", 1, 100, f"AF-M{index}-F1", 6) for index in range(1, 6)]
    + [(f"N{index}", 1, 100, f"AF-N{index}-F1", 6) for index in range(1, 4)]
)


@pytest.mark.parametrize("cap", [1, 5])
def test_cluster_cap_keeps_the_representative_then_an_order_of_its_own(tmp_path: Path, cap: int) -> None:
    output = build(
        tmp_path, caps=(None, cap), summary=CAP_SUMMARY, membership=CAP_MEMBERSHIP, accessions=CAP_ACCESSIONS
    )
    full = {row["model_id"]: row for row in read(output / UNIVERSE)}
    capped = read(output / universe_files("avgplddt_gt85", cap)[0])
    representative = sorted(["AF-T1-F1", "AF-T1-F2"], key=cap_key)
    others = sorted([f"AF-M{index}-F1" for index in range(1, 6)], key=cap_key)
    assert rank_key(others[0]) < rank_key(representative[0])  # the representative is not first by rank
    expected = (representative + others)[:cap] + sorted(
        [f"AF-N{index}-F1" for index in range(1, 4)], key=cap_key
    )[:cap]
    # The cap does not keep the models of the first ranks: AF-M3-F1 ranks before AF-M2-F1.
    assert rank_key("AF-M3-F1") < rank_key("AF-M2-F1")
    assert ("AF-M2-F1" in expected, "AF-M3-F1" in expected) == ((True, False) if cap == 5 else (False, False))
    # Contiguous ranks in hash order; every other value as in the full universe.
    assert [row["model_id"] for row in capped] == sorted(expected, key=rank_key)
    assert [row["global_rank"] for row in capped] == list(range(1, len(expected) + 1))
    for row in capped:
        assert {**row, "global_rank": None} == {**full[row["model_id"]], "global_rank": None}
    assert {row["rep_id"]: row["cluster_universe_size"] for row in capped} == {"T1": 7, "U1": 3}
    manifest, uncapped = manifest_of(output, cap), manifest_of(output)
    assert manifest["max_members_per_cluster"] == cap
    assert manifest["model_count"] == manifest["universe"]["model_count"] == len(expected)
    assert manifest["universe"] == read_universe(output / universe_files("avgplddt_gt85", cap)[0])
    assert manifest["cluster_cap"]["uncapped_universe"] == uncapped["universe"]
    assert manifest["cluster_cap"]["uncapped_model_count"] == uncapped["model_count"] == 10
    assert manifest["cluster_cap"]["clusters_over_cap"] == sum(size > cap for size in (7, 3))
    assert manifest["cluster_cap"]["models_dropped_by_cap"] == 10 - len(expected)
    assert uncapped["max_members_per_cluster"] is None
    assert manifest["files"]["model_universe"]["name"].endswith(f"_k{cap}.parquet")
    # The cap order is recorded in the manifest and the Parquet of a capped universe only.
    assert (manifest["cap_order"], uncapped["cap_order"]) == (CAP_DEFINITION, None)
    path = output / universe_files("avgplddt_gt85", cap)[0]
    assert pq.read_schema(path).metadata[CAP_KEY] == CAP_DEFINITION.encode()
    assert CAP_KEY not in pq.read_schema(output / UNIVERSE).metadata
    # afdb batch prepare takes it, and refuses a universe capped by an older version, which left
    # models out without recording the cap order (it kept those of the first global ranks).
    prepare_batch(path, "b000", 1, 2, tmp_path / "work")
    table = pq.read_table(path)
    old = tmp_path / "old_capped.parquet"
    pq.write_table(table.replace_schema_metadata({UNIVERSE_KEY: table.schema.metadata[UNIVERSE_KEY]}), old)
    with pytest.raises(PreflightBlocked, match="capped by an older version"):
        prepare_batch(old, "b001", 1, 2, tmp_path / "work")


def test_other_lengths_change_the_models_the_bins_and_the_names(tmp_path: Path) -> None:
    output = build(tmp_path)
    lengths = {"min_length": 41, "max_length": 1201}
    for bad in ({"min_length": 0}, {"min_length": 50, "max_length": 49}, {"max_length": 1200.0}):
        with pytest.raises(ValueError, match="lengths"):
            materialize(output, tmp_path / "out_release/accession_ids.csv", source_commit="test", **bad)
    materialize(
        output,
        tmp_path / "out_release/accession_ids.csv",
        source_commit="test",
        memory_limit="256MB",
        threads=1,
        **lengths,
    )
    assert universe_files("avgplddt_gt85", min_length=40, max_length=1200)[0] == UNIVERSE
    name, manifest_name = universe_files("avgplddt_gt85", 2, **lengths)[:2]
    assert (name, manifest_name) == (
        "afdb_production_model_universe_avgplddt_gt85_len41-1201_k2.parquet",
        "production_universe_manifest_len41-1201_k2.json",
    )
    name, manifest_name = universe_files("avgplddt_gt85", **lengths)[:2]
    # AF-A-F1 (40 residues) is out, AF-A-F3 (1,201) in; the bins end at the maximum length.
    assert {row["model_id"]: row["length_bin"] for row in read(output / name)} == {
        "AF-A-F2": "800-1201",
        "AF-A-F3": "800-1201",
        "AF-D-F4": "50-99",
        "AF-R1-F1": "100-199",
    }
    manifest = json.loads((output / manifest_name).read_text())
    assert (manifest["model_length_min"], manifest["model_length_max"]) == (41, 1201)
    # The two rows of AF-A-F1 and AF-R4-F1 (39 residues).
    assert manifest["accession_join"]["out_of_length_range_rows"] == 3


def test_cluster_cap_is_checked(tmp_path: Path) -> None:
    source = release(tmp_path / "release")
    output = tmp_path / "out"
    select_clusters(source, output, downloaded_on="2026-10-30")
    expand_members(source, output, memory_limit="256MB", threads=1)
    for bad in (0, -1, True, 1.0):
        with pytest.raises(ValueError, match="max_members_per_cluster"):
            materialize(
                output,
                source / "accession_ids.csv",
                source_commit="test",
                memory_limit="256MB",
                threads=1,
                max_members_per_cluster=bad,
            )
    for bad in ("0", "-2", "x"):
        with pytest.raises(SystemExit):
            cli.main(
                [
                    "universe",
                    "--output-dir",
                    str(output),
                    "--accessions",
                    str(source / "accession_ids.csv"),
                    "--source-commit",
                    "test",
                    "--max-members-per-cluster",
                    bad,
                ]
            )
    assert (
        cli.main(
            [
                "universe",
                "--output-dir",
                str(output),
                "--accessions",
                str(source / "accession_ids.csv"),
                "--source-commit",
                "test",
                "--memory-limit",
                "256MB",
                "--threads",
                "1",
                "--max-members-per-cluster",
                "1",
            ]
        )
        == 0
    )
    assert sorted(path.name for path in output.iterdir() if "_k" in path.name) == [
        "afdb_production_model_universe_avgplddt_gt85_k1.parquet",
        "model_id_class_exclusions_avgplddt_gt85_k1.tsv.gz",
        "production_universe_manifest_k1.json",
        "same_range_duplicates_avgplddt_gt85_k1.tsv.gz",
    ]
    assert not (output / UNIVERSE).exists() and not (output / UNIVERSE_MANIFEST).exists()
    with pytest.raises(FileExistsError):
        materialize(
            output,
            source / "accession_ids.csv",
            source_commit="test",
            memory_limit="256MB",
            threads=1,
            max_members_per_cluster=1,
        )
