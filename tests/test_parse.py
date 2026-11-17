"""The quality information of a model: the parse of real AFDB v6 files, the geometry, contacts and
pLDDT tails on toy chains, and DSSP as metadata, never a filter."""

from __future__ import annotations

import math
from pathlib import Path

import gemmi
import numpy as np
import pyarrow.parquet as pq
import pytest

from afdb import dssp
from afdb.common import UsageError
from afdb.geometry import backbone_metrics, compactness, low_confidence_tails, plddt_summary
from afdb.parse import (
    BACKBONE,
    METADATA,
    chunk_files,
    extract_residues,
    parse_chunk,
    parse_cif,
    read_document,
)
from conftest import DATA, REAL, cif_bytes

CIFS = {accession: DATA / f"AF-{accession}-F1-model_v6.cif.gz" for accession in REAL}


@pytest.fixture(scope="module")
def mkdssp() -> dict:
    return dssp.settings()


def record(accession: str, length: int | None = None) -> dict:
    length = length or REAL[accession]
    return {"model_id": f"AF-{accession}-F1", "accession": accession, "model_start": 1, "model_end": length,
            "model_length": length}  # fmt: skip


def test_the_rows_have_exactly_the_columns_of_their_schemas(mkdssp: dict) -> None:
    for accession, path in CIFS.items():
        row, backbone = parse_cif(path, record(accession), mkdssp)
        assert list(row) == METADATA.names and list(backbone) == BACKBONE.names
        assert row["parse_status"] == "PARSED_OK" and row["dssp_status"] == "OK"
        assert len(backbone["plddt"]) == len(backbone["dssp_ss8"]) == REAL[accession]


def test_known_values_of_a_real_model(mkdssp: dict) -> None:
    row, backbone = parse_cif(CIFS["K5DDD0"], record("K5DDD0"), mkdssp)
    assert row["plddt_mean"] == pytest.approx(96.1968888888889, abs=1e-12)
    assert (row["plddt_min"], row["qa_global_plddt"], row["software_names_pipe"]) == (
        67.31,
        96.2,
        "AlphaFold|dssp",
    )
    assert (row["ca_contacts_8A"], row["short_range_ca_contacts_8A"], row["long_range_ca_contacts_8A"]) == (
        81,
        11,
        0,
    )
    assert row["dssp_fraction_helix"] == pytest.approx(21 / 45)
    assert row["ca_radius_of_gyration"] == pytest.approx(13.28553830695915, abs=1e-12)
    assert (row["c_terminal_plddt_lt_70_tail_length"], row["longest_plddt_lt_70_span"]) == (1, 1)
    assert row["model_id_comparison_status"] == row["sequence_range_comparison_status"] == "MATCH"
    assert backbone["residue_letters_1"].startswith("M") and backbone["segment_ids"] == [0] * 45


def test_torsions_match_gemmi_on_real_models() -> None:
    for path in CIFS.values():
        residues, _ = extract_residues(read_document(path).sole_block())
        _, phi, psi, omega, _ = backbone_metrics(residues)
        chain = gemmi.read_structure(str(path))[0][0]
        for i in range(1, len(chain) - 1):
            expected = [
                math.degrees(x) for x in gemmi.calculate_phi_psi(chain[i - 1], chain[i], chain[i + 1])
            ]
            assert (phi[i], psi[i]) == pytest.approx(expected, abs=1e-3)
            assert omega[i] == pytest.approx(
                math.degrees(gemmi.calculate_omega(chain[i - 1], chain[i])), abs=1e-3
            )
        assert np.isnan(phi[0]) and np.isnan(omega[0]) and np.isnan(psi[-1])


def _chain(n: int, label_seq=None, chains=None, step: float = 3.8) -> list[dict]:
    """A straight chain with plausible N, CA, C positions (no torsions needed)."""
    label_seq, chains = label_seq or range(1, n + 1), chains or ["A"] * n
    return [
        {
            "model": "1",
            "chain": chains[i],
            "label_seq": label_seq[i],
            "N": [i * step - 1.2, -0.5, 0.0],
            "CA": [i * step, 0.0, 0.0],
            "C": [i * step + 1.2, 0.5, 0.0],
            "O": None,
        }
        for i in range(n)
    ]


def test_breaks_and_chain_ends_split_the_segments() -> None:
    metrics, phi, psi, omega, segments = backbone_metrics(
        _chain(12, label_seq=[1, 2, 3, 4, 5, 9, 10, 11, 12, 13, 14, 15])
    )
    assert metrics["n_intrachain_sequence_index_gaps"] == 1 and metrics["n_intrachain_breaks_union"] == 1
    assert metrics["fraction_in_largest_segment"] == 7 / 12 and segments[5] != segments[4]
    assert np.isnan(psi[4]) and np.isnan(phi[5]) and np.isnan(omega[5])
    _, _, psi, _, segments = backbone_metrics(_chain(12, chains=["A"] * 6 + ["B"] * 6))
    assert np.isnan(psi[5]) and segments == [0] * 6 + [1] * 6
    far, *_ = backbone_metrics(_chain(4, step=6.0))  # CA-CA 6 A: outside 2.5-4.5
    assert far["n_intrachain_ca_ca_breaks"] == 3 and far["has_intrachain_breaks"]


def test_contacts_by_sequence_separation() -> None:
    n = 30
    x = np.random.default_rng(0).uniform(0, 1, size=(n, 3))  # every pair within 8 A
    out = compactness(x, ["A"] * n, list(range(1, n + 1)))

    def pairs(low: int, high: int) -> int:  # pairs with low <= |i - j| < high
        return sum(n - s for s in range(low, high))

    assert (out["ca_contacts_8A"], out["short_range_ca_contacts_8A"]) == (pairs(3, n), pairs(6, 12))
    assert (out["medium_range_ca_contacts_8A"], out["long_range_ca_contacts_8A"]) == (
        pairs(12, 24),
        pairs(24, n),
    )
    assert out["ca_contact_density"] == pytest.approx(pairs(3, n) / n)
    straight = compactness(
        np.column_stack([np.arange(40) * 3.8, np.zeros(40), np.zeros(40)]), ["A"] * 40, range(1, 41)
    )
    assert straight["ca_contacts_8A"] == 0 and straight["ca_max_pairwise_distance"] == pytest.approx(39 * 3.8)
    two = compactness(np.vstack([x, x + 0.01]), ["A"] * n + ["B"] * n, list(range(1, n + 1)) * 2)
    assert two["long_range_ca_contacts_8A"] == 2 * pairs(24, n) + n * n  # other chain: unbounded separation


def test_plddt_tails_and_internal_spans() -> None:
    assert low_confidence_tails([True, True, False, True, False, False, True]) == (2, 1, [1])
    assert low_confidence_tails([True] * 3) == (3, 3, [])
    summary = plddt_summary([40, 60, 95, 65, 45, 92, 30, 69, 99])
    assert (
        summary["n_terminal_plddt_lt_50_tail_length"] == 1 and summary["internal_plddt_lt_50_span_count"] == 2
    )
    assert (
        summary["n_terminal_plddt_lt_70_tail_length"] == 2
        and summary["longest_internal_plddt_lt_70_span"] == 2
    )
    assert summary["fraction_plddt_ge_90"] == pytest.approx(3 / 9) and summary["plddt_values_in_range"]
    assert plddt_summary([float("nan")]) == {"plddt_values_in_range": False}


def test_dssp_maps_its_residues_by_author_numbering() -> None:
    residues = [
        {"auth_chain": "A", "auth_seq": str(n), "ins": "", "letter": c}
        for n, c in ((5, "A"), (6, "C"), (7, "K"))
    ]
    rows = ((7, "K", "P"), (5, "A", "H"), (6, "a", "E"))
    table = "  #  RESIDUE AA STRUCTURE BP1 BP2  ACC\n" + "".join(
        f"{i:5d}{n:5d} A {aa}  {state}" + " " * 20 + "\n" for i, (n, aa, state) in enumerate(rows, 1)
    )
    assert dssp.align(dssp.classic_records(table), residues) == "HE-"  # PPII and blank are '-'
    assert dssp.align(dssp.classic_records(table), residues[:2]) is None


def _executable(path: Path, body: str) -> str:
    path.write_text("#!/bin/sh\n" + body)
    path.chmod(0o755)
    return str(path)


def test_a_dssp_failure_leaves_null_fields_and_never_excludes(tmp_path: Path, mkdssp: dict) -> None:
    broken = {**mkdssp, "executable": _executable(tmp_path / "mkdssp", "exit 1\n"), "data_dir": None}
    row, backbone = parse_cif(CIFS["K5DDD0"], record("K5DDD0"), broken)
    assert (row["dssp_status"], row["dssp_fraction_helix"], backbone["dssp_ss8"]) == ("FAILED", None, None)
    assert row["parse_status"] == "PARSED_OK"
    disabled, _ = parse_cif(CIFS["K5DDD0"], record("K5DDD0"), dssp.settings(False))
    assert disabled["dssp_status"] == "DISABLED"


def test_dssp_must_be_version_4(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("PATH", str(tmp_path))
    with pytest.raises(UsageError, match="not found"):
        dssp.settings()
    _executable(tmp_path / "mkdssp", 'echo "mkdssp version 3.0.0"\n')
    with pytest.raises(UsageError, match="DSSP >= 4"):
        dssp.settings()


def test_a_chunk_keeps_the_parsed_models_and_reports_each_outcome(tmp_path: Path) -> None:
    junk = tmp_path / "AF-QJUNK-F1-model_v6.cif"
    junk.write_text("data_junk\n#\nloop_\n_atom_site.id\n" + "x\n" * 300)
    models = [
        {**record("K5DDD0"), "path": str(CIFS["K5DDD0"])},
        {**record("A0A955ITB9", 50), "path": str(CIFS["A0A955ITB9"])},  # 49 residues for 50
        {**record("A0A6S6UDU5"), "model_id": "AF-QJUNK-F1", "path": str(junk)},
    ]
    task = {
        "root": str(tmp_path),
        "directory": str(tmp_path),
        "chunk": "c000001",
        "dssp": None,
        "models": models,
    }
    outcomes = parse_chunk(task)
    assert [status for _, status, _ in outcomes] == ["PARSED_OK", "PARSED_WITH_WARNINGS", "PARSE_FAILED"]
    assert outcomes[2][2].startswith("ValueError") and str(tmp_path) not in outcomes[2][2]
    metadata, backbone = (pq.read_table(path) for path in chunk_files(tmp_path, "c000001"))
    assert metadata.column("model_id").to_pylist() == backbone.column("model_id").to_pylist() == [
        "AF-K5DDD0-F1", "AF-A0A955ITB9-F1"]  # fmt: skip
    assert (
        metadata.column("parse_reason_codes").to_pylist()[1]
        == "SEQUENCE_RANGE_MISMATCH|COORDINATE_LENGTH_MISMATCH"
    )
    assert metadata.schema == METADATA and backbone.schema == BACKBONE


def test_non_finite_coordinates_and_an_incomplete_backbone_are_flagged(tmp_path: Path) -> None:
    text = cif_bytes("K5DDD0").decode()
    nan = tmp_path / "AF-K5DDD0-F1-model_v6.cif"
    nan.write_text(
        text.replace("ATOM 2   C CA  . MET A 1 1  ? -8.139 ", "ATOM 2   C CA  . MET A 1 1  ? ?      ")
    )
    row, _ = parse_cif(nan, record("K5DDD0"))
    assert row["coordinate_nan_count"] == 1 and row["parse_status"] == "PARSED_WITH_WARNINGS"
    assert row["parse_reason_codes"] == "COORDINATES_NOT_FINITE"
    no_oxygen = tmp_path / "no_oxygen.cif"
    no_oxygen.write_text(
        "\n".join(line for line in text.splitlines() if not line.startswith("ATOM 5   O O "))
    )
    row, backbone = parse_cif(no_oxygen, record("K5DDD0"))
    assert row["parse_reason_codes"] == "BACKBONE_INCOMPLETE" and backbone["atom_masks"][0] == [1, 1, 1, 0]
