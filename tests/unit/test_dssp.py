"""DSSP secondary structure as model metadata (afdb.dssp), never a filter.

Needs mkdssp (DSSP >= 4) on PATH, like the parse itself. The real models are the AFDB v6
fixtures of tests/data (CC-BY-4.0); the ideal ones are built here from backbone torsions.
"""

from __future__ import annotations

import collections
import gzip
import json
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import yaml

from afdb import batch, dssp
from afdb.batch import prepare_batch
from afdb.config import ConfigurationError, load_yaml_strict
from afdb.download import prepare as prepare_download
from afdb.download import raw_path
from afdb.export import compact_training_backbones, export_cif_only
from afdb.parse import backbone_shards_dir, model_shards_dir, parse_cif
from afdb.state import run_lock

DATA = Path(__file__).resolve().parents[1] / "data"
QC = {"ca_contact_cutoff_angstrom": 8.0, "ca_contact_min_sequence_separation": 3}
# The tests/data models: model_id -> length (= seq_db_align_end, all start at 1).
REAL = {"AF-A0A6S6UDU5-F1": 41, "AF-A0A955ITB9-F1": 49, "AF-K5DDD0-F1": 45}
FRACTIONS = ("dssp_fraction_helix", "dssp_fraction_strand", "dssp_fraction_coil")
THREE = {"A": "ALA", "G": "GLY", "K": "LYS", "N": "ASN"}


@pytest.fixture(scope="module")
def mkdssp() -> dict:
    return dssp.settings({})


def _record(model_id: str, length: int) -> dict:
    return {
        "model_id": model_id,
        "accession": model_id[3:-3],
        "model_version": "6",
        "model_start": 1,
        "model_end": length,
        "model_length": length,
    }


# Ideal models: NeRF backbones with standard bond lengths and angles and trans peptides.
def _place(a, b, c, bond: float, angle: float, torsion: float) -> np.ndarray:
    """The atom d bonded to c with |cd| = bond, angle bcd and dihedral abcd (degrees)."""
    angle, torsion = np.radians(angle), np.radians(torsion)
    bc = (c - b) / np.linalg.norm(c - b)
    n = np.cross(b - a, bc)
    n /= np.linalg.norm(n)
    d = np.array(
        [
            -bond * np.cos(angle),
            bond * np.sin(angle) * np.cos(torsion),
            bond * np.sin(angle) * np.sin(torsion),
        ]
    )
    return c + d[0] * bc + d[1] * np.cross(n, bc) + d[2] * n


def _backbone(torsions: list[tuple[float, float]]) -> list[dict[str, np.ndarray]]:
    residues = []
    for phi, psi in torsions:
        if residues:
            prev = residues[-1]
            n = _place(prev["N"], prev["CA"], prev["C"], 1.329, 116.2, prev["psi"])
            ca = _place(prev["CA"], prev["C"], n, 1.458, 121.7, 180.0)
            c = _place(prev["C"], n, ca, 1.525, 111.0, phi)
        else:
            n, ca = np.zeros(3), np.array([1.458, 0.0, 0.0])
            c = _place(np.array([0.0, 1.0, 0.0]), n, ca, 1.525, 111.0, -60.0)
        residues.append({"N": n, "CA": ca, "C": c, "psi": psi})
    for i, residue in enumerate(residues):
        # The carbonyl O lies in the peptide plane, trans to the next N about CA-C.
        nxt = residues[i + 1]["N"] if i + 1 < len(residues) else None
        residue["O"] = (
            _place(nxt, residue["CA"], residue["C"], 1.231, 120.5, 180.0)
            if nxt is not None
            else _place(residue["N"], residue["CA"], residue["C"], 1.231, 120.5, residue["psi"] + 180.0)
        )
    return residues


def _ideal_cif(path: Path, model_id: str, sequence: str, torsions: list[tuple[float, float]]) -> Path:
    """A minimal mmCIF that both gemmi and DSSP read (DSSP needs _pdbx_poly_seq_scheme)."""
    lines = [
        f"data_{model_id}",
        f"_entry.id {model_id}",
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
        f"1 'polypeptide(L)' {sequence}",
        "#",
        "loop_",
        "_entity_poly_seq.entity_id",
        "_entity_poly_seq.num",
        "_entity_poly_seq.mon_id",
        *(f"1 {i} {THREE[aa]}" for i, aa in enumerate(sequence, 1)),
        "#",
        "loop_",
        "_struct_asym.id",
        "_struct_asym.entity_id",
        "A 1",
        "#",
        "loop_",
        *(
            f"_pdbx_poly_seq_scheme.{tag}"
            for tag in (
                "asym_id",
                "entity_id",
                "seq_id",
                "mon_id",
                "pdb_seq_num",
                "auth_seq_num",
                "pdb_mon_id",
                "pdb_strand_id",
                "pdb_ins_code",
                "hetero",
            )
        ),
        *(f"A 1 {i} {THREE[aa]} {i} {i} {THREE[aa]} A . n" for i, aa in enumerate(sequence, 1)),
        "#",
        "loop_",
        *(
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
                "auth_comp_id",
                "auth_asym_id",
                "auth_atom_id",
                "pdbx_PDB_model_num",
            )
        ),
    ]
    atom_id = 1
    for i, (aa, residue) in enumerate(zip(sequence, _backbone(torsions), strict=True), 1):
        for atom in ("N", "CA", "C", "O"):
            x, y, z = residue[atom]
            lines.append(
                f"ATOM {atom_id} {atom[0]} {atom} . {THREE[aa]} A 1 {i} {x:.3f} {y:.3f} {z:.3f} "
                f"1.00 90.00 {i} {THREE[aa]} A {atom} 1"
            )
            atom_id += 1
    path.write_text("\n".join([*lines, "#", ""]), encoding="utf-8")
    return path


def _majority(scalar: dict) -> str:
    return max(FRACTIONS, key=lambda name: scalar[name]).removeprefix("dssp_fraction_")


def test_ideal_helix_and_hairpin_give_their_majority_states(tmp_path: Path, mkdssp: dict) -> None:
    helix = _ideal_cif(tmp_path / "helix.cif", "AF-QHELIX-F1", "A" * 20, [(-57.0, -47.0)] * 20)
    strand = [(-120.0, 140.0)] * 6
    # Two 6-residue strands joined by a type I' turn (Asn-Gly).
    hairpin = _ideal_cif(
        tmp_path / "hairpin.cif",
        "AF-QHAIRPIN-F1",
        "K" * 6 + "NG" + "K" * 6,
        strand + [(50.0, 40.0), (90.0, 0.0)] + strand,
    )
    scalar, backbone = parse_cif(helix, _record("AF-QHELIX-F1", 20), QC, dssp=mkdssp)
    assert scalar["parse_status"] == "PARSED_OK" and scalar["dssp_status"] == "OK"
    assert scalar["dssp_version"] == mkdssp["version"]
    assert _majority(scalar) == "helix" and scalar["dssp_fraction_helix"] >= 0.8
    assert collections.Counter(backbone["dssp_ss8"]).most_common(1)[0][0] == "H"

    scalar, backbone = parse_cif(hairpin, _record("AF-QHAIRPIN-F1", 14), QC, dssp=mkdssp)
    ss8 = backbone["dssp_ss8"]
    assert scalar["parse_status"] == "PARSED_OK" and scalar["dssp_status"] == "OK"
    assert _majority(scalar) == "strand" and scalar["dssp_fraction_strand"] > 0.5
    # Both arms are strands (E) and the two turn residues are not.
    assert ss8[:6].count("E") >= 3 and ss8[8:].count("E") >= 3 and "E" not in ss8[6:8]
    assert scalar["dssp_fraction_helix"] == 0.0


def _dssp_by_residue_number(path: Path, executable: str) -> dict[int, str]:
    """Residue number -> state, read independently from mkdssp's classic output."""
    out = subprocess.run(
        [executable, "--output-format", "dssp", str(path)], capture_output=True, text=True, check=True
    ).stdout.splitlines()
    start = next(i for i, line in enumerate(out) if line.lstrip().startswith("#  RESIDUE"))
    states = {}
    for line in out[start + 1 :]:
        if line[13] != "!":
            states[int(line[5:10])] = line[16]
    return states


@pytest.mark.parametrize("model_id", sorted(REAL))
def test_dssp_string_is_aligned_to_the_residue_arrays(model_id: str, mkdssp: dict) -> None:
    path = DATA / f"{model_id}-model_v6.cif.gz"
    scalar, backbone = parse_cif(path, _record(model_id, REAL[model_id]), QC, dssp=mkdssp)
    ss8 = backbone["dssp_ss8"]
    assert scalar["parse_status"] == "PARSED_OK" and scalar["dssp_status"] == "OK"
    assert len(ss8) == len(backbone["label_seq_ids"]) == len(backbone["ca_coords"]) == REAL[model_id]
    assert set(ss8) <= set("HGIEBTS-")
    expected = _dssp_by_residue_number(path, mkdssp["executable"])
    for code, number in zip(ss8, backbone["auth_seq_ids"], strict=True):
        assert code == {" ": "-", "P": "-"}.get(expected[int(number)], expected[int(number)])
    counts = collections.Counter(ss8)
    n = len(ss8)
    assert scalar["dssp_fraction_helix"] == pytest.approx(sum(counts[c] for c in "HGI") / n)
    assert scalar["dssp_fraction_strand"] == pytest.approx(sum(counts[c] for c in "EB") / n)
    assert sum(scalar[name] for name in FRACTIONS) == pytest.approx(1.0)


def _classic(rows: list[tuple]) -> str:
    """A classic DSSP table; a row is (number, chain, amino acid, state) or '!' for a break."""
    lines = ["  #  RESIDUE AA STRUCTURE BP1 BP2  ACC"]
    for index, row in enumerate(rows, 1):
        if row == "!":
            lines.append(f"{index:5d}" + " " * 8 + "!" + " " * 20)
        else:
            number, chain, amino_acid, state = row
            lines.append(f"{index:5d}{number:5d} {chain} {amino_acid}  {state}" + " " * 20)
    return "\n".join(lines) + "\n"


def test_align_maps_dssp_residues_by_author_numbering() -> None:
    residues = [
        {"auth_chain": "A", "auth_seq": str(n), "ins": "", "letter": letter}
        for n, letter in ((5, "A"), (6, "C"), (7, "K"), (10, "G"))
    ]
    # A break line between 7 and 10, a bridged cysteine (lower case) and a PPII helix (P).
    text = _classic([(5, "A", "A", "H"), (6, "A", "a", "E"), (7, "A", "K", "P"), "!", (10, "A", "G", " ")])
    assert dssp.align(dssp.classic_records(text), residues) == "HE--"
    # The DSSP rows are matched by number, not by position.
    shuffled = _classic([(10, "A", "G", "T"), (7, "A", "K", "S"), (5, "A", "A", "G"), (6, "A", "C", "B")])
    assert dssp.align(dssp.classic_records(shuffled), residues) == "GBST"
    for broken in (
        [(5, "A", "A", "H"), (6, "A", "C", "E"), (7, "A", "K", "S")],  # residue 10 missing
        [(5, "A", "A", "H"), (6, "A", "C", "E"), (7, "A", "K", "S"), (11, "A", "G", " ")],
        [(5, "A", "A", "H"), (6, "A", "C", "E"), (7, "A", "W", "S"), (10, "A", "G", " ")],
        [(5, "B", "A", "H"), (6, "A", "C", "E"), (7, "A", "K", "S"), (10, "A", "G", " ")],
    ):
        assert dssp.align(dssp.classic_records(_classic(broken)), residues) is None
    assert dssp.classic_records("no DSSP table\n") == []


def _executable(path: Path, body: str) -> Path:
    path.write_text("#!/bin/sh\n" + body, encoding="utf-8")
    path.chmod(0o755)
    return path


def test_missing_or_old_dssp_is_a_configuration_error(tmp_path: Path) -> None:
    missing = str(tmp_path / "no-mkdssp")
    with pytest.raises(ConfigurationError, match="DSSP executable .* was not found"):
        dssp.settings({"dssp": {"executable": missing}})
    old = _executable(tmp_path / "old-mkdssp", 'echo "mkdssp version 3.0.0"\n')
    with pytest.raises(ConfigurationError, match="DSSP >= 4 is required"):
        dssp.settings({"dssp": {"executable": str(old)}})
    with pytest.raises(ConfigurationError, match="unknown dssp keys"):
        dssp.settings({"dssp": {"enable": False}})
    assert dssp.settings({"dssp": {"enabled": False, "executable": missing}}) == {"enabled": False}


def test_small_compound_dictionary_directory(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """mkdssp gets a libcifpp data directory whose components.cif is the small subset."""
    source = tmp_path / "libcifpp"
    source.mkdir()
    for name in ("components.cif", "components.cif.gz", "ccd-subset.cif", "mmcif_pdbx.dic"):
        (source / name).write_text(name, encoding="utf-8")
    (tmp_path / "tmp").mkdir()
    monkeypatch.setenv(dssp.DATA_DIR_VARIABLE, str(source))
    monkeypatch.setattr(dssp.tempfile, "gettempdir", lambda: str(tmp_path / "tmp"))
    made = dssp.small_dictionary_dir("/usr/bin/mkdssp")
    assert made is not None and Path(made).parent == tmp_path / "tmp"
    assert (Path(made) / "components.cif").read_text(encoding="utf-8") == "ccd-subset.cif"
    assert (Path(made) / "mmcif_pdbx.dic").read_text(encoding="utf-8") == "mmcif_pdbx.dic"
    assert not (Path(made) / "components.cif.gz").exists()
    assert dssp.small_dictionary_dir("/usr/bin/mkdssp") == made  # made once, reused
    # Without the variable, the data directory is share/libcifpp next to the executable's bin.
    monkeypatch.delenv(dssp.DATA_DIR_VARIABLE)
    shared = tmp_path / "prefix/share/libcifpp"
    shared.mkdir(parents=True)
    for name in ("components.cif", "ccd-subset.cif"):
        (shared / name).write_text(name, encoding="utf-8")
    by_prefix = dssp.small_dictionary_dir(str(tmp_path / "prefix/bin/mkdssp"))
    assert by_prefix is not None and by_prefix != made
    # It applies only when the data directory ships both the dictionary and its subset.
    (shared / "ccd-subset.cif").unlink()
    assert dssp.small_dictionary_dir(str(tmp_path / "prefix/bin/mkdssp")) is None

    version = _executable(tmp_path / "mkdssp", 'echo "mkdssp version 4.5.8"\n')
    assert (
        dssp.settings({"dssp": {"executable": str(version), "small_compound_dictionary": False}})["data_dir"]
        is None
    )
    with pytest.raises(ConfigurationError, match="small_compound_dictionary must be true or false"):
        dssp.settings({"dssp": {"executable": str(version), "small_compound_dictionary": "yes"}})


def test_a_failure_with_the_small_dictionary_is_run_again_with_the_full_one(
    tmp_path: Path, mkdssp: dict
) -> None:
    log = tmp_path / "data_dirs.log"
    small = tmp_path / "small"
    # Fails whenever it is given the small data directory; otherwise it is the real mkdssp.
    picky = _executable(
        tmp_path / "picky-mkdssp",
        f'echo "${{{dssp.DATA_DIR_VARIABLE}:-default}}" >> "{log}"\n'
        f'[ "${dssp.DATA_DIR_VARIABLE}" = "{small}" ] && {{ echo "compound not found" >&2; exit 1; }}\n'
        f'exec "{mkdssp["executable"]}" "$@"\n',
    )
    path = DATA / "AF-K5DDD0-F1-model_v6.cif.gz"
    reference, _ = parse_cif(path, _record("AF-K5DDD0-F1", 45), QC, dssp={**mkdssp, "data_dir": None})
    settings = {**mkdssp, "executable": str(picky), "data_dir": str(small)}
    scalar, backbone = parse_cif(path, _record("AF-K5DDD0-F1", 45), QC, dssp=settings)
    assert scalar["dssp_status"] == "OK" and backbone["dssp_ss8"] is not None
    assert [scalar[name] for name in FRACTIONS] == [reference[name] for name in FRACTIONS]
    runs = log.read_text(encoding="utf-8").split()
    assert len(runs) == 2 and runs[0] == str(small) and runs[1] != str(small)


def test_a_model_over_the_timeout_gets_null_fields(tmp_path: Path, mkdssp: dict) -> None:
    slow = _executable(tmp_path / "slow-mkdssp", "exec sleep 10\n")
    path = DATA / "AF-K5DDD0-F1-model_v6.cif.gz"
    settings = {**mkdssp, "executable": str(slow), "timeout_seconds": 0.5}
    scalar, backbone = parse_cif(path, _record("AF-K5DDD0-F1", 45), QC, dssp=settings)
    assert scalar["parse_status"] == "PARSED_OK" and scalar["parse_reason_codes"] == "OK"
    assert scalar["dssp_status"] == "TIMEOUT" and backbone["dssp_ss8"] is None
    assert all(scalar[name] is None for name in FRACTIONS)


def _real_batch(tmp_path: Path, dssp_config: dict) -> tuple[Path, Path]:
    """A prepared batch of the three tests/data models, with local CIFs and this dssp config."""
    ids = sorted(REAL)
    universe = pd.DataFrame(
        {
            "global_rank": [1, 2, 3],
            "model_id": ids,
            "accession": [m[3:-3] for m in ids],
            "model_version": ["6"] * 3,
            "model_start": [1] * 3,
            "model_end": [REAL[m] for m in ids],
            "model_length": [REAL[m] for m in ids],
            "rep_id": ids,
            "entry_id": [m[3:-3] for m in ids],
            "n_members": [1] * 3,
            "rep_plddt": [95.0] * 3,
            "avg_plddt": [90.0] * 3,
        }
    )
    universe.to_parquet(tmp_path / "universe.parquet", index=False)
    prepare_batch(tmp_path / "universe.parquet", "b000", 1, 3, tmp_path / "work")
    root = tmp_path / "work/b000"
    with run_lock(root, "download") as lock:
        prepare_download(root, load_yaml_strict(root / "config/step3_download.yaml", "step3_download"), lock)
    for model_id in ids:
        path = raw_path(root / "data/raw/afdb_cif/cif_raw", model_id, "6")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(gzip.decompress((DATA / f"{model_id}-model_v6.cif.gz").read_bytes()))
    config = root / "config/step3_parse.yaml"
    document = yaml.safe_load(config.read_text())
    document["parallel"]["default_max_workers_laptop"] = 1
    document["dssp"].update(dssp_config)
    config.write_text(yaml.safe_dump(document, sort_keys=False))
    return root, config


def _parse(root: Path) -> str:
    """The parse stage of afdb batch run on the batch; its summary line."""
    return batch._parse(root, json.loads((root / "batch_manifest.json").read_text()))


def test_a_dssp_failure_on_one_model_is_not_an_exclusion(tmp_path: Path, mkdssp: dict, capsys) -> None:
    failing = "AF-K5DDD0-F1"
    wrapper = _executable(
        tmp_path / "flaky-mkdssp",
        (
            f'case "$*" in *{failing}*) echo "simulated DSSP crash" >&2; exit 1;; esac\n'
            f'exec "{mkdssp["executable"]}" "$@"\n'
        ),
    )
    root, _ = _real_batch(tmp_path, {"executable": str(wrapper)})
    assert _parse(root) == "3 PARSED_OK, 1 without DSSP"
    assert "DSSP gave no secondary structure for 1 models {'FAILED': 1}" in capsys.readouterr().err
    summary = json.loads((root / "reports/step3c_full_parse_summary.json").read_text())
    assert summary["status_counts"] == {"PARSED_OK": 3}
    assert summary["dssp_status_counts"] == {"FAILED": 1, "OK": 2} and summary["dssp_warning_count"] == 1

    final = root / "final"
    result = export_cif_only(
        root / "batch_selection.parquet",
        root / "data/parquet/step3c_model_metadata.parquet",
        backbone_shards_dir(root),
        final,
    )
    assert (result["model_count"], result["excluded_model_count"]) == (3, 0)
    active = pd.read_parquet(final / "afdb_cif_only_model_metadata_full.parquet").set_index("model_id")
    assert active.loc[failing, "cif_dssp_status"] == "FAILED"
    assert active.loc[failing, "cif_dssp_version"] == mkdssp["version"]
    assert active.loc[failing, [f"cif_{name}" for name in FRACTIONS]].isna().all()
    others = active.drop(index=failing)
    assert others.cif_dssp_status.eq("OK").all()
    total = sum(others[f"cif_{name}"] for name in FRACTIONS)
    np.testing.assert_allclose(total, 1.0)
    schema = pq.read_schema(final / "afdb_cif_only_model_metadata_full.parquet")
    assert all(schema.field(f"cif_{name}").type == pa.float64() for name in FRACTIONS)

    compact_training_backbones(
        final / "afdb_cif_only_model_metadata_full.parquet",
        backbone_shards_dir(root),
        final,
        exclusions_path=final / "cif_only_exclusions.parquet",
    )
    shards = sorted((final / "training_backbone_shards").glob("*.parquet"))
    assert all(pq.read_schema(path).field("dssp_ss8").type == pa.string() for path in shards)
    training = pd.concat([pd.read_parquet(path) for path in shards]).set_index("model_id")
    assert training.dssp_ss8[failing] is None
    for model_id in set(REAL) - {failing}:
        assert len(training.dssp_ss8[model_id]) == len(training.label_seq_ids[model_id]) == REAL[model_id]


def test_parse_without_the_dssp_executable_stops_before_writing(tmp_path: Path) -> None:
    root, config = _real_batch(tmp_path, {"executable": str(tmp_path / "no-mkdssp")})
    # A configuration error (exit 2) before anything is written.
    with pytest.raises(ConfigurationError, match="no-mkdssp"):
        _parse(root)
    assert not (root / "state/step3c").exists() and not model_shards_dir(root).exists()

    # dssp.enabled: false parses without DSSP: null DSSP fields, status DISABLED.
    document = yaml.safe_load(config.read_text())
    document["dssp"]["enabled"] = False
    config.write_text(yaml.safe_dump(document, sort_keys=False))
    assert _parse(root) == "3 PARSED_OK"
    metadata = pd.read_parquet(root / "data/parquet/step3c_model_metadata.parquet")
    assert metadata.dssp_status.eq("DISABLED").all() and metadata.dssp_version.isna().all()
    assert metadata[list(FRACTIONS)].isna().all().all()
    backbone = pd.concat([pd.read_parquet(path) for path in backbone_shards_dir(root).glob("*.parquet")])
    assert backbone.dssp_ss8.isna().all()
