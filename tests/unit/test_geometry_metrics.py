"""Correctness tests of the per-residue torsions and per-model structure metrics.

The CIF fixtures in tests/data are unmodified, gzipped AlphaFold DB v6 models, available
under CC-BY-4.0 (see the _pdbx_data_usage category inside each file).
"""

from __future__ import annotations

import math
from pathlib import Path

import gemmi
import numpy as np
import pytest

from afdb.geometry import (
    backbone_metrics,
    ca_pair_summary,
    compactness,
    low_confidence_tails,
    plddt_summary,
)
from afdb.parse import extract_residues, read_document

DATA = Path(__file__).resolve().parents[1] / "data"
CIFS = sorted(DATA.glob("AF-*-model_v6.cif.gz"))
COMPACT_CIF = DATA / "AF-A0A6S6UDU5-F1-model_v6.cif.gz"
# CASP sequence-separation ranges (short 6-11, medium 12-23, long >= 24), CA atoms.
CONTACT_KEYS = (
    "ca_contacts_8A",
    "short_range_ca_contacts_8A",
    "medium_range_ca_contacts_8A",
    "long_range_ca_contacts_8A",
)


def _angle_difference(a, b) -> np.ndarray:
    return (np.asarray(a, dtype=float) - np.asarray(b, dtype=float) + 180.0) % 360.0 - 180.0


def _assert_torsions_equal(observed, expected, tolerance=1e-3) -> None:
    observed = np.asarray(observed, dtype=float)
    expected = np.asarray(expected, dtype=float)
    assert observed.shape == expected.shape
    np.testing.assert_array_equal(np.isnan(observed), np.isnan(expected))
    defined = ~np.isnan(expected)
    assert np.abs(_angle_difference(observed[defined], expected[defined])).max(initial=0) < tolerance


def _parsed_residues(path: Path) -> list[dict]:
    residues, _ = extract_residues(read_document(path).sole_block())
    return residues


# Torsions.
def _gemmi_torsions(path: Path) -> tuple[list[int], list[float], list[float], list[float]]:
    """phi_i, psi_i and omega_i (bond i-1 -> i) per residue, from gemmi's own routines."""
    structure = gemmi.read_structure(str(path))
    seq, phi, psi, omega = [], [], [], []
    for chain in structure[0]:
        residues = [chain[i] for i in range(len(chain))]
        for i, residue in enumerate(residues):
            prev = residues[i - 1] if i else None
            nxt = residues[i + 1] if i + 1 < len(residues) else None
            p, s = gemmi.calculate_phi_psi(prev, residue, nxt)
            seq.append(residue.label_seq)
            phi.append(math.degrees(p))
            psi.append(math.degrees(s))
            omega.append(math.degrees(gemmi.calculate_omega(prev, residue)) if prev else math.nan)
    return seq, phi, psi, omega


def test_fixture_cifs_are_present() -> None:
    assert len(CIFS) >= 3


@pytest.mark.parametrize("path", CIFS, ids=lambda p: p.name.split("-model")[0])
def test_torsions_match_gemmi_on_real_models(path: Path) -> None:
    residues = _parsed_residues(path)
    _, phi, psi, omega, _ = backbone_metrics(residues)
    seq, gphi, gpsi, gomega = _gemmi_torsions(path)
    assert [r["label_seq"] for r in residues] == seq
    _assert_torsions_equal(phi, gphi)
    _assert_torsions_equal(psi, gpsi)
    _assert_torsions_equal(omega, gomega)
    # Chain start: phi and omega undefined, psi defined; chain end: psi undefined.
    assert np.isnan(phi[0]) and np.isnan(omega[0]) and np.isfinite(psi[0])
    assert np.isnan(psi[-1]) and np.isfinite(phi[-1]) and np.isfinite(omega[-1])


def _place(a, b, c, bond: float, angle: float, torsion: float) -> np.ndarray:
    """Atom d with |cd| = bond, angle bcd = angle and dihedral abcd = torsion (degrees)."""
    bc = (c - b) / np.linalg.norm(c - b)
    normal = np.cross(b - a, bc)
    normal /= np.linalg.norm(normal)
    angle, torsion = math.radians(angle), math.radians(torsion)
    local = (
        -bond * math.cos(angle),
        bond * math.sin(angle) * math.cos(torsion),
        bond * math.sin(angle) * math.sin(torsion),
    )
    return c + local[0] * bc + local[1] * np.cross(normal, bc) + local[2] * normal


def _backbone(phi, psi, omega, label_seq=None, chains=None) -> list[dict]:
    """Ideal-geometry N, CA, C backbone with the given per-residue torsions (degrees)."""
    n_atom = np.zeros(3)
    ca = np.array([1.458, 0.0, 0.0])
    c = ca + 1.525 * np.array([-math.cos(math.radians(111.2)), math.sin(math.radians(111.2)), 0.0])
    atoms = [(n_atom, ca, c)]
    for i in range(1, len(phi)):
        n_prev, ca_prev, c_prev = atoms[-1]
        n_atom = _place(n_prev, ca_prev, c_prev, 1.329, 116.2, psi[i - 1])
        ca = _place(ca_prev, c_prev, n_atom, 1.458, 121.7, omega[i])
        c = _place(c_prev, n_atom, ca, 1.525, 111.2, phi[i])
        atoms.append((n_atom, ca, c))
    label_seq = label_seq or list(range(1, len(phi) + 1))
    chains = chains or ["A"] * len(phi)
    return [
        {
            "model": "1",
            "chain": chain,
            "label_seq": seq,
            "N": n.tolist(),
            "CA": a.tolist(),
            "C": cc.tolist(),
            "O": None,
        }
        for (n, a, cc), seq, chain in zip(atoms, label_seq, chains, strict=True)
    ]


def _random_torsions(n: int, seed: int = 7) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    return (rng.uniform(-160, -40, n), rng.uniform(-60, 170, n), rng.choice([180.0, 176.0, -177.0, 4.0], n))


def test_torsions_follow_per_residue_convention_on_ideal_chain() -> None:
    phi, psi, omega = _random_torsions(25)
    out_phi, out_psi, out_omega = backbone_metrics(_backbone(phi, psi, omega))[1:4]
    nan = [math.nan]
    _assert_torsions_equal(out_phi, nan + list(phi[1:]), 1e-6)
    _assert_torsions_equal(out_psi, list(psi[:-1]) + nan, 1e-6)
    _assert_torsions_equal(out_omega, nan + list(omega[1:]), 1e-6)


def test_ideal_alpha_helix_torsions() -> None:
    n = 20
    phi, psi, omega = backbone_metrics(_backbone([-57.0] * n, [-47.0] * n, [180.0] * n))[1:4]
    assert np.nanmean(phi) == pytest.approx(-57.0) and np.nanmean(psi) == pytest.approx(-47.0)
    assert np.nanmean(np.abs(omega)) == pytest.approx(180.0)
    assert np.isfinite(psi[0]) and np.isnan(psi[-1])


def test_torsions_are_nan_across_breaks_and_chain_ends() -> None:
    phi, psi, omega = _random_torsions(12, seed=3)
    # Sequence-index gap between residues 5 and 6 (label_seq 5 -> 9), geometry left intact.
    residues = _backbone(phi, psi, omega, label_seq=[1, 2, 3, 4, 5, 9, 10, 11, 12, 13, 14, 15])
    metrics, out_phi, out_psi, out_omega, segments = backbone_metrics(residues)
    assert metrics["n_intrachain_sequence_index_gaps"] == 1 and segments[5] != segments[4]
    assert metrics["n_intrachain_breaks_union"] == 1 and metrics["fraction_in_largest_segment"] == 7 / 12
    assert np.isnan(out_psi[4]) and np.isnan(out_phi[5]) and np.isnan(out_omega[5])
    assert np.isfinite(out_psi[3]) and np.isfinite(out_psi[5]) and np.isfinite(out_phi[6])
    assert [int(np.isfinite(x).sum()) for x in (out_phi, out_psi, out_omega)] == [12 - 2] * 3
    # Chain boundary between residues 6 and 7.
    chained = _backbone(phi, psi, omega, chains=["A"] * 6 + ["B"] * 6)
    _, out_phi, out_psi, out_omega, _ = backbone_metrics(chained)
    assert np.isnan(out_psi[5]) and np.isnan(out_phi[6]) and np.isnan(out_omega[6])
    # A missing atom only removes the torsions that use it.
    residues = _backbone(phi, psi, omega)
    residues[3]["C"] = None
    _, out_phi, out_psi, out_omega, _ = backbone_metrics(residues)
    assert np.isnan(out_phi[3]) and np.isnan(out_psi[3]) and np.isnan(out_phi[4])
    assert np.isnan(out_omega[4]) and np.isfinite(out_omega[3]) and np.isfinite(out_psi[4])


# Contacts.
def _brute_force_contacts(x, chains, seq, cutoff=8.0, min_sep=3) -> dict[str, int]:
    out = dict.fromkeys(("total", "short_range", "medium_range", "long_range"), 0)
    for i in range(len(x)):
        for j in range(i + 1, len(x)):
            if np.linalg.norm(x[i] - x[j]) > cutoff:
                continue
            s = math.inf if chains[i] != chains[j] else abs(seq[i] - seq[j])
            out["total"] += s >= min_sep
            out["short_range"] += 6 <= s <= 11
            out["medium_range"] += 12 <= s <= 23
            out["long_range"] += s >= 24
    return out


def _random_walk(n: int, seed: int = 11, step: float = 3.8) -> np.ndarray:
    rng = np.random.default_rng(seed)
    steps = rng.normal(size=(n, 3))
    steps *= step / np.linalg.norm(steps, axis=1, keepdims=True)
    return np.cumsum(steps, axis=0)


def test_contacts_exclude_trivial_neighbours_on_extended_chain() -> None:
    n = 40
    x = np.column_stack([np.arange(n) * 3.8, np.zeros(n), np.zeros(n)])
    out = compactness(x, ["A"] * n, list(range(1, n + 1)))
    # Only |i-j| = 1, 2 pairs lie within 8 A on a straight chain; none of them is a contact.
    assert all(out[key] == 0 for key in CONTACT_KEYS)
    assert out["ca_contact_density"] == 0.0


def test_contacts_by_sequence_separation_on_collapsed_chain() -> None:
    n = 30
    x = np.random.default_rng(0).uniform(0, 1, size=(n, 3))  # every pair within 8 A
    out = compactness(x, ["A"] * n, list(range(1, n + 1)))

    def pairs(lo, hi):  # pairs with lo <= |i-j| < hi
        return sum(n - s for s in range(lo, hi))

    expected = {
        "ca_contacts_8A": pairs(3, n),
        "short_range_ca_contacts_8A": pairs(6, 12),
        "medium_range_ca_contacts_8A": pairs(12, 24),
        "long_range_ca_contacts_8A": pairs(24, n),
    }
    assert expected == {
        "ca_contacts_8A": 378,
        "short_range_ca_contacts_8A": 129,
        "medium_range_ca_contacts_8A": 150,
        "long_range_ca_contacts_8A": 21,
    }
    assert {key: out[key] for key in CONTACT_KEYS} == expected
    # The three CASP ranges partition |i-j| >= 6; the total also counts 3 <= |i-j| <= 5.
    assert 129 + 150 + 21 + pairs(3, 6) == 378
    for name in ("short_range", "medium_range", "long_range"):
        assert out[f"{name}_contact_density"] == pytest.approx(expected[f"{name}_ca_contacts_8A"] / n)
    assert out["ca_contact_density"] == pytest.approx(378 / n)
    assert "very_long_range_ca_contacts_8A" not in out


def test_interchain_pairs_count_as_unbounded_separation() -> None:
    n = 30
    x = np.random.default_rng(1).uniform(0, 1, size=(2 * n, 3))
    out = compactness(x, ["A"] * n + ["B"] * n, list(range(1, n + 1)) * 2)
    inter = n * n
    assert out["ca_contacts_8A"] == 2 * 378 + inter
    assert out["short_range_ca_contacts_8A"] == 2 * 129
    assert out["medium_range_ca_contacts_8A"] == 2 * 150
    assert out["long_range_ca_contacts_8A"] == 2 * 21 + inter


def test_contact_separation_uses_label_seq_ids() -> None:
    x = np.zeros((3, 3)) + np.arange(3)[:, None] * 0.1
    out = compactness(x, ["A"] * 3, [1, 2, 10])
    assert out["ca_contacts_8A"] == 2 and out["short_range_ca_contacts_8A"] == 2
    assert out["medium_range_ca_contacts_8A"] == 0 and out["long_range_ca_contacts_8A"] == 0


def test_blocked_pair_summary_matches_brute_force() -> None:
    x = _random_walk(90)
    chains = ["A"] * 60 + ["B"] * 30
    seq = list(range(1, 61)) + list(range(1, 31))
    counts, max_distance = ca_pair_summary(x, chains, seq, block=7)
    assert counts == _brute_force_contacts(x, chains, seq)
    brute_max = max(np.linalg.norm(x[i] - x[j]) for i in range(len(x)) for j in range(i + 1, len(x)))
    assert max_distance == pytest.approx(brute_max, rel=1e-12)
    assert ca_pair_summary(x, chains, seq) == (counts, pytest.approx(max_distance, rel=1e-12))


def test_missing_ca_coordinates_are_ignored() -> None:
    x = _random_walk(30)
    holes = x.copy()
    holes[[0, 7, 21]] = np.nan
    chains, seq = ["A"] * 30, list(range(1, 31))
    keep = [i for i in range(30) if i not in (0, 7, 21)]
    with_holes = compactness(holes, chains, seq)
    reference = compactness(x[keep], [chains[i] for i in keep], [seq[i] for i in keep])
    assert with_holes == pytest.approx(reference)


# Orientation-independent shape.
def _random_rotation(seed: int) -> np.ndarray:
    q, r = np.linalg.qr(np.random.default_rng(seed).normal(size=(3, 3)))
    q = q * np.sign(np.diag(r))
    return q if np.linalg.det(q) > 0 else -q


def test_pca_extents_are_invariant_under_rotation() -> None:
    x = _random_walk(150)
    chains, seq = ["A"] * len(x), list(range(1, len(x) + 1))
    reference = compactness(x, chains, seq)
    for seed in range(5):
        moved = x @ _random_rotation(seed).T + np.array([12.0, -40.0, 7.5])
        out = compactness(moved, chains, seq)
        for key in (
            "ca_pca_extent_1",
            "ca_pca_extent_2",
            "ca_pca_extent_3",
            "ca_max_pairwise_distance",
            "ca_radius_of_gyration",
            "ca_rg_normalized",
        ):
            assert out[key] == pytest.approx(reference[key], rel=1e-9), key
        assert all(out[key] == reference[key] for key in CONTACT_KEYS)
    assert reference["ca_pca_extent_1"] >= reference["ca_pca_extent_2"] >= reference["ca_pca_extent_3"]
    assert not {"bbox_x", "bbox_y", "bbox_z", "bbox_volume", "max_ca_extent"} & set(reference)
    assert not {"ca_pca_box_volume", "mean_distance_to_centroid"} & set(reference)


def test_pca_box_of_a_rotated_cuboid() -> None:
    corners = np.array([[a, b, c] for a in (0, 10) for b in (0, 6) for c in (0, 2)], dtype=float)
    out = compactness(corners @ _random_rotation(42).T, ["A"] * 8, list(range(1, 9)))
    assert [out["ca_pca_extent_1"], out["ca_pca_extent_2"], out["ca_pca_extent_3"]] == pytest.approx(
        [10, 6, 2]
    )
    assert out["ca_max_pairwise_distance"] == pytest.approx(math.sqrt(100 + 36 + 4))


# Length-normalised compactness.
def test_rg_normalized_is_about_one_for_a_compact_real_protein() -> None:
    residues = _parsed_residues(COMPACT_CIF)
    out = compactness(
        [r["CA"] for r in residues], [r["chain"] for r in residues], [r["label_seq"] for r in residues]
    )
    n = len(residues)
    assert out["ca_rg_normalized"] == pytest.approx(out["ca_radius_of_gyration"] / (2.2 * n**0.38))
    assert 0.9 < out["ca_rg_normalized"] < 1.15
    assert "compactness_rg_over_length_cuberoot" not in out
    extended = compactness(
        np.column_stack([np.arange(n) * 3.8, np.zeros(n), np.zeros(n)]), ["A"] * n, list(range(1, n + 1))
    )
    assert extended["ca_rg_normalized"] > 3


# Low-confidence terminal tails and internal spans.
def _tails(summary: dict, threshold: int) -> tuple[int, int, int, int]:
    return (
        summary[f"n_terminal_plddt_lt_{threshold}_tail_length"],
        summary[f"c_terminal_plddt_lt_{threshold}_tail_length"],
        summary[f"internal_plddt_lt_{threshold}_span_count"],
        summary[f"longest_internal_plddt_lt_{threshold}_span"],
    )


def test_terminal_tails_and_internal_spans_at_both_thresholds() -> None:
    values = [30, 40, 60, 95, 95, 45, 55, 65, 95, 95, 60, 30]
    summary = plddt_summary(values, ["A"] * len(values))
    assert _tails(summary, 50) == (2, 1, 1, 1)
    assert _tails(summary, 70) == (3, 2, 1, 3)
    for removed in (
        "internal_plddt_lt_50_count",
        "terminal_plddt_lt_50_count",
        "internal_low_confidence_span_count",
        "terminal_low_confidence_span_count",
    ):
        assert removed not in summary


def test_tails_longer_than_five_residues_are_measured_in_full() -> None:
    values = [20] * 12 + [92] * 30 + [40] * 3 + [92] * 30 + [65] * 15
    summary = plddt_summary(values)
    assert _tails(summary, 50) == (12, 0, 1, 3)
    assert _tails(summary, 70) == (12, 15, 1, 3)


def test_tail_edge_cases() -> None:
    assert low_confidence_tails([]) == (0, 0, [])
    assert low_confidence_tails([False] * 4) == (0, 0, [])
    assert low_confidence_tails([True] * 4) == (4, 4, [])
    assert low_confidence_tails([True, False, True, True, False, True, False, False]) == (1, 0, [2, 1])
    # A non-finite pLDDT is not low: it ends a tail.
    assert _tails(plddt_summary([np.nan, 30, 90, 30]), 50) == (0, 1, 1, 1)


def test_tails_are_per_chain_and_summed() -> None:
    values = [30, 90, 40, 90, 30] + [90, 90, 45, 45, 90]
    summary = plddt_summary(values, ["A"] * 5 + ["B"] * 5)
    assert _tails(summary, 50) == (1, 1, 2, 2)
    assert _tails(summary, 70) == (1, 1, 2, 2)
