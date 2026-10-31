"""PAE step 4 (afdb.pae): eligibility, download validation and resume, metrics, join, identity refusal.

The network is an httpx.MockTransport (OfflineAfdb); every test runs offline.
"""

from __future__ import annotations

import gzip
import json
import math
import shutil
from collections import Counter
from pathlib import Path

import httpx
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import yaml

from afdb.config import ConfigurationError, IntegrityError, PreflightBlocked, RuntimeFailure, sha256_file
from afdb.pae import PACKAGE_DIR, direct_pae_url, download, pae_path, parse, prepare, source_fingerprint
from afdb.pae.outputs import RESIDUE_ARRAY_FIELDS, generation_id_of
from afdb.steps.step4_pae import prepare as public_prepare
from afdb.universe import read_universe, universe_fingerprint, write_parquet_with_universe

ROOT = Path(__file__).resolve().parents[2]
TEMPLATES = {
    "prepare": "step4_prepare_pae.yaml",
    "download": "step4_download.yaml",
    "parse": "step4_parse.yaml",
}
STEP3 = "data/parquet/step3c_model_metadata.parquet"
ELIGIBILITY = "data/parquet/step4b_pre_pae_eligible_models.parquet"
MANIFEST = "data/manifests/step4b_pae_full_manifest.parquet"
STORAGE = "data/raw/afdb_pae/json_gz"
RESULTS = "data/parquet/step4b_pae_full_download_results.parquet"
METADATA = "data/parquet/step4c_pae_metadata.parquet"
JOINED = "data/parquet/step4c_pae_cif_joined.parquet"
OUTPUTS = (METADATA, JOINED, "data/exports/step4c_pae_metadata.csv", "data/exports/step4c_pae_cif_joined.csv")
FAILURES = "data/exports/step4c_pae_full_parse_failures.csv"
MODEL_SHARDS = "data/parquet/step4c/pae_model_shards_full"
RESIDUE_SHARDS = "data/parquet/step4c/pae_residue_shards_full"


def valid_row(model_id: str = "AF-P12345-F1", length: int = 10, **changes) -> dict:
    row = {
        "model_id": model_id,
        "accession": model_id.split("-")[1],
        "model_version": "4",
        "model_start": 1,
        "model_end": length,
        "file_exists": True,
        "download_state": "DOWNLOADED_VALIDATED",
        "parse_status": "PARSED_OK",
        "structural_scope_class": "SINGLE_POLYMER_CHAIN",
        "n_models": 1,
        "n_polymer_entities": 1,
        "n_polymer_chains": 1,
        "monomer_candidate_strict": True,
        "n_residues_with_CA": length,
        "n_residues_with_NCACO": length,
        "coordinate_sequence_length": length,
        "model_length": length,
        "model_id_pattern_valid": True,
        "canonical_sequence_length": length,
    }
    row.update(changes)
    return row


def write_step3(path: Path, rows: list[dict]) -> None:
    frame = pd.DataFrame(rows)
    frame["plddt"] = [[90.0, 91.0]] * len(frame)  # a nested step-3 column: the PAE join leaves it out
    path.parent.mkdir(parents=True, exist_ok=True)
    write_parquet_with_universe(frame, path, universe_fingerprint(frame.model_id))


def make_project(root: Path, rows: list[dict], **changes: dict) -> dict[str, Path]:
    """A marked workspace with step-3 metadata and the production step-4 configs (fast settings)."""
    root.mkdir(parents=True, exist_ok=True)
    (root / ".afdb-workspace.json").write_text(json.dumps({"schema_version": "afdb.workspace.v1"}))
    write_step3(root / STEP3, rows)
    configs = {}
    for stage, name in TEMPLATES.items():
        document = yaml.safe_load((ROOT / "config/production" / name).read_text())
        document["project_root"] = ".."
        if stage == "download":
            document["rate_limit"]["min_interval_seconds"] = 0
            document["direct_download"].update(max_attempts=2, backoff_base_seconds=0)
            document["resources"]["minimum_free_disk_gb"] = 0
        if stage == "parse":
            document["fixed_workers"] = 2
        document.update(changes.get(stage, {}))
        configs[stage] = root / "config" / name
        configs[stage].parent.mkdir(exist_ok=True)
        configs[stage].write_text(yaml.safe_dump(document, sort_keys=False))
    return configs


def matrix(n: int, seed: int = 0) -> np.ndarray:
    values = np.round(np.random.default_rng(seed).uniform(0.0, 31.0, (n, n)) * 4) / 4
    np.fill_diagonal(values, 0.25)
    return values


def pae_document(values: np.ndarray | list, *, declared: float = 31.75, official: bool = True) -> bytes:
    rows = values.tolist() if isinstance(values, np.ndarray) else values
    document = {"predicted_aligned_error": rows, "max_predicted_aligned_error": declared}
    return json.dumps([document] if official else document).encode()


class OfflineAfdb:
    """AlphaFold DB through httpx.MockTransport: PAE documents by URL, API records by accession."""

    API = "https://alphafold.ebi.ac.uk/api/prediction/"

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.files: dict[str, bytes] = {}
        self.api: dict[str, list] = {}
        self.requests: list[str] = []
        original = httpx.AsyncClient.__init__

        def init(client, *args, **kwargs):
            kwargs["transport"] = httpx.MockTransport(self.handle)
            original(client, *args, **kwargs)

        monkeypatch.setattr(httpx.AsyncClient, "__init__", init)

    def handle(self, request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        self.requests.append(url)
        if url in self.files:
            return httpx.Response(200, content=self.files[url])
        if url.startswith(self.API) and url[len(self.API) :] in self.api:
            return httpx.Response(200, json=self.api[url[len(self.API) :]])
        return httpx.Response(404)

    def serve(self, row: dict, document: bytes) -> None:
        self.files[direct_pae_url(row["model_id"], row["model_version"])] = document


DOWNLOAD_ROWS = [valid_row("AF-PA-F1", 30), valid_row("AF-PB-F1", 4), valid_row("AF-PC-F1", 5)]


def downloaded_project(root: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[dict[str, Path], OfflineAfdb]:
    """AF-PA-F1 (30 residues) and AF-PB-F1 (4) downloaded; AF-PC-F1 a permanent failure (HTTP 404)."""
    configs = make_project(root, DOWNLOAD_ROWS)
    prepare.run(configs["prepare"])
    afdb = OfflineAfdb(monkeypatch)
    for seed, row in enumerate(DOWNLOAD_ROWS[:2]):
        afdb.serve(row, pae_document(matrix(row["model_length"], seed)))
    afdb.api["PC"] = [
        {"modelEntityId": "AF-PC-F1", "latestVersion": 4, "paeDocUrl": direct_pae_url("AF-PC-F1", "4")}
    ]
    download.run(configs["download"], approved=True)
    return configs, afdb


# prepare-pae: eligibility and manifest.
def test_valid_model_is_eligible_with_canonical_url_and_target(tmp_path: Path) -> None:
    configs = make_project(tmp_path, [valid_row()])
    report = prepare.run(configs["prepare"])
    assert report["action"] == "CREATED" and report["step4_eligibility"]["eligible_model_count"] == 1
    eligibility = pd.read_parquet(tmp_path / ELIGIBILITY)
    assert eligibility.pre_pae_eligible.tolist() == [True] and eligibility.expected_length.tolist() == [10]
    row = pd.read_parquet(tmp_path / MANIFEST).iloc[0]
    target = pae_path(tmp_path / STORAGE, "AF-P12345-F1", "4")
    assert (
        row.direct_pae_url == "https://alphafold.ebi.ac.uk/files/AF-P12345-F1-predicted_aligned_error_v4.json"
    )
    assert (row.target_path, row.shard) == (target.relative_to(tmp_path).as_posix(), target.parent.name)
    assert read_universe(tmp_path / MANIFEST) == universe_fingerprint(["AF-P12345-F1"])
    assert read_universe(tmp_path / ELIGIBILITY) == read_universe(tmp_path / STEP3)


@pytest.mark.parametrize(
    ("changes", "reason"),
    [
        (
            {
                "file_exists": False,
                "parse_status": "FILE_MISSING",
                "n_models": None,
                "n_polymer_entities": None,
                "n_polymer_chains": None,
                "monomer_candidate_strict": None,
                "n_residues_with_CA": None,
                "n_residues_with_NCACO": None,
                "coordinate_sequence_length": None,
            },
            "CIF_OR_PARSE_UNAVAILABLE",
        ),
        ({"n_models": 2, "monomer_candidate_strict": False}, "N_MODELS_NOT_ONE"),
        ({"n_polymer_entities": 2, "monomer_candidate_strict": False}, "N_POLYMER_ENTITIES_NOT_ONE"),
        ({"n_polymer_chains": 2, "monomer_candidate_strict": False}, "N_POLYMER_CHAINS_NOT_ONE"),
        ({"n_residues_with_CA": 0}, "NO_CA"),
        ({"n_residues_with_NCACO": 0}, "NO_NCACO"),
        ({"model_length": 1201, "model_end": 1201, "coordinate_sequence_length": 1201}, "LENGTH_GT_MAXIMUM"),
        ({"model_length": 11, "model_end": 11}, "MODEL_COORDINATE_LENGTH_MISMATCH"),
        ({"model_version": "v4"}, "MODEL_ID_OR_VERSION_INVALID"),
    ],
)
def test_first_cause_exclusions(tmp_path: Path, changes: dict, reason: str) -> None:
    configs = make_project(tmp_path, [valid_row(**changes), valid_row("AF-Q99999-F1")])
    report = prepare.run(configs["prepare"])
    excluded = pd.read_parquet(tmp_path / ELIGIBILITY).set_index("model_id").loc["AF-P12345-F1"]
    assert (
        not excluded.pre_pae_eligible
        and excluded.pre_pae_primary_reason == excluded.exclusion_reason == reason
    )
    assert report["step4_eligibility"]["exclusion_counts_by_reason"] == {reason: 1}
    assert pd.read_parquet(tmp_path / MANIFEST).model_id.tolist() == ["AF-Q99999-F1"]
    if reason == "CIF_OR_PARSE_UNAVAILABLE":
        assert excluded.pre_pae_reason_codes == reason


def test_warning_status_is_eligible_and_the_coordinate_length_is_expected(tmp_path: Path) -> None:
    rows = [
        valid_row(parse_status="PARSED_WITH_WARNINGS", canonical_sequence_length=999),
        valid_row("AF-P12000-F1", 1200),
        valid_row("AF-P12001-F1", 1201),
    ]
    configs = make_project(tmp_path, rows)
    prepare.run(configs["prepare"])
    eligibility = pd.read_parquet(tmp_path / ELIGIBILITY).set_index("model_id")
    assert eligibility.eligible.to_dict() == {
        "AF-P12000-F1": True,
        "AF-P12001-F1": False,
        "AF-P12345-F1": True,
    }
    assert eligibility.loc["AF-P12001-F1", "exclusion_reason"] == "LENGTH_GT_MAXIMUM"
    assert pd.read_parquet(tmp_path / MANIFEST).expected_length.tolist() == [1200, 10]


def test_inconsistent_duplicated_or_unfingerprinted_step3_input_is_refused(tmp_path: Path) -> None:
    configs = make_project(tmp_path / "a", [valid_row(n_polymer_chains=2, monomer_candidate_strict=True)])
    with pytest.raises(IntegrityError, match="contradicts"):
        prepare.run(configs["prepare"])
    configs = make_project(tmp_path / "b", [valid_row()])
    table = pq.read_table(tmp_path / "b" / STEP3)
    pq.write_table(pa.concat_tables([table, table]), tmp_path / "b" / STEP3)
    with pytest.raises(IntegrityError, match="duplicate model_id"):
        prepare.run(configs["prepare"])
    pd.DataFrame([valid_row()]).to_parquet(tmp_path / "b" / STEP3)
    with pytest.raises(IntegrityError, match="afdb.universe metadata missing"):
        prepare.run(configs["prepare"])
    assert not (tmp_path / "a" / MANIFEST).exists() and not (tmp_path / "b" / MANIFEST).exists()


def test_rerun_is_a_noop_and_another_identity_needs_overwrite(tmp_path: Path) -> None:
    configs = make_project(tmp_path, [valid_row()])
    assert prepare.run(configs["prepare"])["action"] == "CREATED"
    outputs = {path: sha256_file(tmp_path / path) for path in (ELIGIBILITY, MANIFEST)}
    storage = tmp_path / STORAGE
    storage.mkdir(parents=True)
    (storage / "existing.json.gz").write_bytes(b"x")  # a no-op ignores the stored PAE files
    assert prepare.run(configs["prepare"])["action"] == "NOOP"
    assert {path: sha256_file(tmp_path / path) for path in outputs} == outputs
    write_step3(tmp_path / STEP3, [valid_row(canonical_sequence_length=9)])
    with pytest.raises(IntegrityError, match="another .*step3c_sha256.*--overwrite"):
        prepare.run(configs["prepare"])
    with pytest.raises(IntegrityError, match="not empty"):  # a new manifest needs an empty storage
        prepare.run(configs["prepare"], overwrite=True)
    (storage / "existing.json.gz").unlink()
    assert prepare.run(configs["prepare"], overwrite=True)["action"] == "OVERWRITTEN"


def test_altered_or_incomplete_outputs_are_refused(tmp_path: Path) -> None:
    configs = make_project(tmp_path, [valid_row()])
    prepare.run(configs["prepare"])
    table = pq.read_table(tmp_path / MANIFEST)
    frame = table.to_pandas().assign(target_path="data/raw/afdb_pae/json_gz/xx/tampered.json.gz")
    pq.write_table(
        pa.Table.from_pandas(frame, preserve_index=False).replace_schema_metadata(table.schema.metadata),
        tmp_path / MANIFEST,
    )
    with pytest.raises(IntegrityError, match="changed after prepare-pae wrote it"):
        prepare.run(configs["prepare"])
    with pytest.raises(IntegrityError, match="not the manifest prepare-pae wrote"):
        download.run(configs["download"], approved=True)
    (tmp_path / MANIFEST).unlink()
    with pytest.raises(IntegrityError, match="only one of"):
        prepare.run(configs["prepare"])
    assert prepare.run(configs["prepare"], overwrite=True)["action"] == "OVERWRITTEN"


def test_require_all_refuses_a_subset_without_writing(tmp_path: Path) -> None:
    rows = [valid_row(), valid_row("AF-Q99999-F1", n_polymer_chains=2, monomer_candidate_strict=False)]
    configs = make_project(tmp_path, rows, prepare={"eligibility_policy": "require_all"})
    with pytest.raises(IntegrityError, match="require_all"):
        prepare.run(configs["prepare"])
    assert not (tmp_path / MANIFEST).exists() and not (tmp_path / ELIGIBILITY).exists()
    assert (
        json.loads((tmp_path / "reports/final/step4_prepare_pae_report.json").read_text())["status"]
        == "BLOCKED"
    )


def test_public_prepare_dry_run_writes_nothing_and_keys_are_strict(tmp_path: Path) -> None:
    configs = make_project(tmp_path, [valid_row()])
    before = {path: path.stat().st_mtime_ns for path in tmp_path.rglob("*")}
    assert public_prepare(configs["prepare"], dry_run=True).status == "PASS"
    assert {path: path.stat().st_mtime_ns for path in tmp_path.rglob("*")} == before
    text = configs["prepare"].read_text()
    configs["prepare"].write_text(text + "unknown_key: 1\n")
    with pytest.raises(ConfigurationError, match="unknown keys"):
        public_prepare(configs["prepare"], dry_run=True)
    configs["prepare"].write_text(text + "max_model_length: 900\n")
    with pytest.raises(ConfigurationError, match="duplicate YAML key"):
        prepare.run(configs["prepare"])


# download-pae: streaming validation, storage, resume and identity.
@pytest.mark.parametrize(
    ("content", "expected", "error"),
    [
        (pae_document([[0.25, 1], [2, 0.25]]), 2, None),
        (pae_document([[0.25, 1], [2, 0.25]], official=False), 2, None),
        (pae_document([[0.25, 1, 2], [1, 0.25], [2, 1, 0.25]]), 3, "PAE_RAGGED_MATRIX"),
        (pae_document([[0.25, 1, 2], [1, 0.25, 2]]), 2, "PAE_MATRIX_NOT_SQUARE"),
        (pae_document([[0.25, -1], [2, 0.25]]), 2, "PAE_VALUE_NEGATIVE"),
        (pae_document([[0.25, 31], [2, 0.25]], declared=10), 2, "PAE_VALUE_EXCEEDS_MAX"),
        (pae_document([[0.25, 1], [2, 0.25]]), 3, "PAE_LENGTH_NOT_EXACT"),
        (pae_document([[0.25, 1], [2, 0.25]])[:-12], 2, "INVALID_OR_TRUNCATED_JSON"),
        (json.dumps([{"predicted_aligned_error": [[0.25]]}]).encode(), 1, "MAX_PAE_MISSING"),
        (
            json.dumps(
                [{"predicted_aligned_error": [[0.25]], "max_predicted_aligned_error": 1}] * 2
            ).encode(),
            1,
            "OFFICIAL_LIST_MUST_CONTAIN_ONE_OBJECT",
        ),
        (b"<html><body>busy</body></html>", 2, "HTML_RESPONSE"),
        (b"  ", 2, "EMPTY_RESPONSE"),
    ],
)
def test_pae_documents_are_validated_while_streaming(
    tmp_path: Path, content: bytes, expected: int, error: str | None
) -> None:
    path = tmp_path / "document.json"
    path.write_bytes(content)
    if error is None:
        assert download.validate_pae_stream(path, expected, 0.5)["pae_n_values"] == expected**2
    else:
        with pytest.raises(download.PaeValidationError, match=error):
            download.validate_pae_stream(path, expected, 0.5)


def test_stored_files_are_deterministic_gzip(tmp_path: Path) -> None:
    content = pae_document(matrix(6))
    stored = []
    for name in ("a", "b"):
        part = tmp_path / f"{name}.json.part"
        part.write_bytes(content)
        stored.append(download.store(part, tmp_path / f"{name}.json.gz", 6, 6, 0.5))
        assert not part.exists()
    data = (tmp_path / "a.json.gz").read_bytes()
    assert data == (tmp_path / "b.json.gz").read_bytes() and data[4:8] == b"\0\0\0\0"
    assert gzip.decompress(data) == content and stored[0]["gzip_sha256"] == sha256_file(
        tmp_path / "a.json.gz"
    )
    assert (stored[0]["raw_bytes"], stored[0]["pae_n_res"], stored[0]["max_pae"]) == (len(content), 6, 31.75)


def test_download_validates_stores_and_resumes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    configs, afdb = downloaded_project(tmp_path, monkeypatch)
    urls = {row["model_id"]: direct_pae_url(row["model_id"], "4") for row in DOWNLOAD_ROWS}
    # AF-PC-F1: HTTP 404, then the API record points to the same URL, again 404.
    assert Counter(afdb.requests) == {
        urls["AF-PA-F1"]: 1,
        urls["AF-PB-F1"]: 1,
        urls["AF-PC-F1"]: 2,
        OfflineAfdb.API + "PC": 1,
    }
    summary = json.loads((tmp_path / "reports/final/step4b_pae_full_validation.json").read_text())
    assert (summary["status"], summary["validated"], summary["permanent_failures"]) == (
        "PASS WITH WARNINGS",
        2,
        1,
    )
    results = pd.read_parquet(tmp_path / RESULTS)
    assert results.columns.tolist() == download.COLUMNS
    results = results.set_index("model_id")
    assert results.loc[
        "AF-PA-F1",
        ["state", "resolution_mode", "direct_attempts", "api_attempts", "pae_n_res", "pae_n_values"],
    ].tolist() == ["PAE_DOWNLOADED_VALIDATED", "DIRECT", 1, 0, 30, 900]
    assert results.loc["AF-PC-F1", ["state", "resolution_mode", "error_message"]].tolist() == [
        "PERMANENT_FAILURE",
        "API_FALLBACK",
        "FALLBACK_HTTP_404",
    ]
    stored = Path(results.loc["AF-PA-F1", "local_path"])
    assert stored == pae_path(tmp_path / STORAGE, "AF-PA-F1", "4")
    assert gzip.decompress(stored.read_bytes()) == afdb.files[urls["AF-PA-F1"]]
    assert sha256_file(stored) == results.loc["AF-PA-F1", "gzip_sha256"]
    assert pd.read_csv(tmp_path / "data/exports/step4b_pae_full_download_results.csv").shape == (3, 35)
    with pytest.raises(PreflightBlocked, match="--resume"):
        download.run(configs["download"], approved=True)
    # A resume re-validates the stored files: the damaged one is downloaded again, the failure is kept.
    Path(results.loc["AF-PB-F1", "local_path"]).write_bytes(gzip.compress(b"[]"))
    afdb.requests.clear()
    summary = download.run(configs["download"], approved=True, resume=True)
    assert afdb.requests == [urls["AF-PB-F1"]]
    assert (summary["metrics"]["successes"], summary["metrics"]["skipped_resume"]) == (1, 2)
    # --retry-failed retries the permanent failures.
    afdb.serve(DOWNLOAD_ROWS[2], pae_document(matrix(5)))
    summary = download.run(configs["download"], approved=True, resume=True, retry_failed=True)
    assert (summary["status"], summary["validated"], summary["metrics"]["successes"]) == ("PASS", 3, 1)


def test_download_needs_approval_and_refuses_other_code(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    row = valid_row("AF-PA-F1", 3)
    configs = make_project(tmp_path, [row])
    prepare.run(configs["prepare"])
    with pytest.raises(PreflightBlocked, match="PAE_FULL_DOWNLOAD_APPROVED"):
        download.run(configs["download"])
    OfflineAfdb(monkeypatch).serve(row, pae_document(matrix(3)))
    assert download.run(configs["download"], approved=True)["status"] == "PASS"
    monkeypatch.setattr(download, "source_code_fingerprint", lambda: "f" * 64)
    with pytest.raises(IntegrityError, match="another source_code_sha256"):
        download.run(configs["download"], approved=True, resume=True)


def test_source_fingerprint_follows_the_installed_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    files = download.SOURCE_FILES
    assert all(
        (PACKAGE_DIR / name).is_file()
        for name in (*prepare.SOURCE_FILES, *download.SOURCE_FILES, *parse.SOURCE_FILES)
    )
    expected = source_fingerprint(files)
    monkeypatch.chdir(tmp_path)  # a batch workspace: the files come from the package, not the cwd
    assert source_fingerprint(files) == expected
    copy = tmp_path / "site-packages/afdb"
    shutil.copytree(PACKAGE_DIR, copy, ignore=shutil.ignore_patterns("__pycache__"))
    assert source_fingerprint(files, copy) == expected
    (copy / "download.py").write_text((copy / "download.py").read_text() + "\n# changed\n")
    assert source_fingerprint(files, copy) != expected
    (copy / "config.py").unlink()
    with pytest.raises(RuntimeError, match="config.py"):
        source_fingerprint(files, copy)


# parse-pae: metrics, shards, the join with step 3 and resume.
def test_parse_metrics_match_a_direct_computation(tmp_path: Path) -> None:
    values = matrix(30, seed=3)
    path = tmp_path / "document.json.gz"
    path.write_bytes(gzip.compress(pae_document(values)))
    model, residue = parse.parse_metrics(path, "AF-PA-F1", "4")
    flat = values.ravel()
    i, j = np.indices(values.shape)
    distance = abs(i - j)
    assert (model["pae_n_res"], model["pae_n_values"], model["pae_top_level_format"]) == (
        30,
        900,
        "OFFICIAL_LIST",
    )
    assert (model["pae_min"], model["pae_max_observed"]) == (flat.min(), flat.max())
    assert model["pae_mean"] == pytest.approx(flat.mean()) and model["pae_std"] == pytest.approx(flat.std())
    assert model["pae_diagonal_mean"] == pytest.approx(np.diag(values).mean())
    assert model["pae_offdiag_count"] == 870
    assert model["pae_upper_lower_mean_difference"] == pytest.approx(
        values[j > i].mean() - values[i > j].mean()
    )
    for z in (2, 5, 10, 15, 20, 25, 30):
        assert model[f"fraction_pae_le_{z}"] == pytest.approx((flat <= z).mean())
    for name, low, high in parse.SEPARATION:
        band = values[(distance >= low) & (distance <= high)]
        assert model[f"pae_{name}_count"] == band.size
        if band.size:
            assert model[f"pae_{name}_mean"] == pytest.approx(band.mean())
            assert model[f"pae_{name}_fraction_le_10"] == pytest.approx((band <= 10).mean())
        else:
            assert model[f"pae_{name}_mean"] is None and model[f"pae_{name}_fraction_le_10"] is None
    long_range = values[distance >= 24]
    assert model["pae_long_range_count"] == long_range.size
    assert model["pae_long_range_fraction_le_15"] == pytest.approx((long_range <= 15).mean())
    ordered = np.sort(flat)  # quantile: midpoint of the 0.1 A bin of the value at rank q x (n - 1)
    for q, key in ((0.05, "pae_q05"), (0.5, "pae_median"), (0.99, "pae_q99")):
        assert model[key] == pytest.approx(
            math.floor(ordered[int(q * (len(ordered) - 1))] * 10 + 1e-9) / 10 + 0.05
        )
    assert residue["row_mean_pae"] == pytest.approx(values.mean(axis=1))
    assert residue["column_min_pae"] == pytest.approx(values.min(axis=0))
    assert residue["row_fraction_le_5"] == pytest.approx((values <= 5).mean(axis=1))
    assert residue["column_fraction_le_15"] == pytest.approx((values <= 15).mean(axis=0))
    path.write_bytes(gzip.compress(pae_document(values, official=False)))
    variant, _ = parse.parse_metrics(path, "AF-PA-F1", "4")
    assert variant["pae_top_level_format"] == "TOP_LEVEL_OBJECT" and variant["pae_mean"] == model["pae_mean"]
    path.write_bytes(gzip.compress(pae_document([[0.25, 1, 2], [1, 0.25, 2]])))
    with pytest.raises(ValueError, match="PAE_MATRIX_NOT_SQUARE"):
        parse.parse_metrics(path, "AF-PA-F1", "4")


def test_parse_joins_step3_and_resumes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    configs, _ = downloaded_project(tmp_path, monkeypatch)
    with pytest.raises(PreflightBlocked, match="PAE_FULL_PARSE_APPROVED"):
        parse.run(configs["parse"])
    report = parse.run(configs["parse"], approved=True)
    assert [report[key] for key in ("status", "output_written", "input_unavailable", "parse_failed")] == [
        "PASS WITH WARNINGS",
        2,
        1,
        0,
    ]
    metadata = pd.read_parquet(tmp_path / METADATA).set_index("model_id")
    assert metadata.loc["AF-PC-F1", ["pae_parse_state", "pae_parse_reason_code"]].tolist() == [
        "INPUT_UNAVAILABLE",
        "PERMANENT_FAILURE",
    ]
    assert pd.isna(metadata.loc["AF-PC-F1", "pae_mean"]) and metadata.loc["AF-PA-F1", "pae_n_res"] == 30
    assert metadata.loc["AF-PA-F1", "step4c_pipeline_version"] == parse.PIPELINE_VERSION
    # Nothing that changes between two runs: no parse times, generation ids derived from the
    # parser version and the models, the PAE file path relative to the batch root.
    assert not [name for name in metadata.columns if "elapsed" in name]
    written = metadata[metadata.pae_parse_state == "OUTPUT_WRITTEN"]
    for generation, group in written.groupby("step4c_generation_id"):
        assert generation == generation_id_of(list(group.index), {parse.PIPELINE_VERSION})
    assert written.step4b_local_path.str.startswith(STORAGE + "/").all()
    joined = pd.read_parquet(tmp_path / JOINED).set_index("model_id")
    assert not [name for name in joined.columns if "elapsed" in name]
    assert not {"parsed_at_utc", "discovered_path", "expected_raw_path", "expected_gzip_path"} & set(joined)
    # Every scalar step-3 column (a name the metadata has gets step3c_), no nested one.
    assert {"parse_status", "coordinate_sequence_length", "step3c_model_version"} <= set(joined.columns)
    assert "plddt" not in joined.columns
    assert joined.pae_reconciliation_status.to_dict() == {
        "AF-PA-F1": "EXACT_COORDINATE_LENGTH",
        "AF-PB-F1": "EXACT_COORDINATE_LENGTH",
        "AF-PC-F1": "NOT_EVALUABLE",
    }
    assert joined.pae_analytical_success.to_dict() == {"AF-PA-F1": True, "AF-PB-F1": True, "AF-PC-F1": False}
    csv = pd.read_csv(tmp_path / "data/exports/step4c_pae_cif_joined.csv")
    assert csv.columns.tolist() == pq.read_schema(tmp_path / JOINED).names and len(csv) == 3
    assert read_universe(tmp_path / JOINED) == universe_fingerprint(
        [row["model_id"] for row in DOWNLOAD_ROWS]
    )
    residue = pq.read_table(next((tmp_path / RESIDUE_SHARDS).glob("batch-*.parquet"))).to_pylist()
    assert all(len(row[name]) == row["pae_n_res"] for row in residue for name in RESIDUE_ARRAY_FIELDS)
    # A resume parses nothing again, rebuilds the same outputs and removes uncommitted shards.
    before = {path: pq.read_table(tmp_path / path) for path in (METADATA, JOINED)}
    stray = tmp_path / MODEL_SHARDS / "batch-00009-generation-stray-model.parquet"
    stray.write_bytes(b"uncommitted")
    with pytest.raises(PreflightBlocked, match="--resume"):
        parse.run(configs["parse"], approved=True)
    assert parse.run(configs["parse"], approved=True, resume=True)["parsed_this_run"] == 0
    assert all(pq.read_table(tmp_path / path).equals(table) for path, table in before.items())
    assert not stray.exists()
    shard = next((tmp_path / MODEL_SHARDS).glob("batch-*.parquet"))
    shard.write_bytes(shard.read_bytes() + b"\0")
    with pytest.raises(IntegrityError, match="committed PAE shard"):
        parse.run(configs["parse"], approved=True, resume=True)
    monkeypatch.setattr(parse, "source_code_fingerprint", lambda: "f" * 64)
    with pytest.raises(IntegrityError, match="another source_code_sha256"):
        parse.run(configs["parse"], approved=True, resume=True)


def test_parse_failures_are_reported_and_retried(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    configs, _ = downloaded_project(tmp_path, monkeypatch)
    stored = pae_path(tmp_path / STORAGE, "AF-PB-F1", "4")
    original = stored.read_bytes()
    stored.write_bytes(original[:-4] + b"\0\0\0\0")
    with pytest.raises(RuntimeFailure, match="1 PAE files failed to parse"):
        parse.run(configs["parse"], approved=True)
    failures = pd.read_csv(tmp_path / FAILURES)
    assert failures[["model_id", "reason_code", "exception"]].values.tolist() == [
        ["AF-PB-F1", "ValueError", "PAE_GZIP_SHA256_MISMATCH"]
    ]
    assert not any((tmp_path / path).exists() for path in OUTPUTS)
    stored.write_bytes(original)
    report = parse.run(configs["parse"], approved=True, resume=True, retry_failed=True)
    assert (report["output_written"], report["parse_failed"]) == (2, 0)
    assert not (tmp_path / FAILURES).exists() and all((tmp_path / path).is_file() for path in OUTPUTS)


def test_generation_ids_depend_on_the_models_and_the_parser_only() -> None:
    first = generation_id_of(["AF-B-F1", "AF-A-F1"], {"v1"})
    assert first == generation_id_of(["AF-A-F1", "AF-B-F1"], {"v1"}) and len(first) == 32
    assert first != generation_id_of(["AF-A-F1"], {"v1"})
    assert first != generation_id_of(["AF-A-F1", "AF-B-F1"], {"v2"})
    with pytest.raises(IntegrityError, match="several parser versions"):
        generation_id_of(["AF-A-F1"], {"v1", "v2"})
