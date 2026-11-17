"""afdb batch run --retry-failed on a real batch: the three AFDB v6 models of tests/data (CC-BY-4.0)
served by a mock AlphaFold DB, then parsed (mkdssp on PATH), exported, compacted and completed.
"""

from __future__ import annotations

import gzip
import json
from pathlib import Path

import httpx
import pandas as pd
import pyarrow.parquet as pq
import pytest
import yaml

from afdb import cli
from afdb.batch import finalize_dataset, prepare_batch
from afdb.download import AsyncRateLimiter
from afdb.export import EXCLUSION_SCHEMA
from afdb.universe import UNIVERSE, UNIVERSE_MANIFEST
from test_download_rate_limit import FakeClock
from test_production_universe import build

DATA = Path(__file__).resolve().parents[1] / "data"
# model_id -> length (= model_end, all start at 1).
REAL = {"AF-A0A6S6UDU5-F1": 41, "AF-A0A955ITB9-F1": 49, "AF-K5DDD0-F1": 45}
FLAKY = "AF-K5DDD0-F1"


def _edit(path: Path, change) -> None:
    document = yaml.safe_load(path.read_text())
    change(document)
    path.write_text(yaml.safe_dump(document, sort_keys=False))


def _universe(tmp_path: Path) -> Path:
    """The production universe of the three models, built by afdb select, members and universe
    from one cluster that passes the gate: the directory with the Parquet and its manifest."""
    accessions = [m[3:-3] for m in sorted(REAL)]
    return build(
        tmp_path,
        "universe",
        summary=[("R1", 0, 3, 45, 45.0, 95.0, 90.0, 2)],
        membership=[("R1", accession, 1, 9606) for accession in accessions],
        accessions=[(m[3:-3], 1, REAL[m], m, 6) for m in sorted(REAL)],
    )


def _batch(
    tmp_path: Path, monkeypatch, unavailable: set[str], log: list[str], transient: set[str] = frozenset()
) -> Path:
    """A prepared batch of the three models; the mock answers 404 for the unavailable ones and
    for every API lookup, 503 for the files and API lookups of the transient ones, and logs the
    request paths. The rate limiter runs on virtual time."""
    ids = sorted(REAL)
    prepare_batch(_universe(tmp_path) / UNIVERSE, "b000", 1, 3, tmp_path / "work")
    root = tmp_path / "work/b000"
    _edit(root / "config/step3_download.yaml", lambda d: d["resources"].update(minimum_free_disk_gb=0))
    _edit(root / "config/step3_parse.yaml", lambda d: d["parallel"].update(default_max_workers_laptop=1))
    files = {
        f"/files/{m}-model_v6.cif": gzip.decompress((DATA / f"{m}-model_v6.cif.gz").read_bytes()) for m in ids
    }

    def handler(request: httpx.Request) -> httpx.Response:
        log.append(request.url.path)
        if any(model_id[3:-3] in request.url.path for model_id in transient):
            return httpx.Response(503)
        body = files.get(request.url.path)
        if body is None or any(model_id in request.url.path for model_id in unavailable):
            return httpx.Response(404)
        return httpx.Response(200, content=body, headers={"content-type": "chemical/x-mmcif"})

    transport = httpx.MockTransport(handler)

    class Client(httpx.AsyncClient):
        def __init__(self, **kwargs):
            super().__init__(transport=transport, **kwargs)

    monkeypatch.setattr(httpx, "AsyncClient", Client)
    clock = FakeClock()
    monkeypatch.setattr(AsyncRateLimiter, "clock", staticmethod(clock.monotonic))
    monkeypatch.setattr(AsyncRateLimiter, "sleep", staticmethod(clock.sleep))
    return root


def _manifest(root: Path) -> dict:
    return json.loads((root / "batch_manifest.json").read_text())


def test_retry_failed_recovers_the_download_failure_of_a_complete_batch(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    unavailable, log = {FLAKY}, []
    root = _batch(tmp_path, monkeypatch, unavailable, log)
    argv = ["batch", "run", "--batch-root", str(root)]
    final = root / "final"

    # Default: the permanent failure becomes an exclusion and the batch completes.
    assert cli.main(argv) == 0
    out = capsys.readouterr().out
    # stdout holds the summary alone; the JSON reports of the download and the parse go to stderr.
    assert out.startswith("batch b000: COMPLETE\n") and "{" not in out
    assert "download  PASS  2 downloaded, 1 permanent failures" in out
    assert "1 permanent failures (1 download, 0 parse) are exclusions: afdb batch run --retry-failed" in out
    manifest = _manifest(root)
    assert (manifest["status"], manifest["active_model_count"], manifest["excluded_count"]) == (
        "COMPLETE",
        2,
        1,
    )
    failures = manifest["permanent_failures"]
    assert {key: failures[key] for key in ("download", "parse", "total")} == {
        "download": 1,
        "parse": 0,
        "total": 1,
    }
    # 404 for the file and no model in the API answer: a definitive failure, no acceptance needed.
    assert failures["download_classes"] == {
        "definitive": {"count": 1, "reasons": {"API_EXACT_MODEL_NOT_FOUND": 1}},
        "transient": {"count": 0, "reasons": {}},
    }
    assert failures["transient_accepted"] is False
    assert "download failures: 1 definitive (API_EXACT_MODEL_NOT_FOUND: 1), 0 transient (none)" in out
    exclusions = pq.read_table(final / "cif_only_exclusions.parquet")
    assert exclusions.column("model_id").to_pylist() == [FLAKY]
    assert exclusions.column("exclusion_stage").to_pylist() == ["download"]
    # Its parse error columns are all null, and still strings.
    assert exclusions.schema.remove_metadata().equals(EXCLUSION_SCHEMA)
    tsv = pd.read_csv(final / "cif_only_exclusions.tsv.gz", sep="\t")
    assert list(tsv.columns) == EXCLUSION_SCHEMA.names and tsv.model_id.tolist() == [FLAKY]

    # The model is available again; a COMPLETE batch is still left as it is without the flag.
    unavailable.clear()
    sent = len(log)
    assert cli.main(argv) == 0 and len(log) == sent
    assert capsys.readouterr().out.startswith("batch b000: already COMPLETE\n")

    assert cli.main([*argv, "--retry-failed"]) == 0
    out = capsys.readouterr().out
    assert log[sent:] == [f"/files/{FLAKY}-model_v6.cif"]
    assert "download  PASS  3 downloaded, 0 permanent failures (1 of 1 retried recovered)" in out
    assert "compact   PASS  1 shards, 3 rows (replaced the shards of 2 models)" in out
    assert "permanent failures" not in out.split("compact")[-1]
    manifest = _manifest(root)
    assert (manifest["status"], manifest["active_model_count"], manifest["excluded_count"]) == (
        "COMPLETE",
        3,
        0,
    )
    assert manifest["permanent_failures"]["total"] == 0
    assert manifest["download_summary"] == {"success": 3, "failure": 0}
    # The empty exclusions table keeps its schema; the TSV keeps its header.
    exclusions = pq.read_table(final / "cif_only_exclusions.parquet")
    assert exclusions.num_rows == 0 and exclusions.schema.remove_metadata().equals(EXCLUSION_SCHEMA)
    with gzip.open(final / "cif_only_exclusions.tsv.gz", "rt") as handle:
        assert handle.read() == "\t".join(EXCLUSION_SCHEMA.names) + "\n"
    training = json.loads((final / "training_backbone_manifest.json").read_text())
    assert training["active_model_count"] == 3 and training["active_universe"] == manifest["active_universe"]
    # The download report keeps both runs.
    report = json.loads((root / "reports/step3b_full_download_result.json").read_text())
    assert [run["status"] for run in report["runs"]] == ["FAIL_SYSTEMIC", "COMPLETE"]
    assert [run["retry_failed"] for run in report["runs"]] == [False, True]
    assert [run["metrics"]["attempted"] for run in report["runs"]] == [3, 1]
    assert (report["status"], report["all_runs"]["runs"], report["all_runs"]["attempted"]) == (
        "COMPLETE",
        2,
        4,
    )
    # The hashes recorded by the new complete hold: the batch, a slice of the production universe,
    # can be finalized against its manifest.
    universe_manifest = tmp_path / "universe" / UNIVERSE_MANIFEST
    dataset = finalize_dataset(
        [root / "batch_manifest.json"], universe_manifest, tmp_path / "dataset.json", source_commit="test"
    )
    assert (dataset["active_total"], dataset["excluded_total"]) == (3, 0)
    assert dataset["production_universe_manifest"]["universe"] == manifest["production_universe"]
    assert dataset["production_universe_manifest"]["model_count"] == 3


def test_transient_download_failures_keep_the_batch_from_completing(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    # AlphaFold DB answers 503 for the file and the API lookup of one model: a transient failure.
    transient, log = {FLAKY}, []
    root = _batch(tmp_path, monkeypatch, set(), log, transient)
    argv = ["batch", "run", "--batch-root", str(root)]
    assert cli.main(argv) == 3
    out = capsys.readouterr().out
    assert "batch b000: FAIL (exit 3)\n" in out
    assert "complete  FAIL  PreflightBlocked: 1 transient download failures (API_HTTP_503: 1)" in out
    assert "--retry-failed" in out and "--accept-transient-failures" in out
    manifest = _manifest(root)
    # Not COMPLETE, with the failures recorded by class and reason.
    assert manifest["status"] == "PREPARED"
    failures = manifest["permanent_failures"]
    assert failures["download_classes"]["transient"] == {"count": 1, "reasons": {"API_HTTP_503": 1}}
    assert (failures["download"], failures["transient_accepted"]) == (1, False)

    # afdb batch complete alone refuses the same way: exit 3, not COMPLETE, so finalize refuses it.
    complete = ["batch", "complete", "--batch-root", str(root)]
    assert cli.main(complete) == 3
    err = capsys.readouterr().err
    assert "PreflightBlocked: 1 transient download failures (API_HTTP_503: 1)" in err
    assert "--retry-failed" in err and "--accept-transient-failures" in err
    assert _manifest(root)["status"] == "PREPARED"
    assert _manifest(root)["permanent_failures"]["download_classes"]["transient"]["count"] == 1
    universe_manifest = tmp_path / "universe" / UNIVERSE_MANIFEST
    with pytest.raises(RuntimeError, match="batch is not COMPLETE"):
        finalize_dataset(
            [root / "batch_manifest.json"], universe_manifest, tmp_path / "d.json", source_commit="t"
        )

    # Accepted by afdb batch complete: the batch is COMPLETE and records the acceptance.
    assert cli.main([*complete, "--accept-transient-failures"]) == 0
    manifest = _manifest(root)
    assert manifest["status"] == "COMPLETE"
    assert (manifest["excluded_count"], manifest["permanent_failures"]["transient_accepted"]) == (1, True)
    dataset = finalize_dataset(
        [root / "batch_manifest.json"], universe_manifest, tmp_path / "dataset.json", source_commit="t"
    )
    assert dataset["download_failures"] == {"definitive": 0, "transient_accepted": 1}
    assert dataset["batches_with_accepted_transient_failures"] == ["b000"]

    # A COMPLETE batch whose transient failures were not accepted (completed by an earlier
    # version): afdb batch run --accept-transient-failures runs the complete stage again.
    capsys.readouterr()
    manifest_path = root / "batch_manifest.json"
    failures = {**manifest["permanent_failures"], "transient_accepted": False}
    manifest_path.write_text(json.dumps({**manifest, "permanent_failures": failures}))
    sent = len(log)
    assert cli.main([*argv, "--accept-transient-failures"]) == 0 and len(log) == sent
    out = capsys.readouterr().out
    assert "complete  PASS  COMPLETE (1 transient download failures accepted)" in out
    assert "download failures: 0 definitive (none), 1 transient (accepted) (API_HTTP_503: 1)" in out
    assert _manifest(root)["permanent_failures"]["transient_accepted"] is True

    # AlphaFold DB is back: the retry downloads the model and the batch has no failure left.
    transient.clear()
    assert cli.main([*argv, "--retry-failed"]) == 0
    manifest = _manifest(root)
    assert (manifest["status"], manifest["excluded_count"]) == ("COMPLETE", 0)
    assert manifest["permanent_failures"]["total"] == 0


def test_reexport_updates_an_older_export_and_finalize_selects_by_plddt(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    log: list[str] = []
    root = _batch(tmp_path, monkeypatch, set(), log)
    argv = ["batch", "run", "--batch-root", str(root)]
    final = root / "final"

    # --reexport works on a COMPLETE batch only, and it is not a retry.
    assert cli.main([*argv, "--reexport", "--retry-failed"]) == 2
    assert cli.main([*argv, "--reexport"]) == 3
    assert "works on a COMPLETE batch and this one is PREPARED" in capsys.readouterr().err
    assert cli.main(argv) == 0
    capsys.readouterr()
    first = _manifest(root)
    assert (first["status"], first["active_model_count"], first["excluded_count"]) == ("COMPLETE", 3, 0)
    files = {path: path.read_bytes() for path in sorted(final.rglob("*")) if path.is_file()}
    means = (
        pd.read_parquet(final / "afdb_cif_only_model_metadata_full.parquet")
        .set_index("model_id")
        .cif_plddt_mean.sort_values()
    )
    sent = len(log)
    parse_state = (root / "state/step3c/parse_state.sqlite").read_bytes()

    # A batch of an older version, whose export left out the models under its min_model_plddt:
    # finalize refuses it until --reexport exports it again, without a request or a parse.
    old = {**first, "export_contract_schema": "afdb.cif-only-export.contract.v2", "min_model_plddt": 70.0}
    (root / "batch_manifest.json").write_text(json.dumps(old))
    finalize = ["batch", "finalize", "--batch-manifest", str(root / "batch_manifest.json")]
    finalize += ["--production-universe-manifest", str(tmp_path / "universe" / UNIVERSE_MANIFEST)]
    finalize += ["--output", str(tmp_path / "dataset.json"), "--source-commit", "test"]
    assert cli.main(finalize) == 3 and "--reexport" in capsys.readouterr().err
    assert cli.main([*argv, "--reexport"]) == 0
    out = capsys.readouterr().out
    assert out.startswith("batch b000: COMPLETE\n")
    assert [line.split()[0] for line in out.splitlines()[1:]] == ["reexport", "export", "compact", "complete"]
    assert len(log) == sent
    assert (root / "state/step3c/parse_state.sqlite").read_bytes() == parse_state
    assert {path: path.read_bytes() for path in sorted(final.rglob("*")) if path.is_file()} == files
    assert _manifest(root) == first

    # The pLDDT threshold is finalize's: between the two lowest means, one model leaves the dataset.
    threshold = float((means.iloc[0] + means.iloc[1]) / 2)
    assert cli.main([*finalize, "--min-model-plddt", str(threshold)]) == 0
    dataset = json.loads(capsys.readouterr().out)
    selected = pd.read_parquet(tmp_path / dataset["selected_models"]["path"])
    assert (dataset["active_total"], dataset["selected_total"]) == (3, 2)
    assert sorted(selected.model_id) == sorted(means.index[1:])
    assert (selected.cif_plddt_mean >= threshold).all() and set(selected.batch_id) == {"b000"}
    # Each row points to its model in the training shards.
    for shard, rows in selected.groupby("shard"):
        ids = pq.read_table(tmp_path / shard, columns=["model_id"]).column(0).to_pylist()
        assert [ids[row] for row in rows.shard_row] == rows.model_id.tolist()
