"""afdb split: cluster-level assignment, the sequence-enforced audit, the structural similarity
measurement and the novel-fold tiers.

The unit tests replace MMseqs2 and Foldseek by fake searches that feed raw rows through the real
hit rules; the integration test at the end runs both tools on the AFDB v6 fixtures of tests/data
(CC-BY-4.0) and is skipped without them (set AFDB_MMSEQS and AFDB_FOLDSEEK, or put mmseqs and
foldseek on PATH).
"""

from __future__ import annotations

import gzip
import json
import os
import re
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pytest

from afdb import cli, split
from afdb.batch import BATCH_MANIFEST_SCHEMA, DATASET_SCHEMA_VERSION
from afdb.config import ConfigurationError, sha256_file, write_json
from afdb.download import raw_path
from afdb.universe import UNIVERSE_KEY, universe_fingerprint, write_parquet_with_universe

DATA = Path(__file__).resolve().parents[1] / "data"
MMSEQS = os.environ.get("AFDB_MMSEQS") or shutil.which("mmseqs")
FOLDSEEK = os.environ.get("AFDB_FOLDSEEK") or shutil.which("foldseek")


def _clusters(n: int, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    return pd.DataFrame(
        {
            "rep_id": [f"R{i:06d}" for i in range(n)],
            "cluster_size": rng.integers(1, 3_000, n),
            "rep_length": rng.integers(40, 1_300, n),
            "is_dark": rng.integers(0, 2, n),
        }
    )


def _universe(path: Path, clusters: dict[str, list[str]], length: int = 150) -> Path:
    rows = [
        {
            "model_id": model_id,
            "rep_id": rep_id,
            "cluster_universe_size": len(models),
            "rep_length": length,
            "model_length": length,
            "is_dark": 0,
        }
        for rep_id, models in clusters.items()
        for model_id in models
    ]
    frame = pd.DataFrame(rows)
    write_parquet_with_universe(frame, path, universe_fingerprint(frame.model_id))
    return path


def _batch(
    root: Path, batch_id: str, models: list[tuple[str, str, str]], cifs: dict[str, Path] | None = None
) -> Path:
    """A COMPLETE batch with what afdb split reads; models are (model_id, rep_id, sequence)."""
    shards = root / "final/training_backbone_shards"
    shards.mkdir(parents=True)
    ids = [model[0] for model in models]
    metadata = root / "final/afdb_cif_only_model_metadata_full.parquet"
    pd.DataFrame(
        {"model_id": ids, "model_version": "6", "rep_id": [model[1] for model in models]}
    ).to_parquet(metadata)
    pd.DataFrame({"model_id": ids, "residue_letters_1": [model[2] for model in models]}).to_parquet(
        shards / "backbone-00000.parquet"
    )
    training = root / "final/training_backbone_manifest.json"
    write_json(
        training,
        {
            "shards": [
                {
                    "path": "training_backbone_shards/backbone-00000.parquet",
                    "sha256": sha256_file(shards / "backbone-00000.parquet"),
                }
            ]
        },
    )
    for model_id in ids:
        if cifs and model_id in cifs:
            path = raw_path(root / "data/raw/afdb_cif/cif_raw", model_id, "6")
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(gzip.decompress(cifs[model_id].read_bytes()))
        else:
            path = raw_path(root / "data/raw/afdb_cif/cif_raw", model_id, "6")
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(f"data_{model_id}\n")
    write_json(
        root / "batch_manifest.json",
        {
            "schema_version": BATCH_MANIFEST_SCHEMA,
            "batch_id": batch_id,
            "status": "COMPLETE",
            "active_universe": universe_fingerprint(ids),
            "metadata_parquet_path": "final/afdb_cif_only_model_metadata_full.parquet",
            "training_backbone_manifest_path": "final/training_backbone_manifest.json",
            "hashes": {
                "metadata_parquet": sha256_file(metadata),
                "training_backbone_manifest": sha256_file(training),
            },
        },
    )
    return root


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


RAW = {"sequence": ["identity", "qcov", "tcov"], "structure": ["qtmscore", "ttmscore"]}


def _fake_search(
    kind: str,
    rows: dict[tuple[str, str], tuple[float, ...]],
    exhaustive_only: dict[tuple[str, str], tuple[float, ...]] | None = None,
    calls: list | None = None,
):
    """A fake sequence_search / structure_search: the raw tool rows of the (query, target) pairs
    among its queries and targets, through the real rules (sequence_hits, structure_hits, and
    exhaustive_hits for the exhaustive structure search of the fold_novel check, which also finds
    the exhaustive_only pairs the prefilter of the rounds misses); calls records (exhaustive,
    queries, targets)."""

    def search(tool, queries, targets, work, *, threads, exhaustive=False, **thresholds):
        if calls is not None:
            calls.append((exhaustive, sorted(queries.model_id), sorted(targets.model_id)))
        found = {**rows, **(exhaustive_only or {})} if exhaustive else rows
        raw = pd.DataFrame(
            [
                {"query": query, "target": target, **dict(zip(RAW[kind], values, strict=True))}
                for (query, target), values in found.items()
                if query in set(queries.model_id) and target in set(targets.model_id)
            ],
            columns=["query", "target", *RAW[kind]],
        ).astype(dict.fromkeys(RAW[kind], float))
        if exhaustive:
            return split.exhaustive_hits([raw], queries, targets, **thresholds)
        return (split.sequence_hits if kind == "sequence" else split.structure_hits)(raw, **thresholds)

    return search


def _searches(sequence: dict, structure: dict) -> dict:
    """Round searches for resolve_leaks with the default thresholds."""
    fake_sequence, fake_structure = _fake_search("sequence", sequence), _fake_search("structure", structure)
    return {
        "sequence": lambda q, t, n: fake_sequence(
            None, q, t, None, threads=1, seq_id=split.DEFAULT_SEQ_ID, seq_cov=split.DEFAULT_SEQ_COV
        ),
        "structure": lambda q, t, n: fake_structure(None, q, t, None, threads=1, tm=split.DEFAULT_TM),
    }


def _executable(path: Path, body: str) -> Path:
    path.write_text(f"#!/bin/sh\n{body}\n")
    path.chmod(0o755)
    return path


def test_bins_and_fractions() -> None:
    sizes = pd.Series([1, 2, 4, 5, 10, 11, 50, 51, 200, 201, 1000, 1001, 92_941])
    assert list(split._bins(sizes, split.SIZE_BINS)) == [
        "1",
        "2-4",
        "2-4",
        "5-10",
        "5-10",
        "11-50",
        "11-50",
        "51-200",
        "51-200",
        "201-1000",
        "201-1000",
        "1001+",
        "1001+",
    ]
    assert list(split._bins(pd.Series([40, 99, 100, 799, 800, 2_000]), split.REP_LENGTH_BINS)) == [
        "0-99",
        "0-99",
        "100-199",
        "400-799",
        "800+",
        "800+",
    ]
    assert split.check_fractions([0.9, 0.05, 0.05]) == (0.9, 0.05, 0.05)
    for bad in ([0.9, 0.05], [0.9, 0.1, 0.1], [0.0, 0.5, 0.5], [1.1, -0.05, -0.05]):
        with pytest.raises(ConfigurationError):
            split.check_fractions(bad)


def test_assignment_is_deterministic_and_independent_of_row_order() -> None:
    clusters = _clusters(5_000)
    first = split.assign_clusters(clusters, split.DEFAULT_FRACTIONS, 11)
    shuffled = split.assign_clusters(clusters.sample(frac=1, random_state=3), split.DEFAULT_FRACTIONS, 11)
    pd.testing.assert_frame_equal(first, shuffled)
    assert first.rep_id.tolist() == sorted(clusters.rep_id)
    other_seed = split.assign_clusters(clusters, split.DEFAULT_FRACTIONS, 12)
    assert (first.split != other_seed.split).sum() > 100


def test_every_stratum_keeps_the_fractions() -> None:
    result = split.assign_clusters(_clusters(40_000), (0.8, 0.1, 0.1), 7)
    for _, stratum in result.groupby(["size_bin", "rep_length_bin", "is_dark"]):
        counts = stratum.split.value_counts()
        for name in ("val", "test"):
            assert abs(counts.get(name, 0) - 0.1 * len(stratum)) <= 1
    fractions = result.split.value_counts(normalize=True)
    assert abs(fractions["val"] - 0.1) < 0.005 and abs(fractions["test"] - 0.1) < 0.005


def test_hit_rules_keep_every_hit_and_flag_the_leaks() -> None:
    raw = pd.DataFrame(
        {
            "query": ["q1", "q1", "q2", "q3"],
            "target": ["t1", "t1", "t1", "t2"],
            "identity": [0.50, 0.90, 0.30, 0.95],
            "qcov": [0.9, 0.2, 0.5, 0.1],
            "tcov": [0.1, 0.3, 0.1, 0.49],
        }
    )
    hits = split.sequence_hits(raw, seq_id=0.3, seq_cov=0.5)
    # One row per pair; a leaking alignment wins over a higher identity that does not leak.
    assert hits[["query", "target", "score", "leak"]].values.tolist() == [
        ["q1", "t1", 0.5, True],
        ["q2", "t1", 0.3, True],
        ["q3", "t2", 0.95, False],
    ]
    raw = pd.DataFrame(
        {
            "query": ["q1", "q1", "q2"],
            "target": ["t1", "t1", "t1"],
            "qtmscore": [0.31, 0.45, 0.50],
            "ttmscore": [0.62, 0.20, 0.10],
        }
    )
    hits = split.structure_hits(raw, tm=0.5)
    assert hits[["query", "target", "score", "leak"]].values.tolist() == [
        ["q1", "t1", 0.62, True],
        ["q2", "t1", 0.50, True],
    ]
    assert not split.structure_hits(raw, tm=0.63).leak.any()


def test_leak_resolution_enforces_sequence_and_optionally_structure() -> None:
    models = pd.DataFrame(
        {"model_id": ["t1", "t2", "v1", "v2", "x1", "w1"], "rep_id": ["T", "T", "V1", "V2", "X", "W"]}
    )
    # Pairs over threshold: v1-t2 (sequence), v2-v1 and x1-v2 (structure); below: x1-t1, w1-t1.
    searches = _searches(
        {("v1", "t2"): (0.9, 0.9, 0.9), ("x1", "t1"): (0.28, 0.9, 0.8)},
        {("v2", "v1"): (0.6, 0.6), ("x1", "v2"): (0.7, 0.7), ("w1", "t1"): (0.31, 0.45)},
    )
    initial = {"T": "train", "V1": "val", "V2": "val", "X": "test", "W": "val"}

    # enforce: the old behaviour, every pair over threshold moves its cluster.
    splits = dict(initial)
    result = split.resolve_leaks(models, splits, searches, max_rounds=10, enforce=("sequence", "structure"))
    # Round 1 moves V1 (sequence), round 2 V2 (against V1), round 3 X (against V2); round 4 is clean.
    assert result["converged"] and len(result["rounds"]) == 4
    assert result["moved"][["rep_id", "from_split", "round", "kinds"]].values.tolist() == [
        ["V1", "val", 1, "sequence"],
        ["V2", "val", 2, "structure"],
        ["X", "test", 3, "structure"],
    ]
    assert splits == {**initial, "V1": "train", "V2": "train", "X": "train"}
    assert [r["leak_pairs"] for r in result["rounds"]] == [
        {"sequence": 1, "structure": 0},
        {"sequence": 0, "structure": 1},
        {"sequence": 0, "structure": 1},
        {"sequence": 0, "structure": 0},
    ]
    assert result["rounds"][0]["hits"] == {"sequence": 2, "structure": 1}
    assert result["pairs"][
        ["round", "kind", "query", "target", "query_rep_id", "target_rep_id"]
    ].values.tolist() == [
        [1, "sequence", "v1", "t2", "V1", "T"],
        [2, "structure", "v2", "v1", "V2", "V1"],
        [3, "structure", "x1", "v2", "X", "V2"],
    ]
    assert result["pairs"].enforced.all()

    splits = dict(initial)
    result = split.resolve_leaks(models, splits, searches, max_rounds=2, enforce=("sequence", "structure"))
    assert not result["converged"] and splits["X"] == "test" and len(result["moved"]) == 2

    # report: only V1 moves; round 2 finds v2 structurally similar to v1, reports it and stops.
    splits = dict(initial)
    result = split.resolve_leaks(models, splits, searches, max_rounds=10, enforce=("sequence",))
    assert result["converged"] and len(result["rounds"]) == 2
    assert result["moved"][["rep_id", "from_split", "round", "kinds"]].values.tolist() == [
        ["V1", "val", 1, "sequence"]
    ]
    assert splits == {**initial, "V1": "train"}
    assert result["pairs"][["round", "kind", "enforced", "query", "target"]].values.tolist() == [
        [1, "sequence", True, "v1", "t2"],
        [2, "structure", False, "v2", "v1"],
    ]
    assert len(result["hits"]) == 4 and not result["hits"].enforced[result["hits"].kind == "structure"].any()

    # The best hits to the final train of what stays in val/test, over both rounds.
    similarity = split.similarity_to_train(models, splits, result["hits"], tm=0.5, structure=True)
    assert similarity.index.tolist() == ["v2", "x1", "w1"]
    assert similarity.columns.tolist() == split.SIMILARITY_COLUMNS
    table = similarity.astype(object).where(similarity.notna(), None)
    assert table.loc["v2"].tolist() == [None, None, None, None, 0.6, 0.6, 0.6, "v1", "prefilter", True]
    assert table.loc["x1"].tolist() == [0.28, 0.9, 0.8, "t1", None, None, None, None, None, False]
    assert table.loc["w1"].tolist() == [None, None, None, None, 0.45, 0.31, 0.45, "t1", "prefilter", False]
    assert split.similarity_to_train(
        models, splits, result["hits"], tm=0.6, structure=True
    ).struct_hit_to_train["v2"]
    assert (
        split.similarity_to_train(models, splits, result["hits"], tm=0.5, structure=False)
        .struct_hit_to_train.isna()
        .all()
    )

    # The fold_novel check: X and W have no structural hit >= 0.5 after the rounds. Aligned with
    # every train model without prefilter, x1 reaches 0.55 with t2, a pair the prefilter missed.
    calls = []
    exhaustive = _fake_search(
        "structure", {("w1", "t1"): (0.31, 0.45)}, exhaustive_only={("x1", "t2"): (0.55, 0.52)}, calls=calls
    )
    check = split.check_fold_novel(
        models,
        splits,
        result,
        lambda q, t, f: exhaustive(None, q, t, None, threads=1, tm=0.5, exhaustive=True, fold_tm=f),
        fold_tm=0.5,
    )
    assert calls == [(True, ["w1", "x1"], ["t1", "t2", "v1"])]
    assert {**check, "seconds": 0} == {
        "candidate_clusters": 2,
        "candidate_models": 2,
        "target_models": 3,
        "clusters": {"W", "X"},
        "ran": True,
        "hits": 2,
        "hits_at_fold_tm": 1,
        "clusters_with_hit_at_fold_tm": 1,
        "seconds": 0,
    }
    # Its structural hit is reported after the rounds, never enforced.
    assert result["pairs"][["round", "kind", "search", "enforced", "query", "target"]].values.tolist() == [
        [1, "sequence", "prefilter", True, "v1", "t2"],
        [2, "structure", "prefilter", False, "v2", "v1"],
        [3, "structure", "exhaustive", False, "x1", "t2"],
    ]
    similarity = split.similarity_to_train(models, splits, result["hits"], tm=0.5, structure=True)
    table = similarity.astype(object).where(similarity.notna(), None)
    assert table.loc["x1"].tolist() == [0.28, 0.9, 0.8, "t1", 0.55, 0.55, 0.52, "t2", "exhaustive", True]
    # w1-t1 again: on an equal score the round's alignment is kept.
    assert table.loc["w1"].tolist()[4:] == [0.45, 0.31, 0.45, "t1", "prefilter", False]


def _whole_file(found: pd.DataFrame, fold_tm: float) -> dict:
    """What the fold_novel check took from its search before exhaustive_hits: structure_hits of
    the whole hits file, and the counts over all of its pairs."""
    reached = found.score >= fold_tm
    return {
        "hits": found,
        "pairs": len(found),
        "pairs_at_fold_tm": int(reached.sum()),
        "queries_at_fold_tm": pd.Index(found["query"][reached].unique()),
    }


def _fold_novel_audit() -> tuple[pd.DataFrame, dict[str, str], dict]:
    """Six val/test clusters of two models (h00-h11) and three train clusters (t0-t7) after the
    rounds, which found h00-t0 (0.45) and h10-t1 (0.80)."""
    held, train = [f"h{i:02d}" for i in range(12)], [f"t{i}" for i in range(8)]
    models = pd.DataFrame(
        {
            "model_id": held + train,
            "rep_id": [f"H{i // 2}" for i in range(12)] + [f"T{i // 3}" for i in range(8)],
        }
    )
    splits = {f"H{i}": ("val", "test")[i % 2] for i in range(6)} | {f"T{i}": "train" for i in range(3)}
    searches = _searches({}, {("h00", "t0"): (0.45, 0.40), ("h10", "t1"): (0.80, 0.20)})
    return models, splits, split.resolve_leaks(models, splits, searches, max_rounds=10, enforce=("sequence",))


def _exhaustive_raw(seed: int) -> pd.DataFrame:
    """Raw Foldseek rows of the val/test models of _fold_novel_audit against its train models, in
    a random order: 0 to 3 rows per pair (the chains of multi-chain models), scores from a few
    values (ties, scores at the thresholds) or null; h03 has no row and h05 only null scores."""
    rng = np.random.default_rng(seed)
    values, weights = [0.3, 0.45, 0.5, 0.55, 0.6, 0.7, np.nan], [4, 3, 3, 3, 3, 3, 1]
    rows = [
        (query, target, *rng.choice(values, 2, p=np.divide(weights, sum(weights))))
        for query in [f"h{i:02d}" for i in range(12) if i != 3]
        for target in [f"t{i}" for i in range(8)]
        for _ in range(rng.integers(0, 4))
    ]
    raw = pd.DataFrame(rows, columns=["query", "target", "qtmscore", "ttmscore"])
    raw.loc[raw["query"] == "h05", ["qtmscore", "ttmscore"]] = np.nan
    return raw.iloc[rng.permutation(len(raw))].reset_index(drop=True)


def test_exhaustive_hits_in_chunks_give_the_outputs_of_the_whole_file() -> None:
    """exhaustive_hits keeps, chunk by chunk, only the rows of the fold_novel check that reach
    the outputs; the check, its leakage pairs and the similarity to train are those of the whole
    file, for any chunk size and with tm below, at or above fold_tm."""
    for seed in range(12):
        raw = _exhaustive_raw(seed)
        for tm, fold_tm in [(0.5, 0.5), (0.55, 0.5), (0.45, 0.6), (0.7, 0.45)]:
            outcomes = []
            for rows in (None, 1, 7, len(raw)):

                def search(q, t, f, rows=rows, raw=raw, tm=tm):
                    found = raw[raw["query"].isin(q.model_id) & raw.target.isin(t.model_id)]
                    if rows is None:
                        return _whole_file(split.structure_hits(found, tm=tm), f)
                    chunks = (found[i : i + rows] for i in range(0, len(found), rows))
                    return split.exhaustive_hits(chunks, q, t, tm=tm, fold_tm=f)

                models, splits, result = _fold_novel_audit()
                check = split.check_fold_novel(models, splits, result, search, fold_tm)
                assert check["ran"]
                similarity = split.similarity_to_train(models, splits, result["hits"], tm=tm, structure=True)
                outcomes.append(({**check, "seconds": 0}, result["pairs"], similarity))
            for check, pairs, similarity in outcomes[1:]:
                assert check == outcomes[0][0]
                pd.testing.assert_frame_equal(pairs, outcomes[0][1])
                pd.testing.assert_frame_equal(similarity, outcomes[0][2])
            # The rows kept are those structure_hits keeps of the whole file for the same pairs.
            queries = pd.DataFrame({"model_id": [f"h{i:02d}" for i in range(12)]})
            targets = pd.DataFrame({"model_id": [f"t{i}" for i in range(8)]})
            kept = split.exhaustive_hits(
                (raw[i : i + 5] for i in range(0, len(raw), 5)), queries, targets, tm=tm, fold_tm=fold_tm
            )
            whole = split.structure_hits(raw, tm=tm)
            pd.testing.assert_frame_equal(
                kept["hits"], kept["hits"][["query", "target"]].merge(whole, how="left")
            )
            pd.testing.assert_frame_equal(
                kept["hits"][kept["hits"].leak].reset_index(drop=True),
                whole[whole.leak].reset_index(drop=True),
            )
            assert (kept["pairs"], kept["pairs_at_fold_tm"]) == (
                len(whole),
                int((whole.score >= fold_tm).sum()),
            )
            assert set(kept["queries_at_fold_tm"]) == set(whole["query"][whole.score >= fold_tm])
    # h05 (null scores only) keeps a row, as in the whole file; h03 (no row) has none.
    assert "h05" in set(kept["hits"]["query"]) and "h03" not in set(kept["hits"]["query"])

    # A pair outside the queries or targets fails the check, whole or in chunks.
    raw = pd.concat([_exhaustive_raw(0), pd.DataFrame([("t0", "t1", 0.9, 0.9)], columns=raw.columns)])
    for rows in (None, 3):

        def search(q, t, f, rows=rows):
            found = raw[raw["query"].isin([*q.model_id, "t0"]) & raw.target.isin(t.model_id)]
            if rows is None:
                return _whole_file(split.structure_hits(found, tm=0.5), f)
            return split.exhaustive_hits(
                (found[i : i + rows] for i in range(0, len(found), rows)), q, t, tm=0.5, fold_tm=f
            )

        models, splits, result = _fold_novel_audit()
        with pytest.raises(split.RuntimeFailure, match="outside its queries or targets"):
            split.check_fold_novel(models, splits, result, search, 0.5)


def test_structure_search_reads_the_exhaustive_hits_in_chunks(tmp_path: Path, monkeypatch) -> None:
    """The fold_novel check reads the hits file of Foldseek in chunks (HITS_CHUNK_ROWS): the
    entries mapped to the models as in the rounds, the same rows kept and the same errors."""
    queries = pd.DataFrame({"model_id": ["A", "B", "C"], "cif_path": ["/a.cif", "/b.cif.gz", "/c.cif"]})
    targets = pd.DataFrame({"model_id": ["D", "E"], "cif_path": ["/d.cif", "/e.cif"]})
    hits = tmp_path / "hits.tsv"
    foldseek = _executable(tmp_path / "foldseek", f'cp "{hits}" "$4"')
    monkeypatch.setattr(split, "HITS_CHUNK_ROWS", 2)
    runs = iter(range(100))

    def search(exhaustive: bool):
        return split.structure_search(
            str(foldseek),
            queries,
            targets,
            tmp_path / f"run{next(runs)}",
            threads=1,
            tm=0.55,
            exhaustive=exhaustive,
            fold_tm=0.5 if exhaustive else None,
        )

    # q0 = A, q1 = B (two chains), q2 = C (no row); t0 = D, t1 = E (two chains). A-E and B-D
    # have two rows of equal score: the first one is kept. A-D is exactly at fold_tm.
    hits.write_text(
        "q1_A\tt0\t5.000E-01\t4.000E-01\n"
        "q0\tt1_B\t4.000E-01\t6.000E-01\n"
        "q1_B\tt0\t4.000E-01\t5.000E-01\n"
        "q0\tt1_A\t6.000E-01\t3.000E-01\n"
        "q1_A\tt1_A\t3.000E-01\t2.000E-01\n"
        "q0\tt0\t5.000E-01\t5.000E-01\n"
    )
    whole, chunked = _whole_file(search(False), 0.5), search(True)
    assert (
        (chunked["pairs"], chunked["pairs_at_fold_tm"])
        == (whole["pairs"], whole["pairs_at_fold_tm"])
        == (4, 3)
    )
    assert sorted(chunked["queries_at_fold_tm"]) == sorted(whole["queries_at_fold_tm"]) == ["A", "B"]
    # A-E, a leak (>= tm 0.55), and the best pair of B, below tm.
    assert chunked["hits"].values.tolist() == [
        ["A", "E", 0.4, 0.6, 0.6, True],
        ["B", "D", 0.5, 0.4, 0.5, False],
    ]
    pd.testing.assert_frame_equal(
        chunked["hits"], chunked["hits"][["query", "target"]].merge(whole["hits"], how="left")
    )
    with pytest.raises(ValueError, match="fold_tm"):
        split.structure_search(
            str(foldseek), queries, targets, tmp_path / "x", threads=1, tm=0.5, exhaustive=True
        )

    # An entry that is not an audited model comes first, even after a pair outside the targets.
    hits.write_text("q0\tt0\t0.5\t0.5\nq1\tq2\t0.5\t0.5\nx9\tt0\t0.5\t0.5\n")
    for exhaustive in (False, True):
        with pytest.raises(split.RuntimeFailure, match="not audited models"):
            search(exhaustive)
    hits.write_text("q0\tt0\t0.5\t0.5\nq1\tt1\t0.5\t0.5\nq2\tq1\t0.5\t0.5\n")
    assert not search(False).target.isin(targets.model_id).all()
    with pytest.raises(split.RuntimeFailure, match="outside its queries or targets"):
        search(True)

    # No row at all.
    hits.write_text("")
    chunked = search(True)
    assert (chunked["pairs"], chunked["pairs_at_fold_tm"], len(chunked["queries_at_fold_tm"])) == (0, 0, 0)
    assert chunked["hits"].empty and chunked["hits"].columns.tolist() == search(False).columns.tolist()


def test_tiers_follow_the_structural_hits_of_the_audited_models() -> None:
    clusters = pd.DataFrame(
        {
            "rep_id": ["A", "B", "C", "D", "E", "F", "G"],
            "split": ["test", "test", "test", "test", "val", "val", "train"],
            "audited": [True, True, True, False, True, False, True],
        }
    )
    models = pd.DataFrame(
        {
            "rep_id": ["A", "A", "B", "B", "C", "E", "G"],
            "struct_max_tm_to_train": [0.31, np.nan, 0.49, 0.50, np.nan, 0.72, np.nan],
        }
    )
    tiers = split.assign_tiers(clusters, models, fold_tm=0.5).set_index("rep_id")
    # B reaches fold_tm (>=) with one model; C has no Foldseek alignment to train at all.
    assert tiers.test_tier.to_dict() == {
        "A": "fold_novel",
        "B": "seq_novel",
        "C": "fold_novel",
        "D": "unaudited",
        "E": None,
        "F": None,
        "G": None,
    }
    assert tiers.val_tier.to_dict() == {
        "A": None,
        "B": None,
        "C": None,
        "D": None,
        "E": "seq_novel",
        "F": "unaudited",
        "G": None,
    }
    assert tiers.struct_max_tm_to_train.fillna(-1).to_dict() == {
        "A": 0.31,
        "B": 0.5,
        "C": -1,
        "D": -1,
        "E": 0.72,
        "F": -1,
        "G": -1,
    }
    assert (
        split.assign_tiers(clusters, models, fold_tm=0.51).set_index("rep_id").test_tier["B"] == "fold_novel"
    )


def test_assignment_only_run(tmp_path: Path, capsys) -> None:
    universe = _universe(
        tmp_path / "universe.parquet",
        {f"C{i:02d}": [f"AF-C{i:02d}{k}-F1" for k in range(i % 3 + 1)] for i in range(30)},
    )
    out = tmp_path / "split"
    assert cli.main(["split", "--universe", str(universe), "--out", str(out), "--seed", "5"]) == 0
    assert sorted(path.name for path in out.iterdir()) == ["cluster_split.parquet", "split_manifest.json"]
    clusters = pd.read_parquet(out / "cluster_split.parquet")
    assert clusters.rep_id.tolist() == [f"C{i:02d}" for i in range(30)]
    assert clusters.split.equals(clusters.initial_split) and clusters.split.isin(split.SPLITS).all()
    manifest = json.loads((out / "split_manifest.json").read_text())
    assert manifest == json.loads(capsys.readouterr().out)
    assert manifest["status"] == "ASSIGNED" and manifest["audit"] is None
    assert manifest["assignment"]["seed"] == 5
    assert manifest["assignment"]["fractions"] == {"train": 0.9, "val": 0.05, "test": 0.05}
    models = pd.read_parquet(universe)
    assert manifest["universe"]["fingerprint"] == universe_fingerprint(models.model_id)
    assert manifest["universe"]["sha256"] == sha256_file(universe)
    counts = manifest["counts"]["universe"]
    assert sum(counts["clusters"]["final"].values()) == 30 and sum(counts["models"]["final"].values()) == 60
    assert counts["models"]["initial"] == {
        name: int(clusters.n_models[clusters.split == name].sum()) for name in split.SPLITS
    }
    assert manifest["outputs"] == {"cluster_split.parquet": sha256_file(out / "cluster_split.parquet")}
    # Outputs are never overwritten.
    assert cli.main(["split", "--universe", str(universe), "--out", str(out)]) == 3


def _audit_setup(
    tmp_path: Path, monkeypatch, *, missed: bool = False
) -> tuple[Path, list[Path], dict[str, str]]:
    """20 clusters of two models in one stratum; batches hold T, V1, V2, X and W (see below).
    missed: the fold_novel check finds Xa-Ta (TM 0.51), which the prefilter of the rounds misses."""
    clusters = {f"C{i:02d}": [f"AF-C{i:02d}A-F1", f"AF-C{i:02d}B-F1"] for i in range(20)}
    universe = _universe(tmp_path / "universe.parquet", clusters)
    table = pd.DataFrame({"rep_id": list(clusters), "cluster_size": 2, "rep_length": 150, "is_dark": 0})
    initial = split.assign_clusters(table, (0.5, 0.25, 0.25), 3).set_index("rep_id").split
    val, test = initial.index[initial == "val"], initial.index[initial == "test"]
    roles = {"T": initial.index[initial == "train"][0], "V1": val[0], "V2": val[1], "W": val[2], "X": test[0]}
    model = {f"{role}{k}": clusters[rep_id][i] for role, rep_id in roles.items() for i, k in enumerate("ab")}
    first = _batch(
        tmp_path / "b1",
        "b1",
        [(model_id, rep_id, "MKV" * 20) for role, rep_id in roles.items() for model_id in clusters[rep_id]],
    )
    # A model of b1 again, and a model of an older universe build mapped by its rep_id.
    second = _batch(
        tmp_path / "b2",
        "b2",
        [(model["Ta"], roles["T"], "MKV" * 20), ("AF-OLDBUILD-F1", roles["W"], "MKV" * 20)],
    )
    monkeypatch.setattr(
        split, "resolve_tool", lambda executable, name, hint: {"path": executable, "version": "fake"}
    )
    # Over threshold: V1a-Tb (sequence), V2a-V1a and Xa-V2b (structure); the rest is below it.
    monkeypatch.setattr(
        split,
        "sequence_search",
        _fake_search(
            "sequence",
            {
                (model["V1a"], model["Tb"]): (0.95, 0.9, 0.9),
                (model["Wa"], model["Ta"]): (0.45, 0.30, 0.20),
                (model["Xb"], model["Tb"]): (0.25, 0.95, 0.95),
            },
        ),
    )
    monkeypatch.setattr(
        split,
        "structure_search",
        _fake_search(
            "structure",
            {
                (model["V2a"], model["V1a"]): (0.62, 0.55),
                (model["Xa"], model["V2b"]): (0.58, 0.71),
                (model["Wa"], model["Tb"]): (0.42, 0.48),
                (model["Wb"], model["Ta"]): (0.40, 0.35),
                (model["Xb"], model["Ta"]): (0.47, 0.44),
            },
            exhaustive_only={(model["Xa"], model["Ta"]): (0.51, 0.40)} if missed else None,
        ),
    )
    return universe, [first, second], {**roles, **model}


def _audit_command(universe: Path, out: Path, batches: list[Path], *extra: str) -> list[str]:
    return [
        "split",
        "--universe",
        str(universe),
        "--out",
        str(out),
        "--fractions",
        "0.5",
        "0.25",
        "0.25",
        "--seed",
        "3",
        "--batch-root",
        str(batches[0]),
        "--batch-root",
        str(batches[1]),
        *extra,
    ]


def _table(frame: pd.DataFrame, index: str, columns: list[str]) -> dict:
    """{index: [values]} with None for every null, to compare the outputs exactly."""
    frame = frame.set_index(index)[columns].astype(object)
    return dict(zip(frame.index, frame.where(frame.notna(), None).values.tolist(), strict=True))


def test_report_mode_moves_only_sequence_leaks_and_measures_structure(tmp_path: Path, monkeypatch) -> None:
    universe, batches, ids = _audit_setup(tmp_path, monkeypatch)
    out = tmp_path / "split"
    assert cli.main(_audit_command(universe, out, batches)) == 0
    manifest = json.loads((out / "split_manifest.json").read_text())
    audit = manifest["audit"]
    # Round 1 moves V1 (sequence); round 2 finds V2a structurally similar to V1a, reported only.
    assert manifest["status"] == "AUDITED" and audit["converged"] and audit["rounds_run"] == 2
    assert audit["enforced"] == ["sequence"] and audit["structure"]["action"] == "report"
    assert audit["leak_pairs"] == {"sequence": 1, "structure": 1} and audit["moved_clusters"] == 1
    assert [r["hits"] for r in audit["rounds"]] == [
        {"sequence": 3, "structure": 3},
        {"sequence": 0, "structure": 1},
    ]
    assert manifest["counts"]["universe"] == {
        "clusters": {
            "initial": {"train": 10, "val": 5, "test": 5},
            "final": {"train": 11, "val": 4, "test": 5},
        },
        "models": {
            "initial": {"train": 20, "val": 10, "test": 10},
            "final": {"train": 22, "val": 8, "test": 10},
        },
    }
    assert manifest["counts"]["audited"]["models"] == {
        "initial": {"train": 2, "val": 7, "test": 2},
        "final": {"train": 4, "val": 5, "test": 2},
    }
    moved = pd.read_csv(out / "moved_clusters.tsv", sep="\t")
    assert moved[["rep_id", "from_split", "round", "kinds"]].values.tolist() == [
        [ids["V1"], "val", 1, "sequence"]
    ]
    pairs = pd.read_csv(out / "leakage_pairs.tsv", sep="\t")
    assert pairs[["round", "kind", "enforced", "query", "target", "score"]].values.tolist() == [
        [1, "sequence", True, ids["V1a"], ids["Tb"], 0.95],
        [2, "structure", False, ids["V2a"], ids["V1a"], 0.62],
    ]

    models = pd.read_parquet(out / "model_split.parquet")
    # No path of this machine: the batch roots and the universe are relative to the output
    # directory, the tools named without their path.
    assert str(tmp_path) not in (out / "split_manifest.json").read_text()
    assert sorted(models.batch_root.unique()) == ["../b1", "../b2"]
    assert [batch["batch_root"] for batch in audit["batches"]] == ["../b1", "../b2"]
    assert manifest["universe"]["path"] == "../universe.parquet"
    assert audit["sequence"]["executable"] == "mmseqs" and "path" not in audit["sequence"]
    measured = [*split.SIMILARITY_COLUMNS, "val_tier", "test_tier"]
    assert models.columns.tolist()[-len(measured) - 1 :] == [*measured, "tier_provisional"]
    # Every audited val/test model: its best hits to the final train (V1 included), and its tier.
    no_hit = [None] * 5
    assert _table(models[models.split != "train"], "model_id", measured) == {
        ids["V2a"]: [
            None,
            None,
            None,
            None,
            0.62,
            0.62,
            0.55,
            ids["V1a"],
            "prefilter",
            True,
            "seq_novel",
            None,
        ],
        ids["V2b"]: [None, None, None, None, *no_hit, False, "seq_novel", None],
        ids["Wa"]: [
            0.45,
            0.30,
            0.20,
            ids["Ta"],
            0.48,
            0.42,
            0.48,
            ids["Tb"],
            "prefilter",
            False,
            "fold_novel",
            None,
        ],
        ids["Wb"]: [
            None,
            None,
            None,
            None,
            0.40,
            0.40,
            0.35,
            ids["Ta"],
            "prefilter",
            False,
            "fold_novel",
            None,
        ],
        "AF-OLDBUILD-F1": [None, None, None, None, *no_hit, False, "fold_novel", None],
        ids["Xa"]: [None, None, None, None, *no_hit, False, None, "fold_novel"],
        ids["Xb"]: [
            0.25,
            0.95,
            0.95,
            ids["Tb"],
            0.47,
            0.47,
            0.44,
            ids["Ta"],
            "prefilter",
            False,
            None,
            "fold_novel",
        ],
    }
    # Two batches and no dataset manifest: every tier is provisional.
    assert models.tier_provisional[models.split != "train"].all()
    # Train models are not measured.
    assert models[models.split == "train"][measured].isna().all().all()
    clusters = pd.read_parquet(out / "cluster_split.parquet").set_index("rep_id")
    assert clusters.struct_max_tm_to_train.dropna().to_dict() == {
        ids["V2"]: 0.62,
        ids["W"]: 0.48,
        ids["X"]: 0.47,
    }
    assert clusters.test_tier.value_counts().to_dict() == {"unaudited": 4, "fold_novel": 1}
    assert clusters.val_tier.value_counts().to_dict() == {"unaudited": 2, "seq_novel": 1, "fold_novel": 1}
    assert (clusters.loc[ids["V2"], "val_tier"], clusters.loc[ids["X"], "test_tier"]) == (
        "seq_novel",
        "fold_novel",
    )
    assert clusters.test_tier.notna().eq(clusters.split == "test").all()
    assert clusters.val_tier.notna().eq(clusters.split == "val").all()
    # The fold_novel clusters W and X were confirmed by the check without prefilter; V2 is
    # seq_novel by a round's hit.
    assert clusters.tier_search.dropna().to_dict() == {
        ids["V2"]: "prefilter",
        ids["W"]: "exhaustive",
        ids["X"]: "exhaustive",
    }
    held = clusters.split != "train"
    assert set(clusters.tier_scope[held]) == {"audited_batches"} and clusters.tier_provisional[held].all()
    assert clusters.tier_audited_train_fraction[held].eq(round(4 / 22, 10)).all()
    assert clusters[~held][split.TIER_CONTEXT_COLUMNS].isna().all().all()

    # Manifest: the parameters and counts of both tiers and of the similarity, as data; the rules
    # are stated in docs/OPERATIONS.md.
    assert manifest["schema_version"] == "afdb.split.manifest.v4"
    assert not prose(manifest)
    tiers = manifest["tiers"]
    assert {key: tiers[key] for key in ("fold_novel_search", "fold_tm", "tm_score", "values")} == {
        "fold_novel_search": "exhaustive",
        "fold_tm": 0.5,
        "tm_score": "max(qtmscore, ttmscore)",
        "values": list(split.TIERS),
    }
    assert (tiers["scope"], tiers["provisional"]) == ("audited_batches", True)
    assert tiers["train_coverage"] == {
        "audited_train_models": 4,
        "audited_train_clusters": 2,
        "universe_train_models": 22,
        "universe_train_clusters": 11,
        "universe_train_model_fraction": round(4 / 22, 10),
        "universe_train_cluster_fraction": round(2 / 11, 10),
        "dataset": None,
        "scope": "audited_batches",
        "reference": "universe",
        "audited_train_fraction": round(4 / 22, 10),
    }
    assert {**tiers["fold_novel_check"], "seconds": 0} == {
        "candidate_clusters": 2,
        "candidate_models": 5,
        "target_models": 4,
        "ran": True,
        "hits": 3,
        "hits_at_fold_tm": 0,
        "clusters_with_hit_at_fold_tm": 0,
        "seconds": 0,
    }
    assert tiers["searches"] == {
        "fold_novel": {"exhaustive": 2, "prefilter": 0, "none": 0},
        "seq_novel": {"exhaustive": 0, "prefilter": 1, "none": 0},
    }
    assert audit["structure"]["fold_novel_check"]["arguments"][:6] == list(split.FOLDSEEK_EXHAUSTIVE_ARGS)
    assert tiers["counts"] == {
        "val": {
            "clusters": {"fold_novel": 1, "seq_novel": 1, "unaudited": 2},
            "universe_models": {"fold_novel": 2, "seq_novel": 2, "unaudited": 4},
            "audited_models": {"fold_novel": 3, "seq_novel": 2},
        },
        "test": {
            "clusters": {"fold_novel": 1, "seq_novel": 0, "unaudited": 4},
            "universe_models": {"fold_novel": 2, "seq_novel": 0, "unaudited": 8},
            "audited_models": {"fold_novel": 2, "seq_novel": 0},
        },
    }
    assert (audit["sequence"]["identity"], audit["sequence"]["action"]) == ("fident", "enforce")
    assert audit["similarity"] == {
        "val": {"models": 5, "struct_hit_to_train": 1},
        "test": {"models": 2, "struct_hit_to_train": 0},
    }

    # A lower --fold-tm makes W and X seq_novel; struct_hit_to_train still follows --tm.
    assert cli.main(_audit_command(universe, tmp_path / "fold045", batches, "--fold-tm", "0.45")) == 0
    lower = pd.read_parquet(tmp_path / "fold045/cluster_split.parquet").set_index("rep_id")
    assert (lower.loc[ids["W"], "val_tier"], lower.loc[ids["X"], "test_tier"]) == ("seq_novel", "seq_novel")
    lower_models = pd.read_parquet(tmp_path / "fold045/model_split.parquet")
    assert lower_models.struct_hit_to_train.sum() == 1


def test_enforce_mode_moves_structural_hits_like_before(tmp_path: Path, monkeypatch) -> None:
    universe, batches, ids = _audit_setup(tmp_path, monkeypatch)
    out = tmp_path / "split"
    command = _audit_command(universe, out, batches, "--structure-action", "enforce")
    assert cli.main(command) == 0
    manifest = json.loads((out / "split_manifest.json").read_text())
    audit = manifest["audit"]
    assert audit["enforced"] == ["sequence", "structure"] and audit["structure"]["action"] == "enforce"
    assert manifest["status"] == "AUDITED" and audit["converged"] and audit["rounds_run"] == 4
    assert (audit["audited_models"], audit["audited_clusters"]) == (11, 5)
    assert audit["models_in_several_batches"] == 1 and audit["models_not_in_universe_mapped_by_rep_id"] == 1
    assert audit["leak_pairs"] == {"sequence": 1, "structure": 2} and audit["moved_clusters"] == 3
    assert (audit["sequence"]["seq_id"], audit["sequence"]["seq_cov"], audit["structure"]["tm"]) == (
        0.3,
        0.5,
        0.5,
    )
    assert audit["sequence"]["coverage"] == "max(qcov, tcov)"
    assert audit["structure"]["tm_score"] == "max(qtmscore, ttmscore)"
    assert [batch["batch_id"] for batch in audit["batches"]] == ["b1", "b2"]
    assert manifest["counts"]["universe"] == {
        "clusters": {
            "initial": {"train": 10, "val": 5, "test": 5},
            "final": {"train": 13, "val": 3, "test": 4},
        },
        "models": {
            "initial": {"train": 20, "val": 10, "test": 10},
            "final": {"train": 26, "val": 6, "test": 8},
        },
    }
    assert manifest["counts"]["audited"]["models"] == {
        "initial": {"train": 2, "val": 7, "test": 2},
        "final": {"train": 8, "val": 3, "test": 0},
    }

    clusters = pd.read_parquet(out / "cluster_split.parquet").set_index("rep_id")
    models = pd.read_parquet(out / "model_split.parquet")
    # Whole clusters: every model takes the split of its cluster.
    assert models.split.equals(models.rep_id.map(clusters.split))
    assert models.groupby("rep_id").split.nunique().eq(1).all()
    assert clusters.moved_round.dropna().to_dict() == {ids["V1"]: 1, ids["V2"]: 2, ids["X"]: 3}
    assert clusters.audited.sum() == 5 and clusters.loc[ids["W"], "split"] == "val"
    assert models.in_universe.sum() == 10 and not models.set_index("model_id").in_universe["AF-OLDBUILD-F1"]
    moved = pd.read_csv(out / "moved_clusters.tsv", sep="\t")
    assert moved[["rep_id", "from_split", "round", "kinds"]].values.tolist() == [
        [ids["V1"], "val", 1, "sequence"],
        [ids["V2"], "val", 2, "structure"],
        [ids["X"], "test", 3, "structure"],
    ]
    pairs = pd.read_csv(out / "leakage_pairs.tsv", sep="\t")
    assert pairs.columns.tolist() == split.PAIR_COLUMNS
    assert pairs[["round", "kind", "query", "target", "score"]].values.tolist() == [
        [1, "sequence", ids["V1a"], ids["Tb"], 0.95],
        [2, "structure", ids["V2a"], ids["V1a"], 0.62],
        [3, "structure", ids["Xa"], ids["V2b"], 0.71],
    ]
    assert pairs.enforced.all()
    assert manifest["outputs"]["leakage_pairs.tsv"] == sha256_file(out / "leakage_pairs.tsv")
    # What stays in val/test has no structural hit to train; the tiers are computed all the same.
    assert manifest["audit"]["similarity"] == {
        "val": {"models": 3, "struct_hit_to_train": 0},
        "test": {"models": 0, "struct_hit_to_train": 0},
    }
    assert models[models.split == "val"].struct_hit_to_train.eq(False).all()
    assert models.set_index("model_id").struct_max_tm_to_train[ids["Wa"]] == 0.48
    assert clusters.loc[ids["W"], "val_tier"] == "fold_novel"
    assert clusters.test_tier.dropna().eq("unaudited").sum() == 4
    assert manifest["tiers"]["counts"]["test"]["clusters"] == {
        "fold_novel": 0,
        "seq_novel": 0,
        "unaudited": 4,
    }

    # The audit stops at --max-rounds and says so (exit code 1).
    assert cli.main([*command[:4], str(tmp_path / "capped"), *command[5:], "--max-rounds", "2"]) == 1
    capped = json.loads((tmp_path / "capped/split_manifest.json").read_text())
    assert capped["status"] == "NOT_CONVERGED" and capped["audit"]["moved_clusters"] == 2


def test_tiers_are_final_only_for_a_completely_audited_dataset(tmp_path: Path, monkeypatch) -> None:
    universe, batches, ids = _audit_setup(tmp_path, monkeypatch, missed=True)
    audited = sorted(
        {
            model_id
            for root in batches
            for model_id in pd.read_parquet(root / "final/afdb_cif_only_model_metadata_full.parquet").model_id
        }
    )

    def dataset(name: str, model_ids: list[str]) -> Path:
        path = tmp_path / name
        write_json(
            path,
            {
                "dataset_schema_version": DATASET_SCHEMA_VERSION,
                "batches": [{"batch_id": root.name, "batch_root": root.name} for root in batches],
                "global_active_universe": universe_fingerprint(model_ids),
            },
        )
        return path

    def run(out: str, manifest: Path, *extra: str) -> tuple[dict, pd.DataFrame]:
        command = ["split", "--universe", str(universe), "--out", str(tmp_path / out), "--fractions"]
        command += ["0.5", "0.25", "0.25", "--seed", "3", "--dataset-manifest", str(manifest), *extra]
        assert cli.main(command) == 0
        document = json.loads((tmp_path / out / "split_manifest.json").read_text())
        return document, pd.read_parquet(tmp_path / out / "cluster_split.parquet").set_index("rep_id")

    # Every active model of the dataset audited: the tiers are final for that dataset.
    manifest, clusters = run("complete", dataset("complete.json", audited))
    tiers = manifest["tiers"]
    assert (tiers["scope"], tiers["provisional"]) == ("dataset", False)
    assert tiers["train_coverage"]["dataset"] == {
        "active_models": 11,
        "audited_active_models": 11,
        "complete": True,
        "audited_train_models": 4,
        "audited_train_clusters": 2,
    }
    assert tiers["train_coverage"]["audited_train_fraction"] == 1.0
    held = clusters.split != "train"
    assert set(clusters.tier_scope[held]) == {"dataset"} and not clusters.tier_provisional[held].any()
    assert clusters.tier_audited_train_fraction[held].eq(1.0).all()
    # The check without prefilter finds Xa-Ta (0.51): X is seq_novel, on that search's hit.
    assert (clusters.loc[ids["X"], "test_tier"], clusters.loc[ids["X"], "tier_search"]) == (
        "seq_novel",
        "exhaustive",
    )
    assert tiers["fold_novel_check"]["clusters_with_hit_at_fold_tm"] == 1
    models = pd.read_parquet(tmp_path / "complete/model_split.parquet").set_index("model_id")
    assert models.loc[
        ids["Xa"], ["struct_max_tm_to_train", "struct_best_search", "struct_hit_to_train"]
    ].tolist() == [
        0.51,
        "exhaustive",
        True,
    ]
    pairs = pd.read_csv(tmp_path / "complete/leakage_pairs.tsv", sep="\t")
    assert pairs[pairs.search == "exhaustive"][
        ["round", "kind", "enforced", "query", "target"]
    ].values.tolist() == [[3, "structure", False, ids["Xa"], ids["Ta"]]]

    # A dataset with a model that no audited batch holds: provisional.
    manifest, clusters = run("partial", dataset("partial.json", [*audited, "AF-ELSEWHERE-F1"]))
    assert (manifest["tiers"]["scope"], manifest["tiers"]["provisional"]) == ("audited_batches", True)
    assert manifest["tiers"]["train_coverage"]["dataset"]["complete"] is False
    assert clusters.tier_provisional[clusters.split != "train"].all()

    # --fold-novel-search prefilter: no check, the tiers rest on the rounds; X stays fold_novel.
    manifest, clusters = run(
        "prefilter", dataset("complete2.json", audited), "--fold-novel-search", "prefilter"
    )
    assert manifest["tiers"]["fold_novel_check"] == {"ran": False}
    assert manifest["audit"]["structure"]["fold_novel_check"]["arguments"] is None
    assert (clusters.loc[ids["X"], "test_tier"], clusters.loc[ids["X"], "tier_search"]) == (
        "fold_novel",
        "prefilter",
    )


def test_dataset_manifest_dry_run_and_input_errors(tmp_path: Path, monkeypatch, capsys) -> None:
    universe, batches, ids = _audit_setup(tmp_path, monkeypatch)
    dataset = tmp_path / "dataset.json"
    write_json(
        dataset,
        {
            "dataset_schema_version": DATASET_SCHEMA_VERSION,
            "batches": [{"batch_id": root.name, "batch_root": root.name} for root in batches],
        },
    )
    assert split.dataset_batch_roots(dataset) == batches
    out = tmp_path / "split"
    assert (
        cli.main(
            [
                "split",
                "--universe",
                str(universe),
                "--out",
                str(out),
                "--dataset-manifest",
                str(dataset),
                "--dry-run",
            ]
        )
        == 0
    )
    plan = json.loads(capsys.readouterr().out)
    assert plan["status"] == "DRY_RUN" and plan["audit"]["audited_models"] == 11 and not out.exists()
    # A batch model whose cluster is not in the universe cannot be assigned.
    stray = _batch(tmp_path / "b3", "b3", [("AF-STRAY-F1", "NOT-A-CLUSTER", "MKV")])
    assert (
        cli.main(["split", "--universe", str(universe), "--out", str(out), "--batch-root", str(stray)]) == 4
    )
    assert "clusters outside the universe" in capsys.readouterr().err
    # A universe that no longer matches its stored fingerprint.
    table = pq.read_table(universe)
    wrong = {"schema_version": "afdb.universe.v1", "model_count": 1, "sha256": "0" * 64}
    pq.write_table(
        table.replace_schema_metadata({UNIVERSE_KEY: json.dumps(wrong).encode()}), tmp_path / "bad.parquet"
    )
    assert cli.main(["split", "--universe", str(tmp_path / "bad.parquet"), "--out", str(out)]) == 4


def test_missing_tools_are_clear_errors_unless_disabled(tmp_path: Path, monkeypatch, capsys) -> None:
    universe = _universe(tmp_path / "universe.parquet", {"C1": ["AF-C1A-F1"], "C2": ["AF-C2A-F1"]})
    batch = _batch(tmp_path / "b1", "b1", [("AF-C1A-F1", "C1", "MKV"), ("AF-C2A-F1", "C2", "MKL")])
    base = ["split", "--universe", str(universe), "--batch-root", str(batch)]
    assert cli.main([*base, "--out", str(tmp_path / "a"), "--mmseqs", str(tmp_path / "no-mmseqs")]) == 3
    assert "MMseqs2 executable not found" in capsys.readouterr().err
    mmseqs = _executable(tmp_path / "mmseqs", "echo 18.fake")
    with_mmseqs = [*base, "--mmseqs", str(mmseqs), "--foldseek", str(tmp_path / "no-foldseek")]
    assert cli.main([*with_mmseqs, "--out", str(tmp_path / "b")]) == 3
    assert "--no-structure-audit" in capsys.readouterr().err
    monkeypatch.setattr(split, "sequence_search", _fake_search("sequence", {}))
    # Enforcing structure needs the structure audit.
    assert (
        cli.main(
            [
                *with_mmseqs,
                "--out",
                str(tmp_path / "c"),
                "--no-structure-audit",
                "--structure-action",
                "enforce",
            ]
        )
        == 2
    )
    assert "structure audit" in capsys.readouterr().err
    assert cli.main([*with_mmseqs, "--out", str(tmp_path / "c"), "--no-structure-audit"]) == 0
    manifest = json.loads((tmp_path / "c/split_manifest.json").read_text())
    assert manifest["audit"]["structure"] == {"enabled": False} and manifest["tiers"] == {"enabled": False}
    assert manifest["audit"]["sequence"]["version"] == "18.fake"
    assert manifest["audit"]["leak_pairs"] == {"sequence": 0, "structure": 0}
    assert manifest["audit"]["similarity"]["test"]["struct_hit_to_train"] is None
    models = pd.read_parquet(tmp_path / "c/model_split.parquet")
    assert (
        models[["struct_max_tm_to_train", "struct_hit_to_train", "val_tier", "test_tier"]].isna().all().all()
    )


def test_cli_defaults_are_the_module_defaults() -> None:
    args = cli.build_parser().parse_args(["split", "--universe", "u", "--out", "o"])
    assert tuple(args.fractions) == split.DEFAULT_FRACTIONS and args.seed == split.DEFAULT_SEED
    assert (args.seq_id, args.seq_cov, args.tm) == (
        split.DEFAULT_SEQ_ID,
        split.DEFAULT_SEQ_COV,
        split.DEFAULT_TM,
    )
    assert (args.structure_action, args.fold_tm) == (split.DEFAULT_STRUCTURE_ACTION, split.DEFAULT_FOLD_TM)
    assert args.fold_novel_search == split.DEFAULT_FOLD_NOVEL_SEARCH == split.FOLD_NOVEL_SEARCHES[0]
    assert args.max_rounds == split.DEFAULT_MAX_ROUNDS and args.batch_root == []
    with pytest.raises(SystemExit) as caught:
        cli.build_parser().parse_args(["split", "--help"])
    assert caught.value.code == 0


@pytest.mark.integration
@pytest.mark.skipif(
    not (MMSEQS and FOLDSEEK),
    reason="MMseqs2 or Foldseek not available (AFDB_MMSEQS / AFDB_FOLDSEEK or PATH)",
)
def test_real_tools_flag_a_copied_model(tmp_path: Path) -> None:
    gemmi = pytest.importorskip("gemmi")
    real = ["AF-A0A6S6UDU5-F1", "AF-A0A955ITB9-F1", "AF-K5DDD0-F1"]
    cifs = {model_id: DATA / f"{model_id}-model_v6.cif.gz" for model_id in real}
    # A copy of AF-K5DDD0-F1 under another model and cluster: identical sequence and structure.
    cifs["AF-COPY0001-F1"] = cifs["AF-K5DDD0-F1"]
    reps = {model_id: model_id for model_id in real} | {"AF-COPY0001-F1": "COPY"}
    universe = _universe(
        tmp_path / "universe.parquet", {rep: [model] for model, rep in reps.items()}, length=45
    )
    table = pd.DataFrame({"rep_id": list(reps.values()), "cluster_size": 1, "rep_length": 45, "is_dark": 0})
    # One cluster of four goes to val: pick a seed that sends the copy there.
    seed = next(
        seed
        for seed in range(100)
        if split.assign_clusters(table, (0.75, 0.25, 0.0), seed).set_index("rep_id").split["COPY"] == "val"
    )
    sequences = {
        model_id: gemmi.one_letter_code([residue.name for residue in gemmi.read_structure(str(path))[0][0]])
        for model_id, path in cifs.items()
    }
    batch = _batch(tmp_path / "b1", "b1", [(m, reps[m], sequences[m]) for m in sorted(reps)], cifs)
    out = tmp_path / "split"
    assert (
        cli.main(
            [
                "split",
                "--universe",
                str(universe),
                "--out",
                str(out),
                "--batch-root",
                str(batch),
                "--fractions",
                "0.75",
                "0.25",
                "0",
                "--seed",
                str(seed),
                "--mmseqs",
                MMSEQS,
                "--foldseek",
                FOLDSEEK,
                "--threads",
                "2",
            ]
        )
        == 0
    )
    manifest = json.loads((out / "split_manifest.json").read_text())
    assert manifest["status"] == "AUDITED" and manifest["audit"]["rounds_run"] == 1
    assert manifest["audit"]["leak_pairs"] == {"sequence": 1, "structure": 1}
    pairs = pd.read_csv(out / "leakage_pairs.tsv", sep="\t").set_index("kind")
    assert (pairs["query"] == "AF-COPY0001-F1").all() and (pairs.target == "AF-K5DDD0-F1").all()
    assert pairs.identity["sequence"] == 1.0 and pairs.qcov["sequence"] == 1.0
    assert pairs.score["structure"] > 0.99 and pairs.qtmscore["structure"] > 0.99
    # Report mode: the sequence leak moved the copy, the structural hit is recorded only.
    assert pairs.enforced["sequence"] and not pairs.enforced["structure"]
    models = pd.read_parquet(out / "model_split.parquet")
    assert models.split.eq("train").all() and models.initial_split.eq("val").sum() == 1

    # The copy and its original in train, the two other models in val: their similarity is measured.
    seed = next(
        seed
        for seed in range(100)
        if split.assign_clusters(table, (0.5, 0.5, 0.0), seed)
        .set_index("rep_id")
        .split[["COPY", "AF-K5DDD0-F1"]]
        .eq("train")
        .all()
    )
    measured = tmp_path / "measured"
    assert (
        cli.main(
            [
                "split",
                "--universe",
                str(universe),
                "--out",
                str(measured),
                "--batch-root",
                str(batch),
                "--fractions",
                "0.5",
                "0.5",
                "0",
                "--seed",
                str(seed),
                "--mmseqs",
                MMSEQS,
                "--foldseek",
                FOLDSEEK,
                "--threads",
                "2",
            ]
        )
        == 0
    )
    models = pd.read_parquet(measured / "model_split.parquet").set_index("model_id")
    held = models[models.split == "val"]
    assert len(held) == 2 and held.val_tier.isin(["fold_novel", "seq_novel"]).all()
    tm = held.struct_max_tm_to_train
    assert tm.dropna().between(0, 1).all() and held.struct_hit_to_train.eq(tm.fillna(0) >= 0.5).all()
    assert held.struct_best_target.dropna().isin(["AF-K5DDD0-F1", "AF-COPY0001-F1"]).all()
    assert held.val_tier.eq(np.where(tm.fillna(0) >= 0.5, "seq_novel", "fold_novel")).all()
    tiers = json.loads((measured / "split_manifest.json").read_text())["tiers"]["counts"]["val"]["clusters"]
    assert tiers["fold_novel"] + tiers["seq_novel"] == 2 and tiers["unaudited"] == 0
