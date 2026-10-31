"""Two-tier train/val/test split by Foldseek cluster, sequence-enforced, with a novel-fold tier.

Assignment, over the whole universe and without structures: every cluster (rep_id) goes whole
to train, val or test (ASSIGNMENT_RULE). Audit, over the active models of COMPLETE batches: the
val/test models are searched against the train models with MMseqs2 (SEQUENCE_RULE) and
Foldseek (STRUCTURE_RULE). Main tier: every val/test cluster with a sequence leak moves to train
until a round moves nothing (RESOLUTION_RULE); structural similarity to train is measured per
model and reported (MEASUREMENT_RULE), and only enforced like sequence with
structure_action="enforce". Second tier: every val and test cluster is fold_novel, seq_novel or
unaudited by its structural similarity to train (TIER_RULE); the fold_novel candidates are
checked without Foldseek's prefilter (FOLD_NOVEL_CHECK_RULE), and the tiers are provisional unless
every active train model of the dataset was audited (train_coverage, TIER_SENSITIVITY).
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable, Collection, Iterable, Sequence
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from .batch import DATASET_SCHEMA_VERSION, _read_batch_manifest, _resolve_under
from .clusters import publish_json, sql_path, utc_now
from .config import ConfigurationError, IntegrityError, PreflightBlocked, RuntimeFailure, sha256_file
from .download import raw_path
from .universe import UNIVERSE_KEY, _fingerprint, universe_fingerprint

# v3: assignment.rep_length_bins (was length_bins), the bins of the representative length.
SCHEMA_VERSION = "afdb.split.manifest.v3"
SPLITS = ("train", "val", "test")
HELD_OUT = ("val", "test")
DEFAULT_FRACTIONS = (0.90, 0.05, 0.05)
DEFAULT_SEED = 20261030
DEFAULT_SEQ_ID, DEFAULT_SEQ_COV, DEFAULT_TM = 0.30, 0.50, 0.50
DEFAULT_FOLD_TM = 0.50
DEFAULT_MAX_ROUNDS = 10
# report: structural similarity is measured, not enforced; enforce: it also moves clusters.
STRUCTURE_ACTIONS = ("report", "enforce")
DEFAULT_STRUCTURE_ACTION = "report"
TIERS = ("fold_novel", "seq_novel", "unaudited")
# Lower bounds of the strata bins: models of the cluster in the universe, representative length.
SIZE_BINS = (1, 2, 5, 11, 51, 201, 1001)
REP_LENGTH_BINS = (0, 100, 200, 400, 800)
# Histogram edges of the similarity summaries (TM-score, identity) in the manifest.
SUMMARY_EDGES = (0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)
UNIVERSE_COLUMNS = ("model_id", "rep_id", "cluster_universe_size", "rep_length", "model_length", "is_dark")
# MMseqs2: sensitive search, significant hits only, exact identity and coverage (backtrace).
# No --min-seq-id: every significant hit is kept to measure the closest one, the leak rule is
# applied afterwards.
MMSEQS_ARGS = ("-s", "7.5", "-e", "0.001", "--alignment-mode", "3", "--seq-id-mode", "0", "-c", "0")
# Foldseek: TM-align alignments and TM-scores after the default 3Di prefilter (the audit rounds).
FOLDSEEK_ARGS = ("--alignment-type", "1")
# The fold_novel check: every candidate model aligned with every train model, no prefilter, no
# E-value cut, and --max-seqs set to the number of targets (FOLD_NOVEL_SEARCHES, run_split).
FOLDSEEK_EXHAUSTIVE_ARGS = ("--alignment-type", "1", "--exhaustive-search", "1", "-e", "inf")
# exhaustive: the fold_novel candidates go through that check; prefilter: the tiers rest on the
# audit rounds alone (cheaper on very large audits, less sensitive).
FOLD_NOVEL_SEARCHES = ("exhaustive", "prefilter")
DEFAULT_FOLD_NOVEL_SEARCH = "exhaustive"
# tier_scope: dataset when every active model of the dataset manifest was audited (the tiers are
# final for that dataset), else audited_batches (provisional: train models outside the audited
# batches were not searched).
TIER_SCOPES = ("dataset", "audited_batches")
# Where `afdb batch prepare` stores the CIFs of a batch (download storage root, parse input).
CIF_ROOT = "data/raw/afdb_cif/cif_raw"
CLUSTER_SPLIT, MODEL_SPLIT = "cluster_split.parquet", "model_split.parquet"
LEAKAGE_PAIRS, MOVED_CLUSTERS, MANIFEST = "leakage_pairs.tsv", "moved_clusters.tsv", "split_manifest.json"
PAIR_COLUMNS = [
    "round",
    "kind",
    "search",
    "enforced",
    "query",
    "query_rep_id",
    "query_split",
    "target",
    "target_rep_id",
    "score",
    "identity",
    "qcov",
    "tcov",
    "qtmscore",
    "ttmscore",
]
SCORE_COLUMNS = ["score", "identity", "qcov", "tcov", "qtmscore", "ttmscore"]
MOVED_COLUMNS = [
    "rep_id",
    "from_split",
    "round",
    "kinds",
    "leak_pairs",
    "example_query",
    "example_target",
    "example_kind",
    "example_score",
]
SIMILARITY_COLUMNS = [
    "seq_max_id_to_train",
    "seq_best_qcov",
    "seq_best_tcov",
    "seq_best_target",
    "struct_max_tm_to_train",
    "struct_best_qtm",
    "struct_best_ttm",
    "struct_best_target",
    "struct_best_search",
    "struct_hit_to_train",
]
# Columns of cluster_split.parquet on the val and test clusters (TIER_RULE, run_split).
TIER_CONTEXT_COLUMNS = ["tier_search", "tier_scope", "tier_provisional", "tier_audited_train_fraction"]
NORMALISATIONS = {
    "fident": "identical residues / alignment length (MMseqs2 --seq-id-mode 0)",
    "qcov": "fraction of the query (val/test) sequence covered by the alignment",
    "tcov": "fraction of the target (train) sequence covered by the alignment",
    "qtmscore": "TM-score normalised by the query (val/test model) length",
    "ttmscore": "TM-score normalised by the target (train model) length",
}

ASSIGNMENT_RULE = (
    "every Foldseek cluster (rep_id) goes whole to one split. Strata: cluster size bin (size_bin: "
    "models of the cluster in the universe, cluster_universe_size), representative length bin "
    "(rep_length_bin: rep_length, the median model_length when null) and is_dark. Within a "
    "stratum of n clusters ordered by SHA256('<seed>\\t' + rep_id), position i (0-based) takes "
    "u = (i + 0.5) / n and goes to val when u < f_val, to test when u < f_val + f_test, else to "
    "train: round(n * f) clusters of each split per stratum, whatever the order of the input."
)
SEQUENCE_RULE = (
    "MMseqs2 easy-search of the val/test sequences (queries) against the train sequences "
    "(targets), residue_letters_1 of the training shards, every hit with E-value <= 1e-3. A pair "
    "leaks when fident (identical residues / alignment length) >= seq_id and max(qcov, tcov) >= "
    "seq_cov: the alignment covers at least seq_cov of the query or of the target. Sequence "
    "leaks are always enforced."
)
STRUCTURE_RULE = (
    "Foldseek easy-search in TM-align mode (--alignment-type 1, default 3Di prefilter and "
    "--max-seqs) of the val/test structures (queries) against the train structures (targets), the "
    "batch CIFs. The score of a pair is max(qtmscore, ttmscore): the TM-score normalised by the "
    "query or by the target length, whichever is larger; the pair is a structural hit when its "
    "score >= tm. Structural hits of the rounds are measured and reported (structure_action "
    "report) or also enforced like sequence leaks (structure_action enforce)."
)
FOLD_NOVEL_CHECK_RULE = (
    "after the rounds, the audited models of every val/test cluster that the rounds leave without "
    "a structural hit >= fold_tm (the fold_novel candidates) are aligned with every audited train "
    "model by Foldseek in TM-align mode without prefilter (--exhaustive-search 1, -e inf, "
    "--max-seqs = number of train models), so that 'no hit' is not a prefilter artefact. Its "
    "alignments join the measurement (search exhaustive in leakage_pairs.tsv and "
    "struct_best_search) and the tiers; they are never enforced, so with structure_action enforce "
    "a structural hit that only this check finds stays in val/test, as seq_novel."
)
RESOLUTION_RULE = (
    "every val/test cluster with a model in an enforced pair (a sequence leak; a structural hit "
    "too with structure_action enforce) moves whole to train. Round 1 searches the val/test models "
    "against all train models; each later round searches the remaining val/test models against "
    "the models moved in the previous round, with both tools, until a round moves nothing "
    "(converged) or max_rounds rounds ran. Only audited models are searched; val against test is "
    "not audited."
)
MEASUREMENT_RULE = (
    "for every audited model whose cluster ends in val or test, its best hits to the final train "
    "models over all rounds (round 1 against the initial train models, each later round against "
    "the models just moved; complete when the audit converged). struct_max_tm_to_train: the "
    "highest max(qtmscore, ttmscore) among its Foldseek alignments to train, with that alignment's "
    "qtmscore (struct_best_qtm, normalised by the val/test model length), ttmscore "
    "(struct_best_ttm, normalised by the train model length), train model (struct_best_target) "
    "and search (struct_best_search: prefilter, the rounds, or exhaustive, the fold_novel check "
    "when it found a higher score); struct_hit_to_train: struct_max_tm_to_train >= tm. "
    "seq_max_id_to_train: the highest fident among its MMseqs2 hits to train (E-value <= 1e-3, "
    "any coverage; ties go to the larger max(qcov, tcov)), with that hit's qcov (seq_best_qcov), "
    "tcov (seq_best_tcov) and train model (seq_best_target). Null when the tool reported no "
    "alignment to train (struct_hit_to_train is then false); train models are not measured. A "
    "multi-chain model takes its best chain."
)
TIER_RULE = (
    "val_tier and test_tier of every val and test cluster, from its audited models: fold_novel "
    "when none has struct_max_tm_to_train >= fold_tm (the same max(qtmscore, ttmscore), so a hit "
    "normalised by either length counts: strict novelty; a model without any Foldseek alignment "
    "to train has no hit); seq_novel otherwise, i.e. separated from train by cluster and by "
    "sequence but structurally similar to a train model; unaudited when no model of the cluster "
    "was audited. Null for train clusters and when the structure audit is disabled. "
    "tier_search: the search a fold_novel or seq_novel tier rests on (exhaustive: the fold_novel "
    "check; prefilter: the rounds alone; none: there was no audited train model). Every tier is "
    "relative to the audited train models only: tier_scope is dataset when every active model of "
    "the dataset manifest was audited, otherwise audited_batches and tier_provisional is true; "
    "tier_audited_train_fraction is the fraction of the train models of the reference (the "
    "dataset, or the universe without a complete dataset) that the audit searched."
)
TIER_SENSITIVITY = (
    "fold_novel means that no alignment with max(qtmscore, ttmscore) >= fold_tm was found to an "
    "audited train model. Its sensitivity depends on: (1) coverage: train models outside the "
    "audited batches are never searched (train_coverage; provisional tiers); (2) the search: the "
    "rounds use Foldseek's 3Di prefilter, which can miss pairs with a TM-score >= 0.5, so the "
    "fold_novel candidates are checked without prefilter (fold_novel_check) unless "
    "fold_novel_search is prefilter; (3) the scores: Foldseek's TM-align mode (--tmalign-fast 1) "
    "on whole models, whose low-pLDDT tails lower the length-normalised TM-scores; (4) val is not "
    "searched against test."
)
PAIRS_NOTE = (
    "leakage_pairs.tsv and leak_pairs: the pairs at or above the threshold of their kind found in "
    "any round (sequence leaks, structural hits; search prefilter) or by the fold_novel check "
    "(structural hits; search exhaustive, round after the last audit round); enforced pairs moved "
    "their val/test cluster to train, the others are reported only."
)

Search = Callable[[pd.DataFrame, pd.DataFrame, int], pd.DataFrame]


def check_fractions(fractions: Sequence[float]) -> tuple[float, float, float]:
    values = tuple(float(value) for value in fractions)
    if (
        len(values) != 3
        or min(values) < 0
        or values[0] <= 0
        or not math.isclose(sum(values), 1.0, abs_tol=1e-9)
    ):
        raise ConfigurationError(
            f"fractions must be train val test >= 0, train > 0, summing to 1: {fractions}"
        )
    return values


def _bins(values: pd.Series, edges: Sequence[int]) -> np.ndarray:
    labels = [
        f"{low}+" if high is None else str(low) if high == low + 1 else f"{low}-{high - 1}"
        for low, high in zip(edges, (*edges[1:], None), strict=True)
    ]
    index = np.searchsorted(edges, values.to_numpy(), side="right") - 1
    if (index < 0).any():
        raise ValueError(f"value below the first bin {edges[0]}")
    return np.asarray(labels, dtype=object)[index]


def assign_clusters(clusters: pd.DataFrame, fractions: Sequence[float], seed: int) -> pd.DataFrame:
    """rep_id, cluster_size, rep_length, is_dark -> the same rows with the strata and split."""
    _, val, test = check_fractions(fractions)
    if clusters.rep_id.duplicated().any():
        raise ValueError("duplicate rep_id")
    if clusters[["cluster_size", "rep_length", "is_dark"]].isna().any().any():
        raise IntegrityError("null cluster size, representative length or is_dark")
    frame = clusters.assign(
        size_bin=_bins(clusters.cluster_size, SIZE_BINS),
        rep_length_bin=_bins(clusters.rep_length, REP_LENGTH_BINS),
    )
    frame["key"] = [hashlib.sha256(f"{seed}\t{rep_id}".encode()).hexdigest() for rep_id in frame.rep_id]
    frame = frame.sort_values(["size_bin", "rep_length_bin", "is_dark", "key"])
    strata = frame.groupby(["size_bin", "rep_length_bin", "is_dark"], sort=False)
    u = (strata.cumcount() + 0.5) / strata.rep_id.transform("size")
    frame["split"] = np.select([u < val, u < val + test], ["val", "test"], "train")
    return frame.drop(columns="key").sort_values("rep_id").reset_index(drop=True)


def read_clusters(con: duckdb.DuckDBPyConnection, universe: Path) -> pd.DataFrame:
    """One row per cluster of the universe; the view `universe` stays for later queries."""
    missing = sorted(set(UNIVERSE_COLUMNS) - set(pq.read_schema(universe).names))
    if missing:
        raise ConfigurationError(f"universe {universe} lacks columns {missing}")
    con.execute(f"CREATE VIEW universe AS SELECT * FROM read_parquet('{sql_path(universe)}')")
    clusters = con.execute("""
        SELECT rep_id, count(*) AS n_models, max(cluster_universe_size) AS cluster_size,
          CAST(coalesce(max(rep_length), median(model_length)) AS BIGINT) AS rep_length,
          max(is_dark) AS is_dark,
          count(DISTINCT cluster_universe_size) > 1 OR count(DISTINCT rep_length) > 1
            OR count(DISTINCT is_dark) > 1 AS inconsistent
        FROM universe GROUP BY rep_id""").df()
    if clusters.inconsistent.any():
        raise IntegrityError(
            f"{int(clusters.inconsistent.sum())} clusters with several sizes, "
            "representative lengths or is_dark values in the universe"
        )
    return clusters.drop(columns="inconsistent")


def _relative(path: Path | str, base: Path) -> str:
    """path relative to the directory base (with '..' when it lies outside), POSIX style."""
    return Path(os.path.relpath(Path(path).resolve(), base.resolve())).as_posix()


def dataset_batch_roots(path: Path) -> list[Path]:
    """The batch roots of a finalized dataset manifest. Its paths are relative to its directory
    (absolute in manifests of earlier versions): each batch's batch_root, or for manifests
    without it the batch above each training shard."""
    path = path.expanduser().resolve()
    document = json.loads(path.read_text(encoding="utf-8"))
    if document.get("dataset_schema_version") != DATASET_SCHEMA_VERSION:
        raise ConfigurationError(f"not an afdb dataset manifest: {path}")
    base = path.parent
    roots: dict[str, Path] = {}
    for batch in document.get("batches", []):
        if batch.get("batch_root") is None:
            continue
        root = (base / batch["batch_root"]).resolve()
        manifest = root / "batch_manifest.json"
        if not manifest.is_file() or (
            json.loads(manifest.read_text(encoding="utf-8")).get("batch_id") != batch["batch_id"]
        ):
            raise PreflightBlocked(f"no batch {batch['batch_id']} at {root} (dataset manifest {path})")
        roots.setdefault(batch["batch_id"], root)
    for shard in document["training_shards"]:
        if shard["batch_id"] in roots:
            continue
        for parent in (base / shard["path"]).resolve().parents:
            manifest = parent / "batch_manifest.json"
            if (
                manifest.is_file()
                and json.loads(manifest.read_text(encoding="utf-8")).get("batch_id") == shard["batch_id"]
            ):
                roots.setdefault(shard["batch_id"], parent)
                break
        else:
            raise PreflightBlocked(f"no batch {shard['batch_id']} above the training shard {shard['path']}")
    return list(roots.values())


def _cif_path(root: Path, model_id: str, version: str) -> str | None:
    path = raw_path(root / CIF_ROOT, model_id, version)
    return str(path) if path.is_file() else None


def load_batches(roots: Iterable[Path]) -> tuple[pd.DataFrame, list[dict[str, Any]], int]:
    """Active models of COMPLETE batches (model_id, rep_id, sequence, cif_path, batch_id), the
    batches and the number of models found in several batches (kept once, from the first)."""
    frames, batches, seen = [], [], set()
    for root in roots:
        root = Path(root).expanduser().resolve()
        if root in seen:
            continue
        seen.add(root)
        if not (root / "batch_manifest.json").is_file():
            raise PreflightBlocked(f"not a batch root (no batch_manifest.json): {root}")
        manifest = _read_batch_manifest(root / "batch_manifest.json")
        if manifest.get("status") != "COMPLETE":
            raise PreflightBlocked(f"batch is not COMPLETE: {root}")
        metadata_path = _resolve_under(root, manifest["metadata_parquet_path"], "metadata_parquet_path")
        training_path = _resolve_under(
            root, manifest["training_backbone_manifest_path"], "training_backbone_manifest_path"
        )
        shards = [
            (_resolve_under(training_path.parent, shard["path"], "training shard"), shard["sha256"])
            for shard in json.loads(training_path.read_text(encoding="utf-8"))["shards"]
        ]
        for path, expected in [
            (metadata_path, manifest["hashes"]["metadata_parquet"]),
            (training_path, manifest["hashes"]["training_backbone_manifest"]),
            *shards,
        ]:
            if sha256_file(path) != expected:
                raise IntegrityError(f"{path} changed since batch {manifest['batch_id']} was completed")
        metadata = pd.read_parquet(metadata_path, columns=["model_id", "model_version", "rep_id"])
        if universe_fingerprint(metadata.model_id) != manifest["active_universe"]:
            raise IntegrityError(f"active metadata of {root} does not match its active universe")
        sequences = pd.concat(
            [pd.read_parquet(path, columns=["model_id", "residue_letters_1"]) for path, _ in shards],
            ignore_index=True,
        )
        if sorted(sequences.model_id) != sorted(metadata.model_id):
            raise IntegrityError(f"training shards and active metadata of {root} hold other models")
        frame = metadata.merge(
            sequences.rename(columns={"residue_letters_1": "sequence"}), on="model_id", validate="one_to_one"
        )
        frame["batch_id"], frame["batch_root"] = manifest["batch_id"], str(root)
        frame["cif_path"] = [
            _cif_path(root, model_id, str(version))
            for model_id, version in zip(frame.model_id, frame.model_version, strict=True)
        ]
        frames.append(frame)
        batches.append(
            {
                "batch_id": manifest["batch_id"],
                "batch_root": str(root),
                "active_models": len(frame),
                "active_universe": manifest["active_universe"],
            }
        )
    if not frames:
        raise ConfigurationError("no batch to audit")
    models = pd.concat(frames, ignore_index=True)
    if models.sequence.isna().any() or (models.sequence.str.len() == 0).any():
        raise IntegrityError("audited models without a sequence in the training shards")
    repeated = models[models.model_id.duplicated(keep=False)]
    if (repeated.groupby("model_id")[["rep_id", "sequence"]].nunique() > 1).any().any():
        raise IntegrityError("a model in several batches has another rep_id or sequence")
    return models.drop_duplicates("model_id").reset_index(drop=True), batches, repeated.model_id.nunique()


def resolve_tool(executable: str, name: str, hint: str) -> dict[str, str]:
    path = shutil.which(executable)
    if path is None:
        raise PreflightBlocked(f"{name} executable not found: {executable!r} ({hint})")
    result = subprocess.run([path, "version"], capture_output=True, text=True)
    if result.returncode != 0:
        raise PreflightBlocked(f"{name} at {path} does not run: {result.stderr.strip()[-500:]}")
    return {"path": path, "version": result.stdout.strip()}


def _tool_record(tool: dict[str, str]) -> dict[str, str]:
    """The manifest's record of a tool: its name and version, not the path on this machine."""
    return {"executable": Path(tool["path"]).name, "version": tool["version"]}


def _run(command: list[str], name: str) -> None:
    result = subprocess.run(command, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeFailure(
            f"{name} failed with exit code {result.returncode}: {' '.join(command)}\n"
            f"{(result.stderr or result.stdout)[-2000:]}"
        )


def _read_hits(path: Path, columns: list[str]) -> pd.DataFrame:
    if path.stat().st_size == 0:
        return pd.DataFrame(
            {
                column: pd.Series(dtype=object if column in ("query", "target") else float)
                for column in columns
            }
        )
    return pd.read_csv(path, sep="\t", header=None, names=columns, dtype={"query": str, "target": str})


def _best(hits: pd.DataFrame) -> pd.DataFrame:
    """One row per (query, target): a leaking alignment if any, else its best scoring one."""
    hits = hits.sort_values(["query", "target", "leak", "score"], ascending=[True, True, False, False])
    return hits.drop_duplicates(["query", "target"]).reset_index(drop=True)


def _concat(frames: list[pd.DataFrame], columns: list[str]) -> pd.DataFrame:
    frames = [frame for frame in frames if not frame.empty]
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=columns)


def sequence_hits(hits: pd.DataFrame, *, seq_id: float, seq_cov: float) -> pd.DataFrame:
    """MMseqs2 rows (query, target, identity, qcov, tcov) -> one row per pair, with score
    (identity) and leak: fident >= seq_id and max(qcov, tcov) >= seq_cov (SEQUENCE_RULE)."""
    leak = (hits.identity >= seq_id) & (np.maximum(hits.qcov, hits.tcov) >= seq_cov)
    return _best(hits.assign(score=hits.identity, leak=leak))


def structure_hits(hits: pd.DataFrame, *, tm: float) -> pd.DataFrame:
    """Foldseek rows (query, target, qtmscore, ttmscore) -> one row per pair, with score
    (max(qtmscore, ttmscore)) and leak: a structural hit, score >= tm (STRUCTURE_RULE)."""
    score = np.maximum(hits.qtmscore, hits.ttmscore)
    return _best(hits.assign(score=score, leak=score >= tm))


def sequence_search(
    tool: str,
    queries: pd.DataFrame,
    targets: pd.DataFrame,
    work: Path,
    *,
    threads: int,
    seq_id: float,
    seq_cov: float,
) -> pd.DataFrame:
    """Every significant MMseqs2 hit of the queries against the targets (sequence_hits)."""
    work.mkdir(parents=True)
    for name, frame in (("query", queries), ("target", targets)):
        with open(work / f"{name}.fasta", "w", encoding="utf-8") as handle:
            for model_id, sequence in zip(frame.model_id, frame.sequence, strict=True):
                handle.write(f">{model_id}\n{sequence}\n")
    out = work / "hits.tsv"
    _run(
        [
            tool,
            "easy-search",
            str(work / "query.fasta"),
            str(work / "target.fasta"),
            str(out),
            str(work / "tmp"),
            *MMSEQS_ARGS,
            "--threads",
            str(threads),
            "--format-output",
            "query,target,fident,qcov,tcov",
            "-v",
            "1",
        ],
        "MMseqs2",
    )
    hits = _read_hits(out, ["query", "target", "identity", "qcov", "tcov"])
    return sequence_hits(hits, seq_id=seq_id, seq_cov=seq_cov)


def structure_search(
    tool: str,
    queries: pd.DataFrame,
    targets: pd.DataFrame,
    work: Path,
    *,
    threads: int,
    tm: float,
    exhaustive: bool = False,
) -> pd.DataFrame:
    """Every Foldseek TM-align alignment of the queries against the targets (structure_hits):
    after the 3Di prefilter (FOLDSEEK_ARGS), or of every pair (exhaustive:
    FOLDSEEK_EXHAUSTIVE_ARGS, --max-seqs the number of targets)."""
    arguments = (
        [*FOLDSEEK_EXHAUSTIVE_ARGS, "--max-seqs", str(max(len(targets), 1))]
        if exhaustive
        else list(FOLDSEEK_ARGS)
    )
    names = {}
    for prefix, frame in (("q", queries), ("t", targets)):
        (work / prefix).mkdir(parents=True)
        for index, (model_id, path) in enumerate(zip(frame.model_id, frame.cif_path, strict=True)):
            suffix = ".cif.gz" if str(path).endswith(".gz") else ".cif"
            (work / prefix / f"{prefix}{index}{suffix}").symlink_to(path)
            names[f"{prefix}{index}"] = model_id
    out = work / "hits.tsv"
    _run(
        [
            tool,
            "easy-search",
            str(work / "q"),
            str(work / "t"),
            str(out),
            str(work / "tmp"),
            *arguments,
            "--threads",
            str(threads),
            "--format-output",
            "query,target,qtmscore,ttmscore",
            "-v",
            "1",
        ],
        "Foldseek",
    )
    hits = _read_hits(out, ["query", "target", "qtmscore", "ttmscore"])
    # Entries are named after the links, plus _<chain> for multi-chain models.
    for column in ("query", "target"):
        hits[column] = hits[column].str.extract(r"^([qt]\d+)", expand=False).map(names)
    if hits[["query", "target"]].isna().any().any():
        raise RuntimeFailure("Foldseek returned entries that are not audited models")
    return structure_hits(hits, tm=tm)


def resolve_leaks(
    models: pd.DataFrame,
    splits: dict[str, str],
    searches: dict[str, Search],
    max_rounds: int,
    *,
    enforce: Collection[str],
) -> dict[str, Any]:
    """Move val/test clusters with an enforced leak to train until a round moves nothing
    (RESOLUTION_RULE).

    `models` holds model_id and rep_id plus what the searches read; `splits` (rep_id -> split)
    is updated in place. A search returns its hits of val/test queries against train targets,
    one row per (query, target) with score and leak (the pair passes the threshold of its kind).
    The leaks of the `enforce` kinds move clusters; every hit is returned (hits) to measure the
    similarity to train of what stays in val/test (similarity_to_train).
    """
    if not set(enforce) <= set(searches):
        raise ValueError(f"enforced kinds without a search: {sorted(set(enforce) - set(searches))}")
    rep_of = models.set_index("model_id").rep_id
    targets = models[models.rep_id.map(splits) == "train"]
    hits, moved, rounds, converged = [], [], [], False
    for number in range(1, max_rounds + 1):
        queries = models[models.rep_id.map(splits).isin(HELD_OUT)]
        if queries.empty or targets.empty:
            converged = True
            break
        started = time.monotonic()
        found = _concat(
            [search(queries, targets, number).assign(kind=kind) for kind, search in searches.items()],
            ["query", "target", "score", "leak", "kind"],
        )
        if not (found["query"].isin(queries.model_id).all() and found.target.isin(targets.model_id).all()):
            raise RuntimeFailure(f"round {number}: a search returned a pair outside its queries or targets")
        found = found.assign(
            round=number,
            search="prefilter",
            enforced=found.kind.isin(enforce),
            leak=found.leak.astype(bool),
            query_rep_id=found["query"].map(rep_of),
            target_rep_id=found.target.map(rep_of),
        )
        found["query_split"] = found.query_rep_id.map(splits)
        pairs = found.loc[found.leak]
        enforced = pairs.loc[pairs.enforced]
        for rep_id, group in enforced.groupby("query_rep_id"):
            best = group.sort_values("score", ascending=False).iloc[0]
            moved.append(
                {
                    "rep_id": rep_id,
                    "from_split": splits[rep_id],
                    "round": number,
                    "kinds": ",".join(sorted(group.kind.unique())),
                    "leak_pairs": len(group),
                    "example_query": best["query"],
                    "example_target": best.target,
                    "example_kind": best.kind,
                    "example_score": best.score,
                }
            )
        leaking = sorted(enforced.query_rep_id.unique())
        rounds.append(
            {
                "round": number,
                "query_models": len(queries),
                "target_models": len(targets),
                "hits": {kind: int((found.kind == kind).sum()) for kind in searches},
                "leak_pairs": {kind: int((pairs.kind == kind).sum()) for kind in searches},
                "leaking_models": {
                    kind: int(pairs["query"][pairs.kind == kind].nunique()) for kind in searches
                },
                "moved_clusters": len(leaking),
                "moved_models": int(queries.rep_id.isin(leaking).sum()),
                "seconds": round(time.monotonic() - started, 1),
            }
        )
        print(
            f"afdb split: round {number}: {len(queries)} val/test against {len(targets)} train models, "
            f"{rounds[-1]['leak_pairs']} pairs over threshold, {len(leaking)} clusters moved "
            f"({'+'.join(enforce)} enforced)",
            file=sys.stderr,
        )
        hits.append(found)
        if not leaking:
            converged = True
            break
        splits.update(dict.fromkeys(leaking, "train"))
        targets = models[models.rep_id.isin(leaking)]
    columns = [*PAIR_COLUMNS, "leak"]
    hits = _concat(hits, columns).reindex(columns=columns)
    hits = hits.astype(
        {**dict.fromkeys(SCORE_COLUMNS, float), "round": "int64", "leak": bool, "enforced": bool}
    )
    return {
        "hits": hits,
        "pairs": hits.loc[hits.leak, PAIR_COLUMNS].reset_index(drop=True),
        "moved": pd.DataFrame(moved, columns=MOVED_COLUMNS),
        "rounds": rounds,
        "converged": converged,
    }


def fold_novel_candidates(
    models: pd.DataFrame, splits: dict[str, str], hits: pd.DataFrame, fold_tm: float
) -> pd.DataFrame:
    """The audited models of the val/test clusters without a structural hit >= fold_tm in `hits`
    (the clusters the tiers would call fold_novel)."""
    held = models[models.rep_id.map(splits).isin(HELD_OUT)]
    structure = hits[(hits.kind == "structure") & hits["query"].isin(held.model_id)]
    reached = set(structure.loc[structure.score >= fold_tm, "query"].map(models.set_index("model_id").rep_id))
    return held[~held.rep_id.isin(reached)]


def check_fold_novel(
    models: pd.DataFrame,
    splits: dict[str, str],
    result: dict[str, Any],
    search: Callable[[pd.DataFrame, pd.DataFrame], pd.DataFrame],
    fold_tm: float,
) -> dict[str, Any]:
    """The fold_novel check (FOLD_NOVEL_CHECK_RULE): `search` (exhaustive) of the candidates of
    fold_novel_candidates against every train model; its alignments are added to the hits and
    pairs of `result` (search exhaustive, never enforced, round after the last one). Returns
    the summary for the manifest, with the rep_ids searched ("clusters")."""
    started = time.monotonic()
    candidates = fold_novel_candidates(models, splits, result["hits"], fold_tm)
    targets = models[models.rep_id.map(splits) == "train"]
    summary: dict[str, Any] = {
        "candidate_clusters": int(candidates.rep_id.nunique()),
        "candidate_models": len(candidates),
        "target_models": len(targets),
        "clusters": set(),
    }
    if candidates.empty or targets.empty:
        return {**summary, "ran": False, "hits": 0, "hits_at_fold_tm": 0, "seconds": 0.0}
    found = search(candidates, targets)
    if not (found["query"].isin(candidates.model_id).all() and found.target.isin(targets.model_id).all()):
        raise RuntimeFailure("the fold_novel check returned a pair outside its queries or targets")
    rep_of = models.set_index("model_id").rep_id
    found = found.assign(
        round=len(result["rounds"]) + 1,
        kind="structure",
        search="exhaustive",
        enforced=False,
        leak=found.leak.astype(bool),
        query_rep_id=found["query"].map(rep_of),
        target_rep_id=found.target.map(rep_of),
    )
    found["query_split"] = found.query_rep_id.map(splits)
    columns = [*PAIR_COLUMNS, "leak"]
    hits = _concat([result["hits"], found.reindex(columns=columns)], columns).astype(result["hits"].dtypes)
    result["hits"] = hits
    result["pairs"] = hits.loc[hits.leak, PAIR_COLUMNS].reset_index(drop=True)
    reached = found.loc[found.score >= fold_tm, "query_rep_id"]
    print(
        f"afdb split: fold_novel check: {len(candidates)} models of {summary['candidate_clusters']} "
        f"candidate clusters against {len(targets)} train models without prefilter, "
        f"{reached.nunique()} clusters with a hit >= fold_tm",
        file=sys.stderr,
    )
    return {
        **summary,
        "ran": True,
        "clusters": set(candidates.rep_id),
        "hits": len(found),
        "hits_at_fold_tm": int((found.score >= fold_tm).sum()),
        "clusters_with_hit_at_fold_tm": int(reached.nunique()),
        "seconds": round(time.monotonic() - started, 1),
    }


def similarity_to_train(
    models: pd.DataFrame, splits: dict[str, str], hits: pd.DataFrame, *, tm: float, structure: bool
) -> pd.DataFrame:
    """The best hits to train of every audited model of a val/test cluster, by model_id
    (MEASUREMENT_RULE); `hits` are those of resolve_leaks."""
    held = pd.Index(models.model_id[models.rep_id.map(splits).isin(HELD_OUT)], name="model_id")
    hits = hits.loc[hits["query"].isin(held)]
    # A model moved to train never comes back: the targets of the remaining queries are train.
    if not hits.target.map(models.set_index("model_id").rep_id).map(splits).eq("train").all():
        raise RuntimeFailure("a hit of a val/test model has a target outside train")
    sequence = hits.loc[hits.kind == "sequence"]
    sequence = (
        sequence.assign(coverage=np.maximum(sequence.qcov, sequence.tcov))
        .sort_values(["query", "score", "coverage", "target"], ascending=[True, False, False, True])
        .drop_duplicates("query")
        .set_index("query")
    )
    structure_ = hits.loc[hits.kind == "structure"]
    # On equal scores the round (prefilter) alignment comes first: exhaustive only when the
    # fold_novel check found a higher score.
    structure_ = (
        structure_.assign(order=(structure_.search != "prefilter").astype(int))
        .sort_values(["query", "score", "order", "target"], ascending=[True, False, True, True])
        .drop_duplicates("query")
        .set_index("query")
    )
    out = pd.DataFrame(index=held)
    for column, frame, source in (
        ("seq_max_id_to_train", sequence, "score"),
        ("seq_best_qcov", sequence, "qcov"),
        ("seq_best_tcov", sequence, "tcov"),
        ("seq_best_target", sequence, "target"),
        ("struct_max_tm_to_train", structure_, "score"),
        ("struct_best_qtm", structure_, "qtmscore"),
        ("struct_best_ttm", structure_, "ttmscore"),
        ("struct_best_target", structure_, "target"),
        ("struct_best_search", structure_, "search"),
    ):
        out[column] = frame[source].reindex(held).to_numpy()
    out["struct_hit_to_train"] = (
        (out.struct_max_tm_to_train >= tm) if structure else pd.Series(pd.NA, index=held)
    ).astype("boolean")
    return out


def assign_tiers(clusters: pd.DataFrame, models: pd.DataFrame, fold_tm: float) -> pd.DataFrame:
    """Clusters (rep_id, split, audited) and audited models (rep_id, struct_max_tm_to_train) ->
    per cluster the max struct_max_tm_to_train of its audited models (val/test clusters only),
    val_tier and test_tier (TIER_RULE), in the order of `clusters`."""
    best = models.groupby("rep_id").struct_max_tm_to_train.max()
    held = clusters.split.isin(HELD_OUT)
    out = pd.DataFrame(
        {
            "rep_id": clusters.rep_id,
            "struct_max_tm_to_train": clusters.rep_id.map(best).where(held).astype(float),
        }
    )
    tier = pd.Series(
        np.where(
            ~clusters.audited.astype(bool),
            "unaudited",
            np.where(out.struct_max_tm_to_train >= fold_tm, "seq_novel", "fold_novel"),
        ),
        index=clusters.index,
        dtype=object,
    )
    for name in HELD_OUT:
        out[f"{name}_tier"] = tier.where(clusters.split == name, None)
    return out


def _fraction(part: int, whole: int) -> float | None:
    return round(part / whole, 10) if whole else None


def train_coverage(
    models: pd.DataFrame, universe_counts: dict[str, Any], dataset: dict[str, Any] | None
) -> dict[str, Any]:
    """How much of the train set the audit searched: audited train models and clusters against
    the train models and clusters of the universe and, with a dataset manifest, whether every
    active model of the dataset was audited (scope dataset) or not (scope audited_batches).
    `models` are the audited models with their final split and batch_id."""
    train = models.split == "train"
    coverage: dict[str, Any] = {
        "audited_train_models": int(train.sum()),
        "audited_train_clusters": int(models.rep_id[train].nunique()),
        "universe_train_models": int(universe_counts["models"]["final"]["train"]),
        "universe_train_clusters": int(universe_counts["clusters"]["final"]["train"]),
    }
    coverage["universe_train_model_fraction"] = _fraction(
        coverage["audited_train_models"], coverage["universe_train_models"]
    )
    coverage["universe_train_cluster_fraction"] = _fraction(
        coverage["audited_train_clusters"], coverage["universe_train_clusters"]
    )
    coverage["dataset"] = None
    complete = False
    if dataset is not None:
        ids = {item["batch_id"] for item in [*dataset.get("batches", []), *dataset["training_shards"]]}
        in_dataset = models.batch_id.isin(ids)
        active = dataset.get("global_active_universe") or {}
        complete = universe_fingerprint(models.model_id[in_dataset]) == active
        coverage["dataset"] = {
            "active_models": active.get("model_count"),
            "audited_active_models": int(in_dataset.sum()),
            "complete": complete,
            "audited_train_models": int((in_dataset & train).sum()),
            "audited_train_clusters": int(models.rep_id[in_dataset & train].nunique()),
        }
    coverage["scope"] = TIER_SCOPES[0] if complete else TIER_SCOPES[1]
    # The fraction of the reference train set searched: all of the dataset's when it is complete,
    # else that of the universe's train models.
    coverage["reference"] = "dataset" if complete else "universe"
    coverage["audited_train_fraction"] = 1.0 if complete else coverage["universe_train_model_fraction"]
    return coverage


def tier_context(
    clusters: pd.DataFrame, coverage: dict[str, Any], checked: Collection[str], searched: bool
) -> dict[str, pd.Series]:
    """TIER_CONTEXT_COLUMNS of every cluster with a tier (TIER_RULE): the search a fold_novel or
    seq_novel tier rests on (exhaustive for the clusters of the fold_novel check, else prefilter,
    none when there was no train model to search), the scope, provisional and the audited
    fraction of the reference train set; null for the other clusters."""
    tier = clusters.val_tier.combine_first(clusters.test_tier)
    held = tier.notna()
    novelty = tier.isin(TIERS[:2])
    search = np.select(
        [novelty & clusters.rep_id.isin(set(checked)), novelty & searched, novelty],
        ["exhaustive", "prefilter", "none"],
        default=None,
    )
    provisional = coverage["scope"] != "dataset"
    return {
        "tier_search": pd.Series(search, index=clusters.index, dtype=object),
        "tier_scope": pd.Series(coverage["scope"], index=clusters.index, dtype=object).where(held, None),
        "tier_provisional": pd.Series(provisional, index=clusters.index, dtype="boolean").where(held, pd.NA),
        "tier_audited_train_fraction": pd.Series(
            coverage["audited_train_fraction"], index=clusters.index, dtype=float
        ).where(held),
    }


def _counts(frame: pd.DataFrame, column: str, weight: str | None = None) -> dict[str, int]:
    grouped = frame.groupby(column)[weight].sum() if weight else frame.groupby(column).size()
    return {split: int(grouped.get(split, 0)) for split in SPLITS}


def _before_after(frame: pd.DataFrame, weight: str | None = None) -> dict[str, dict[str, int]]:
    return {"initial": _counts(frame, "initial_split", weight), "final": _counts(frame, "split", weight)}


def _summary(values: pd.Series) -> dict[str, Any]:
    """Models, models without a hit, quantiles and histogram (SUMMARY_EDGES) of a similarity."""
    present = values.dropna().astype(float)
    labels = [
        f"[0, {SUMMARY_EDGES[0]})",
        *(f"[{low}, {high})" for low, high in zip(SUMMARY_EDGES, SUMMARY_EDGES[1:], strict=False)),
        f"[{SUMMARY_EDGES[-1]}, 1]",
    ]
    index = np.searchsorted(SUMMARY_EDGES, present.to_numpy(), side="right")
    quantiles = {
        name: round(float(present.quantile(q)), 4)
        for name, q in (("min", 0.0), ("q25", 0.25), ("median", 0.5), ("q75", 0.75), ("max", 1.0))
    }
    return {
        "models": len(values),
        "no_hit": int(values.isna().sum()),
        "quantiles": quantiles if len(present) else None,
        "histogram": {label: int((index == i).sum()) for i, label in enumerate(labels)},
    }


def _tier_counts(clusters: pd.DataFrame, models: pd.DataFrame, column: str) -> dict[str, dict[str, int]]:
    tiers = clusters[column]
    return {
        "clusters": {tier: int((tiers == tier).sum()) for tier in TIERS},
        "universe_models": {tier: int(clusters.n_models[tiers == tier].sum()) for tier in TIERS},
        "audited_models": {tier: int((models[column] == tier).sum()) for tier in TIERS[:2]},
    }


def _write(path: Path, frame: pd.DataFrame) -> None:
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        if path.suffix == ".parquet":
            pq.write_table(pa.Table.from_pandas(frame, preserve_index=False), temporary, compression="zstd")
        else:
            frame.to_csv(temporary, sep="\t", index=False, na_rep="")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def run_split(
    universe: Path,
    out: Path,
    *,
    batch_roots: Sequence[Path] = (),
    dataset_manifest: Path | None = None,
    fractions: Sequence[float] = DEFAULT_FRACTIONS,
    seed: int = DEFAULT_SEED,
    seq_id: float = DEFAULT_SEQ_ID,
    seq_cov: float = DEFAULT_SEQ_COV,
    tm: float = DEFAULT_TM,
    fold_tm: float = DEFAULT_FOLD_TM,
    structure_action: str = DEFAULT_STRUCTURE_ACTION,
    fold_novel_search: str = DEFAULT_FOLD_NOVEL_SEARCH,
    mmseqs: str = "mmseqs",
    foldseek: str = "foldseek",
    threads: int = 8,
    structure_audit: bool = True,
    max_rounds: int = DEFAULT_MAX_ROUNDS,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Assign the clusters of `universe`, audit the batches if any, write the outputs to `out`."""
    started = time.monotonic()
    fractions = check_fractions(fractions)
    for name, value in (("seq_id", seq_id), ("seq_cov", seq_cov), ("tm", tm), ("fold_tm", fold_tm)):
        if not 0.0 <= value <= 1.0:
            raise ConfigurationError(f"{name} must be in [0, 1]: {value}")
    if structure_action not in STRUCTURE_ACTIONS:
        raise ConfigurationError(f"structure_action must be one of {STRUCTURE_ACTIONS}: {structure_action!r}")
    if fold_novel_search not in FOLD_NOVEL_SEARCHES:
        raise ConfigurationError(
            f"fold_novel_search must be one of {FOLD_NOVEL_SEARCHES}: {fold_novel_search!r}"
        )
    if structure_action == "enforce" and not structure_audit:
        raise ConfigurationError(
            "structure_action enforce needs the structure audit (drop --no-structure-audit)"
        )
    enforce = ("sequence", "structure") if structure_action == "enforce" else ("sequence",)
    universe, out = universe.expanduser().resolve(), out.expanduser().resolve()
    if not universe.is_file():
        raise PreflightBlocked(f"universe not found: {universe}")
    # The batches of the dataset first: a model also in another batch counts as the dataset's.
    dataset, dataset_roots = None, []
    if dataset_manifest:
        dataset_manifest = dataset_manifest.expanduser().resolve()
        dataset_roots = dataset_batch_roots(dataset_manifest)
        dataset = json.loads(dataset_manifest.read_text(encoding="utf-8"))
    roots = [*dataset_roots, *batch_roots]
    audit = bool(roots)
    names = [CLUSTER_SPLIT, MANIFEST] + ([MODEL_SPLIT, LEAKAGE_PAIRS, MOVED_CLUSTERS] if audit else [])
    existing = [str(out / name) for name in names if (out / name).exists()]
    if existing:
        raise PreflightBlocked(f"outputs already exist: {existing}")
    tools: dict[str, dict[str, str]] = {}
    if audit:
        tools["sequence"] = resolve_tool(mmseqs, "MMseqs2", "pass --mmseqs PATH")
        if structure_audit:
            tools["structure"] = resolve_tool(
                foldseek, "Foldseek", "pass --foldseek PATH or --no-structure-audit"
            )
        models, batches, repeated = load_batches(roots)
        no_cif = models.cif_path.isna()
        if structure_audit and no_cif.any():
            raise PreflightBlocked(
                f"{int(no_cif.sum())} audited models have no CIF under {CIF_ROOT}, "
                f"e.g. {models.model_id[no_cif].iloc[0]}: the "
                "structure audit needs them (or --no-structure-audit)"
            )
    with duckdb.connect() as con:
        con.execute(f"SET threads={int(threads)}")
        clusters = read_clusters(con, universe)
        fingerprint = _fingerprint(con, "universe")
        if audit:
            con.register("audited", models[["model_id"]])
            known = con.execute("SELECT model_id, rep_id FROM universe JOIN audited USING (model_id)").df()
    stored = (pq.read_schema(universe).metadata or {}).get(UNIVERSE_KEY)
    if stored is not None and json.loads(stored) != fingerprint:
        raise IntegrityError(
            f"universe {universe} does not match its stored {UNIVERSE_KEY.decode()} fingerprint"
        )
    clusters = assign_clusters(clusters, fractions, seed).rename(columns={"split": "initial_split"})
    splits = dict(zip(clusters.rep_id, clusters.initial_split, strict=True))
    document: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "created_at": utc_now(),
        "status": "DRY_RUN" if dry_run else None,
        # Paths relative to the output directory (out): the manifest holds none of this machine.
        "paths_relative_to": "the directory of this manifest",
        "universe": {
            "path": _relative(universe, out),
            "fingerprint": fingerprint,
            "fingerprint_stored": stored is not None,
            "clusters": len(clusters),
            "models": int(clusters.n_models.sum()),
        },
        "assignment": {
            "rule": ASSIGNMENT_RULE,
            "seed": seed,
            "fractions": dict(zip(SPLITS, fractions, strict=True)),
            "size_bins": list(SIZE_BINS),
            "rep_length_bins": list(REP_LENGTH_BINS),
            "strata": int(clusters.groupby(["size_bin", "rep_length_bin", "is_dark"]).ngroups),
        },
        "audit": None,
        "tiers": None,
    }
    if audit:
        # Models of another universe build are mapped to their cluster by rep_id.
        known = known.set_index("model_id").rep_id
        models["in_universe"] = models.model_id.isin(known.index)
        conflicting = models.in_universe & (models.model_id.map(known) != models.rep_id)
        if conflicting.any():
            raise IntegrityError(
                f"{int(conflicting.sum())} audited models have another rep_id in the universe, "
                f"e.g. {models.model_id[conflicting].iloc[0]}"
            )
        outside = ~models.rep_id.isin(clusters.rep_id)
        if outside.any():
            raise IntegrityError(
                f"{int(outside.sum())} audited models belong to clusters outside the universe, "
                f"e.g. {models.model_id[outside].iloc[0]} ({models.rep_id[outside].iloc[0]})"
            )
        document["audit"] = {
            "batches": [{**batch, "batch_root": _relative(batch["batch_root"], out)} for batch in batches],
            "dataset_manifest": _relative(dataset_manifest, out) if dataset_manifest else None,
            "audited_models": len(models),
            "audited_clusters": int(models.rep_id.nunique()),
            "models_in_several_batches": int(repeated),
            "models_not_in_universe_mapped_by_rep_id": int((~models.in_universe).sum()),
            "sequence": {
                "rule": SEQUENCE_RULE,
                "action": "enforce",
                "seq_id": seq_id,
                "seq_cov": seq_cov,
                "identity": "fident",
                "coverage": "max(qcov, tcov)",
                **{key: NORMALISATIONS[key] for key in ("fident", "qcov", "tcov")},
                **_tool_record(tools["sequence"]),
                "arguments": list(MMSEQS_ARGS),
            },
            "structure": (
                {
                    "rule": STRUCTURE_RULE,
                    "action": structure_action,
                    "tm": tm,
                    "tm_score": "max(qtmscore, ttmscore)",
                    **{key: NORMALISATIONS[key] for key in ("qtmscore", "ttmscore")},
                    **_tool_record(tools["structure"]),
                    "arguments": list(FOLDSEEK_ARGS),
                    "fold_novel_check": {
                        "rule": FOLD_NOVEL_CHECK_RULE,
                        "search": fold_novel_search,
                        "arguments": (
                            [*FOLDSEEK_EXHAUSTIVE_ARGS, "--max-seqs", "<number of train models>"]
                            if fold_novel_search == "exhaustive"
                            else None
                        ),
                    },
                }
                if structure_audit
                else {"enabled": False}
            ),
            "resolution": RESOLUTION_RULE,
            "enforced": list(enforce),
            "pairs": PAIRS_NOTE,
            "max_rounds": max_rounds,
            "threads": threads,
        }
        structure_note = (
            "not enforced: measured per model (struct_max_tm_to_train, struct_hit_to_train)"
            if structure_action == "report"
            else "enforced: no structural hit to train at tm found by the rounds either (the fold_novel "
            "check reports, without enforcing, the ones only it finds)"
        )
        document["tiers"] = (
            {
                "main": (
                    "val and test as a whole (counts): whole Foldseek clusters, no sequence leak to train "
                    f"(enforced); structural similarity to train {structure_note}"
                ),
                "novel_fold": (
                    "the fold_novel clusters of test (test_tier) and of val (val_tier): no audited "
                    "model with a structural hit at fold_tm to an audited train model; seq_novel "
                    "clusters are in the main tier only, unaudited ones were not checked. Relative to "
                    "the audited train models only: final for the dataset when scope is dataset, "
                    "provisional otherwise (train_coverage)"
                ),
                "rule": TIER_RULE,
                "sensitivity": TIER_SENSITIVITY,
                "fold_novel_search": fold_novel_search,
                "fold_tm": fold_tm,
                "tm_score": "max(qtmscore, ttmscore)",
                **{key: NORMALISATIONS[key] for key in ("qtmscore", "ttmscore")},
                "values": list(TIERS),
            }
            if structure_audit
            else {"enabled": False}
        )
    if dry_run:
        document["counts"] = {
            "universe_clusters": _counts(clusters, "initial_split"),
            "universe_models": _counts(clusters, "initial_split", "n_models"),
        }
        return document
    out.mkdir(parents=True, exist_ok=True)
    if audit:
        with tempfile.TemporaryDirectory(prefix=".afdb-split-", dir=out) as work:
            work = Path(work)
            searches: dict[str, Search] = {
                "sequence": lambda q, t, n: sequence_search(
                    tools["sequence"]["path"],
                    q,
                    t,
                    work / f"round{n}-sequence",
                    threads=threads,
                    seq_id=seq_id,
                    seq_cov=seq_cov,
                )
            }
            if structure_audit:
                searches["structure"] = lambda q, t, n: structure_search(
                    tools["structure"]["path"], q, t, work / f"round{n}-structure", threads=threads, tm=tm
                )
            result = resolve_leaks(models, splits, searches, max_rounds, enforce=enforce)
            check: dict[str, Any] = {"ran": False, "clusters": set()}
            if structure_audit and fold_novel_search == "exhaustive":
                check = check_fold_novel(
                    models,
                    splits,
                    result,
                    lambda q, t: structure_search(
                        tools["structure"]["path"],
                        q,
                        t,
                        work / "fold-novel-check",
                        threads=threads,
                        tm=tm,
                        exhaustive=True,
                    ),
                    fold_tm,
                )
    clusters["split"] = clusters.rep_id.map(splits)
    columns = [
        "rep_id",
        "split",
        "initial_split",
        "size_bin",
        "rep_length_bin",
        "is_dark",
        "cluster_size",
        "rep_length",
        "n_models",
    ]
    counts: dict[str, Any] = {
        "universe": {"clusters": _before_after(clusters), "models": _before_after(clusters, "n_models")}
    }
    paths = [out / CLUSTER_SPLIT]
    if audit:
        clusters["audited"] = clusters.rep_id.isin(models.rep_id)
        moved_round = result["moved"].set_index("rep_id")["round"]
        clusters["moved_round"] = clusters.rep_id.map(moved_round).astype("Int64")
        models["split"] = models.rep_id.map(splits)
        models["initial_split"] = models.rep_id.map(clusters.set_index("rep_id").initial_split)
        models = models.join(
            similarity_to_train(models, splits, result["hits"], tm=tm, structure=structure_audit),
            on="model_id",
        )
        models["struct_hit_to_train"] = models.struct_hit_to_train.astype("boolean")
        if structure_audit:
            tiers = assign_tiers(clusters, models, fold_tm)
            clusters = clusters.assign(
                **{column: tiers[column] for column in tiers.columns if column != "rep_id"}
            )
        else:
            clusters = clusters.assign(struct_max_tm_to_train=np.nan, val_tier=None, test_tier=None)
        coverage = train_coverage(models, counts["universe"], dataset)
        clusters = clusters.assign(
            **tier_context(clusters, coverage, check["clusters"], bool(result["rounds"]))
        )
        tier_of = clusters.set_index("rep_id")
        for column in ("val_tier", "test_tier", "tier_provisional"):
            models[column] = models.rep_id.map(tier_of[column])
        columns += [
            "audited",
            "moved_round",
            "struct_max_tm_to_train",
            "val_tier",
            "test_tier",
            *TIER_CONTEXT_COLUMNS,
        ]
        model_split = models[
            [
                "model_id",
                "rep_id",
                "split",
                "initial_split",
                "in_universe",
                "batch_id",
                "batch_root",
                *SIMILARITY_COLUMNS,
                "val_tier",
                "test_tier",
                "tier_provisional",
            ]
        ]
        # batch_root relative to the output directory, as in the manifest.
        roots = {root: _relative(root, out) for root in model_split.batch_root.unique()}
        model_split = model_split.assign(batch_root=model_split.batch_root.map(roots))
        _write(out / MODEL_SPLIT, model_split.sort_values("model_id"))
        _write(out / LEAKAGE_PAIRS, result["pairs"].sort_values(["round", "kind", "query", "target"]))
        _write(out / MOVED_CLUSTERS, result["moved"].sort_values(["round", "rep_id"]))
        paths += [out / MODEL_SPLIT, out / LEAKAGE_PAIRS, out / MOVED_CLUSTERS]
        pairs = result["pairs"]
        counts["audited"] = {
            "clusters": _before_after(clusters[clusters.audited]),
            "models": _before_after(models),
        }
        document["audit"].update(
            {
                "rounds": result["rounds"],
                "rounds_run": len(result["rounds"]),
                "converged": result["converged"],
                "leak_pairs": {kind: int((pairs.kind == kind).sum()) for kind in ("sequence", "structure")},
                "leaking_models": {
                    kind: int(pairs["query"][pairs.kind == kind].nunique())
                    for kind in ("sequence", "structure")
                },
                "moved_clusters": len(result["moved"]),
                "moved_models": int(models.rep_id.isin(result["moved"].rep_id).sum()),
                "similarity": {
                    "rule": MEASUREMENT_RULE,
                    "complete": result["converged"],
                    **{
                        name: {
                            "models": int((models.split == name).sum()),
                            "struct_hit_to_train": (
                                int(models.struct_hit_to_train[models.split == name].sum())
                                if structure_audit
                                else None
                            ),
                            "struct_max_tm_to_train": (
                                _summary(models.struct_max_tm_to_train[models.split == name])
                                if structure_audit
                                else None
                            ),
                            "seq_max_id_to_train": _summary(models.seq_max_id_to_train[models.split == name]),
                        }
                        for name in HELD_OUT
                    },
                },
            }
        )
        if structure_audit:
            document["tiers"]["counts"] = {
                name: _tier_counts(clusters, models, f"{name}_tier") for name in HELD_OUT
            }
            tier = clusters.val_tier.combine_first(clusters.test_tier)
            document["tiers"].update(
                {
                    "scope": coverage["scope"],
                    "provisional": coverage["scope"] != "dataset",
                    "train_coverage": coverage,
                    "fold_novel_check": {key: value for key, value in check.items() if key != "clusters"},
                    # Clusters per tier by the search the tier rests on (tier_search).
                    "searches": {
                        name: {
                            search: int(((tier == name) & (clusters.tier_search == search)).sum())
                            for search in ("exhaustive", "prefilter", "none")
                        }
                        for name in TIERS[:2]
                    },
                }
            )
    _write(out / CLUSTER_SPLIT, clusters[columns])
    document["status"] = "ASSIGNED" if not audit else "AUDITED" if result["converged"] else "NOT_CONVERGED"
    document["universe"]["sha256"] = sha256_file(universe)
    document["counts"] = counts
    document["outputs"] = {path.name: sha256_file(path) for path in paths}
    document["runtime_seconds"] = round(time.monotonic() - started, 1)
    publish_json(out / MANIFEST, document)
    return document
