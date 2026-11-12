"""PAE metrics of the downloaded models and the output table of afdb batch pae.

PAE[i][j] (A) is the expected position error of residue j when the prediction and the true
structure are aligned on residue i; AlphaFold DB gives integers, 0 on the diagonal. The table has
one row per step-3 model of the batch, sorted by model_id:

- model_id, model_version; pae_status OK (metrics below), EXCLUDED or DOWNLOAD_FAILED, and
  pae_reason (afdb.pae.eligibility.REASONS, or the download failure: HTTP_404, an invalid document);
- pae_n_res (the matrix size) and pae_json_sha256 (the AlphaFold DB file as downloaded);
- the off-diagonal values (i != j): pae_offdiag_mean, _std (population), _max, the quantiles
  pae_offdiag_q10 ... _q99 (numpy's default, linear interpolation) and
  fraction_offdiag_pae_le_{5,10,15,20};
- pae_upper_lower_mean_difference: mean over j > i minus mean over j < i (asymmetry);
- by sequence separation s = |i - j|, the CASP ranges of the step-3 contact columns: local
  (pae_sep_3_5_*), short (pae_sep_6_11_*) and medium (pae_sep_12_23_*) with mean, std and the
  fractions <= 5 and 10 A, and the long range s >= 24 (pae_long_range_*) with mean, std,
  q25, median, q75 and the fractions <= 5, 10, 15 and 20 A;
- per residue (float32 lists, Parquet only): row_mean_pae, the mean error over the protein when
  aligned on the residue, and column_mean_pae, the mean error of the residue over all alignments
  (both include the diagonal).

A metric of an empty set (no long range below 25 residues) is null. Means and standard deviations
come from the sum and the sum of squares, exact for integer values. Nothing depends on the run:
the Parquet file and its CSV (the scalar columns) are byte-reproducible.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import math
import multiprocessing as mp
import os
from collections.abc import Callable, Mapping
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from tqdm import tqdm

from ..config import IntegrityError, temp_path
from ..universe import UNIVERSE_KEY, assert_same_universe, universe_fingerprint
from . import DOWNLOAD_STATE, METADATA_CSV, METADATA_PARQUET, PIPELINE_VERSION, STORAGE, pae_path
from .download import VALIDATED, DownloadState, PaeInvalid, load_matrix

THRESHOLDS = (5, 10, 15, 20)
BAND_THRESHOLDS = (5, 10)
QUANTILES = {"q10": 0.10, "q25": 0.25, "median": 0.50, "q75": 0.75, "q90": 0.90, "q95": 0.95, "q99": 0.99}
LONG_RANGE_QUANTILES = {"q25": 0.25, "median": 0.50, "q75": 0.75}
# The CASP sequence-separation ranges, as the contact columns of afdb.geometry.
BANDS = (("sep_3_5", 3, 5), ("sep_6_11", 6, 11), ("sep_12_23", 12, 23))
LONG_RANGE = 24
PROFILES = ("row_mean_pae", "column_mean_pae")
# Below this many files the parse runs in this process; above, in PARSE_WORKERS spawned ones.
PARALLEL_FROM = 64
PARSE_WORKERS = 8


def _columns() -> list[str]:
    names = ["pae_offdiag_mean", "pae_offdiag_std", "pae_offdiag_max"]
    names += [f"pae_offdiag_{name}" for name in QUANTILES]
    names += [f"fraction_offdiag_pae_le_{z}" for z in THRESHOLDS]
    names.append("pae_upper_lower_mean_difference")
    for band, _, _ in BANDS:
        names += [f"pae_{band}_mean", f"pae_{band}_std"]
        names += [f"pae_{band}_fraction_le_{z}" for z in BAND_THRESHOLDS]
    names += ["pae_long_range_mean", "pae_long_range_std"]
    names += [f"pae_long_range_{name}" for name in LONG_RANGE_QUANTILES]
    names += [f"pae_long_range_fraction_le_{z}" for z in THRESHOLDS]
    return names


METRICS = _columns()
SCHEMA = pa.schema(
    [
        pa.field("model_id", pa.string(), nullable=False),
        pa.field("model_version", pa.string(), nullable=False),
        pa.field("pae_status", pa.string(), nullable=False),
        pa.field("pae_reason", pa.string()),
        pa.field("pae_n_res", pa.int32()),
        pa.field("pae_json_sha256", pa.string()),
        *(pa.field(name, pa.float64()) for name in METRICS),
        *(pa.field(name, pa.list_(pa.float32())) for name in PROFILES),
    ]
)


def _stats(prefix: str, values: np.ndarray, thresholds: tuple[int, ...]) -> dict[str, float | None]:
    """Mean, population std and the fractions <= each threshold of a set of values."""
    n = values.size
    mean = float(values.sum()) / n if n else None
    out = {
        prefix + "mean": mean,
        prefix + "std": math.sqrt(max(0.0, float((values * values).sum()) / n - mean * mean)) if n else None,
    }
    for z in thresholds:
        out[f"{prefix}fraction_le_{z}"] = int(np.count_nonzero(values <= z)) / n if n else None
    return out


def _quantiles(prefix: str, values: np.ndarray, quantiles: Mapping[str, float]) -> dict[str, float | None]:
    found = np.quantile(values, list(quantiles.values())) if values.size else [None] * len(quantiles)
    return {
        prefix + name: None if value is None else float(value)
        for name, value in zip(quantiles, found, strict=True)
    }


def pae_metrics(matrix: np.ndarray) -> dict[str, Any]:
    """The metrics (METRICS, pae_n_res) and the per-residue profiles (PROFILES) of a PAE matrix."""
    n = len(matrix)
    index = np.arange(n)
    separation = np.abs(index[:, None] - index[None, :])
    off = matrix[separation > 0]
    upper, lower = matrix[index[:, None] < index[None, :]], matrix[index[:, None] > index[None, :]]
    global_ = _stats("pae_offdiag_", off, THRESHOLDS)
    row: dict[str, Any] = {
        "pae_n_res": n,
        "pae_offdiag_mean": global_["pae_offdiag_mean"],
        "pae_offdiag_std": global_["pae_offdiag_std"],
        "pae_offdiag_max": float(off.max()) if off.size else None,
        **_quantiles("pae_offdiag_", off, QUANTILES),
        **{f"fraction_offdiag_pae_le_{z}": global_[f"pae_offdiag_fraction_le_{z}"] for z in THRESHOLDS},
        "pae_upper_lower_mean_difference": (
            float(upper.sum()) / upper.size - float(lower.sum()) / lower.size if upper.size else None
        ),
    }
    for band, low, high in BANDS:
        row.update(
            _stats(f"pae_{band}_", matrix[(separation >= low) & (separation <= high)], BAND_THRESHOLDS)
        )
    long_range = matrix[separation >= LONG_RANGE]
    row.update(_stats("pae_long_range_", long_range, THRESHOLDS))
    row.update(_quantiles("pae_long_range_", long_range, LONG_RANGE_QUANTILES))
    row["row_mean_pae"] = (matrix.sum(axis=1) / n).astype(np.float32)
    row["column_mean_pae"] = (matrix.sum(axis=0) / n).astype(np.float32)
    return row


def parse_file(path: str, expected_length: int, gzip_sha256: str) -> dict[str, Any] | str:
    """The metrics of one stored PAE file, or why it is no longer the file that was validated."""
    try:
        data = Path(path).read_bytes()
    except FileNotFoundError:
        return "STORED_FILE_MISSING"
    if hashlib.sha256(data).hexdigest() != gzip_sha256:
        return "STORED_FILE_CHANGED"
    try:
        return pae_metrics(load_matrix(gzip.decompress(data), expected_length))
    except (PaeInvalid, OSError, EOFError) as exc:
        return f"STORED_FILE_INVALID:{exc}"


def _parse_all(jobs: list[tuple[str, int, str]]) -> list[dict[str, Any] | str]:
    if len(jobs) < PARALLEL_FROM:
        return [parse_file(*job) for job in tqdm(jobs, desc="PAE parse")]
    # Spawned workers, as the step-3 parse: a fork of a process running pyarrow threads can deadlock.
    with ProcessPoolExecutor(max_workers=PARSE_WORKERS, mp_context=mp.get_context("spawn")) as pool:
        return list(
            tqdm(
                pool.map(parse_file, *zip(*jobs, strict=True), chunksize=8), total=len(jobs), desc="PAE parse"
            )
        )


def _profiles(values: list[np.ndarray | None]) -> pa.Array:
    lengths = [0 if value is None else len(value) for value in values]
    offsets = pa.array(np.concatenate([[0], np.cumsum(lengths)]).astype(np.int32))
    flat = np.concatenate([value for value in values if value is not None] or [np.empty(0, np.float32)])
    mask = pa.array([value is None for value in values])
    return pa.ListArray.from_arrays(
        offsets, pa.array(flat, pa.float32()), type=pa.list_(pa.float32()), mask=mask
    )


def parse(batch_root: Path, eligibility: pd.DataFrame, rows: list[Mapping[str, Any]]) -> pa.Table:
    """The output table: the metrics of every validated download (eligibility: every step-3
    model; rows: the download state). A stored file that changed since its validation goes back
    to the download (IntegrityError: the next run downloads it again)."""
    storage = batch_root / STORAGE
    downloads = {row["model_id"]: row for row in rows}
    validated = eligibility[
        eligibility.model_id.isin(
            [model_id for model_id, row in downloads.items() if row["state"] == VALIDATED]
        )
    ]
    jobs = [
        (str(pae_path(storage, model_id, version)), int(length), downloads[model_id]["gzip_sha256"])
        for model_id, version, length in validated[
            ["model_id", "model_version", "expected_length"]
        ].itertuples(index=False)
    ]
    results = dict(zip(validated.model_id, _parse_all(jobs), strict=True))
    bad = {model_id: result for model_id, result in results.items() if isinstance(result, str)}
    if bad:
        with DownloadState(batch_root / DOWNLOAD_STATE) as state:
            state.reset(bad)
        first = next(iter(bad.items()))
        raise IntegrityError(
            f"{len(bad)} stored PAE files changed after their validation ({first[0]}: {first[1]}): "
            "run afdb batch pae --yes again to download them again"
        )
    columns: dict[str, list] = {field.name: [] for field in SCHEMA}
    for model_id, version, reason in eligibility[
        ["model_id", "model_version", "exclusion_reason"]
    ].itertuples(index=False):
        download = downloads.get(model_id, {})
        metrics = results.get(model_id, {})
        if reason is not None:
            status = "EXCLUDED"
        else:
            status = "OK" if metrics else "DOWNLOAD_FAILED"
            reason = download.get("reason")
        columns["model_id"].append(model_id)
        columns["model_version"].append(version)
        columns["pae_status"].append(status)
        columns["pae_reason"].append(reason)
        columns["pae_json_sha256"].append(download.get("json_sha256") if metrics else None)
        for name in ("pae_n_res", *METRICS, *PROFILES):
            columns[name].append(metrics.get(name))
    arrays = [
        _profiles(columns[field.name])
        if field.name in PROFILES
        else pa.array(columns[field.name], field.type)
        for field in SCHEMA
    ]
    return pa.Table.from_arrays(arrays, schema=SCHEMA)


def _atomic(path: Path, write: Callable[[Path], None]) -> None:
    temporary = temp_path(path)
    try:
        write(temporary)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def write_outputs(batch_root: Path, table: pa.Table, universe: Mapping[str, Any]) -> None:
    """The Parquet table, with the batch universe and the pipeline version in its schema metadata,
    and the CSV of its scalar columns; each one written atomically."""
    assert_same_universe(universe, universe_fingerprint(table["model_id"].to_pylist()), "PAE table")
    metadata = {
        UNIVERSE_KEY: json.dumps(dict(universe), sort_keys=True).encode(),
        b"afdb.pae.pipeline_version": PIPELINE_VERSION.encode(),
    }
    _atomic(
        batch_root / METADATA_PARQUET,
        lambda temporary: pq.write_table(
            table.replace_schema_metadata(metadata), temporary, compression="zstd"
        ),
    )
    scalar = table.drop_columns(list(PROFILES)).to_pandas(integer_object_nulls=True)
    _atomic(batch_root / METADATA_CSV, lambda temporary: scalar.to_csv(temporary, index=False))
