"""afdb step4 parse-pae: PAE metrics of every downloaded model, joined with the step-3 metadata.

Each validated PAE file is checked against its download record (gzip and raw sizes and sha256,
size and declared maximum) and streamed once: per model the global statistics and quantiles,
the fractions <= 2..30 A, the off-diagonal ones, nine sequence-separation bands and the long range
(|i-j| >= 24); per residue the row and column means, minima and fractions <= 5/10/15 A (float32).
Batches of models run in worker processes; each batch is one model shard and one residue shard
(afdb.pae.outputs) committed to the SQLite state with their sha256, so a resume skips and checks
them. Models whose download failed are INPUT_UNAVAILABLE. Without parse failures the metadata
table and its join with the step-3 metadata are rebuilt from the state and the shards.
"""

from __future__ import annotations

import gzip
import json
import math
import multiprocessing as mp
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import ijson
import numpy as np
import pandas as pd
from tqdm import tqdm

from ..config import (
    ConfigurationError,
    IntegrityError,
    PreflightBlocked,
    RuntimeFailure,
    atomic_write_json,
    config_path,
    nested,
    sha256_file,
)
from ..state import _State
from ..universe import read_universe
from . import (
    APPROVAL,
    DOWNLOAD_FAILED,
    VALIDATED,
    bind_identity,
    load_manifest,
    load_step,
    raw_provenance,
    source_fingerprint,
    step_lock,
    utc_now,
    write_csv,
)
from .outputs import (
    MODEL_ARROW_SCHEMA_VERSION,
    MODEL_SCHEMA_FINGERPRINT,
    PAE_SCHEMA_VERSION,
    RESIDUE_ARROW_SCHEMA_VERSION,
    RESIDUE_SCHEMA_FINGERPRINT,
    build_outputs,
    remove_orphan_shards,
    write_shards,
)

# The model shards record it (step4c_pipeline_version).
PIPELINE_VERSION = "step4c-pae-parser-1.1.0"
# Relative to the installed afdb package (afdb.pae.source_fingerprint).
SOURCE_FILES = ("pae/__init__.py", "pae/parse.py", "pae/outputs.py", "config.py", "state.py", "universe.py")
DOWNLOAD_COLUMNS = (
    "model_id",
    "model_version",
    "state",
    "local_path",
    "gzip_bytes",
    "gzip_sha256",
    "raw_bytes",
    "raw_sha256",
    "pae_n_res",
    "pae_n_values",
    "max_pae",
)
SEPARATION = (
    ("sep_0", 0, 0),
    ("sep_1_2", 1, 2),
    ("sep_3_5", 3, 5),
    ("sep_6_11", 6, 11),
    ("sep_12_23", 12, 23),
    ("sep_24_47", 24, 47),
    ("sep_48_95", 48, 95),
    ("sep_96_191", 96, 191),
    ("sep_192_plus", 192, 10**12),
)
THRESHOLDS = (2, 5, 10, 15, 20, 25, 30)
BAND_THRESHOLDS = (5, 10, 15, 20)
RESIDUE_THRESHOLDS = (5, 10, 15)
# Long range |i - j| >= 24, as CASP and the long_range CA contacts of afdb.geometry.
LONG_RANGE = 24


def source_code_fingerprint() -> str:
    return source_fingerprint(SOURCE_FILES)


class _Stat:
    """Count, sum, sum of squares, minimum and maximum of a stream of values."""

    def __init__(self) -> None:
        self.n, self.s, self.ss, self.lo, self.hi = 0, 0.0, 0.0, math.inf, -math.inf

    def add(self, x: float) -> None:
        self.n += 1
        self.s += x
        self.ss += x * x
        self.lo = min(self.lo, x)
        self.hi = max(self.hi, x)

    def out(self, prefix: str) -> dict[str, Any]:
        mean = self.s / self.n if self.n else None
        variance = max(0, self.ss / self.n - mean * mean) if self.n else None
        return {
            prefix + "count": self.n,
            prefix + "mean": mean,
            prefix + "std": math.sqrt(variance) if variance is not None else None,
            prefix + "min": self.lo if self.n else None,
            prefix + "max": self.hi if self.n else None,
        }


def _quantile(histogram: dict[int, int], q: float) -> float | None:
    """Midpoint of the 0.1 A bin that holds the q quantile."""
    target, running = q * max(0, sum(histogram.values()) - 1), 0
    for bin_, count in sorted(histogram.items()):
        if running + count > target:
            return bin_ / 10 + 0.05
        running += count
    return None


def parse_metrics(
    path: Path, model_id: str, model_version: str, max_pae_tolerance: float = 0.5
) -> tuple[dict, dict]:
    """(model metrics, residue arrays) of one gzip PAE file, in one streaming pass."""
    started = time.monotonic()
    every, diagonal, off, upper, lower, long = (_Stat() for _ in range(6))
    histogram: dict[int, int] = {}
    long_histogram: dict[int, int] = {}
    every_le = dict.fromkeys(THRESHOLDS, 0)
    off_le, long_le = dict.fromkeys(BAND_THRESHOLDS, 0), dict.fromkeys(BAND_THRESHOLDS, 0)
    bands = {name: (_Stat(), dict.fromkeys(BAND_THRESHOLDS, 0)) for name, _, _ in SEPARATION}
    row_means, row_mins, row_le, row_widths = [], [], [], []
    column_sum = column_min = column_le = None
    i = j = -1
    declared = top = None
    with gzip.open(path, "rb") as handle:
        for prefix, event, value in ijson.parse(handle):
            if top is None and prefix == "" and event in {"start_array", "start_map"}:
                top = "OFFICIAL_LIST" if event == "start_array" else "TOP_LEVEL_OBJECT"
            item = "item." if top == "OFFICIAL_LIST" else ""
            base = item + "predicted_aligned_error"
            if prefix == base + ".item" and event == "start_array":
                i, j = i + 1, -1
                row, row_min, row_count = _Stat(), math.inf, dict.fromkeys(RESIDUE_THRESHOLDS, 0)
            elif prefix == base + ".item.item" and event == "number":
                j += 1
                x = float(value)
                if not math.isfinite(x) or x < 0:
                    raise ValueError("PAE_VALUE_INVALID")
                if column_sum is None:
                    column_sum, column_min = np.zeros(1, dtype=np.float64), np.full(1, np.inf)
                    column_le = {z: np.zeros(1, dtype=np.int64) for z in RESIDUE_THRESHOLDS}
                if j >= len(column_sum):
                    width = j + 1
                    column_sum = np.pad(column_sum, (0, width - len(column_sum)))
                    column_min = np.pad(column_min, (0, width - len(column_min)), constant_values=np.inf)
                    for z in column_le:
                        column_le[z] = np.pad(column_le[z], (0, width - len(column_le[z])))
                every.add(x)
                row.add(x)
                row_min = min(row_min, x)
                bin_ = int(math.floor(x * 10 + 1e-9))
                histogram[bin_] = histogram.get(bin_, 0) + 1
                for z in THRESHOLDS:
                    every_le[z] += x <= z
                column_sum[j] += x
                column_min[j] = min(column_min[j], x)
                for z in RESIDUE_THRESHOLDS:
                    row_count[z] += x <= z
                    column_le[z][j] += x <= z
                distance = abs(i - j)
                band = next(name for name, low, high in SEPARATION if low <= distance <= high)
                bands[band][0].add(x)
                for z in BAND_THRESHOLDS:
                    bands[band][1][z] += x <= z
                if i == j:
                    diagonal.add(x)
                else:
                    off.add(x)
                    for z in off_le:
                        off_le[z] += x <= z
                if j > i:
                    upper.add(x)
                elif i > j:
                    lower.add(x)
                if distance >= LONG_RANGE:
                    long.add(x)
                    long_histogram[bin_] = long_histogram.get(bin_, 0) + 1
                    for z in long_le:
                        long_le[z] += x <= z
            elif prefix == base + ".item" and event == "end_array":
                if row.n < 1:
                    raise ValueError("PAE_EMPTY_ROW")
                row_means.append(row.s / row.n)
                row_mins.append(row_min)
                row_le.append({z: row_count[z] / row.n for z in row_count})
                row_widths.append(row.n)
            elif prefix == item + "max_predicted_aligned_error" and event == "number":
                declared = float(value)
    n = len(row_means)
    if (
        n < 1
        or column_sum is None
        or len(column_sum) != n
        or every.n != n * n
        or any(w != n for w in row_widths)
    ):
        raise ValueError("PAE_MATRIX_NOT_SQUARE")
    if declared is None or not math.isfinite(declared) or declared <= 0:
        raise ValueError("MAX_PREDICTED_ALIGNED_ERROR_INVALID")
    if every.hi > declared + max_pae_tolerance:
        raise ValueError("PAE_OBSERVED_EXCEEDS_DECLARED_MAX")
    upper_mean = upper.s / upper.n if upper.n else None
    lower_mean = lower.s / lower.n if lower.n else None
    model = {
        "model_id": model_id,
        "model_version": str(model_version),
        "pae_schema_version": PAE_SCHEMA_VERSION,
        "pae_n_res": n,
        "pae_n_values": every.n,
        "pae_matrix_square": True,
        "pae_top_level_format": top,
        "max_predicted_aligned_error": declared,
        "pae_min": every.lo,
        "pae_max_observed": every.hi,
        "pae_mean": every.s / every.n,
        "pae_std": math.sqrt(max(0, every.ss / every.n - (every.s / every.n) ** 2)),
        **diagonal.out("pae_diagonal_"),
        **off.out("pae_offdiag_"),
        "pae_upper_triangle_mean": upper_mean,
        "pae_lower_triangle_mean": lower_mean,
        "pae_upper_lower_mean_difference": (
            upper_mean - lower_mean if upper_mean is not None and lower_mean is not None else None
        ),
        "parse_elapsed_seconds": time.monotonic() - started,
    }
    for q in (5, 10, 25, 50, 75, 90, 95, 99):
        model["pae_median" if q == 50 else f"pae_q{q:02d}"] = _quantile(histogram, q / 100)
    for z in THRESHOLDS:
        model[f"fraction_pae_le_{z}"] = every_le[z] / every.n
    for z in BAND_THRESHOLDS:
        model[f"fraction_offdiag_pae_le_{z}"] = off_le[z] / off.n if off.n else None
    for name, (stat, counts) in bands.items():
        model.update(stat.out(f"pae_{name}_"))
        for z, count in counts.items():
            model[f"pae_{name}_fraction_le_{z}"] = count / stat.n if stat.n else None
    model.update(long.out("pae_long_range_"))
    for q, name in ((0.25, "q25"), (0.5, "median"), (0.75, "q75")):
        model[f"pae_long_range_{name}"] = _quantile(long_histogram, q)
    for z in BAND_THRESHOLDS:
        model[f"pae_long_range_fraction_le_{z}"] = long_le[z] / long.n if long.n else None
    residue = {
        "model_id": model_id,
        "pae_schema_version": PAE_SCHEMA_VERSION,
        "pae_n_res": n,
        "row_mean_pae": np.asarray(row_means, np.float32).tolist(),
        "row_min_pae": np.asarray(row_mins, np.float32).tolist(),
    }
    for z in RESIDUE_THRESHOLDS:
        residue[f"row_fraction_le_{z}"] = np.asarray([values[z] for values in row_le], np.float32).tolist()
    residue["column_mean_pae"] = np.asarray(column_sum / n, np.float32).tolist()
    residue["column_min_pae"] = np.asarray(column_min, np.float32).tolist()
    for z in RESIDUE_THRESHOLDS:
        residue[f"column_fraction_le_{z}"] = np.asarray(column_le[z] / n, np.float32).tolist()
    return model, residue


def parse_one(row: dict[str, Any], tolerance: float) -> dict[str, Any]:
    """Worker: check one downloaded file against its download record and compute its metrics."""
    model_id, started = str(row["model_id"]), time.monotonic()
    try:
        path = Path(str(row["local_path"]))
        if not path.is_file():
            raise FileNotFoundError("PAE_JSON_GZ_NOT_FOUND")
        gzip_bytes = int(row["gzip_bytes"])
        if path.stat().st_size != gzip_bytes:
            raise ValueError("PAE_GZIP_SIZE_MISMATCH")
        gzip_sha256 = sha256_file(path)
        if gzip_sha256 != str(row["gzip_sha256"]):
            raise ValueError("PAE_GZIP_SHA256_MISMATCH")
        raw_bytes, raw_sha256 = raw_provenance(path)
        if raw_bytes != int(row["raw_bytes"]):
            raise ValueError("PAE_RAW_SIZE_MISMATCH")
        if raw_sha256 != str(row["raw_sha256"]):
            raise ValueError("PAE_RAW_SHA256_MISMATCH")
        download_max = float(row["max_pae"])
        if not math.isfinite(download_max) or download_max <= 0:
            raise ValueError("STEP4B_MAX_PAE_INVALID")
        expected = int(row["expected_length"])
        if expected <= 0:
            raise ValueError("EXPECTED_LENGTH_INVALID")
        if int(row["pae_n_res"]) != expected or int(row["pae_n_values"]) != expected**2:
            raise ValueError("STEP4B_PAE_SIZE_MISMATCH")
        model, residue = parse_metrics(path, model_id, str(row["model_version"]), max_pae_tolerance=tolerance)
        if model["pae_n_res"] != expected or model["pae_n_values"] != expected**2:
            raise ValueError("PAE_LENGTH_MISMATCH")
        if abs(model["max_predicted_aligned_error"] - download_max) > tolerance:
            raise ValueError("STEP4B_DECLARED_MAX_PAE_MISMATCH")
        model.update(
            {
                "model_arrow_schema_version": MODEL_ARROW_SCHEMA_VERSION,
                "residue_arrow_schema_version": RESIDUE_ARROW_SCHEMA_VERSION,
                "model_schema_fingerprint": MODEL_SCHEMA_FINGERPRINT,
                "residue_schema_fingerprint": RESIDUE_SCHEMA_FINGERPRINT,
                "step4c_pipeline_version": PIPELINE_VERSION,
                "expected_length": expected,
                "input_local_path": str(path),
                "input_gzip_bytes": gzip_bytes,
                "input_gzip_sha256": gzip_sha256,
                "input_raw_bytes": raw_bytes,
                "input_raw_sha256": raw_sha256,
                "step4b_download_state": str(row["state"]),
                "step4b_max_pae": download_max,
            }
        )
        residue["residue_arrow_schema_version"] = RESIDUE_ARROW_SCHEMA_VERSION
        return {
            "model_id": model_id,
            "model": model,
            "residue": residue,
            "error_code": None,
            "error_message": None,
            "elapsed": time.monotonic() - started,
        }
    except Exception as exc:
        return {
            "model_id": model_id,
            "model": None,
            "residue": None,
            "error_code": type(exc).__name__,
            "error_message": str(exc),
            "elapsed": time.monotonic() - started,
        }


class ParseState(_State):
    """One row per manifest model (PENDING, PARSING, OUTPUT_WRITTEN, PARSE_FAILED, INPUT_UNAVAILABLE),
    the committed shard generations and the step identity."""

    TABLE = "parses"
    COLUMNS = [
        "model_id",
        "input_state",
        "state",
        "generation_id",
        "error_code",
        "error_message",
        "elapsed",
        "updated_at",
    ]
    SCHEMA = (
        """CREATE TABLE IF NOT EXISTS parses(model_id TEXT PRIMARY KEY, input_state TEXT NOT NULL,
              state TEXT NOT NULL, generation_id TEXT, error_code TEXT, error_message TEXT, elapsed REAL,
              updated_at TEXT NOT NULL)""",
        """CREATE TABLE IF NOT EXISTS generations(generation_id TEXT PRIMARY KEY, batch_id TEXT NOT NULL,
              model_path TEXT NOT NULL UNIQUE, residue_path TEXT NOT NULL UNIQUE, model_sha256 TEXT NOT NULL,
              residue_sha256 TEXT NOT NULL, row_count INTEGER NOT NULL, committed_at TEXT NOT NULL)""",
        "CREATE TABLE IF NOT EXISTS parse_meta(key TEXT PRIMARY KEY, value TEXT NOT NULL)",
    )

    def seed(self, data: pd.DataFrame) -> None:
        now = utc_now()
        with self._write():
            self.con.executemany(
                """INSERT INTO parses(model_id,input_state,state,error_code,error_message,updated_at)
                VALUES(?,?,?,?,?,?) ON CONFLICT(model_id) DO NOTHING""",
                [
                    (model_id, state, "PENDING", None, None, now)
                    if state == VALIDATED
                    else (
                        model_id,
                        state,
                        "INPUT_UNAVAILABLE",
                        state,
                        "Step 4B terminal input unavailable",
                        now,
                    )
                    for model_id, state in zip(data.model_id, data.state, strict=True)
                ],
            )

    def recover(self) -> int:
        with self._write():
            return self.con.execute(
                """UPDATE parses SET state='PENDING',generation_id=NULL,error_code='INTERRUPTED_RECOVERED',
                error_message='PARSING recovered as PENDING',updated_at=? WHERE state='PARSING'""",
                (utc_now(),),
            ).rowcount

    def reset_failed(self) -> int:
        with self._write():
            return self.con.execute(
                """UPDATE parses SET state='PENDING',generation_id=NULL,error_code=NULL,error_message=NULL,
                elapsed=NULL,updated_at=? WHERE state='PARSE_FAILED'""",
                (utc_now(),),
            ).rowcount

    def mark_parsing(self, model_ids: list[str]) -> None:
        now = utc_now()
        with self._write():
            self.con.executemany(
                """UPDATE parses SET state='PARSING',error_code=NULL,error_message=NULL,
                updated_at=? WHERE model_id=? AND state='PENDING'""",
                [(now, model_id) for model_id in model_ids],
            )

    def record_failures(self, failures: list[dict[str, Any]]) -> None:
        now = utc_now()
        with self._write():
            self.con.executemany(
                """UPDATE parses SET state='PARSE_FAILED',generation_id=NULL,error_code=?,error_message=?,
                elapsed=?,updated_at=? WHERE model_id=?""",
                [
                    (
                        row["error_code"],
                        str(row["error_message"])[:2000],
                        row["elapsed"],
                        now,
                        row["model_id"],
                    )
                    for row in failures
                ],
            )

    def commit(self, record: dict[str, Any], elapsed: dict[str, float]) -> None:
        now = utc_now()
        with self._write():
            self.con.execute(
                """INSERT INTO generations(generation_id,batch_id,model_path,residue_path,model_sha256,
                residue_sha256,row_count,committed_at) VALUES(?,?,?,?,?,?,?,?)""",
                (
                    record["generation_id"],
                    record["batch_id"],
                    record["model_path"],
                    record["residue_path"],
                    record["model_sha256"],
                    record["residue_sha256"],
                    record["row_count"],
                    now,
                ),
            )
            self.con.executemany(
                """UPDATE parses SET state='OUTPUT_WRITTEN',generation_id=?,
                error_code=NULL,error_message=NULL,
                elapsed=?,updated_at=? WHERE model_id=? AND state='PARSING'""",
                [
                    (record["generation_id"], elapsed[model_id], now, model_id)
                    for model_id in record["model_ids"]
                ],
            )

    def pending_ids(self) -> set[str]:
        return {row[0] for row in self.con.execute("SELECT model_id FROM parses WHERE state='PENDING'")}

    def generations(self) -> list[dict[str, Any]]:
        return [
            dict(row)
            for row in self.con.execute("SELECT * FROM generations ORDER BY committed_at,generation_id")
        ]


def _inputs(paths: dict[str, Path], root: Path) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Manifest rows with their download record; validated files resolved inside the PAE storage."""
    manifest, universe, manifest_identity = load_manifest(
        paths["input_manifest"], root, paths["storage_root"]
    )
    summary = json.loads(paths["download_summary"].read_text(encoding="utf-8"))
    if summary.get("status") not in ("PASS", "PASS WITH WARNINGS"):
        raise PreflightBlocked(f"the PAE download gate is {summary.get('status')}: {summary.get('problems')}")
    if sha256_file(paths["cif_metadata"]) != manifest_identity.get("step3c_sha256"):
        raise IntegrityError(
            f"{paths['cif_metadata']} is not the step-3 metadata prepare-pae read: "
            "rerun afdb step4 prepare-pae --overwrite"
        )
    try:
        if read_universe(paths["download_results"]) != universe:
            raise IntegrityError(f"{paths['download_results']} holds other models than the manifest")
    except RuntimeError as exc:
        raise IntegrityError(f"{paths['download_results']}: {exc}") from exc
    downloads = pd.read_parquet(paths["download_results"])
    if not downloads.state.isin([VALIDATED, *DOWNLOAD_FAILED]).all():
        raise PreflightBlocked("the PAE download is not finished: rerun afdb step4 download-pae --resume")
    data = manifest.merge(
        downloads[list(DOWNLOAD_COLUMNS)],
        on="model_id",
        how="inner",
        validate="one_to_one",
        suffixes=("", "_step4b"),
    )
    if not data.model_version.astype(str).equals(data.model_version_step4b.astype(str)):
        raise IntegrityError("the download results and the manifest disagree on model versions")
    data = data.drop(columns=["model_version_step4b"])
    storage = paths["storage_root"].resolve()
    for index in data.index[data.state.eq(VALIDATED)]:
        path = Path(str(data.at[index, "local_path"])).resolve()
        if not path.is_relative_to(storage):
            raise IntegrityError(f"PAE file outside the PAE storage: {path}")
        data.at[index, "local_path"] = str(path)
    return data.sort_values("model_id").reset_index(drop=True), universe


def _parse_pending(
    pending: pd.DataFrame,
    state: ParseState,
    paths: dict[str, Path],
    workers: int,
    batch_size: int,
    tolerance: float,
) -> int:
    parsed = 0
    if pending.empty:
        return parsed
    progress = tqdm(total=len(pending), desc="PAE parse", unit="JSON")
    try:
        # Spawned workers, as in the Step 3 parse: a fork of this process, which runs the threads of
        # pyarrow and duckdb, can deadlock in the child (Python 3.12 warns about it).
        with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn")) as pool:
            for number, start in enumerate(range(0, len(pending), batch_size), start=1):
                rows = pending.iloc[start : start + batch_size].to_dict("records")
                state.mark_parsing([row["model_id"] for row in rows])
                results = []
                for future in as_completed([pool.submit(parse_one, row, tolerance) for row in rows]):
                    results.append(future.result())
                    progress.update()
                results.sort(key=lambda result: result["model_id"])
                failures = [result for result in results if result["error_code"]]
                successes = [result for result in results if not result["error_code"]]
                if failures:
                    state.record_failures(failures)
                if successes:
                    record = write_shards(
                        [result["model"] for result in successes],
                        [result["residue"] for result in successes],
                        paths["model_shard_dir"],
                        paths["residue_shard_dir"],
                        f"{number:05d}",
                    )
                    state.commit(record, {result["model_id"]: result["elapsed"] for result in successes})
                    parsed += len(successes)
    finally:
        progress.close()
    return parsed


def run(
    config: str | Path, *, resume: bool = False, retry_failed: bool = False, approved: bool = False
) -> dict[str, Any]:
    """Parse the downloaded PAE files (resuming from the state) and write the outputs; returns the report."""
    cfg, root, config = load_step(config, "step4_parse")
    if not approved:
        raise PreflightBlocked(
            f"the PAE parse needs approval: {APPROVAL['parse']}=YES "
            "(afdb batch pae --yes sets it for its own run)"
        )
    workers, batch_size = nested(cfg, "fixed_workers"), nested(cfg, "batch_size")
    if any(
        isinstance(value, bool) or not isinstance(value, int) or value < 1 for value in (workers, batch_size)
    ):
        raise ConfigurationError("fixed_workers and batch_size must be positive integers")
    tolerance = float(nested(cfg, "max_pae_tolerance"))
    paths = {
        key: config_path(cfg, root, key)
        for key in (
            "input_manifest",
            "download_summary",
            "download_results",
            "cif_metadata",
            "storage_root",
            "state_path",
            "model_shard_dir",
            "residue_shard_dir",
            "output_metadata_parquet",
            "output_metadata_csv",
            "output_join_parquet",
            "output_join_csv",
            "run_report",
            "parse_failures_csv",
        )
    }
    with step_lock(root, "step4 parse-pae"):
        data, universe = _inputs(paths, root)
        identity = {
            "pipeline_version": PIPELINE_VERSION,
            "manifest_sha256": sha256_file(paths["input_manifest"]),
            "download_results_sha256": sha256_file(paths["download_results"]),
            "cif_metadata_sha256": sha256_file(paths["cif_metadata"]),
            "config_sha256": sha256_file(config),
            "source_code_sha256": source_code_fingerprint(),
        }
        if paths["state_path"].exists() and not resume:
            raise PreflightBlocked(f"{paths['state_path']} exists: pass --resume to continue it")
        with ParseState(paths["state_path"]) as state:
            bind_identity(
                state,
                "parse_meta",
                identity,
                f"parse state {paths['state_path']}",
                "resume refused; remove the step-4 parse state and shards to parse again",
            )
            state.assert_known(data.model_id)
            state.seed(data)
            recovered = state.recover()
            retried = state.reset_failed() if retry_failed else 0
            for generation in state.generations():
                for kind in ("model", "residue"):
                    path = Path(generation[f"{kind}_path"])
                    if not path.is_file() or sha256_file(path) != generation[f"{kind}_sha256"]:
                        raise IntegrityError(
                            f"committed PAE shard {path} is missing or changed: remove the "
                            "step-4 parse state and shards to parse again"
                        )
            committed = {
                generation[f"{kind}_path"]
                for generation in state.generations()
                for kind in ("model", "residue")
            }
            orphans = remove_orphan_shards((paths["model_shard_dir"], paths["residue_shard_dir"]), committed)
            resume_skipped = len(data) - len(state.pending_ids())
            pending = data[data.model_id.isin(state.pending_ids())]
            parsed = _parse_pending(pending, state, paths, workers, batch_size, tolerance)
            state_rows = pd.DataFrame(state.rows())
            shards = [generation["model_path"] for generation in state.generations()]
        counts = state_rows.state.value_counts()
        report = {
            "status": "PASS WITH WARNINGS" if counts.get("INPUT_UNAVAILABLE", 0) else "PASS",
            "manifest_rows": len(data),
            "output_written": int(counts.get("OUTPUT_WRITTEN", 0)),
            "input_unavailable": int(counts.get("INPUT_UNAVAILABLE", 0)),
            "parse_failed": int(counts.get("PARSE_FAILED", 0)),
            "parsed_this_run": parsed,
            "resume_skipped": resume_skipped,
            "recovered_parsing": recovered,
            "retry_failed_reset": retried,
            "orphan_files_removed": orphans,
            "workers": workers,
            "batch_size": batch_size,
            "model_schema_fingerprint": MODEL_SCHEMA_FINGERPRINT,
            "residue_schema_fingerprint": RESIDUE_SCHEMA_FINGERPRINT,
            "identity": identity,
            "pae_universe": universe,
            "completed_at_utc": utc_now(),
        }
        failed = state_rows[state_rows.state.eq("PARSE_FAILED")]
        if len(failed):
            source = data.set_index("model_id")
            write_csv(
                paths["parse_failures_csv"],
                pd.DataFrame(
                    {
                        "model_id": failed.model_id,
                        "input_path": failed.model_id.map(source.local_path),
                        "step4b_state": failed.model_id.map(source.state),
                        "step4c_state": failed.state,
                        "batch": None,
                        "generation_id": failed.generation_id,
                        "exception": failed.error_message,
                        "reason_code": failed.error_code,
                        "timestamp": failed.updated_at,
                    }
                ),
            )
            report["status"] = "FAIL"
            atomic_write_json(paths["run_report"], report)
            raise RuntimeFailure(
                f"{len(failed)} PAE files failed to parse (see {paths['parse_failures_csv']}); "
                "fix them and rerun with --resume --retry-failed"
            )
        paths["parse_failures_csv"].unlink(missing_ok=True)
        build_outputs(paths, data, state_rows, shards, paths["cif_metadata"], universe, root=root)
        atomic_write_json(paths["run_report"], report)
        return report
