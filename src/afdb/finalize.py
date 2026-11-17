"""Step 5: the dataset of COMPLETE batches of one universe, after your filters.

Every model of the batches ends with one outcome, the first of FILTERS it fails, or selected:
nothing is dropped for any other reason, and dataset.json counts each one. The dataset is
dataset.json, models.parquet (the universe columns, the batch, the coordinates version and the
quality columns of every selected model, prefixed cif_) and the backbones of the selected models
(backbones/part-NNNNN.parquet, SHARD_MODELS per file), all in global_rank order.
"""

from __future__ import annotations

import shutil
from collections import Counter
from contextlib import ExitStack
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from .batch import LOCK, MODELS, PARSED_DIR, open_batch
from .common import (
    SCHEMAS,
    Blocked,
    IntegrityError,
    Lock,
    UsageError,
    done_before,
    durable_replace,
    fingerprint,
    provenance,
    relative,
    sha256_file,
    utc_now,
    write_json,
    write_parquet,
)
from .parse import METADATA, chunk_files
from .universe import universe_manifest

DATASET, MODELS_FILE, BACKBONES = "dataset.json", "models.parquet", "backbones"
SHARD_MODELS = 5_000
FILTERS = (
    "download_failed_definitive",  # AlphaFold DB has no such file (HTTP 404 or 410)
    "download_failed_transient_accepted",  # afdb batch run --accept-transient-failures
    "parse_failed",
    "parse_warnings",  # integrity checks: more than one chain, chain breaks, a length or identity mismatch
    "length_out_of_bounds",  # --min-length, --max-length (model_length)
    "plddt_below_threshold",  # cif_plddt_mean < --min-model-plddt
)
# Parse bookkeeping, the same for every selected model (PARSED_OK): not in models.parquet.
LEFT_OUT = ("parse_status", "parse_warning_count", "parse_reason_codes")


def _batch_models(root: Path, document: dict[str, Any]) -> pd.DataFrame:
    """The models of a COMPLETE batch of the universe, with their state and parse metadata."""
    manifest, con = open_batch(root)
    try:
        if (manifest["universe"]["parquet_sha256"], manifest["universe"]["fingerprint"]) != (
            document["parquet_sha256"],
            document["universe"],
        ):
            raise IntegrityError(f"batch {root} was prepared from another universe")
        if manifest["status"] != "COMPLETE":
            raise Blocked(f"batch {root} is {manifest['status']}, not COMPLETE: run afdb batch run")
        columns = "model_id, download, definitive, coordinates_version, cif_sha256, parse, chunk"
        state = pd.read_sql_query(f"SELECT {columns} FROM models", con)
    finally:
        con.close()
    if state.download.eq("PENDING").any() or (state.download.eq("DONE") & state.parse.isna()).any():
        raise Blocked(f"batch {root} has models without an outcome: run afdb batch run")
    transient = int((state.download.eq("FAILED") & state.definitive.eq(0)).sum())
    if transient > manifest.get("transient_accepted", 0):
        raise Blocked(f"batch {root} has {transient} transient download failures it did not accept")
    chunks = sorted(state.chunk.dropna().unique())
    paths = [chunk_files(root / PARSED_DIR, chunk) for chunk in chunks]
    if missing := [str(path) for pair in paths for path in pair if not path.is_file()]:
        raise IntegrityError(f"batch {root}: parse files missing, such as {missing[0]}")
    # The rows of each model are those of the chunk its state names.
    tables = [
        pq.read_table(path[0]).to_pandas().assign(chunk=chunk)
        for path, chunk in zip(paths, chunks, strict=True)
    ]
    metadata = pd.concat(tables) if tables else METADATA.empty_table().to_pandas().assign(chunk=None)
    try:
        frame = (
            pq.read_table(root / MODELS)
            .to_pandas()
            .merge(state, on="model_id", how="left", validate="one_to_one")
            .merge(metadata, on=["model_id", "chunk"], how="left", validate="one_to_one", indicator=True)
        )
    except pd.errors.MergeError as exc:
        raise IntegrityError(f"batch {root}: a model repeated in its state or parse chunks") from exc
    parsed = frame.parse.isin(["PARSED_OK", "PARSED_WITH_WARNINGS"])
    if not frame._merge.eq("both").eq(parsed).all():
        raise IntegrityError(f"batch {root}: the parse chunks do not hold the parsed models")
    return frame.drop(columns="_merge").assign(batch_id=manifest["batch_id"], batch_root=str(root))


def _reasons(
    frame: pd.DataFrame, min_model_plddt: float, lengths: tuple[int | None, int | None]
) -> np.ndarray:
    """The first filter each model fails, None for a selected one."""
    failed = frame.download.eq("FAILED")
    low, high = lengths
    rules = [
        failed & frame.definitive.eq(1),
        failed & frame.definitive.eq(0),
        frame.parse.eq("PARSE_FAILED"),
        frame.parse.eq("PARSED_WITH_WARNINGS"),
        frame.model_length.lt(low if low is not None else 0) | frame.model_length.gt(high or np.inf),
        frame.plddt_mean.lt(min_model_plddt),
    ]
    return np.select([rule.to_numpy(bool) for rule in rules], list(FILTERS), default=None)


def _write_backbones(selected: pd.DataFrame, directory: Path) -> list[dict[str, Any]]:
    """The backbones of the selected models, in their order, SHARD_MODELS per file."""
    shards = []
    for number, start in enumerate(range(0, len(selected), SHARD_MODELS)):
        part = selected.iloc[start : start + SHARD_MODELS]
        pieces = []
        for (root, chunk), group in part.groupby(["batch_root", "chunk"], sort=False):
            table = pq.read_table(chunk_files(Path(root) / PARSED_DIR, chunk)[1])
            row = {model_id: index for index, model_id in enumerate(table.column("model_id").to_pylist())}
            pieces.append(table.take([row[model_id] for model_id in group.model_id]))
        shard = pa.concat_tables(pieces)
        row = {model_id: index for index, model_id in enumerate(shard.column("model_id").to_pylist())}
        shard = shard.take([row[model_id] for model_id in part.model_id])
        if pc.list_value_length(shard.column("plddt")).to_pylist() != part.model_length.tolist():
            raise IntegrityError("a backbone does not have the length of its model")
        path = directory / BACKBONES / f"part-{number:05d}.parquet"
        write_parquet(shard, path)
        shards.append({"path": relative(path, directory), "models": len(part), "sha256": sha256_file(path)})
    return shards


def finalize(
    batch_roots: list[Path],
    universe: Path,
    out: Path,
    *,
    min_model_plddt: float = 70.0,
    min_length: int | None = None,
    max_length: int | None = None,
    source_commit: str | None = None,
) -> dict[str, Any]:
    if not 0.0 <= min_model_plddt < 100.0 or (min_length or 0) > (max_length or float("inf")):
        raise UsageError("--min-model-plddt must be in [0, 100) and --min-length at most --max-length")
    roots = sorted({root.expanduser().resolve() for root in batch_roots})
    universe, out = universe.expanduser().resolve(), out.expanduser().resolve()
    parameters = {
        "batches": [relative(root, out) for root in roots],
        "universe": relative(universe, out),
        "min_model_plddt": float(min_model_plddt),
        "min_length": min_length,
        "max_length": max_length,
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    with ExitStack() as locks:
        locks.enter_context(Lock(out.parent / f".{out.name}.lock"))  # one finalize at a time per --out
        if done := done_before(out / DATASET, "dataset", parameters):
            return done
        if out.exists() and any(out.iterdir()):
            raise FileExistsError(f"{out} exists and is not empty")
        document = universe_manifest(universe)
        for root in roots:
            locks.enter_context(Lock(root / LOCK))
        frame = pd.concat([_batch_models(root, document) for root in roots], ignore_index=True)
        if (
            frame.global_rank.duplicated().any()
            or frame.groupby("batch_root").batch_id.first().duplicated().any()
        ):
            raise IntegrityError("the batches overlap or two of them share a batch_id")
        ranges = frame.groupby("batch_id").global_rank.agg(["min", "max"]).sort_values("min")
        frame["reason"] = _reasons(frame, min_model_plddt, (min_length, max_length))
        unexplained = frame.reason.isna() & ~(frame.download.eq("DONE") & frame.parse.eq("PARSED_OK"))
        if unexplained.any():
            example = frame.model_id[unexplained].iloc[0]
            raise IntegrityError(
                f"{int(unexplained.sum())} models without a parsed outcome, such as {example}"
            )
        selected = frame[frame.reason.isna()].sort_values("global_rank").reset_index(drop=True)
        if selected.empty:
            raise Blocked("no model passes the filters")
        # A v4 file's global pLDDT is the per-atom mean: for v4 coordinates (imported, or downloaded when 4
        # is the model's latest version), the per-residue mean, as in v6.
        other = selected.coordinates_version.eq("4")
        selected.loc[other, "qa_global_plddt"] = selected.loc[other, "plddt_mean"].round(2)
        partial = out.with_name(f".{out.name}.partial")
        if partial.exists():
            shutil.rmtree(partial)  # left by a finalize that was cut
        partial.mkdir(parents=True)
        shards = _write_backbones(selected, partial)
        selected["backbone_file"] = [shards[index // SHARD_MODELS]["path"] for index in range(len(selected))]
        selected["backbone_row"] = np.arange(len(selected)) % SHARD_MODELS
        # The universe columns (coordinates_version after model_version), then the quality columns.
        fields, text = list(pq.read_schema(universe)), pa.string()
        at = [field.name for field in fields].index("model_version") + 1
        quality = [
            (f"cif_{field.name}", field.type)
            for field in METADATA
            if field.name not in ("model_id", *LEFT_OUT)
        ]
        extra = [("batch_id", text), ("cif_file_sha256", text)]
        tail = [("backbone_file", text), ("backbone_row", pa.int64())]
        schema = pa.schema(
            [*fields[:at], ("coordinates_version", text), *fields[at:], *extra, *quality, *tail]
        )
        table = selected.rename(columns={"cif_sha256": "file_sha256"})
        table = table.rename(columns={name: f"cif_{name}" for name in ["file_sha256", *METADATA.names[1:]]})
        write_parquet(
            pa.Table.from_pandas(table[schema.names], schema=schema, preserve_index=False),
            partial / MODELS_FILE,
        )
        warned = frame.parse_reason_codes[frame.reason.eq("parse_warnings")]
        warnings = Counter(code for codes in warned for code in codes.split("|"))
        manifest = {
            "schema_version": SCHEMAS["dataset"],
            "created_at": utc_now(),
            "provenance": provenance(source_commit),
            "parameters": parameters,
            "universe": {"parquet_sha256": document["parquet_sha256"], "fingerprint": document["universe"]},
            "batches": [
                {
                    "batch_id": batch_id,
                    "global_rank_start": int(row["min"]),
                    "global_rank_end": int(row["max"]),
                }
                for batch_id, row in ranges.iterrows()
            ],
            "counts": {
                "models": len(frame),
                "selected": len(selected),
                "excluded_by_filter": {name: int(frame.reason.eq(name).sum()) for name in FILTERS},
                "parse_warning_codes": dict(sorted(warnings.items())),
                "selected_by_coordinates_version": dict(
                    sorted(Counter(selected.coordinates_version).items())
                ),
            },
            "selected": fingerprint(selected.model_id),
            "files": {MODELS_FILE: sha256_file(partial / MODELS_FILE), BACKBONES: shards},
        }
        write_json(partial / DATASET, manifest)
        durable_replace(partial, out)
    return manifest
