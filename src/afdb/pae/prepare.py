"""afdb step4 prepare-pae: the PAE eligibility of the step-3 models and the download manifest.

A model gets a PAE when its CIF parsed with an allowed status and it is a strict monomer (one
model, one polymer entity, one chain, consistent with the step-3 flag) with CA and N-CA-C-O
atoms, a model length equal to its coordinate length and at most max_model_length, and a valid
model_id and version. The first failed rule, in REASON_ORDER, is the exclusion reason; all of
them are in pre_pae_reason_codes. The expected PAE size is the coordinate length.

Both outputs carry the universe fingerprint and the step identity (step-3 input, config, code
and content): a rerun with the same identity is a no-op, another one needs --overwrite, and a
new manifest needs an empty PAE storage.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from ..config import (
    ConfigurationError,
    IntegrityError,
    RuntimeFailure,
    atomic_write_json,
    config_path,
    nested,
    sha256_file,
)
from ..universe import PARENT_UNIVERSE_KEY, UNIVERSE_KEY, read_universe, universe_fingerprint
from . import (
    IDENTITY_KEY,
    check_identity,
    direct_pae_url,
    load_step,
    pae_path,
    read_identity,
    source_fingerprint,
    step_lock,
    table_sha256,
    utc_now,
    write_parquet,
)

PIPELINE_VERSION = "step4-prepare-pae-2.0.0"
# Relative to the installed afdb package (afdb.pae.source_fingerprint).
SOURCE_FILES = ("pae/__init__.py", "pae/prepare.py", "config.py", "state.py", "universe.py")
VALID_PARSE_STATUSES = ("PARSED_OK", "PARSED_WITH_WARNINGS")
POLICIES = ("allow_subset", "require_all")
INPUT_COLUMNS = (
    "model_id",
    "accession",
    "model_version",
    "model_start",
    "model_end",
    "file_exists",
    "download_state",
    "parse_status",
    "structural_scope_class",
    "n_models",
    "n_polymer_entities",
    "n_polymer_chains",
    "monomer_candidate_strict",
    "n_residues_with_CA",
    "n_residues_with_NCACO",
    "coordinate_sequence_length",
    "model_length",
    "model_id_pattern_valid",
    "canonical_sequence_length",
)
INTEGER_COLUMNS = (
    "n_models",
    "n_polymer_entities",
    "n_polymer_chains",
    "n_residues_with_CA",
    "n_residues_with_NCACO",
    "coordinate_sequence_length",
    "model_length",
    "canonical_sequence_length",
)
REASON_ORDER = (
    "CIF_OR_PARSE_UNAVAILABLE",
    "N_MODELS_NOT_ONE",
    "N_POLYMER_ENTITIES_NOT_ONE",
    "N_POLYMER_CHAINS_NOT_ONE",
    "STRICT_MONOMER_INVALID",
    "NO_CA",
    "NO_NCACO",
    "COORDINATE_LENGTH_MISSING_OR_NONPOSITIVE",
    "MODEL_LENGTH_MISSING_OR_NONPOSITIVE",
    "MODEL_COORDINATE_LENGTH_MISMATCH",
    "LENGTH_GT_MAXIMUM",
    "MODEL_ID_OR_VERSION_INVALID",
)


def _schema(fields: list[tuple[str, pa.DataType]], required: set[str]) -> pa.Schema:
    return pa.schema([pa.field(name, kind, nullable=name not in required) for name, kind in fields])


_STRING, _INT, _BOOL = pa.string(), pa.int64(), pa.bool_()
ELIGIBILITY_SCHEMA = _schema(
    [
        ("model_id", _STRING),
        ("accession", _STRING),
        ("model_version", _STRING),
        ("model_start", _INT),
        ("model_end", _INT),
        ("file_exists", _BOOL),
        ("download_state", _STRING),
        ("parse_status", _STRING),
        ("structural_scope_class", _STRING),
        ("n_models", _INT),
        ("n_polymer_entities", _INT),
        ("n_polymer_chains", _INT),
        ("monomer_candidate_strict", _BOOL),
        ("monomer_candidate_recomputed", _BOOL),
        ("monomer_candidate_consistent", _BOOL),
        ("n_residues_with_CA", _INT),
        ("n_residues_with_NCACO", _INT),
        ("coordinate_sequence_length", _INT),
        ("model_length", _INT),
        ("model_id_pattern_valid", _BOOL),
        ("canonical_sequence_length", _INT),
        ("expected_length", _INT),
        ("pre_pae_eligible", _BOOL),
        ("pre_pae_primary_reason", _STRING),
        ("pre_pae_reason_codes", _STRING),
        ("eligible", _BOOL),
        ("exclusion_reason", _STRING),
    ],
    {
        "model_id",
        "pre_pae_eligible",
        "pre_pae_primary_reason",
        "pre_pae_reason_codes",
        "eligible",
        "exclusion_reason",
    },
)
_MANIFEST_FIELDS = [
    ("model_id", _STRING),
    ("accession", _STRING),
    ("model_version", _STRING),
    ("model_start", _INT),
    ("model_end", _INT),
    ("parse_status", _STRING),
    ("pre_pae_eligible", _BOOL),
    ("monomer_candidate_strict", _BOOL),
    ("n_models", _INT),
    ("n_polymer_entities", _INT),
    ("n_polymer_chains", _INT),
    ("n_residues_with_CA", _INT),
    ("n_residues_with_NCACO", _INT),
    ("model_length", _INT),
    ("coordinate_sequence_length", _INT),
    ("expected_length", _INT),
    ("direct_pae_url", _STRING),
    ("target_path", _STRING),
    ("shard", _STRING),
    ("pae_already_available", _BOOL),
    ("pae_download_required", _BOOL),
]
MANIFEST_SCHEMA = _schema(_MANIFEST_FIELDS, {name for name, _ in _MANIFEST_FIELDS})


def _valid_identity(model_id: object, accession: object, version: object) -> bool:
    if model_id is None or pd.isna(model_id) or accession is None or pd.isna(accession):
        return False
    version_text = "" if version is None or pd.isna(version) else str(version).strip()
    return bool(
        re.fullmatch(r"[A-Za-z0-9._-]+", str(model_id).strip()) and re.fullmatch(r"[1-9][0-9]*", version_text)
    )


def evaluate_eligibility(
    frame: pd.DataFrame, *, allowed_parse_statuses: tuple[str, ...], max_model_length: int
) -> tuple[pd.DataFrame, dict[str, int], dict[str, int]]:
    """(eligibility table sorted by model_id, first-reason waterfall, count of models per reason)."""
    missing = sorted(set(INPUT_COLUMNS) - set(frame.columns))
    if missing:
        raise IntegrityError(f"the step-3 metadata lacks the columns {missing}")
    work = frame.loc[:, INPUT_COLUMNS].copy()
    if work.model_id.isna().any() or work.model_id.astype(str).str.strip().eq("").any():
        raise IntegrityError("null or empty model_id in the step-3 metadata")
    work["model_id"] = work.model_id.astype(str)
    if not work.model_id.is_unique:
        duplicates = work.model_id[work.model_id.duplicated()].head(10).tolist()
        raise IntegrityError(f"duplicate model_id in the step-3 metadata: {duplicates}")
    for name in INTEGER_COLUMNS:
        work[name] = pd.to_numeric(work[name], errors="coerce").astype("Int64")
    evaluable = work.file_exists.eq(True) & work.parse_status.isin(allowed_parse_statuses)
    topology = evaluable & work[["n_models", "n_polymer_entities", "n_polymer_chains"]].notna().all(axis=1)
    recomputed = (
        (work.n_models.eq(1) & work.n_polymer_entities.eq(1) & work.n_polymer_chains.eq(1))
        .astype("boolean")
        .where(topology, pd.NA)
    )
    observed = work.monomer_candidate_strict.astype("boolean")
    contradictions = topology & observed.notna() & observed.ne(recomputed)
    if contradictions.any():
        ids = work.loc[contradictions, "model_id"].head(10).tolist()
        raise IntegrityError(
            f"monomer_candidate_strict contradicts the step-3 topology of "
            f"{int(contradictions.sum())} models: {ids}"
        )
    consistent = observed.eq(recomputed).astype("boolean").where(topology & observed.notna(), pd.NA)
    identity_valid = pd.Series(
        [
            _valid_identity(*values)
            for values in zip(work.model_id, work.accession, work.model_version, strict=True)
        ],
        index=work.index,
        dtype=bool,
    )
    masks = {
        "CIF_OR_PARSE_UNAVAILABLE": ~evaluable,
        "N_MODELS_NOT_ONE": evaluable & ~work.n_models.eq(1).fillna(False),
        "N_POLYMER_ENTITIES_NOT_ONE": evaluable & ~work.n_polymer_entities.eq(1).fillna(False),
        "N_POLYMER_CHAINS_NOT_ONE": evaluable & ~work.n_polymer_chains.eq(1).fillna(False),
        "STRICT_MONOMER_INVALID": evaluable
        & ~(observed.eq(True).fillna(False) & consistent.eq(True).fillna(False)),
        "NO_CA": evaluable & ~work.n_residues_with_CA.gt(0).fillna(False),
        "NO_NCACO": evaluable & ~work.n_residues_with_NCACO.gt(0).fillna(False),
        "COORDINATE_LENGTH_MISSING_OR_NONPOSITIVE": evaluable
        & ~work.coordinate_sequence_length.gt(0).fillna(False),
        "MODEL_LENGTH_MISSING_OR_NONPOSITIVE": evaluable & ~work.model_length.gt(0).fillna(False),
        "MODEL_COORDINATE_LENGTH_MISMATCH": evaluable
        & work.model_length.notna()
        & work.coordinate_sequence_length.notna()
        & work.model_length.ne(work.coordinate_sequence_length),
        "LENGTH_GT_MAXIMUM": evaluable & work.model_length.gt(max_model_length).fillna(False),
        "MODEL_ID_OR_VERSION_INVALID": ~identity_valid,
    }
    primary = pd.Series("ELIGIBLE", index=work.index, dtype="string")
    unassigned = pd.Series(True, index=work.index)
    for reason in REASON_ORDER:
        selected = unassigned & masks[reason]
        primary.loc[selected] = reason
        unassigned &= ~selected
    codes = [
        "|".join(reason for reason in REASON_ORDER if bool(masks[reason].loc[index])) or "ELIGIBLE"
        for index in work.index
    ]
    eligible = primary.eq("ELIGIBLE")
    work["monomer_candidate_recomputed"] = recomputed
    work["monomer_candidate_consistent"] = consistent
    work["expected_length"] = work.coordinate_sequence_length
    work["pre_pae_eligible"] = eligible
    work["pre_pae_primary_reason"] = primary
    work["pre_pae_reason_codes"] = pd.Series(codes, index=work.index, dtype="string")
    work["eligible"] = eligible
    work["exclusion_reason"] = primary
    work["model_version"] = work.model_version.astype("string")
    work["accession"] = work.accession.astype("string")
    work = work.sort_values("model_id", kind="mergesort").reset_index(drop=True)
    waterfall = {reason: int(work.pre_pae_primary_reason.eq(reason).sum()) for reason in REASON_ORDER}
    waterfall["ELIGIBLE"] = int(work.pre_pae_eligible.sum())
    reason_counts = {
        reason: int(
            work.pre_pae_reason_codes.str.split("|").map(lambda codes, reason=reason: reason in codes).sum()
        )
        for reason in REASON_ORDER
    }
    return work[list(ELIGIBILITY_SCHEMA.names)], waterfall, reason_counts


def build_manifest(eligibility: pd.DataFrame, root: Path, storage_root: Path) -> pd.DataFrame:
    """The eligible models with their canonical PAE URL and target path (relative to root)."""
    selected = eligibility[eligibility.pre_pae_eligible.eq(True)].copy()
    targets = [
        pae_path(storage_root, str(model_id), str(version))
        for model_id, version in zip(selected.model_id, selected.model_version, strict=True)
    ]
    selected["direct_pae_url"] = [
        direct_pae_url(str(model_id), str(version))
        for model_id, version in zip(selected.model_id, selected.model_version, strict=True)
    ]
    selected["target_path"] = [target.relative_to(root).as_posix() for target in targets]
    selected["shard"] = [target.parent.name for target in targets]
    selected["pae_already_available"] = False
    selected["pae_download_required"] = True
    return (
        selected[list(MANIFEST_SCHEMA.names)].sort_values("model_id", kind="mergesort").reset_index(drop=True)
    )


def _arrow(frame: pd.DataFrame, schema: pa.Schema) -> pa.Table:
    return pa.Table.from_pandas(
        frame, schema=schema, preserve_index=False, safe=True
    ).replace_schema_metadata(None)


def settings(cfg: dict[str, Any]) -> tuple[tuple[str, ...], int, str]:
    """(allowed parse statuses, max_model_length, eligibility policy) of a prepare config."""
    statuses = tuple(nested(cfg, "allowed_parse_statuses"))
    maximum = nested(cfg, "max_model_length")
    policy = nested(cfg, "eligibility_policy")
    if not statuses or len(set(statuses)) != len(statuses) or not set(statuses) <= set(VALID_PARSE_STATUSES):
        raise ConfigurationError(f"allowed_parse_statuses must be distinct values of {VALID_PARSE_STATUSES}")
    if isinstance(maximum, bool) or not isinstance(maximum, int) or maximum < 1:
        raise ConfigurationError("max_model_length must be a positive integer")
    if policy not in POLICIES:
        raise ConfigurationError(f"eligibility_policy must be one of {POLICIES}")
    return statuses, maximum, policy


def run(config: str | Path, *, overwrite: bool = False) -> dict[str, Any]:
    """Write the eligibility and the manifest (or check them, a no-op); returns the report."""
    cfg, root, config = load_step(config, "step4_prepare")
    statuses, maximum, policy = settings(cfg)
    paths = {
        key: config_path(cfg, root, key)
        for key in (
            "input_step3c",
            "output_eligibility",
            "output_manifest",
            "pae_storage_root",
            "report_json",
        )
    }
    with step_lock(root, "step4 prepare-pae"):
        source = paths["input_step3c"]
        try:
            universe = read_universe(source)
        except RuntimeError as exc:
            raise IntegrityError(f"{source}: {exc}") from exc
        missing = sorted(set(INPUT_COLUMNS) - set(pq.read_schema(source).names))
        if missing:
            raise IntegrityError(f"{source} lacks the columns {missing}")
        frame = pq.read_table(source, columns=list(INPUT_COLUMNS)).to_pandas()
        eligibility, waterfall, reason_counts = evaluate_eligibility(
            frame, allowed_parse_statuses=statuses, max_model_length=maximum
        )
        eligible = eligibility.pre_pae_eligible
        contract = {
            "policy": policy,
            "input_model_count": len(eligibility),
            "eligible_model_count": int(eligible.sum()),
            "excluded_model_count": int((~eligible).sum()),
            "max_model_length": maximum,
            "exclusion_counts_by_reason": {
                str(reason): int(count)
                for reason, count in eligibility.loc[~eligible, "exclusion_reason"].value_counts().items()
            },
        }
        report: dict[str, Any] = {
            "status": "PASS",
            "step4_eligibility": contract,
            "waterfall": waterfall,
            "reason_counts": reason_counts,
            "allowed_parse_statuses": list(statuses),
            "expected_length_source": "coordinate_sequence_length",
            "step3_universe": universe,
            "created_at_utc": utc_now(),
        }
        if policy == "require_all" and contract["excluded_model_count"]:
            atomic_write_json(
                paths["report_json"], {**report, "status": "BLOCKED", "action": "REQUIRE_ALL_REJECTED"}
            )
            raise IntegrityError(
                f"eligibility_policy require_all, but models are excluded: "
                f"{contract['exclusion_counts_by_reason']}"
            )
        if not eligible.any():
            raise RuntimeFailure(f"no PAE-eligible model: {contract['exclusion_counts_by_reason']}")
        manifest = build_manifest(eligibility, root, paths["pae_storage_root"])
        tables = {
            paths["output_eligibility"]: _arrow(eligibility, ELIGIBILITY_SCHEMA),
            paths["output_manifest"]: _arrow(manifest, MANIFEST_SCHEMA),
        }
        identity = {
            "pipeline_version": PIPELINE_VERSION,
            "step3c_sha256": sha256_file(source),
            "config_sha256": sha256_file(config),
            "source_code_sha256": source_fingerprint(SOURCE_FILES),
            "max_model_length": maximum,
            "eligibility_content_sha256": table_sha256(tables[paths["output_eligibility"]]),
            "manifest_content_sha256": table_sha256(tables[paths["output_manifest"]]),
        }
        pae_universe = universe_fingerprint(manifest.model_id)
        report.update(identity=identity, pae_universe=pae_universe)
        existing = [path.exists() for path in tables]
        if any(existing) and not overwrite:
            remedy = "rerun afdb step4 prepare-pae with --overwrite to rebuild both outputs"
            if not all(existing):
                raise IntegrityError(
                    f"only one of {', '.join(path.name for path in tables)} exists: {remedy}"
                )
            for path in tables:
                check_identity(read_identity(path), identity, str(path), remedy)
                key = "manifest" if path == paths["output_manifest"] else "eligibility"
                if table_sha256(pq.read_table(path)) != identity[f"{key}_content_sha256"]:
                    raise IntegrityError(f"{path} was changed after prepare-pae wrote it: {remedy}")
            report["action"] = "NOOP"
        else:
            storage = paths["pae_storage_root"]
            if storage.exists() and any(storage.iterdir()):
                raise IntegrityError(
                    f"the PAE storage {storage} is not empty: a new manifest needs an empty "
                    "storage (move the PAE files of the earlier manifest away)"
                )
            write_parquet(
                paths["output_eligibility"],
                tables[paths["output_eligibility"]],
                {UNIVERSE_KEY: universe, IDENTITY_KEY: identity},
            )
            write_parquet(
                paths["output_manifest"],
                tables[paths["output_manifest"]],
                {UNIVERSE_KEY: pae_universe, PARENT_UNIVERSE_KEY: universe, IDENTITY_KEY: identity},
            )
            report["action"] = "OVERWRITTEN" if any(existing) else "CREATED"
        atomic_write_json(paths["report_json"], report)
        return report
