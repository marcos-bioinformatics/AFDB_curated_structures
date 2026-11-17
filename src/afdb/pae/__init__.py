"""Optional PAE (predicted aligned error) step 4 of a COMPLETE batch: `afdb batch pae`.

eligibility  afdb.pae.eligibility: which step-3 models get a PAE, and the reason of each other one
download     afdb.pae.download: download, validate and store (gzip) the AFDB PAE JSON files
metrics      afdb.pae.metrics: per-model metrics and per-residue profiles, one output table
batch        afdb.pae.batch: `afdb batch pae`, the stages under one lock and pae_manifest.json

The parameters are the constants of these modules; the paths below are relative to the batch root.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

from ..download import validate_url

# Recorded in pae_manifest.json and in the schema metadata of the output table.
PIPELINE_VERSION = "step4-pae-3.0.0"
# AlphaFold DB PAE files of models longer than this are not downloaded (the default maximum length
# of the universe).
MAX_MODEL_LENGTH = 1200
STORAGE = "data/raw/afdb_pae/json_gz"
# The download state and the lock of the step; afdb.batch refuses a retry of the core batch once
# state/step4b exists (STEP4_PATHS).
DOWNLOAD_STATE = "state/step4b/pae_download_state.sqlite"
LOCK = "state/step4b/pae.lock"
METADATA_PARQUET = "data/parquet/step4c_pae_metadata.parquet"
METADATA_CSV = "data/exports/step4c_pae_metadata.csv"
PAE_MANIFEST = "pae_manifest.json"
FILES_BASE = "https://alphafold.ebi.ac.uk/files"


def pae_url(model_id: str, model_version: str | int) -> str:
    """The version-pinned AlphaFold DB URL of a model's PAE JSON."""
    return validate_url(f"{FILES_BASE}/{model_id}-predicted_aligned_error_v{model_version}.json", "pae")


def pae_path(storage: Path, model_id: str, model_version: str | int) -> Path:
    """The stored (gzip) PAE file of a model: in sha256(model_id)[:2], as the CIF files."""
    shard = hashlib.sha256(model_id.encode()).hexdigest()[:2]
    return storage / shard / f"{model_id}-predicted_aligned_error_v{model_version}.json.gz"
