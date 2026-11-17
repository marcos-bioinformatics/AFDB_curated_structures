"""Which step-3 models of a batch get a PAE (afdb batch pae), and why the others do not.

A model is eligible when its CIF parsed, it is a strict monomer, its coordinates cover its residue
range, it has at most MAX_MODEL_LENGTH residues and a PAE of the version of its coordinates can be
had. The rules are tested in the order of REASONS; the first one a model fails is its exclusion
reason. The PAE of an eligible model must be a square matrix of coordinate_sequence_length residues
(its expected length), of the AlphaFold DB version of its coordinates (pae_version): the model's
own, downloaded, or the v4 file imported with v4 coordinates (afdb batch import --allow-v4).

Only the step-3 columns of STEP3_COLUMNS are read.
"""

from __future__ import annotations

import re
from collections.abc import Collection

import numpy as np
import pandas as pd

from ..config import IntegrityError
from . import MAX_MODEL_LENGTH

STEP3_COLUMNS = (
    "model_id",
    "model_version",
    "parse_status",
    "monomer_candidate_strict",
    "model_length",
    "coordinate_sequence_length",
)
PARSED = ("PARSED_OK", "PARSED_WITH_WARNINGS")
REASONS = {
    "NOT_PARSED": "parse_status is neither PARSED_OK nor PARSED_WITH_WARNINGS: the CIF is missing "
    "or did not parse",
    "NOT_STRICT_MONOMER": "monomer_candidate_strict is not true: the CIF has more than one model, "
    "polymer entity or polymer chain",
    "MODEL_COORDINATE_LENGTH_MISMATCH": "coordinate_sequence_length differs from model_length: the "
    "coordinates do not cover the model's residue range, so the PAE size cannot be checked",
    "LENGTH_GT_MAXIMUM": f"coordinate_sequence_length above {MAX_MODEL_LENGTH:,} residues",
    "NO_PAE_FOR_COORDINATES": "the coordinates are of another AlphaFold DB version (afdb batch import "
    "--allow-v4) and no PAE file of that version was imported with them; the PAE of the model's own "
    "version would not match them",
}
# The model_id and version build a URL and a file name: no other characters.
_MODEL_ID = re.compile(r"[A-Za-z0-9._-]+")
_VERSION = re.compile(r"[1-9][0-9]*")


def evaluate(
    frame: pd.DataFrame, max_model_length: int = MAX_MODEL_LENGTH, imported: Collection[str] = ()
) -> pd.DataFrame:
    """model_id, model_version, pae_version, expected_length and exclusion_reason (None when
    eligible) of every step-3 model, sorted by model_id. pae_version is coordinates_version when
    frame has it (the models of other versions need their PAE in imported), else model_version."""
    ids, versions = frame.model_id.astype(str), frame.model_version.astype(str)
    valid = ids.map(lambda text: bool(_MODEL_ID.fullmatch(text))) & versions.map(
        lambda text: bool(_VERSION.fullmatch(text))
    )
    if not valid.all():
        raise IntegrityError(
            f"invalid model_id or model_version in the step-3 metadata: {ids[~valid][:5].tolist()}"
        )
    pae_versions = frame.get("coordinates_version", versions).astype(str)
    length = pd.to_numeric(frame.coordinate_sequence_length, errors="coerce")
    failed = [
        ~frame.parse_status.isin(PARSED),
        ~frame.monomer_candidate_strict.eq(True).fillna(False).astype(bool),
        length.ne(pd.to_numeric(frame.model_length, errors="coerce")),
        length.gt(max_model_length),
        pae_versions.ne(versions) & ~ids.isin(imported),
    ]
    # np.select takes the first rule that applies.
    reason = pd.Series(
        np.select([rule.to_numpy(bool) for rule in failed], list(REASONS), default=""),
        index=frame.index,
        dtype=object,
    )
    result = pd.DataFrame(
        {
            "model_id": ids,
            "model_version": versions,
            "pae_version": pae_versions,
            "expected_length": length.astype("Int64"),
            "exclusion_reason": reason.where(reason.ne(""), None),
        }
    )
    return result.sort_values("model_id", kind="mergesort").reset_index(drop=True)
