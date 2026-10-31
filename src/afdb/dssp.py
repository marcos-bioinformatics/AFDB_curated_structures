"""Secondary structure of each model with DSSP (the external mkdssp executable, version >= 4).

The parse workers run mkdssp on the CIF of every parsed model. Its classic output is mapped onto
the parsed residues by author chain, residue number and insertion code, so dssp_ss8 holds one
code per residue of the backbone arrays, in their order:
  H alpha helix, G 3-10 helix, I pi helix, E strand, B isolated bridge, T turn, S bend, - none.
DSSP 4 also assigns the polyproline II helix 'P', only to residues it leaves without any other
state; it is written '-' to keep the classic 8 states. The model fractions, over all residues,
are helix H+G+I, strand E+B and coil (the rest).

DSSP is metadata, not a filter: a model on which DSSP fails keeps its parse status, with null
dssp_ss8 and fractions and a dssp_status other than OK (see STATUSES).
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from .config import ConfigurationError

DEFAULT_EXECUTABLE = "mkdssp"
DEFAULT_TIMEOUT_SECONDS = 120.0
MINIMUM_MAJOR_VERSION = 4
CONFIG_KEYS = ("enabled", "executable", "timeout_seconds")
SS8_CODES = "HGIEBTS-"
HELIX, STRAND = frozenset("HGI"), frozenset("EB")
# Column 17 of the classic DSSP format -> 8-state code.
CLASSIC_TO_SS8 = {**{code: code for code in "HGIEBTS"}, " ": "-", "P": "-"}
STATUSES = {
    "OK": "every parsed residue has its DSSP state",
    "DISABLED": "dssp.enabled is false",
    "TIMEOUT": "mkdssp ran longer than dssp.timeout_seconds",
    "FAILED": "mkdssp did not start or exited with an error",
    "UNALIGNED": "the DSSP residues are not exactly the parsed residues",
}
# Statuses counted as DSSP warnings in the parse summary; none of them excludes a model.
WARNING_STATUSES = frozenset({"TIMEOUT", "FAILED", "UNALIGNED"})
MODEL_FIELDS = (
    "dssp_fraction_helix",
    "dssp_fraction_strand",
    "dssp_fraction_coil",
    "dssp_status",
    "dssp_version",
)


def settings(config: Mapping[str, Any]) -> dict[str, Any]:
    """The dssp block of a step3_parse config, resolved once before the workers start.

    Optional keys: enabled (default true), executable (default mkdssp, looked up on PATH) and
    timeout_seconds per model (default 120). With DSSP enabled, an executable that is missing,
    does not run or is older than version 4 is a configuration error.
    """
    block = config.get("dssp")
    block = {} if block is None else block
    if not isinstance(block, Mapping):
        raise ConfigurationError("dssp must be a mapping")
    unknown = sorted(set(block) - set(CONFIG_KEYS))
    if unknown:
        raise ConfigurationError(f"unknown dssp keys: {', '.join(map(str, unknown))}")
    enabled = block.get("enabled", True)
    if type(enabled) is not bool:
        raise ConfigurationError(f"dssp.enabled must be true or false: {enabled!r}")
    if not enabled:
        return {"enabled": False}
    executable = block.get("executable", DEFAULT_EXECUTABLE)
    timeout = block.get("timeout_seconds", DEFAULT_TIMEOUT_SECONDS)
    if not isinstance(executable, str) or not executable.strip():
        raise ConfigurationError(f"dssp.executable must be a command name or path: {executable!r}")
    if type(timeout) not in (int, float) or not timeout > 0:
        raise ConfigurationError(f"dssp.timeout_seconds must be a positive number: {timeout!r}")
    found = shutil.which(executable)
    if found is None:
        raise ConfigurationError(
            f"dssp.enabled is true but the DSSP executable {executable!r} was not found: install "
            "DSSP >= 4 (conda install -c conda-forge dssp, or apt install dssp), point "
            "dssp.executable to mkdssp, or set dssp.enabled: false"
        )
    found = os.path.abspath(found)
    return {
        "enabled": True,
        "executable": found,
        "version": executable_version(found),
        "timeout_seconds": float(timeout),
    }


def executable_version(executable: str) -> str:
    """The version printed by `executable --version`, which must be DSSP 4 or later."""
    try:
        done = subprocess.run(
            [executable, "--version"],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            encoding="utf-8",
            errors="replace",
            timeout=60,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise ConfigurationError(f"the DSSP executable {executable} does not run: {exc}") from exc
    output = f"{done.stdout}\n{done.stderr}".strip()
    match = re.search(r"\b(\d+)\.\d+(?:\.\d+)*\b", output)
    if done.returncode != 0 or match is None:
        raise ConfigurationError(
            f"{executable} --version gave no DSSP version (exit {done.returncode}): {output[:200]!r}"
        )
    if int(match.group(1)) < MINIMUM_MAJOR_VERSION:
        raise ConfigurationError(
            f"{executable} is DSSP {match.group(0)}: DSSP >= {MINIMUM_MAJOR_VERSION} is required "
            "(mmCIF input and --output-format)"
        )
    return match.group(0)


def classic_records(text: str) -> list[tuple[str, str, str, str, str]]:
    """(chain, residue number, insertion code, amino acid, state) of each residue of classic output.

    Fixed columns of the classic format: 6-10 residue number, 11 insertion code, 12 chain,
    14 amino acid ('!' marks a chain break line, not a residue) and 17 the state.
    """
    lines = text.splitlines()
    start = next((i for i, line in enumerate(lines) if line.startswith("  #  RESIDUE")), None)
    if start is None:
        return []
    return [
        (line[11], line[5:10].strip(), line[10].strip(), line[13], line[16])
        for line in lines[start + 1 :]
        if len(line) >= 17 and line[13] != "!"
    ]


def align(
    records: Sequence[tuple[str, str, str, str, str]], residues: Sequence[Mapping[str, Any]]
) -> str | None:
    """The 8-state string in residue order; None unless the DSSP residues are exactly the parsed ones.

    Each DSSP residue must match one parsed residue by author chain, residue number and
    insertion code, with the same amino acid (DSSP writes bridged cysteines in lower case and
    other residues as X), and every parsed residue must have a state.
    """
    keys = [(str(r["auth_chain"]), str(r["auth_seq"]), str(r["ins"] or "")) for r in residues]
    position = {key: index for index, key in enumerate(keys)}
    if len(position) != len(keys) or len(records) != len(keys):
        return None
    codes: list[str | None] = [None] * len(keys)
    for chain, number, insertion, amino_acid, state in records:
        index = position.get((chain, number, insertion))
        code = CLASSIC_TO_SS8.get(state)
        if index is None or codes[index] is not None or code is None:
            return None
        letter = residues[index]["letter"]
        if amino_acid.isupper() and "X" not in (amino_acid, letter) and amino_acid != letter:
            return None
        codes[index] = code
    return "".join(codes)  # type: ignore[arg-type]


def model_fields(status: str, version: str | None, codes: str | None = None) -> dict[str, Any]:
    if codes:
        n = len(codes)
        helix = sum(code in HELIX for code in codes)
        strand = sum(code in STRAND for code in codes)
        fractions = (helix / n, strand / n, (n - helix - strand) / n)
    else:
        fractions = (None, None, None)
    return dict(zip(MODEL_FIELDS, (*fractions, status, version), strict=True))


def assign(
    cif_path: Path, residues: Sequence[Mapping[str, Any]], dssp: Mapping[str, Any] | None
) -> tuple[str | None, dict[str, Any]]:
    """(dssp_ss8, model fields) of one parsed model; dssp comes from settings(), None = disabled.

    A failure is reported on stderr and gives a null string and null fractions.
    """
    if not dssp or not dssp.get("enabled"):
        return None, model_fields("DISABLED", None)
    version = dssp["version"]
    try:
        done = subprocess.run(
            [dssp["executable"], "--output-format", "dssp", str(cif_path)],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            encoding="utf-8",
            errors="replace",
            timeout=dssp["timeout_seconds"],
        )
    except subprocess.TimeoutExpired:
        return _failure(cif_path, "TIMEOUT", version, f"no result after {dssp['timeout_seconds']:g} s")
    except (OSError, subprocess.SubprocessError) as exc:
        return _failure(cif_path, "FAILED", version, str(exc))
    if done.returncode != 0:
        message = " ".join(done.stderr.split())[:300]
        return _failure(cif_path, "FAILED", version, f"exit {done.returncode}: {message}")
    records = classic_records(done.stdout)
    codes = align(records, residues)
    if codes is None:
        return _failure(
            cif_path,
            "UNALIGNED",
            version,
            f"{len(records)} DSSP residues for {len(residues)} parsed residues",
        )
    return codes, model_fields("OK", version, codes)


def _failure(cif_path: Path, status: str, version: str, detail: str) -> tuple[None, dict[str, Any]]:
    print(
        f"warning: DSSP {status} for {Path(cif_path).name}: {detail}; the model keeps null DSSP "
        "fields and is not excluded",
        file=sys.stderr,
    )
    return None, model_fields(status, version)
