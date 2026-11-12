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

libcifpp, the library behind mkdssp, reads the compound of every residue type from
components.cif in its data directory. The conda-forge builds ship the whole Chemical Component
Dictionary there (about 500 MB), and mkdssp opens it once per residue type: more than a second
per model. They also ship ccd-subset.cif, with the 20 standard amino acids. By default mkdssp
runs with a private data directory in which that subset is components.cif (see
small_dictionary_dir): the same output in about a tenth of the time. A model on which that run
fails or does not align is run again with the full dictionary before it counts as a failure.
"""

from __future__ import annotations

import hashlib
import os
import re
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from .config import ConfigurationError

DEFAULT_EXECUTABLE = "mkdssp"
DEFAULT_TIMEOUT_SECONDS = 120.0
MINIMUM_MAJOR_VERSION = 4
CONFIG_KEYS = ("enabled", "executable", "timeout_seconds", "small_compound_dictionary")
# libcifpp data directory: the environment variable that selects it and the files in it.
DATA_DIR_VARIABLE = "LIBCIFPP_DATA_DIR"
COMPOUND_DICTIONARY = "components.cif"
COMPOUND_SUBSET = "ccd-subset.cif"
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

    Optional keys: enabled (default true), executable (default mkdssp, looked up on PATH),
    timeout_seconds per model (default 120) and small_compound_dictionary (default true: run
    mkdssp with the small compound dictionary when its libcifpp ships one). With DSSP enabled, an
    executable that is missing, does not run or is older than version 4 is a configuration error.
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
    small = block.get("small_compound_dictionary", True)
    if type(small) is not bool:
        raise ConfigurationError(f"dssp.small_compound_dictionary must be true or false: {small!r}")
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
        "data_dir": small_dictionary_dir(found) if small else None,
    }


def small_dictionary_dir(executable: str) -> str | None:
    """A libcifpp data directory whose components.cif is the small subset; None if not applicable.

    The source is LIBCIFPP_DATA_DIR or, without it, share/libcifpp next to the executable's bin
    directory. It applies only when the source holds both components.cif and ccd-subset.cif. The
    directory is made once per source under the temporary directory, owned by this user, with
    symbolic links to the files of the source (mmCIF dictionaries included); it is safe to make
    it from several processes at once.
    """
    source = Path(
        os.environ.get(DATA_DIR_VARIABLE) or Path(executable).resolve().parent.parent / "share/libcifpp"
    )
    if not (source / COMPOUND_DICTIONARY).is_file() or not (source / COMPOUND_SUBSET).is_file():
        return None
    source = source.resolve()
    digest = hashlib.sha256(str(source).encode()).hexdigest()[:16]
    target = Path(tempfile.gettempdir()) / f"afdb-libcifpp-{os.getuid()}-{digest}"
    try:
        target.mkdir(mode=0o700, exist_ok=True)
        if target.is_symlink() or target.stat().st_uid != os.getuid():
            return None
        links = {
            path.name: path
            for path in source.iterdir()
            if path.name not in (COMPOUND_DICTIONARY, f"{COMPOUND_DICTIONARY}.gz")
        }
        links[COMPOUND_DICTIONARY] = source / COMPOUND_SUBSET
        for name, destination in links.items():
            link = target / name
            if link.is_symlink() and Path(os.readlink(link)) == destination:
                continue
            temporary = target / f".{name}.{os.getpid()}"
            temporary.unlink(missing_ok=True)
            temporary.symlink_to(destination)
            os.replace(temporary, link)
    except OSError:
        return None
    return str(target)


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

    A failure is reported on stderr and gives a null string and null fractions. With the small
    compound dictionary (dssp["data_dir"]), a run that fails or does not align is repeated with
    the full dictionary of the environment, so the small one can only make DSSP faster.
    """
    if not dssp or not dssp.get("enabled"):
        return None, model_fields("DISABLED", None)
    version = dssp["version"]
    data_dir = dssp.get("data_dir")
    codes, status, detail = _run(cif_path, residues, dssp, data_dir)
    if codes is None and data_dir is not None and status != "TIMEOUT":
        codes, status, detail = _run(cif_path, residues, dssp, None)
    if codes is None:
        return _failure(cif_path, status, version, detail)
    return codes, model_fields("OK", version, codes)


def _run(
    cif_path: Path, residues: Sequence[Mapping[str, Any]], dssp: Mapping[str, Any], data_dir: str | None
) -> tuple[str | None, str, str]:
    """(dssp_ss8, status, failure detail) of one mkdssp run; data_dir replaces LIBCIFPP_DATA_DIR."""
    try:
        done = subprocess.run(
            [dssp["executable"], "--output-format", "dssp", str(cif_path)],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            encoding="utf-8",
            errors="replace",
            timeout=dssp["timeout_seconds"],
            env=None if data_dir is None else {**os.environ, DATA_DIR_VARIABLE: data_dir},
        )
    except subprocess.TimeoutExpired:
        return None, "TIMEOUT", f"no result after {dssp['timeout_seconds']:g} s"
    except (OSError, subprocess.SubprocessError) as exc:
        return None, "FAILED", str(exc)
    if done.returncode != 0:
        message = " ".join(done.stderr.split())[:300]
        return None, "FAILED", f"exit {done.returncode}: {message}"
    records = classic_records(done.stdout)
    codes = align(records, residues)
    if codes is None:
        return None, "UNALIGNED", f"{len(records)} DSSP residues for {len(residues)} parsed residues"
    return codes, "OK", ""


def _failure(cif_path: Path, status: str, version: str, detail: str) -> tuple[None, dict[str, Any]]:
    print(
        f"warning: DSSP {status} for {Path(cif_path).name}: {detail}; the model keeps null DSSP "
        "fields and is not excluded",
        file=sys.stderr,
    )
    return None, model_fields(status, version)
