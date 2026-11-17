"""Secondary structure of each model with DSSP (the external mkdssp executable, version >= 4).

The parse runs mkdssp on the CIF of every model and maps its classic output onto the parsed
residues by author chain, residue number and insertion code: dssp_ss8 has one code per residue,
H alpha helix, G 3-10 helix, I pi helix, E strand, B bridge, T turn, S bend, - none (DSSP 4's
polyproline 'P' is written '-'). The fractions over all residues are helix H+G+I, strand E+B and
coil (the rest). DSSP is metadata, not a filter: on a failure the model keeps null DSSP fields.

The conda-forge mkdssp reads a 500 MB compound dictionary once per residue type (more than a
second per model); it also ships ccd-subset.cif, the 20 standard amino acids. small_dictionary_dir
makes mkdssp use that subset, ten times faster with the same output; a model it fails on is run
again with the full dictionary.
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

from .common import UsageError

EXECUTABLE = "mkdssp"
TIMEOUT_SECONDS = 120.0
MINIMUM_MAJOR_VERSION = 4
# libcifpp data directory: the environment variable that selects it and the files in it.
DATA_DIR_VARIABLE = "LIBCIFPP_DATA_DIR"
COMPOUND_DICTIONARY = "components.cif"
COMPOUND_SUBSET = "ccd-subset.cif"
HELIX, STRAND = frozenset("HGI"), frozenset("EB")
# Column 17 of the classic DSSP format -> 8-state code.
CLASSIC_TO_SS8 = {**{code: code for code in "HGIEBTS"}, " ": "-", "P": "-"}
# dssp_status: OK (every parsed residue has its DSSP state), DISABLED (afdb batch prepare
# --no-dssp), TIMEOUT (mkdssp ran longer than TIMEOUT_SECONDS), FAILED (mkdssp did not start or
# exited with an error) or UNALIGNED (the DSSP residues are not exactly the parsed residues). None
# of them excludes a model.
MODEL_FIELDS = (
    "dssp_fraction_helix",
    "dssp_fraction_strand",
    "dssp_fraction_coil",
    "dssp_status",
    "dssp_version",
)


def settings(enabled: bool = True) -> dict[str, Any]:
    """The DSSP settings of a parse, resolved once before the workers start: mkdssp on PATH, of
    version 4 or later (UsageError otherwise), with the small compound dictionary when its
    libcifpp ships one. enabled=False parses without DSSP (dssp_status DISABLED)."""
    if not enabled:
        return {"enabled": False}
    found = shutil.which(EXECUTABLE)
    if found is None:
        raise UsageError(
            "DSSP (mkdssp >= 4) was not found on PATH: install it (conda install -c conda-forge dssp, "
            "or apt install dssp), or prepare the batch with --no-dssp"
        )
    found = os.path.abspath(found)
    version, data_dir = executable_version(found), small_dictionary_dir(found)
    return {"enabled": True, "executable": found, "version": version, "timeout_seconds": TIMEOUT_SECONDS,
            "data_dir": data_dir}  # fmt: skip


def small_dictionary_dir(executable: str) -> str | None:
    """A libcifpp data directory (LIBCIFPP_DATA_DIR, else share/libcifpp of the executable's
    prefix) whose components.cif is the small subset, None without both files: symbolic links in a
    directory of this user under the temporary directory, safe to make from several processes."""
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
        options = {"capture_output": True, "encoding": "utf-8", "errors": "replace", "timeout": 60}
        done = subprocess.run([executable, "--version"], stdin=subprocess.DEVNULL, **options)
    except (OSError, subprocess.SubprocessError) as exc:
        raise UsageError(f"the DSSP executable {executable} does not run: {exc}") from exc
    output = f"{done.stdout}\n{done.stderr}".strip()
    match = re.search(r"\b(\d+)\.\d+(?:\.\d+)*\b", output)
    if done.returncode != 0 or match is None:
        raise UsageError(
            f"{executable} --version gave no DSSP version (exit {done.returncode}): {output[:200]!r}"
        )
    if int(match.group(1)) < MINIMUM_MAJOR_VERSION:
        raise UsageError(
            f"{executable} is DSSP {match.group(0)}: DSSP >= {MINIMUM_MAJOR_VERSION} is required "
            "(mmCIF input and --output-format)"
        )
    return match.group(0)


def classic_records(text: str) -> list[tuple[str, str, str, str, str]]:
    """(chain, residue number, insertion code, amino acid, state) of each residue of classic output:
    columns 6-10, 11, 12, 14 ('!' marks a chain break line, not a residue) and 17."""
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
    """The 8-state string in residue order; None unless the DSSP residues are exactly the parsed
    ones, matched by author chain, number and insertion code, with the same amino acid (DSSP writes
    bridged cysteines in lower case and other residues as X)."""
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
