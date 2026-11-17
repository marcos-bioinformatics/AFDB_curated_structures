"""The command line: one command per step. Every command prints its result as JSON on stdout,
except afdb batch files (a TSV)."""

from __future__ import annotations

import argparse
import csv
import json
import sys
import traceback
from contextlib import nullcontext
from pathlib import Path

from . import batch, finalize, pae, universe
from .common import exit_code

PIPELINE = """\
The six steps (afdb <command> --help for each one):
  1-2  afdb select          the Foldseek clusters of the AFDB clusters v6 files, filtered by pLDDT
  3    afdb universe        up to K models per cluster, ranked in a fixed unbiased order
  4    afdb batch prepare   a slice of the universe by rank, then afdb batch run: download (or
                            afdb batch files and import), parse and quality information
  5    afdb finalize        your filter (mean pLDDT >= X): the dataset
  6    afdb pae             optional: the predicted aligned error of the dataset's models

Exit codes: 0 OK, 2 usage, 3 blocked (missing input, existing output, transient failures, a file
of another version), 4 integrity, 5 execution, 6 lock held, 130 interrupted."""


def _plddt(value: str) -> float:
    if not 0.0 <= float(value) < 100.0:
        raise argparse.ArgumentTypeError(f"outside [0, 100): {value}")
    return float(value)


def _positive(value: str) -> int:
    if int(value) < 1:
        raise argparse.ArgumentTypeError(f"not a positive integer: {value}")
    return int(value)


def _files(batch_root: Path, out: Path | None) -> None:
    rows = batch.files(batch_root)
    with open(out, "w", newline="") if out else nullcontext(sys.stdout) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="afdb",
        description="A non-redundant, high-quality set of AlphaFold DB v6 structures.",
        epilog=PIPELINE,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    steps = parser.add_subparsers(dest="command", required=True, metavar="command")

    def command(where, name: str, help_text: str, handler, *paths: str, commit: bool = False):
        """A command: handler gets the options by name; paths are required path options."""
        sub = where.add_parser(name, help=help_text, description=help_text)
        sub.set_defaults(handler=handler)
        for path in paths:
            option, _, path_help = path.partition(": ")
            sub.add_argument(option, type=Path, required=True, help=path_help)
        if commit:
            sub.add_argument(
                "--source-commit",
                help="code commit to record (default: git describe "
                "--always --dirty of the checkout afdb runs from, otherwise none)",
            )
        return sub.add_argument

    add = command(
        steps, "select", "Steps 1-2: the Foldseek clusters with representative pLDDT > R and mean pLDDT > A",
        universe.select, "--source-dir: the AFDB clusters v6 files",
        "--output-dir: directory of the universe (clusters.parquet, clusters.json)", commit=True,
    )  # fmt: skip
    add("--downloaded-on", required=True, help="download date of the files (YYYY-MM-DD)")
    add("--rep-plddt-gt", type=_plddt, default=90.0, metavar="R", help="default %(default)g")
    add("--avg-plddt-gt", type=_plddt, default=85.0, metavar="A", help="default %(default)g")

    add = command(
        steps, "universe", "Step 3: up to K models per selected cluster, ranked in a fixed order: "
        "universe[_len<MIN>-<MAX>][_k<K>].parquet and its manifest (.json)",
        universe.build_universe, "--output-dir: the directory of afdb select",
        "--accessions: AlphaFold DB accession_ids.csv", commit=True,
    )  # fmt: skip
    add("--source-dir", type=Path, help="the AFDB clusters v6 files (default: those of afdb select)")
    add("--max-members-per-cluster", type=_positive, metavar="K", help="at most K per cluster (default: all)")
    add("--min-length", type=_positive, default=40, help="residues (default %(default)s)")
    add("--max-length", type=_positive, default=1200, help="residues (default %(default)s)")
    add("--temp-dir", type=Path, help="DuckDB temporary files (default --output-dir)")
    add("--memory-limit", default="4GB", help="DuckDB memory limit (default %(default)s)")
    add("--threads", type=_positive, default=8, help="DuckDB threads (default %(default)s)")

    batches = steps.add_parser("batch", help="Step 4: batches, slices of the universe by rank")
    group = batches.add_subparsers(dest="batch_command", required=True, metavar="command")
    root = "--batch-root: the batch directory (WORKSPACE_ROOT/BATCH_ID)"
    add = command(
        group, "prepare", "Step 4: the batch of a global_rank slice of the universe", batch.prepare,
        "--universe: universe Parquet of afdb universe (its manifest next to it)",
        "--workspace-root: directory of the batches", commit=True,
    )  # fmt: skip
    add("--batch-id", required=True, help="letters, digits, '.', '_' and '-'")
    add(
        "--rank-start",
        type=lambda value: value if value == "auto" else _positive(value),
        required=True,
        help="first global_rank, or auto: after every batch of --workspace-root",
    )
    add("--count", type=_positive, required=True, help="models in the batch")
    add("--no-dssp", dest="dssp_enabled", action="store_false", help="parse without DSSP")
    add = command(group, "files", "Step 4: the CIF files of a batch, for a bulk download (TSV)", _files, root)
    add("--out", type=Path, help="TSV to write (default: stdout)")
    add = command(
        group, "import", "Step 4: import CIF files you already have", batch.import_files, root, commit=True
    )
    add("--from", dest="source", type=Path, required=True, help="directory searched recursively")
    add("--allow-v4", action="store_true", help="also v4 files, recorded as coordinates_version 4")
    add = command(
        group, "run", "Step 4: download, parse and complete a batch (resumes)", batch.run, root, commit=True
    )
    retry = "try the transient download failures and the parse failures again (not HTTP 404/410)"
    add("--retry-failed", action="store_true", help=retry)
    add(
        "--accept-transient-failures",
        action="store_true",
        help="complete the batch although transient download failures remain (HTTP 429 budget spent, "
        "5xx, timeouts...); the dataset counts them as excluded",
    )
    add("--workers", type=_positive, default=8, help="parse processes (default %(default)s)")

    add = command(
        steps, "finalize", "Step 5: your filter on COMPLETE batches: the dataset", finalize.finalize,
        "--universe: the universe Parquet the batches were cut from", "--out: dataset directory to write",
        commit=True,
    )  # fmt: skip
    add("--batch-root", dest="batch_roots", type=Path, action="append", required=True, metavar="BATCH_ROOT",
        help="a COMPLETE batch (repeatable)")  # fmt: skip
    add("--min-model-plddt", type=_plddt, default=70.0, metavar="X", help="default %(default)g")
    add("--min-length", type=_positive, help="model_length (default: no bound)")
    add("--max-length", type=_positive, help="model_length (default: no bound)")

    add = command(
        steps, "pae", "Step 6 (optional): the PAE of a dataset's models, of their coordinates' version",
        pae.run, "--dataset: dataset directory of afdb finalize", commit=True,
    )  # fmt: skip
    add("--from", dest="source", type=Path, help="import local PAE JSON(.gz) files first")
    add("--workers", type=_positive, default=8, help="processes of the import (default %(default)s)")
    return parser


def main(argv: list[str] | None = None) -> int:
    options = vars(build_parser().parse_args(argv))
    name = " ".join(filter(None, (options.pop("command"), options.pop("batch_command", None))))
    handler = options.pop("handler")
    try:
        result = handler(**options)
    except KeyboardInterrupt:
        print(f"afdb {name}: interrupted", file=sys.stderr)
        return 130
    except Exception as exc:
        code = exit_code(exc)
        if code is None:
            traceback.print_exc()
        print(f"afdb {name}: {type(exc).__name__}: {exc}", file=sys.stderr)
        return code or 5
    if result is not None:
        print(json.dumps(result, indent=2, sort_keys=True))
    return 0
