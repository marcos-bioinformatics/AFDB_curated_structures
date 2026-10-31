from __future__ import annotations

import importlib.util
import json
import re
import tomllib
from pathlib import Path

import pytest
import yaml

import afdb
from afdb import cli
from afdb.cli import CommandResult
from afdb.config import ConfigurationError, IntegrityError, LockOccupied, PreflightBlocked, RuntimeFailure

ROOT = Path(__file__).resolve().parents[2]


def test_namespace_and_console_script() -> None:
    project = tomllib.loads((ROOT / "pyproject.toml").read_text())
    # One version: afdb.__version__, which the build reads (dynamic, no version in pyproject).
    assert "version" in project["project"]["dynamic"] and "version" not in project["project"]
    assert project["tool"]["setuptools"]["dynamic"]["version"] == {"attr": "afdb.__version__"}
    # CITATION.cff cites this version.
    assert yaml.safe_load((ROOT / "CITATION.cff").read_text(encoding="utf-8"))["version"] == afdb.__version__
    assert importlib.util.find_spec("afdb" + "_" + "pilot") is None
    # One console script: every command is an afdb subcommand.
    assert project["project"]["scripts"] == {"afdb": "afdb.cli:main"}
    assert not (ROOT / "src" / ("afdb" + "_" + "pilot")).exists()


def test_environment_pins_the_lower_bounds_of_pyproject() -> None:
    # pyproject.toml declares ranges from the validated versions; environment.yml pins exactly those.
    project = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
    environment = yaml.safe_load((ROOT / "environment.yml").read_text())
    pins = dict(item.split("==") for item in environment["dependencies"] if "==" in str(item))
    conda_names = {"duckdb": "python-duckdb", "PyYAML": "pyyaml"}
    requirements = [
        *project["dependencies"],
        *(r for extra in project["optional-dependencies"].values() for r in extra),
    ]
    for requirement in requirements:
        name, lower = re.fullmatch(r"([A-Za-z0-9_-]+)>=([0-9.]+)(,<[0-9.]+)?", requirement).group(1, 2)
        assert pins[conda_names.get(name, name)] == lower, requirement
    # The external tools are pinned too.
    assert {"dssp", "mmseqs2", "foldseek"} <= set(pins)


@pytest.mark.parametrize(
    "args",
    [
        ["--help"],
        ["select", "--help"],
        ["members", "--help"],
        ["step3", "--help"],
        ["step4", "--help"],
        ["step3", "download-cif", "--help"],
        ["step3", "parse-cif", "--help"],
        ["step4", "prepare-pae", "--help"],
        ["step4", "download-pae", "--help"],
        ["step4", "parse-pae", "--help"],
        ["universe", "--help"],
        ["export", "--help"],
        ["compact", "--help"],
        ["batch", "--help"],
        ["batch", "prepare", "--help"],
        ["batch", "run", "--help"],
        ["batch", "complete", "--help"],
        ["batch", "pae", "--help"],
        ["batch", "finalize", "--help"],
    ],
)
def test_help_tree(args: list[str]) -> None:
    with pytest.raises(SystemExit) as caught:
        cli.build_parser().parse_args(args)
    assert caught.value.code == 0


@pytest.mark.parametrize(
    "args",
    [
        ["unknown"],
        ["step3", "unknown"],
        ["step3", "parse-cif"],
        ["step3", "parse-cif", "--config", "x", "--overwrite"],
        ["step4", "download-pae", "--config", "x", "--overwrite"],
        ["select", "--source-dir", "x", "--output-dir", "y"],
        ["batch"],
        ["batch", "run"],
        ["batch", "pae", "--yes"],
        ["export", "--selection", "x"],
        # Counts, shard sizes and threads must be positive integers.
        ["batch", "prepare", "--universe", "u", "--batch-id", "b", "--rank-start", "1", "--count", "0"]
        + ["--workspace-root", "w"],
        ["compact", "--active-metadata", "a", "--canonical-backbone-dir", "b", "--exclusions", "e"]
        + ["--output-dir", "o", "--training-models-per-backbone-shard", "-1"],
        ["members", "--source-dir", "s", "--output-dir", "o", "--threads", "0"],
        ["universe", "--output-dir", "o", "--accessions", "a", "--source-commit", "c", "--threads", "x"],
    ],
)
def test_argument_errors_are_two(args: list[str]) -> None:
    with pytest.raises(SystemExit) as caught:
        cli.build_parser().parse_args(args)
    assert caught.value.code == 2


def test_dry_run_is_read_only(tmp_path: Path) -> None:
    # Hermetic: a marked workspace under tmp_path, not the repository tree.
    (tmp_path / ".afdb-workspace.json").write_text(json.dumps({"schema_version": "afdb.workspace.v1"}))
    (tmp_path / "data").mkdir()
    (tmp_path / "data/step3c_model_metadata.parquet").write_bytes(b"")
    config = tmp_path / "config/step4_prepare_pae.yaml"
    config.parent.mkdir()
    config.write_text(
        "project_root: ..\ninput_step3c: data/step3c_model_metadata.parquet\n"
        "output_eligibility: data/eligibility.parquet\n"
        "output_manifest: data/manifest.parquet\nreport_json: reports/step4.json\n"
    )
    before = {p: (p.stat().st_size, p.stat().st_mtime_ns) for p in tmp_path.rglob("*")}
    assert cli.main(["step4", "prepare-pae", "--config", str(config), "--dry-run"]) == 0
    assert {p: (p.stat().st_size, p.stat().st_mtime_ns) for p in tmp_path.rglob("*")} == before


@pytest.mark.parametrize(
    ("error", "code"),
    [
        (ConfigurationError("bad"), 2),
        (PreflightBlocked("missing"), 3),
        (IntegrityError("bad identity"), 4),
        (RuntimeFailure("boom"), 5),
        (LockOccupied("busy"), 6),
    ],
)
def test_normalized_exit_codes(monkeypatch, error, code) -> None:
    monkeypatch.setattr(cli, "_dispatch", lambda _args: (_ for _ in ()).throw(error))
    assert (
        cli.main(
            ["step3", "parse-cif", "--config", str(ROOT / "config/production/step3_parse.yaml"), "--dry-run"]
        )
        == code
    )


@pytest.mark.parametrize(
    ("error", "code"),
    [
        (ConfigurationError("bad"), 2),
        (PreflightBlocked("missing"), 3),
        (IntegrityError("bad identity"), 4),
        (RuntimeFailure("boom"), 5),
        (LockOccupied("busy"), 6),
        (FileNotFoundError("no input"), 3),
        (FileExistsError("output exists"), 3),
        (ValueError("bad value"), 2),
        (RuntimeError("gate failed"), 5),
        (KeyError("unexpected"), 5),
        (KeyboardInterrupt(), 130),
    ],
)
def test_production_commands_exit_with_the_documented_codes(monkeypatch, capsys, error, code) -> None:
    from afdb import batch

    def fail(*args, **kwargs):
        raise error

    monkeypatch.setattr(batch, "complete_batch", fail)
    assert cli.main(["batch", "complete", "--batch-root", "b000"]) == code
    err = capsys.readouterr().err
    # One line with the command and the error; a traceback only for an unexpected type.
    message = "interrupted" if code == 130 else f"{type(error).__name__}: {error}"
    assert err.endswith(f"afdb batch complete: {message}\n")
    assert ("Traceback" in err) is isinstance(error, KeyError)


def test_dispatches_one_orchestrator(monkeypatch) -> None:
    calls = []
    from afdb.steps import step3_parse_cif

    result = CommandResult("step3 parse-cif", ROOT / "config/production/step3_parse.yaml", ROOT, True)
    monkeypatch.setattr(
        step3_parse_cif, "run", lambda *args, **kwargs: calls.append((args, kwargs)) or result
    )
    assert cli.main(["step3", "parse-cif", "--config", str(result.config), "--dry-run"]) == 0
    assert len(calls) == 1 and calls[0][1] == {"dry_run": True, "resume": False, "retry_failed": False}


def test_production_subcommand_routes_to_its_handler(monkeypatch, capsys) -> None:
    from afdb import batch

    calls = []
    monkeypatch.setattr(
        batch, "complete_batch", lambda root, **kwargs: calls.append((root, kwargs)) or {"status": "COMPLETE"}
    )
    assert cli.main(["batch", "complete", "--batch-root", "b000"]) == 0
    assert calls == [(Path("b000"), {"accept_transient_failures": False})]
    assert json.loads(capsys.readouterr().out) == {"status": "COMPLETE"}
    with pytest.raises(SystemExit) as caught:
        cli.main(["batch", "prepare", "--batch-id", "b001", "--rank-start", "first"])
    assert caught.value.code == 2
