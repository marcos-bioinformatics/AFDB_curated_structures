from __future__ import annotations

import hashlib
import json
import os
import sys
import tempfile
import tomllib
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import yaml


class AfdbError(Exception):
    """Expected public CLI failure with a stable exit code."""

    exit_code = 5
    status = "FAIL"


class ConfigurationError(AfdbError):
    exit_code = 2


class PreflightBlocked(AfdbError):
    exit_code = 3
    status = "BLOCKED"


class IntegrityError(AfdbError):
    exit_code = 4


class RuntimeFailure(AfdbError):
    exit_code = 5


class LockOccupied(AfdbError):
    exit_code = 6


def is_workspace(path: Path) -> bool:
    """path is a marked workspace (a batch root): its .afdb-workspace.json holds the schema."""
    workspace_marker = path / ".afdb-workspace.json"
    if not workspace_marker.is_file():
        return False
    try:
        marker = json.loads(workspace_marker.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    return marker == {"schema_version": "afdb.workspace.v1"}


def _is_afdb_root(path: Path) -> bool:
    workspace_marker = path / ".afdb-workspace.json"
    if workspace_marker.is_file():
        if is_workspace(path):
            return True
        try:
            json.loads(workspace_marker.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return False
    marker = path / "pyproject.toml"
    if not marker.is_file():
        return False
    try:
        project = tomllib.loads(marker.read_text(encoding="utf-8")).get("project", {})
    except (OSError, tomllib.TOMLDecodeError):
        return False
    return project.get("name") in {"afdb-curated-structures", "afdb"} and (path / "src/afdb").is_dir()


def find_project_root(start: Path | None = None) -> Path:
    candidates = []
    if start is not None:
        candidate = start.expanduser().resolve()
        candidates.append(candidate if candidate.is_dir() else candidate.parent)
    candidates.extend([Path.cwd().resolve(), Path(__file__).resolve().parent])
    seen: set[Path] = set()
    for candidate in candidates:
        for parent in (candidate, *candidate.parents):
            if parent in seen:
                continue
            seen.add(parent)
            if _is_afdb_root(parent):
                return parent
    raise ConfigurationError(
        "no AFDB code root or marked workspace found (pyproject.toml or .afdb-workspace.json)"
    )


def resolve_project_path(root: Path, value: str, key: str) -> Path:
    raw = Path(value)
    if raw.is_absolute():
        raise ConfigurationError(f"{key}: absolute paths are not allowed: {value}")
    resolved = (root / raw).resolve()
    try:
        resolved.relative_to(root.resolve())
    except ValueError as exc:
        raise ConfigurationError(f"{key}: path outside the project root: {value}") from exc
    return resolved


class StrictSafeLoader(yaml.SafeLoader):
    pass


def _construct_mapping(loader: StrictSafeLoader, node: yaml.MappingNode, deep: bool = False):
    mapping: dict[Any, Any] = {}
    for key_node, value_node in node.value:
        key = loader.construct_object(key_node, deep=deep)
        if key in mapping:
            raise ConfigurationError(f"duplicate YAML key: {key}")
        mapping[key] = loader.construct_object(value_node, deep=deep)
    return mapping


StrictSafeLoader.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, _construct_mapping)

TOP_LEVEL_KEYS = {
    # sample and adaptive_concurrency are obsolete pilot keys: older configs still load and the
    # downloader ignores them. So is the top-level minimum_free_disk_gb: the disk preflight reads the
    # resources block. In step3_parse, benchmark (and parallel.models_per_batch) are obsolete pilot
    # keys that the parser ignores. IGNORED_KEYS lists every accepted key without effect.
    "step3_download": {
        "project_root",
        "scope",
        "strategy",
        "download_only",
        "parse_structures",
        "compress",
        "fixed_concurrency",
        "api_fallback_enabled",
        "api_concurrency",
        "api_requests_per_second",
        "resume",
        "minimum_free_disk_gb",
        "continue_on_permanent_failure",
        "inputs",
        "full_manifest",
        "full_ids_tsv",
        "full_state",
        "expected",
        "sample",
        "direct_download",
        "api_fallback",
        "rate_limit",
        "adaptive_concurrency",
        "storage",
        "resources",
        "output",
    },
    "step3_parse": {
        "project_root",
        "schema",
        "inputs",
        "expected",
        "parser",
        "parallel",
        "progress",
        "qc",
        "benchmark",
        "output",
        "dssp",
    },
    # The PAE steps (afdb.pae); afdb batch pae writes these configs (afdb.pae.batch.step4_configs).
    "step4_prepare": {
        "project_root",
        "input_step3c",
        "output_eligibility",
        "output_manifest",
        "pae_storage_root",
        "report_json",
        "max_model_length",
        "eligibility_policy",
        "allowed_parse_statuses",
    },
    "step4_download": {
        "project_root",
        "input_manifest",
        "storage_root",
        "state_path",
        "api_cache_path",
        "output_results_parquet",
        "output_results_csv",
        "output_summary_json",
        "provenance_manifest",
        "output_hashes",
        "fixed_concurrency",
        "max_pae_tolerance",
        "compression_level",
        "direct_download",
        "api_fallback",
        "rate_limit",
        "resources",
    },
    "step4_parse": {
        "project_root",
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
        "fixed_workers",
        "batch_size",
        "max_pae_tolerance",
    },
}


# Keys (dotted for nested ones) that older configs carry and the code never reads: they still
# load, with one warning line listing them; afdb batch prepare and config/production no longer
# write them. (parallel.models_per_batch has its own warning in afdb.steps.step3_parse_cif.)
IGNORED_KEYS = {
    "step3_download": (
        "scope",
        "strategy",
        "download_only",
        "parse_structures",
        "compress",
        "api_fallback_enabled",
        "api_concurrency",
        "api_requests_per_second",
        "resume",
        "minimum_free_disk_gb",
        "sample",
        "adaptive_concurrency",
        "direct_download.base_url",
        "direct_download.follow_redirects",
        "direct_download.keep_raw_cif",
        "direct_download.compress",
        "api_fallback.concurrency",
        "api_fallback.exact_model_match_required",
        "api_fallback.allow_legacy_entry_id_match",
        "api_fallback.allow_different_version_substitution",
        "api_fallback.cache_responses",
        "storage.temporary_suffix",
        "storage.fsync_final_file",
        "storage.calculate_sha256",
        "output.csv_encoding",
    ),
    "step3_parse": (
        "schema",
        "expected",
        "parser",
        "progress",
        "benchmark",
        "inputs.cif_gzip_root",
        "parallel.mode",
        "parallel.laptop_worker_candidates",
        "parallel.workstation_worker_candidates",
        "parallel.memory_safety_limit_gb",
        "qc.plddt_thresholds",
        "qc.calculate_backbone_bond_lengths",
        "qc.calculate_backbone_torsions",
        "qc.calculate_radius_of_gyration",
        "qc.calculate_bounding_box",
        "qc.calculate_ca_contact_density",
        "qc.calculate_all_atom_clashes",
        "output.metric_float_dtype",
        "output.csv_encoding",
        "output.csv_separator",
        "output.include_sequence_in_csv",
        "output.emit_long_residue_table",
    ),
}
_MISSING = object()


def ignored_keys(config: Mapping[str, Any], command: str) -> list[str]:
    """The IGNORED_KEYS of command present in config."""
    found = []
    for dotted in IGNORED_KEYS.get(command, ()):
        value: Any = config
        for part in dotted.split("."):
            value = value.get(part, _MISSING) if isinstance(value, Mapping) else _MISSING
        if value is not _MISSING:
            found.append(dotted)
    return found


def warn_ignored_keys(config: Mapping[str, Any], command: str, path: Path) -> None:
    """One stderr line listing the keys of config that have no effect, if any."""
    found = ignored_keys(config, command)
    if found:
        print(f"warning: {path}: keys without effect, ignored: {', '.join(found)}", file=sys.stderr)


def load_yaml_strict(path: Path, command: str | None = None) -> dict[str, Any]:
    config_path = path.expanduser().resolve()
    if not config_path.is_file():
        raise ConfigurationError(f"missing config: {config_path}")
    try:
        loaded = yaml.load(config_path.read_text(encoding="utf-8"), Loader=StrictSafeLoader)
    except ConfigurationError:
        raise
    except (OSError, yaml.YAMLError) as exc:
        raise ConfigurationError(f"invalid YAML: {config_path}: {exc}") from exc
    if not isinstance(loaded, dict):
        raise ConfigurationError("the YAML must hold a mapping at the top level")
    if command:
        allowed = TOP_LEVEL_KEYS[command]
        unknown = sorted(set(loaded) - allowed)
        if unknown:
            raise ConfigurationError(f"unknown keys for {command}: {', '.join(unknown)}")
    root = find_project_root(config_path)
    declared = loaded.get("project_root")
    if declared is None:
        raise ConfigurationError("missing required key project_root")
    if not isinstance(declared, str):
        raise ConfigurationError("project_root must be a string")
    declared_root = (config_path.parent / declared).resolve()
    if declared_root != root:
        raise ConfigurationError(f"project_root does not point to the AFDB root: {declared}")
    return loaded


def nested(config: Mapping[str, Any], dotted: str) -> Any:
    value: Any = config
    for part in dotted.split("."):
        if not isinstance(value, Mapping) or part not in value:
            raise ConfigurationError(f"missing required key {dotted}")
        value = value[part]
    return value


def config_path(config: Mapping[str, Any], root: Path, dotted: str) -> Path:
    value = nested(config, dotted)
    if not isinstance(value, str):
        raise ConfigurationError(f"{dotted} must be a path string")
    return resolve_project_path(root, value, dotted)


def sha256_file(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def temp_path(destination: Path) -> Path:
    destination.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=f".{destination.name}.", suffix=".tmp", dir=destination.parent)
    os.close(fd)
    return Path(name)


def atomic_write_text(destination: Path, text: str) -> None:
    temp = temp_path(destination)
    try:
        temp.write_text(text, encoding="utf-8")
        os.replace(temp, destination)
    finally:
        temp.unlink(missing_ok=True)


def atomic_write_json(destination: Path, value: Any) -> None:
    atomic_write_text(destination, json.dumps(value, indent=2, sort_keys=True) + "\n")
