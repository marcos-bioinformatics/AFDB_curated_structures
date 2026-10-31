from __future__ import annotations

import sys
from pathlib import Path

from ..cli import read_and_preflight
from ..config import find_project_root, nested
from ..state import run_lock


def run(config: str | Path, *, dry_run: bool = False, resume: bool = False, retry_failed: bool = False):
    root = find_project_root(Path(config))
    command = "dry-run" if dry_run else "parse"
    with run_lock(root, command) as process_lock:
        cfg, result = read_and_preflight(
            config,
            "step3_parse",
            [
                "inputs.model_level",
                "inputs.full_download_manifest",
                "inputs.full_download_state",
                "inputs.cif_raw_root",
            ],
            [],
            dry_run,
            "step3 parse-cif",
            resume=resume,
        )
        result.outputs = ["data/parquet/step3c_model_metadata.parquet"]
        if dry_run:
            # The dry run also checks the qc ranges and the DSSP executable that the parse would run.
            from ..dssp import settings
            from ..parse import qc_settings

            qc_settings(cfg)
            settings(cfg)
            return result
        # One worker task parses and writes one canonical shard of models_per_output_shard models.
        # --resume skips the models already parsed; --retry-failed also parses the failed ones again.
        workers, models_per_shard = (
            int(nested(cfg, f"parallel.{key}"))
            for key in ("default_max_workers_laptop", "models_per_output_shard")
        )
        obsolete = nested(cfg, "parallel").get("models_per_batch")
        if obsolete is not None and obsolete != models_per_shard:
            print(
                f"warning: parallel.models_per_batch={obsolete} is obsolete and ignored; "
                f"canonical shards hold parallel.models_per_output_shard={models_per_shard} models",
                file=sys.stderr,
            )
        from .. import parse

        parse.parse_all(
            root, cfg, process_lock, workers, models_per_shard, resume=resume, retry_failed=retry_failed
        )
        return result
