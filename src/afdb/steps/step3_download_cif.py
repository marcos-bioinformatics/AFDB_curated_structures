from __future__ import annotations

from pathlib import Path

from ..cli import finish_internal, read_and_preflight
from ..config import find_project_root
from ..state import run_lock


def run(config: str | Path, *, dry_run: bool = False, resume: bool = False, retry_failed: bool = False):
    root = find_project_root(Path(config))
    command = "dry-run" if dry_run else "download"
    with run_lock(root, command) as process_lock:
        cfg, result = read_and_preflight(
            config,
            "step3_download",
            ["inputs.model_level", "inputs.member_level", "inputs.step2_manifest"],
            ["full_manifest", "full_state"],
            dry_run,
            "step3 download-cif",
            resume=resume,
        )
        if dry_run:
            return result
        # Downloading always resumes from the state; --resume does not change which models are fetched.
        from ..download import download_all, prepare

        prepare(root, cfg, process_lock)
        return finish_internal(result, download_all(root, cfg, process_lock, retry_failed=retry_failed))
