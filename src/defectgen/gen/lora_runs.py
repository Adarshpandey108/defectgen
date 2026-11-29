"""Bookkeeping for finished LoRA runs: collect run_info.json files, carry runs across sessions.

Layout written by train_lora.py: <root>/k<K>/<defect>/{final/, checkpoints/, samples/,
run_info.json}. Dry runs live under <root>/dryrun/ and are always ignored here.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any


def _completed_infos(root: Path) -> list[tuple[Path, dict[str, Any]]]:
    found = []
    for info_path in sorted(root.rglob("run_info.json")):
        if "dryrun" in info_path.relative_to(root).parts:
            continue
        info = json.loads(info_path.read_text())
        if info.get("complete") and not info.get("dry_run"):
            found.append((info_path.parent, info))
    return found


def collect_run_infos(root: Path) -> list[dict[str, Any]]:
    """One dict per completed (non-dry) run under `root`, deduplicated by run_id."""
    by_id: dict[str, dict[str, Any]] = {}
    for _, info in _completed_infos(root):
        by_id.setdefault(info["run_id"], info)
    return [by_id[k] for k in sorted(by_id)]


def import_completed_runs(sources: list[Path], dest_root: Path) -> list[str]:
    """Copy completed runs found under `sources` into `dest_root` (skip ones already there).

    Lets a new Kaggle session resume: add the previous session's output as an input, and its
    finished LoRAs are copied over so train_lora.py skips them.
    """
    imported = []
    for source in sources:
        if not source.is_dir():
            continue
        for run_dir, info in _completed_infos(source):
            target = dest_root / f"k{info['k']}" / info["defect"]
            if (target / "run_info.json").is_file():
                continue
            shutil.copytree(run_dir, target, dirs_exist_ok=True)
            imported.append(info["run_id"])
    return imported
