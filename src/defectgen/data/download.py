"""Fetch one MVTec AD category, extract it, and verify per-folder file counts.

Usage:
    python -m defectgen.data.download                    # download + verify
    python -m defectgen.data.download --archive x.tar.xz # use a local archive
    python -m defectgen.data.download --dry-run          # only count what is on disk
"""

from __future__ import annotations

import argparse
import shutil
import sys
import tarfile
import urllib.request
from pathlib import Path
from typing import Any

from defectgen.config import get, load_config

Counts = dict[str, dict[str, int]]

MANUAL_DOWNLOAD_HELP = """[download] No download URL or archive given.
MVTec AD requires accepting its licence (CC BY-NC-SA 4.0) on a web form:
  https://www.mvtec.com/company/research/datasets/mvtec-ad/downloads
Then either:
  python -m defectgen.data.download --url '<leather.tar.xz link>'
  python -m defectgen.data.download --archive /path/to/leather.tar.xz"""


def category_root(cfg: dict[str, Any], data_root: Path | None = None) -> Path:
    """`<data_root>/<mvtec_subdir>/<category>` from data.yaml."""
    root = data_root or Path(get(cfg, "paths.data_root"))
    return root / get(cfg, "paths.mvtec_subdir") / get(cfg, "category")


def count_images(cat_root: Path, image_ext: str) -> Counts:
    """Count images per sub-folder of train/ and test/, and masks in ground_truth/."""
    counts: Counts = {}
    for split in ("train", "test", "ground_truth"):
        split_dir = cat_root / split
        if not split_dir.is_dir():
            continue
        counts[split] = {
            sub.name: sum(1 for f in sub.iterdir() if f.suffix.lower() == image_ext)
            for sub in sorted(split_dir.iterdir())
            if sub.is_dir()
        }
    return counts


def verify_counts(counts: Counts, expected: Counts) -> list[str]:
    """Problems found (empty list = OK). Every defect image must also have a mask."""
    problems: list[str] = []
    for split, folders in expected.items():
        for folder, n_expected in folders.items():
            n_found = counts.get(split, {}).get(folder, 0)
            if n_found != n_expected:
                problems.append(f"{split}/{folder}: expected {n_expected}, found {n_found}")
    for defect, n_images in counts.get("test", {}).items():
        if defect == "good":
            continue
        n_masks = counts.get("ground_truth", {}).get(defect, 0)
        if n_masks != n_images:
            problems.append(f"ground_truth/{defect}: {n_masks} masks for {n_images} images")
    return problems


def download_file(url: str, dest: Path) -> Path:
    """Stream `url` to `dest` (skips if already present)."""
    if dest.is_file() and dest.stat().st_size > 0:
        print(f"[download] archive already present: {dest}")
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    print(f"[download] {url} -> {dest}")
    with urllib.request.urlopen(url) as resp, tmp.open("wb") as fh:  # noqa: S310 (config URL)
        shutil.copyfileobj(resp, fh)
    tmp.rename(dest)
    return dest


def extract_archive(archive: Path, dest_dir: Path) -> None:
    """Extract a tar archive safely (no absolute paths / links outside dest)."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    print(f"[download] extracting {archive.name} -> {dest_dir}")
    with tarfile.open(archive) as tar:
        tar.extractall(dest_dir, filter="data")


def print_counts(counts: Counts) -> None:
    for split, folders in counts.items():
        for folder, n in folders.items():
            print(f"  {split:<13} {folder:<8} {n:>4}")


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--config", default="data", help="data config name or path")
    p.add_argument("--data-root", type=Path, default=None, help="override paths.data_root")
    p.add_argument("--url", default=None, help="override download.url")
    p.add_argument("--archive", type=Path, default=None, help="use a local .tar.xz instead")
    p.add_argument("--dry-run", action="store_true", help="no download; just count + verify")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    cfg = load_config(args.config)
    cat_root = category_root(cfg, args.data_root)
    image_ext = get(cfg, "download.image_ext")

    if not args.dry_run and not cat_root.is_dir():
        url = args.url or get(cfg, "download.url", default=None)
        if args.archive is None and not url:
            print(MANUAL_DOWNLOAD_HELP)
            return 1
        archive = args.archive or download_file(
            url, cat_root.parent / f"{get(cfg, 'category')}.tar.xz"
        )
        extract_archive(archive, cat_root.parent)

    if not cat_root.is_dir():
        print(f"[download] {cat_root} does not exist (dry run: nothing downloaded).")
        return 0 if args.dry_run else 1

    counts = count_images(cat_root, image_ext)
    print(f"[download] file counts for {cat_root}:")
    print_counts(counts)
    problems = verify_counts(counts, get(cfg, "expected_counts"))
    for problem in problems:
        print(f"[download] MISMATCH {problem}")
    if not problems:
        print("[download] all counts match expected_counts.")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
