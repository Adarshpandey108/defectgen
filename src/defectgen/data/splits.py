"""Build leakage-safe test / val / train-pool splits and nested K subsets.

All paths in splits.json are relative to the MVTec category root, e.g. `test/glue/003.png`.

Usage:
    python -m defectgen.data.splits             # build + validate + save data/splits.json
    python -m defectgen.data.splits --dry-run   # build + validate + print, do not save
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path
from typing import Any

from defectgen.config import get, load_config
from defectgen.data.download import category_root

GOOD = "good"
ALL = "all"
Splits = dict[str, Any]


class LeakageError(AssertionError):
    """Raised when an image appears in more than one split or K subsets are inconsistent."""


def mask_path_for(rel_image: str) -> str:
    """`test/glue/003.png` -> `ground_truth/glue/003_mask.png`."""
    path = Path(rel_image)
    defect = path.parent.name
    return f"ground_truth/{defect}/{path.stem}_mask{path.suffix}"


def list_images(cat_root: Path, folder: str, image_ext: str) -> list[str]:
    """Sorted relative image paths inside `<cat_root>/<folder>`."""
    directory = cat_root / folder
    files = sorted(f for f in directory.iterdir() if f.suffix.lower() == image_ext)
    return [f.relative_to(cat_root).as_posix() for f in files]


def _rng(seed: int, name: str) -> random.Random:
    """Independent, stable RNG per defect type so adding a type never reshuffles others."""
    return random.Random(f"{seed}:{name}")


def split_defect_type(
    images: list[str], test_n: int, val_n: int, seed: int, name: str
) -> tuple[list[str], list[str], list[str]]:
    """Shuffle once with a fixed seed, then cut into (test, val, train_pool)."""
    if len(images) < test_n + val_n + 1:
        raise ValueError(f"{name}: {len(images)} images is too few for test={test_n} val={val_n}")
    shuffled = images[:]
    _rng(seed, name).shuffle(shuffled)
    return shuffled[:test_n], shuffled[test_n : test_n + val_n], shuffled[test_n + val_n :]


def split_good(images: list[str], val_fraction: float, seed: int) -> tuple[list[str], list[str]]:
    """Clean test/good images -> (test, val)."""
    shuffled = images[:]
    _rng(seed, GOOD).shuffle(shuffled)
    n_val = round(len(shuffled) * val_fraction)
    return shuffled[n_val:], shuffled[:n_val]


def k_subsets(train_pool: list[str], k_values: list[int | str]) -> dict[str, list[str]]:
    """Nested prefixes of the (already shuffled) train pool: K=3 is inside K=5 is inside all."""
    out: dict[str, list[str]] = {}
    for k in k_values:
        if k == ALL:
            out[ALL] = train_pool[:]
            continue
        if int(k) > len(train_pool):
            raise ValueError(f"K={k} is larger than the train pool ({len(train_pool)})")
        out[str(k)] = train_pool[: int(k)]
    return out


def build_splits(cat_root: Path, cfg: dict[str, Any]) -> Splits:
    """Build the full splits dict from the files on disk and data.yaml."""
    image_ext = get(cfg, "download.image_ext")
    seed = int(get(cfg, "splits.seed"))
    k_values = get(cfg, "splits.k_values")
    splits: Splits = {
        "category": get(cfg, "category"),
        "seed": seed,
        "defect_types": list(get(cfg, "defect_types")),
        "test": {},
        "val": {},
        "train_pool": {},
        "k_subsets": {str(k): {} for k in k_values},
        "train_good": list_images(cat_root, "train/good", image_ext),
    }
    for defect in splits["defect_types"]:
        test, val, pool = split_defect_type(
            list_images(cat_root, f"test/{defect}", image_ext),
            int(get(cfg, "splits.test_per_type")),
            int(get(cfg, "splits.val_per_type")),
            seed,
            defect,
        )
        splits["test"][defect], splits["val"][defect], splits["train_pool"][defect] = (
            test,
            val,
            pool,
        )
        for k, subset in k_subsets(pool, k_values).items():
            splits["k_subsets"][k][defect] = subset
    good_test, good_val = split_good(
        list_images(cat_root, "test/good", image_ext),
        float(get(cfg, "splits.good_val_fraction")),
        seed,
    )
    splits["test"][GOOD], splits["val"][GOOD] = good_test, good_val
    validate_splits(splits)
    return splits


def _flatten(split: dict[str, list[str]]) -> set[str]:
    return {img for images in split.values() for img in images}


def validate_splits(splits: Splits) -> None:
    """Raise LeakageError if any image is shared across splits or K subsets are wrong."""
    groups = {
        "test": _flatten(splits["test"]),
        "val": _flatten(splits["val"]),
        "train_pool": _flatten(splits["train_pool"]),
        "train_good": set(splits["train_good"]),
    }
    names = list(groups)
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            shared = groups[a] & groups[b]
            if shared:
                examples = sorted(shared)[:3]
                raise LeakageError(f"{len(shared)} images in both {a} and {b}: {examples}")
    for defect, pool in splits["train_pool"].items():
        previous: set[str] = set()
        for k in _ordered_k(splits["k_subsets"]):
            subset = set(splits["k_subsets"][k][defect])
            if not subset <= set(pool):
                raise LeakageError(f"K={k}/{defect} uses images outside the train pool")
            if not previous <= subset:
                raise LeakageError(f"K subsets for {defect} are not nested at K={k}")
            previous = subset


def _ordered_k(k_subsets_: dict[str, Any]) -> list[str]:
    return sorted(k_subsets_, key=lambda k: float("inf") if k == ALL else int(k))


def k_train_images(splits: Splits, k: int | str) -> dict[str, list[str]]:
    """Real training defects for regime K (the only real defects a run may see)."""
    key = str(k)
    if key not in splits["k_subsets"]:
        raise KeyError(f"K={k} not in splits (have {list(splits['k_subsets'])})")
    return splits["k_subsets"][key]


def save_splits(splits: Splits, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(splits, indent=2) + "\n", encoding="utf-8")


def load_splits(path: Path) -> Splits:
    splits = json.loads(path.read_text(encoding="utf-8"))
    validate_splits(splits)
    return splits


def summarize(splits: Splits) -> str:
    lines = [f"{'type':<8}{'test':>6}{'val':>6}{'pool':>6}  K subsets"]
    for defect in [*splits["defect_types"], GOOD]:
        pool = splits["train_pool"].get(defect, [])
        ks = " ".join(f"K{k}={len(v.get(defect, []))}" for k, v in splits["k_subsets"].items())
        lines.append(
            f"{defect:<8}{len(splits['test'][defect]):>6}{len(splits['val'][defect]):>6}"
            f"{len(pool):>6}  {ks if defect != GOOD else '-'}"
        )
    lines.append(f"train/good (clean images to paint onto): {len(splits['train_good'])}")
    return "\n".join(lines)


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--config", default="data")
    p.add_argument("--data-root", type=Path, default=None)
    p.add_argument("--out", type=Path, default=None, help="override paths.splits_file")
    p.add_argument("--dry-run", action="store_true", help="build + print, do not save")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    cfg = load_config(args.config)
    splits = build_splits(category_root(cfg, args.data_root), cfg)
    print(f"[splits] seed={splits['seed']}")
    print(summarize(splits))
    if args.dry_run:
        print("[splits] dry run: not saved.")
        return 0
    out = args.out or Path(get(cfg, "paths.splits_file"))
    save_splits(splits, out)
    print(f"[splits] saved {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
