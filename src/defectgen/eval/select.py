"""Phase 4 choices, made on VAL only (test is never read here).

- best_amount: for one K, the synthetic amount (images per type) with the highest mean val
  mask mAP50 over seeds.
- best_k_for_both: the K where the best synthetic amount gains most over real-only on val;
  "synthetic + copy-paste" is run there.
- seed_real_rows: the real-only runs are the "0 synthetic images" points of the Phase 4 grid.
  They were already trained in Phase 1 with identical settings, so their rows are copied into
  the detector CSV instead of being retrained.

Usage:
    python -m defectgen.eval.select --results-csv results/detector.csv
    python -m defectgen.eval.select --results-csv results/detector.csv --out results/selection.json
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

from defectgen.results import append_result, read_rows, read_run_ids

VAL_METRIC = "val_mask_map50"


def group_means(
    rows: list[dict[str, str]], method: str, k: str, metric: str = VAL_METRIC
) -> dict[int, tuple[float, int]]:
    """{n_synthetic: (mean metric, number of seeds)} for one method and K."""
    groups: dict[int, list[float]] = {}
    for r in rows:
        if r["method"] == method and str(r["k"]) == str(k):
            groups.setdefault(int(r.get("n_synthetic") or 0), []).append(float(r[metric]))
    return {n: (statistics.fmean(v), len(v)) for n, v in groups.items()}


def best_amount(
    rows: list[dict[str, str]], k: str, min_seeds: int, metric: str = VAL_METRIC
) -> tuple[int, float]:
    """(amount, mean val) of the best synthetic amount for K; ties go to the smaller amount."""
    groups = group_means(rows, "synthetic", k, metric)
    complete = {n: m for n, (m, count) in groups.items() if count >= min_seeds}
    if not complete:
        raise ValueError(f"no synthetic amount for K={k} has {min_seeds} seeds")
    best = min(complete, key=lambda n: (-complete[n], n))
    return best, complete[best]


def best_k_for_both(
    rows: list[dict[str, str]], k_values: list[str], min_seeds: int, metric: str = VAL_METRIC
) -> dict[str, object]:
    """K with the largest val gain of its best synthetic amount over real-only (ties: first K)."""
    per_k = {}
    for k in k_values:
        n, syn = best_amount(rows, k, min_seeds, metric)
        real = group_means(rows, "real", k, metric).get(0)
        if real is None or real[1] < min_seeds:
            raise ValueError(f"real-only K={k} has fewer than {min_seeds} seeds")
        per_k[k] = {
            "n_synthetic": n,
            "val_synthetic": syn,
            "val_real": real[0],
            "gain": syn - real[0],
        }
    best = max(k_values, key=lambda k: (per_k[k]["gain"], -k_values.index(k)))
    return {
        "metric": metric,
        "per_k": per_k,
        "best_k": best,
        "n_synthetic": per_k[best]["n_synthetic"],
    }


def seed_real_rows(source_csv: Path, target_csv: Path) -> int:
    """Copy real-only rows from `source_csv` into `target_csv` (skipping ones already there)."""
    done = read_run_ids(target_csv)
    added = 0
    for row in read_rows(source_csv):
        if row["method"] == "real" and row["run_id"] not in done:
            append_result(target_csv, row)
            added += 1
    return added


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--results-csv", type=Path, required=True)
    p.add_argument("--k", nargs="+", default=["3", "5", "all"])
    p.add_argument("--min-seeds", type=int, default=3)
    p.add_argument("--out", type=Path, default=None, help="write the choice as JSON")
    p.add_argument("--dry-run", action="store_true", help="print only, never write --out")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    choice = best_k_for_both(read_rows(args.results_csv), list(args.k), args.min_seeds)
    text = json.dumps(choice, indent=2)
    print(text)
    if args.out and not args.dry_run:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
