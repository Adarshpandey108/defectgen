import json

import pytest

from defectgen.eval.select import (
    best_amount,
    best_k_for_both,
    group_means,
    main,
    seed_real_rows,
)
from defectgen.results import append_result, read_rows


def _row(method, k, n, seed, val, test=0.0):
    return {
        "run_id": f"leather-{method}-k{k}-n{n}-s{seed}",
        "seed": seed,
        "method": method,
        "k": k,
        "n_synthetic": n,
        "val_mask_map50": val,
        "test_mask_map50": test,
    }


def _grid():
    rows = []
    for s in range(3):
        rows += [_row("real", "3", 0, s, 0.50), _row("real", "all", 0, s, 0.70)]
        rows += [
            _row("synthetic", "3", 50, s, 0.55),
            _row("synthetic", "3", 100, s, 0.60),
            _row("synthetic", "3", 200, s, 0.60),  # tie with 100 -> smaller amount wins
            _row("synthetic", "all", 50, s, 0.72),
            _row("synthetic", "all", 100, s, 0.71),
        ]
    return [{k: str(v) for k, v in r.items()} for r in rows]


def test_group_means():
    g = group_means(_grid(), "synthetic", "3")
    assert g[50] == (pytest.approx(0.55), 3)


def test_best_amount_tie_goes_to_smaller():
    assert best_amount(_grid(), "3", 3) == (100, pytest.approx(0.60))
    assert best_amount(_grid(), "all", 3)[0] == 50


def test_best_amount_ignores_incomplete_groups():
    rows = _grid() + [{k: str(v) for k, v in _row("synthetic", "3", 400, 0, 0.99).items()}]
    assert best_amount(rows, "3", 3)[0] == 100
    with pytest.raises(ValueError):
        best_amount(rows, "5", 3)


def test_choice_never_depends_on_test():
    rows = _grid()
    for r in rows:
        if r["method"] == "synthetic" and r["n_synthetic"] == "50":
            r["test_mask_map50"] = "0.99"
    assert best_amount(rows, "3", 3)[0] == 100


def test_best_k_for_both_uses_val_gain_over_real():
    choice = best_k_for_both(_grid(), ["3", "all"], 3)
    assert choice["best_k"] == "3" and choice["n_synthetic"] == 100  # +0.10 beats +0.02
    assert choice["per_k"]["all"]["gain"] == pytest.approx(0.02)


def test_seed_real_rows_copies_only_real_and_is_idempotent(tmp_path):
    src, dst = tmp_path / "baseline.csv", tmp_path / "detector.csv"
    for r in [_row("real", "3", 0, 0, 0.5), _row("copy_paste", "3", 0, 0, 0.6)]:
        append_result(src, r)
    assert seed_real_rows(src, dst) == 1
    assert seed_real_rows(src, dst) == 0
    copied = read_rows(dst)
    assert [r["method"] for r in copied] == ["real"]
    assert copied[0]["timestamp"] == read_rows(src)[0]["timestamp"]  # original training time kept


def test_main_writes_json_unless_dry_run(tmp_path):
    csv = tmp_path / "d.csv"
    for r in _grid():
        append_result(csv, r)
    out = tmp_path / "sel.json"
    main(["--results-csv", str(csv), "--k", "3", "all", "--out", str(out), "--dry-run"])
    assert not out.exists()
    main(["--results-csv", str(csv), "--k", "3", "all", "--out", str(out)])
    assert json.loads(out.read_text())["best_k"] == "3"
