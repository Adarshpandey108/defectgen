import csv
from pathlib import Path

import pytest

from defectgen.results import (
    ResultsError,
    append_result,
    read_rows,
    read_run_ids,
    run_exists,
)


def test_append_creates_file_with_header(tmp_path: Path):
    path = tmp_path / "sub" / "r.csv"
    append_result(path, {"run_id": "a", "seed": 0, "map50": 0.5})
    with path.open() as fh:
        rows = list(csv.reader(fh))
    assert rows[0][:2] == ["run_id", "seed"]
    assert "timestamp" in rows[0]
    assert len(rows) == 2


def test_append_never_overwrites(tmp_path: Path):
    path = tmp_path / "r.csv"
    append_result(path, {"run_id": "a", "seed": 0, "map50": 0.5})
    append_result(path, {"run_id": "b", "seed": 1, "map50": 0.6})
    rows = read_rows(path)
    assert [r["run_id"] for r in rows] == ["a", "b"]
    assert rows[1]["seed"] == "1"


def test_duplicate_run_id_rejected(tmp_path: Path):
    path = tmp_path / "r.csv"
    append_result(path, {"run_id": "a", "seed": 0})
    with pytest.raises(ResultsError):
        append_result(path, {"run_id": "a", "seed": 0})


def test_new_column_rejected(tmp_path: Path):
    path = tmp_path / "r.csv"
    append_result(path, {"run_id": "a", "seed": 0, "map50": 0.1})
    with pytest.raises(ResultsError):
        append_result(path, {"run_id": "b", "seed": 0, "surprise": 1})


def test_missing_columns_left_blank(tmp_path: Path):
    path = tmp_path / "r.csv"
    append_result(path, {"run_id": "a", "seed": 0, "map50": 0.1})
    append_result(path, {"run_id": "b", "seed": 0})
    assert read_rows(path)[1]["map50"] == ""


@pytest.mark.parametrize("row", [{"seed": 0}, {"run_id": "a"}, {"run_id": "", "seed": 0}])
def test_required_columns(tmp_path: Path, row):
    with pytest.raises(ResultsError):
        append_result(tmp_path / "r.csv", row)


def test_run_ids_for_resume(tmp_path: Path):
    path = tmp_path / "r.csv"
    assert read_run_ids(path) == set()
    append_result(path, {"run_id": "x", "seed": 2})
    assert run_exists(path, "x")
    assert not run_exists(path, "y")


def _append_many(args: tuple[str, int]) -> None:
    path, worker = args
    for i in range(20):
        append_result(Path(path), {"run_id": f"w{worker}-{i}", "seed": 0, "value": i})


def test_parallel_appends_do_not_corrupt(tmp_path):
    import multiprocessing as mp

    csv_path = tmp_path / "r.csv"
    with mp.get_context("spawn").Pool(4) as pool:
        pool.map(_append_many, [(str(csv_path), w) for w in range(4)])
    rows = read_rows(csv_path)
    assert len(rows) == 80
    assert len({r["run_id"] for r in rows}) == 80
    assert csv_path.read_text().count("run_id") == 1  # one header only
