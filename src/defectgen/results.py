"""Append-only results CSV writer. Rows are keyed by run_id and never overwritten."""

from __future__ import annotations

import csv
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

try:  # POSIX file locks: parallel GPU workers may append to the same CSV
    import fcntl
except ImportError:  # pragma: no cover - Windows: no locking, run one writer at a time
    fcntl = None  # type: ignore[assignment]

REQUIRED_COLUMNS = ("run_id", "seed")


class ResultsError(ValueError):
    """Raised for malformed rows, schema drift or duplicate run_ids."""


def read_header(csv_path: Path) -> list[str] | None:
    """Header of an existing CSV, or None if the file does not exist / is empty."""
    if not csv_path.is_file() or csv_path.stat().st_size == 0:
        return None
    with csv_path.open(newline="", encoding="utf-8") as fh:
        return next(csv.reader(fh), None)


def read_rows(csv_path: Path) -> list[dict[str, str]]:
    """All rows as dicts (empty list if the file does not exist)."""
    if not csv_path.is_file():
        return []
    with csv_path.open(newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def read_run_ids(csv_path: Path) -> set[str]:
    """Run ids already recorded, used to resume sweeps after a Colab disconnect."""
    return {row["run_id"] for row in read_rows(csv_path)}


def run_exists(csv_path: Path, run_id: str) -> bool:
    return run_id in read_run_ids(csv_path)


def _validate_row(row: Mapping[str, Any]) -> None:
    missing = [c for c in REQUIRED_COLUMNS if c not in row or row[c] in (None, "")]
    if missing:
        raise ResultsError(f"Result row is missing required columns: {missing}")


@contextmanager
def locked(csv_path: Path) -> Iterator[None]:
    """Exclusive lock on `<csv>.lock` so check-then-append is atomic across processes."""
    lock_path = csv_path.with_name(csv_path.name + ".lock")
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a") as fh:
        if fcntl is not None:
            fcntl.flock(fh, fcntl.LOCK_EX)
        try:
            yield
        finally:
            if fcntl is not None:
                fcntl.flock(fh, fcntl.LOCK_UN)


def append_result(csv_path: Path, row: Mapping[str, Any]) -> dict[str, Any]:
    """Append one row. Adds a UTC timestamp (a copied row keeps its own).

    Refuses duplicate run_ids and new columns.
    """
    _validate_row(row)
    with locked(csv_path):
        return _append_unlocked(csv_path, row)


def _append_unlocked(csv_path: Path, row: Mapping[str, Any]) -> dict[str, Any]:
    full_row: dict[str, Any] = {**row}
    if not full_row.get("timestamp"):
        full_row["timestamp"] = datetime.now(UTC).isoformat()
    header = read_header(csv_path)
    if header is None:
        header = [*REQUIRED_COLUMNS, *[k for k in full_row if k not in REQUIRED_COLUMNS]]
    else:
        unknown = [k for k in full_row if k not in header]
        if unknown:
            raise ResultsError(f"Columns {unknown} are not in the existing header of {csv_path}")
        if run_exists(csv_path, str(full_row["run_id"])):
            raise ResultsError(f"run_id {full_row['run_id']!r} already exists in {csv_path}")
    write_header = read_header(csv_path) is None
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("a", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=header, restval="")
        if write_header:
            writer.writeheader()
        writer.writerow(full_row)
    return full_row
