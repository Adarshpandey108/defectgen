import tarfile
from pathlib import Path

from defectgen.data.download import (
    category_root,
    count_images,
    extract_archive,
    main,
    verify_counts,
)
from tests.conftest import FAKE_COUNTS, N_TEST_GOOD, N_TRAIN_GOOD


def test_category_root(data_cfg, tmp_path: Path):
    assert category_root(data_cfg, tmp_path) == tmp_path / "mvtec_ad" / "leather"


def test_count_images(fake_mvtec: Path, data_cfg):
    counts = count_images(category_root(data_cfg, fake_mvtec), ".png")
    assert counts["train"] == {"good": N_TRAIN_GOOD}
    assert counts["test"] == {**FAKE_COUNTS, "good": N_TEST_GOOD}
    assert counts["ground_truth"] == FAKE_COUNTS


def test_verify_counts_ok_and_mismatch():
    counts = {"test": {"glue": 3}, "ground_truth": {"glue": 3}}
    assert verify_counts(counts, {"test": {"glue": 3}}) == []
    problems = verify_counts(counts, {"test": {"glue": 4}})
    assert problems == ["test/glue: expected 4, found 3"]


def test_verify_counts_flags_missing_masks():
    counts = {"test": {"cut": 3}, "ground_truth": {"cut": 2}}
    assert any("masks" in p for p in verify_counts(counts, {}))


def test_extract_archive(tmp_path: Path):
    src = tmp_path / "src" / "leather" / "train" / "good"
    src.mkdir(parents=True)
    (src / "000.png").write_bytes(b"x")
    archive = tmp_path / "leather.tar.xz"
    with tarfile.open(archive, "w:xz") as tar:
        tar.add(tmp_path / "src" / "leather", arcname="leather")
    extract_archive(archive, tmp_path / "out")
    assert (tmp_path / "out" / "leather" / "train" / "good" / "000.png").is_file()


def test_main_dry_run_reports_mismatch_against_real_expected_counts(fake_mvtec: Path):
    # Fake data has fewer good images than real MVTec, so verification must fail loudly.
    assert main(["--data-root", str(fake_mvtec), "--dry-run"]) == 1


def test_main_dry_run_without_data(tmp_path: Path):
    assert main(["--data-root", str(tmp_path), "--dry-run"]) == 0


def test_main_without_url_or_archive_explains_manual_step(tmp_path: Path, capsys):
    assert main(["--data-root", str(tmp_path)]) == 1
    assert "licence" in capsys.readouterr().out


def test_main_with_local_archive(fake_mvtec: Path, tmp_path: Path):
    archive = tmp_path / "leather.tar.xz"
    with tarfile.open(archive, "w:xz") as tar:
        tar.add(fake_mvtec / "mvtec_ad" / "leather", arcname="leather")
    new_root = tmp_path / "fresh"
    # Fake counts differ from real MVTec, so verification returns 1, but extraction must work.
    assert main(["--data-root", str(new_root), "--archive", str(archive)]) == 1
    assert (new_root / "mvtec_ad" / "leather" / "train" / "good").is_dir()
