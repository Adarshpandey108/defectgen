import json
from pathlib import Path

from defectgen.gen.lora_runs import collect_run_infos, import_completed_runs


def _run(root: Path, k: str, defect: str, complete: bool = True, dry: bool = False) -> Path:
    run_dir = root / ("dryrun" if dry else "") / f"k{k}" / defect
    (run_dir / "final").mkdir(parents=True)
    (run_dir / "final" / "pytorch_lora_weights.safetensors").write_bytes(b"w")
    info = {
        "run_id": f"leather-lora-{defect}-k{k}-s0",
        "k": k,
        "defect": defect,
        "complete": complete,
        "dry_run": dry,
    }
    (run_dir / "run_info.json").write_text(json.dumps(info))
    return run_dir


def test_collect_only_completed_non_dry_runs(tmp_path: Path):
    _run(tmp_path, "3", "glue")
    _run(tmp_path, "5", "cut", complete=False)
    _run(tmp_path, "3", "poke", dry=True)
    ids = [i["run_id"] for i in collect_run_infos(tmp_path)]
    assert ids == ["leather-lora-glue-k3-s0"]


def test_import_completed_runs_copies_and_skips_existing(tmp_path: Path):
    prev, dest = tmp_path / "prev", tmp_path / "dest"
    _run(prev, "3", "glue")
    _run(prev, "3", "color")
    _run(prev, "5", "fold", complete=False)
    _run(dest, "3", "color")  # already present -> not overwritten
    imported = import_completed_runs([prev, tmp_path / "missing"], dest)
    assert imported == ["leather-lora-glue-k3-s0"]
    assert (dest / "k3" / "glue" / "final" / "pytorch_lora_weights.safetensors").is_file()
    assert not (dest / "k5" / "fold").exists()


def test_import_handles_nested_kaggle_input_layout(tmp_path: Path):
    nested = tmp_path / "input" / "defectgen-lora" / "lora"
    _run(nested, "all", "cut")
    dest = tmp_path / "working" / "lora"
    assert import_completed_runs([tmp_path / "input"], dest) == ["leather-lora-cut-kall-s0"]
    assert (dest / "kall" / "cut" / "run_info.json").is_file()
