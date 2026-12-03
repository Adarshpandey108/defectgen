import numpy as np
import pytest

from defectgen.demo.build import best_val_run, crop_box, pick_examples, triptych
from defectgen.demo.publish import LORA_FILE, lora_card, lora_files


def _run(method, k, n, seed, val, test):
    return {
        "run_id": f"r-{method}-{k}-{n}-{seed}",
        "method": method,
        "k": k,
        "n_synthetic": str(n),
        "seed": str(seed),
        "val_mask_map50": str(val),
        "test_mask_map50": str(test),
    }


def test_best_val_run_ignores_test():
    rows = [
        _run("synthetic", "5", 100, 0, 0.60, 0.99),
        _run("synthetic", "5", 100, 1, 0.70, 0.10),
        _run("synthetic", "5", 50, 2, 0.90, 0.90),  # other amount: not a candidate
    ]
    assert best_val_run(rows, "synthetic", "5", 100)["seed"] == "1"
    with pytest.raises(ValueError):
        best_val_run(rows, "real", "5", 0)


def test_crop_box_sizes_to_mask_and_stays_inside():
    mask = np.zeros((1024, 1024), bool)
    mask[500:520, 500:520] = True  # 20 px defect -> min crop
    assert crop_box(mask, 160, 512, 2.5)[2] == 160
    mask[:] = False
    mask[0:300, 0:100] = True  # big defect at the corner -> 512 max, clamped to the image
    top, left, side = crop_box(mask, 160, 512, 2.5)
    assert (top, left, side) == (0, 0, 512)
    with pytest.raises(ValueError):
        crop_box(np.zeros((10, 10), bool), 4, 8, 2.0)


def test_triptych_shape():
    clean = np.zeros((300, 300, 3), np.uint8)
    gen = np.full((300, 300, 3), 200, np.uint8)
    label = np.zeros((300, 300), bool)
    label[100:150, 100:150] = True
    out = triptych(clean, gen, label, (64, 256, 2.0), 128)
    assert out.shape == (128, 3 * 128 + 2 * 6, 3)
    assert (out[:, :128] == 0).all() and (out[:, 134:262] == 200).all()


def test_pick_examples_uses_test_split_only():
    splits = {
        "test": {"glue": ["test/glue/2.png", "test/glue/1.png"], "good": ["test/good/9.png"]},
        "val": {"glue": ["test/glue/5.png"]},
    }
    assert pick_examples(splits, ["glue"], 1) == ["test/glue/1.png", "test/good/9.png"]


def test_lora_files_and_card(tmp_path):
    for k, d in [("3", "glue"), ("all", "fold")]:
        final = tmp_path / f"k{k}" / d / "final"
        final.mkdir(parents=True)
        (final / LORA_FILE).write_bytes(b"x")
        (final.parent / "run_info.json").write_text("{}")
        (final.parent / "checkpoints").mkdir()
        (final.parent / "checkpoints" / LORA_FILE).write_bytes(b"x")  # not uploaded
    files = [str(f) for f in lora_files(tmp_path)]
    assert files == [
        f"k3/glue/final/{LORA_FILE}",
        "k3/glue/run_info.json",
        f"kall/fold/final/{LORA_FILE}",
        "kall/fold/run_info.json",
    ]
    rows = [
        {
            "defect": "glue",
            "k": "3",
            "steps": "800",
            "final_loss": "0.0112",
            "train_minutes": "36.3",
        }
    ]
    card = lora_card(rows, "me/repo", "https://github.com/x/y", "base/model")
    assert card.startswith("---\nlicense: cc-by-nc-sa-4.0\nbase_model: base/model")
    assert "| glue | 3 | `k3/glue/final` | 800 | 0.0112 | 36 |" in card


def test_report_section_and_md_table_html():
    from defectgen.demo.build import md_table_html, report_section

    report = "# T\n\n## Main\n\n| a | b |\n|---|---|\n| 1 | <x> |\n\n## Next\n\ntext\n"
    md = report_section(report, "Main")
    assert md == "| a | b |\n|---|---|\n| 1 | <x> |"
    html = md_table_html(md)
    assert html == (
        "<table><thead><tr><th>a</th><th>b</th></tr></thead>"
        "<tbody><tr><td>1</td><td>&lt;x&gt;</td></tr></tbody></table>"
    )
    with pytest.raises(ValueError):
        report_section(report, "Missing")


def _vlm(method, seed, val_type, val_loc):
    return {
        "run_id": f"v-{method}-{seed}",
        "method": method,
        "k": "5",
        "seed": str(seed),
        "val_type_acc": str(val_type),
        "val_loc_acc": str(val_loc),
    }


def test_best_vlm_run_uses_val_and_skips_rule_baselines():
    from defectgen.demo.build import best_vlm_run

    rows = [_vlm("real", 0, 0.8, 0.6), _vlm("real", 1, 0.9, 0.7), _vlm("real", 2, 0.7, 0.9)]
    rows.append({**_vlm("detector_real", 0, 0, 0), "val_type_acc": "", "val_loc_acc": ""})
    assert best_vlm_run(rows, "real", "5")["seed"] == "1"  # seeds 1 and 2 tie at 0.80 -> lowest
    with pytest.raises(ValueError):
        best_vlm_run(rows, "synthetic", "5")


def test_example_names_and_truths(tmp_path):
    from defectgen.demo.build import example_name, example_truths

    assert example_name("test/glue/011.png") == "glue_011.jpg"
    preds = tmp_path / "test_predictions.jsonl"
    preds.write_text(
        '{"image": "test/glue/011.png", "truth": "Glue defect, small size, near the top. '
        'Severity: low.", "pred": "x"}\n{"image": "test/good/000.png", "truth": "No defect.", '
        '"pred": "x"}\n'
    )
    truths = example_truths(preds, ["test/glue/011.png", "test/good/000.png"])
    assert truths["good_000.jpg"] == "No defect."
    with pytest.raises(ValueError):
        example_truths(preds, ["test/cut/001.png"])
