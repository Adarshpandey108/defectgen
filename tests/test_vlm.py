import json

import numpy as np
import pytest

from defectgen.data.splits import LeakageError
from defectgen.vlm.captions import (
    NO_DEFECT,
    CaptionParams,
    accuracy,
    describe,
    location_word,
    parse,
    size_cuts,
    size_word,
)
from defectgen.vlm.data import Item, check_no_leak, epoch_order, synthetic_items

P = CaptionParams(3, (0.01, 0.05), {"small": "low", "medium": "medium", "large": "high"})


def _mask(h=90, w=90, box=(40, 50, 40, 50)):
    m = np.zeros((h, w), bool)
    y0, y1, x0, x1 = box
    m[y0:y1, x0:x1] = True
    return m


@pytest.mark.parametrize(
    "box,word",
    [
        ((0, 10, 0, 10), "top-left"),
        ((0, 10, 40, 50), "top"),
        ((40, 50, 40, 50), "centre"),
        ((40, 50, 80, 90), "right"),
        ((80, 90, 80, 90), "bottom-right"),
    ],
)
def test_location_word(box, word):
    assert location_word(_mask(box=box)) == word


def test_size_word_and_cuts_from_train_masks():
    assert [size_word(s, (0.01, 0.05)) for s in (0.005, 0.01, 0.2)] == ["small", "medium", "large"]
    masks = [_mask(box=(0, s, 0, s)) for s in (3, 9, 30)]  # shares 0.0011, 0.01, 0.111
    lo, hi = size_cuts(masks, (0.5, 0.5))
    assert lo == hi == pytest.approx(0.01)
    with pytest.raises(ValueError):
        size_cuts([], (0.3, 0.6))


def test_describe_and_parse_round_trip():
    cap = describe("glue", _mask(box=(40, 50, 40, 60)), P)  # 200 / 8100 = 0.025 -> medium
    assert cap == "Glue defect, medium size, near the centre. Severity: medium."
    assert parse(cap) == {"type": "glue", "size": "medium", "loc": "centre", "sev": "medium"}
    assert describe(None, None, P) == NO_DEFECT
    assert describe("cut", np.zeros((9, 9), bool), P) == NO_DEFECT
    assert parse("No defect.")["type"] == "good"
    assert parse("something else")["type"] == "unknown"


def test_accuracy_counts_location_only_with_right_type():
    truth = [
        "Glue defect, small size, near the top. Severity: low.",
        "Cut defect, large size, near the centre. Severity: high.",
        NO_DEFECT,
        NO_DEFECT,
    ]
    pred = [
        "Glue defect, small size, near the top. Severity: low.",  # all right
        "Poke defect, large size, near the centre. Severity: high.",  # wrong type, right place
        NO_DEFECT,
        "Fold defect, small size, near the left. Severity: low.",  # false alarm
    ]
    acc = accuracy(pred, truth)
    assert acc["type_acc"] == 0.5
    assert acc["defect_acc"] == 0.75
    assert acc["loc_acc"] == 0.5 and acc["size_acc"] == 0.5
    assert acc["exact_acc"] == 0.5
    with pytest.raises(ValueError):
        accuracy([], [])


def test_epoch_order_same_budget_for_any_set_size():
    small = [Item(f"s{i}", "c", "real") for i in range(7)]  # type: ignore[arg-type]
    big = [Item(f"b{i}", "c", "real") for i in range(50)]  # type: ignore[arg-type]
    a, b = epoch_order(small, 60, 0, 0), epoch_order(big, 60, 0, 0)
    assert len(a) == len(b) == 60
    assert {i.image for i in a[:56]} == {i.image for i in small}  # 8 whole copies first
    assert epoch_order(small, 60, 0, 0) == a and epoch_order(small, 60, 0, 1) != a


def test_check_no_leak(tmp_path):
    splits = {"val": {"glue": ["test/glue/1.png"]}, "test": {"good": ["test/good/2.png"]}}
    ok = [Item(tmp_path / "train/good/3.png", NO_DEFECT, "clean")]
    check_no_leak(ok, splits, tmp_path)
    bad = ok + [Item(tmp_path / "test/glue/1.png", "x", "real")]
    with pytest.raises(LeakageError):
        check_no_leak(bad, splits, tmp_path)


def test_synthetic_items_checks_k_and_count(tmp_path):
    import cv2

    for i in range(2):
        for sub in ("images", "masks"):
            (tmp_path / "glue" / sub).mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(tmp_path / "glue/images" / f"syn_{i}.png"), np.zeros((90, 90, 3), np.uint8))
        cv2.imwrite(str(tmp_path / "glue/masks" / f"syn_{i}.png"), _mask().astype(np.uint8) * 255)
    (tmp_path / "manifest.json").write_text(json.dumps({"k": "5"}))
    items = synthetic_items(tmp_path, "5", ["glue"], 2, P)
    assert [i.caption for i in items] == [
        "Glue defect, medium size, near the centre. Severity: medium."
    ] * 2
    with pytest.raises(LeakageError):
        synthetic_items(tmp_path, "3", ["glue"], 2, P)
    with pytest.raises(FileNotFoundError):
        synthetic_items(tmp_path, "5", ["glue"], 3, P)


def test_accum_steps_keeps_images_per_step():
    from defectgen.vlm.finetune import accum_steps

    assert accum_steps(8, 4) == 2
    assert accum_steps(8, 8) == 1
    assert accum_steps(8, 3) == 3  # 3 + 3 + 2
    assert accum_steps(2, 4) == 1
    with pytest.raises(ValueError):
        accum_steps(8, 0)
