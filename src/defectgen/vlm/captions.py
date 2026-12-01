"""Captions from masks, caption parsing, and caption accuracy (Phase 7). Numpy only.

    "Glue defect, medium size, near the centre. Severity: medium."
    "No defect."

Size is the defect's share of the image area, cut into small / medium / large at the tertiles
of the K TRAIN masks (never val or test). Location is the 3 x 3 grid cell of the mask's centre.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

import numpy as np

from defectgen.config import get

NO_DEFECT = "No defect."
GOOD = "good"
ROWS = ("top", "", "bottom")
COLS = ("left", "", "right")
_PATTERN = re.compile(
    r"^\s*(?P<type>[a-z]+) defect, (?P<size>small|medium|large) size, near the "
    r"(?P<loc>[a-z-]+)\. severity: (?P<sev>[a-z]+)\.?\s*$"
)


@dataclass(frozen=True)
class CaptionParams:
    grid: int
    size_cuts: tuple[float, float]  # area-share cut points small|medium|large
    severity: dict[str, str]

    @classmethod
    def from_config(cls, cfg: dict[str, Any], cuts: tuple[float, float]) -> CaptionParams:
        return cls(int(get(cfg, "captions.grid")), cuts, dict(get(cfg, "captions.severity")))


def area_share(mask: np.ndarray) -> float:
    return float(mask.astype(bool).mean())


def size_cuts(train_masks: list[np.ndarray], quantiles: tuple[float, float]) -> tuple[float, float]:
    """Area-share cut points at the given quantiles of the TRAIN masks."""
    if not train_masks:
        raise ValueError("need train masks to set the size cuts")
    shares = [area_share(m) for m in train_masks]
    lo, hi = (float(np.quantile(shares, q)) for q in quantiles)
    return lo, hi


def size_word(share: float, cuts: tuple[float, float]) -> str:
    return "small" if share < cuts[0] else ("medium" if share < cuts[1] else "large")


def location_word(mask: np.ndarray, grid: int = 3) -> str:
    """Grid cell of the mask's centre of mass: 'top-left', 'top', ..., 'centre', ... ."""
    if grid != 3:
        raise ValueError("only a 3 x 3 grid has names")
    ys, xs = np.nonzero(mask)
    if len(ys) == 0:
        raise ValueError("empty mask")
    h, w = mask.shape[:2]
    row = min(int(ys.mean() / h * grid), grid - 1)
    col = min(int(xs.mean() / w * grid), grid - 1)
    name = "-".join(p for p in (ROWS[row], COLS[col]) if p)
    return name or "centre"


def describe(defect: str | None, mask: np.ndarray | None, params: CaptionParams) -> str:
    """Caption for one image; defect None (or an empty mask) means a clean image."""
    if defect is None or mask is None or not mask.any():
        return NO_DEFECT
    size = size_word(area_share(mask), params.size_cuts)
    loc = location_word(mask, params.grid)
    sev = params.severity[size]
    return f"{defect.capitalize()} defect, {size} size, near the {loc}. Severity: {sev}."


def parse(caption: str) -> dict[str, str]:
    """Fields of a caption: type ('good' for no defect, 'unknown' if unreadable), size, loc, sev."""
    text = caption.strip().lower()
    if text.startswith("no defect"):
        return {"type": GOOD, "size": "", "loc": "", "sev": ""}
    m = _PATTERN.match(text)
    if not m:
        return {"type": "unknown", "size": "", "loc": "", "sev": ""}
    return m.groupdict()


def accuracy(pred: list[str], truth: list[str]) -> dict[str, float]:
    """Caption accuracy on paired lists.

    type_acc      share of all images whose type (incl. 'good') is right
    defect_acc    defect vs no-defect right, over all images
    loc_acc       over defect images: location right (a wrong type counts as wrong)
    size_acc      over defect images: size right (same rule)
    exact_acc     share of all images whose caption matches exactly
    """
    if len(pred) != len(truth) or not truth:
        raise ValueError("need equally long, non-empty lists")
    p, t = [parse(x) for x in pred], [parse(x) for x in truth]
    n = len(t)
    defect_idx = [i for i in range(n) if t[i]["type"] != GOOD]
    ok_type = [p[i]["type"] == t[i]["type"] for i in range(n)]

    def share(field: str) -> float:
        if not defect_idx:
            return float("nan")
        hits = sum(ok_type[i] and p[i][field] == t[i][field] for i in defect_idx)
        return hits / len(defect_idx)

    return {
        "type_acc": sum(ok_type) / n,
        "defect_acc": sum((p[i]["type"] == GOOD) == (t[i]["type"] == GOOD) for i in range(n)) / n,
        "loc_acc": share("loc"),
        "size_acc": share("size"),
        "exact_acc": sum(parse(a) == parse(b) for a, b in zip(pred, truth, strict=True)) / n,
    }
