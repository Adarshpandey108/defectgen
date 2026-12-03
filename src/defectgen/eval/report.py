"""Phase 5 report: every table, plot and the README results section, rebuilt from results/*.csv.

Reads only CSVs (nothing is typed in by hand, nothing is estimated):
    results/baseline.csv    real-only + copy-paste (Phase 1)
    results/detector.csv    real-only (copied) + GenAI synthetic + both (Phase 4)
    results/generation.csv  accept rates (Phase 3)
    results/quality.csv     KID + real-vs-fake accuracy (Phase 3)
    results/vlm.csv         defect-caption accuracy (Phase 7)

The GenAI amount per K is chosen on VAL (eval/select.py); test numbers are only reported.
A gain counts only if it is larger than both standard deviations (protocol rule).

Writes results/report.md, results/plots/*.png, and the marked blocks of README.md.

Usage:
    python -m defectgen.eval.report             # or: make report
    python -m defectgen.eval.report --dry-run   # print, write nothing
"""

from __future__ import annotations

import argparse
import statistics
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from defectgen.config import get, load_config
from defectgen.eval.select import best_amount
from defectgen.results import read_rows

TEST = "test_mask_map50"
VAL = "val_mask_map50"
K_LABEL = {"3": "3", "5": "5", "all": "All (8–10)"}
# K lines: one-hue ordinal ramp of the GenAI colour (light = fewest real images), validated.
COLORS = {"3": "#3fc3a3", "5": "#00967a", "all": "#005e49"}
# Methods: categorical slots 1-3, colour-blind safe as a set; direct labels / tables for contrast.
METHOD_COLORS = {"real": "#257de0", "copy_paste": "#f47230", "synthetic": "#00b894"}
METHOD_LABEL = {"real": "Real only", "copy_paste": "+ Copy-paste", "synthetic": "+ GenAI"}
INK, INK_2, GRID = "#191919", "#666666", "#e6e6e6"


@dataclass(frozen=True)
class Stat:
    mean: float
    std: float
    n: int

    def __str__(self) -> str:
        return f"{self.mean:.3f} ± {self.std:.3f}"


def stat(
    rows: list[dict[str, str]], method: str, k: str, metric: str = TEST, n_syn: int = 0
) -> Stat | None:
    """Mean ± std over seeds of one (method, K, synthetic amount), or None if never run."""
    vals = [
        float(r[metric])
        for r in rows
        if r["method"] == method and str(r["k"]) == k and int(r.get("n_synthetic") or 0) == n_syn
    ]
    if not vals:
        return None
    std = statistics.stdev(vals) if len(vals) > 1 else 0.0
    return Stat(statistics.fmean(vals), std, len(vals))


def significant(better: Stat, worse: Stat) -> bool:
    """Protocol rule: the gain must exceed BOTH standard deviations."""
    gain = better.mean - worse.mean
    return gain > better.std and gain > worse.std


def compare(a: Stat, b: Stat) -> str:
    """'above' / 'below' / 'on par' for a vs b under the protocol rule."""
    if significant(a, b):
        return "above"
    if significant(b, a):
        return "below"
    return "on par"


@dataclass(frozen=True)
class KResult:
    k: str
    real: Stat
    copy_paste: Stat
    synthetic: Stat
    n_synthetic: int  # chosen on val
    both: Stat | None
    n_both: int


def main_table(
    baseline: list[dict[str, str]],
    detector: list[dict[str, str]],
    k_values: list[str],
    min_seeds: int,
) -> list[KResult]:
    out = []
    for k in k_values:
        n, _ = best_amount(detector, k, min_seeds)
        both_rows = [r for r in detector if r["method"] == "both" and str(r["k"]) == k]
        n_both = int(both_rows[0]["n_synthetic"]) if both_rows else 0
        real, cp = stat(baseline, "real", k), stat(baseline, "copy_paste", k)
        syn = stat(detector, "synthetic", k, n_syn=n)
        if real is None or cp is None or syn is None:
            raise ValueError(f"missing runs for K={k}")
        both = stat(detector, "both", k, n_syn=n_both) if both_rows else None
        out.append(KResult(k, real, cp, syn, n, both, n_both))
    return out


def k_words(k: str) -> str:
    """Plain words for a K value: '3 real' / 'all real'."""
    return "all real" if k == "all" else f"{k} real"


def headline(table: list[KResult]) -> str:
    """Headline sentences built only from the table and the protocol rule."""
    wins = [r for r in table if significant(r.synthetic, r.real)]
    if not wins:
        return (
            "Adding GenAI synthetic defects did not raise test mask mAP50 beyond seed noise "
            f"with {' / '.join(k_words(r.k) for r in table)} defect images per class "
            "(mean of 3 seeds, real-only test set)."
        )
    best = max(wins, key=lambda r: r.synthetic.mean - r.real.mean)
    vs_cp = {
        "above": f"above copy-paste ({best.copy_paste})",
        "below": f"below copy-paste ({best.copy_paste})",
        "on par": f"on par with copy-paste ({best.copy_paste}) within seed noise",
    }[compare(best.synthetic, best.copy_paste)]
    text = (
        f"With {k_words(best.k)} defect images per class, adding {best.n_synthetic} GenAI "
        f"synthetic defects per class raised mask mAP50 from {best.real} to {best.synthetic} "
        f"(mean ± std of 3 seeds, real-only test set), {vs_cp}."
    )
    notes = []
    for r in table:
        if r is best:
            continue
        gain = "a gain beyond" if significant(r.synthetic, r.real) else "within"
        notes.append(f"with {k_words(r.k)} images: {r.real} → {r.synthetic}, {gain} seed noise")
    if notes:
        joined = "; ".join(notes)
        text += f" {joined[0].upper()}{joined[1:]}."
    behind = [k_words(r.k) for r in table if compare(r.synthetic, r.copy_paste) == "below"]
    if behind:
        text += f" Copy-paste stays ahead of GenAI with {' and '.join(behind)} images."
    return text


def results_markdown(table: list[KResult]) -> str:
    lines = [
        "| Real images per type (K) | Real only | + Copy-paste "
        "| + GenAI synthetic (best on val) | + Both |",
        "|---|---|---|---|---|",
    ]
    for r in table:
        both = f"{r.both} ({r.n_both}/type)" if r.both else "not run"
        lines.append(
            f"| {K_LABEL[r.k]} | {r.real} | {r.copy_paste} "
            f"| {r.synthetic} ({r.n_synthetic}/type) | {both} |"
        )
    return "\n".join(lines)


def grid_markdown(detector: list[dict[str, str]], k_values: list[str], amounts: list[int]) -> str:
    """Full Phase 4 grid: val and test for every K x synthetic amount (0 = real only)."""
    head = "| K | " + " | ".join(f"{n}/type val · test" for n in amounts) + " |"
    lines = [head, "|---|" + "---|" * len(amounts)]
    for k in k_values:
        cells = []
        for n in amounts:
            method = "real" if n == 0 else "synthetic"
            v, t = stat(detector, method, k, VAL, n), stat(detector, method, k, TEST, n)
            cells.append(f"{v.mean:.3f} · {t}" if v and t else "–")
        lines.append(f"| {K_LABEL[k]} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def per_class(
    baseline: list[dict[str, str]],
    detector: list[dict[str, str]],
    table: list[KResult],
    defects: list[str],
) -> dict[str, dict[str, dict[str, Stat]]]:
    """{K: {method: {defect: Stat}}} of test AP50 per class, GenAI at its val-chosen amount."""
    out: dict[str, dict[str, dict[str, Stat]]] = {}
    for r in table:
        out[r.k] = {}
        for method, rows, n in (
            ("real", baseline, 0),
            ("copy_paste", baseline, 0),
            ("synthetic", detector, r.n_synthetic),
        ):
            out[r.k][method] = {d: stat(rows, method, r.k, f"test_ap50_{d}", n) for d in defects}
    return out


def per_class_markdown(pc: dict[str, dict[str, dict[str, Stat]]], defects: list[str]) -> str:
    lines = ["| K | Method | " + " | ".join(defects) + " |", "|---|---|" + "---|" * len(defects)]
    for k, methods in pc.items():
        for method, by_defect in methods.items():
            cells = [f"{by_defect[d].mean:.2f}" for d in defects]
            lines.append(f"| {K_LABEL[k]} | {METHOD_LABEL[method]} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def generation_markdown(
    generation: list[dict[str, str]],
    quality: list[dict[str, str]],
    k_values: list[str],
    defects: list[str],
) -> str:
    q = {(r["method"], r["defect"], str(r["k"])): r for r in quality}
    g = {(r["defect"], str(r["k"])): r for r in generation}
    lines = [
        "| K | Defect | Accepted / attempted | KID GenAI · copy-paste "
        "| Real-vs-fake acc. GenAI · copy-paste |",
        "|---|---|---|---|---|",
    ]
    for k in k_values:
        for d in defects:
            gen, syn, cp = g.get((d, k)), q.get(("synthetic", d, k)), q.get(("copy_paste", d, k))
            if not (gen and syn and cp):
                continue
            lines.append(
                f"| {K_LABEL[k]} | {d} | {gen['accepted']} / {gen['attempted']} "
                f"({float(gen['accept_rate']):.0%}) | {float(syn['kid_mean']):.3f} · "
                f"{float(cp['kid_mean']):.3f} | {float(syn['realfake_acc']):.2f} · "
                f"{float(cp['realfake_acc']):.2f} |"
            )
    return "\n".join(lines)


def _style(ax: Any) -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=INK_2, labelsize=9)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def plot_map_vs_synthetic(
    detector: list[dict[str, str]], k_values: list[str], amounts: list[int], path: Path
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 4.2), dpi=150)
    for k in k_values:
        pts = [
            (n, s)
            for n in amounts
            if (s := stat(detector, "real" if n == 0 else "synthetic", k, TEST, n))
        ]
        xs, ys = [p[0] for p in pts], [p[1].mean for p in pts]
        lo = [p[1].mean - p[1].std for p in pts]
        hi = [p[1].mean + p[1].std for p in pts]
        ax.fill_between(xs, lo, hi, color=COLORS[k], alpha=0.12, linewidth=0)
        ax.plot(xs, ys, color=COLORS[k], linewidth=2, marker="o", markersize=6, label=f"K = {k}")
        ax.annotate(
            f"K = {k}",
            (xs[-1], ys[-1]),
            xytext=(8, 0),
            textcoords="offset points",
            va="center",
            fontsize=9,
            color=INK,
        )
    _style(ax)
    ax.set_xticks(amounts)
    ax.set_xlim(-10, max(amounts) + 40)
    ax.set_xlabel("GenAI synthetic images added per defect type (0 = real only)", color=INK_2)
    ax.set_ylabel("Test mask mAP50", color=INK_2)
    ax.set_title(
        "Detector score vs amount of GenAI data (mean ± std, 3 seeds)",
        color=INK,
        fontsize=11,
        loc="left",
    )
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, facecolor="white")
    plt.close(fig)


def plot_per_class(
    pc: dict[str, dict[str, dict[str, Stat]]], defects: list[str], path: Path
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ks = list(pc)
    fig, axes = plt.subplots(1, len(ks), figsize=(4 * len(ks), 3.8), dpi=150, sharey=True)
    axes = axes if len(ks) > 1 else [axes]
    methods = list(METHOD_COLORS)
    width = 0.26
    for ax, k in zip(axes, ks, strict=True):
        for i, m in enumerate(methods):
            xs = [j + (i - 1) * width for j in range(len(defects))]
            ys = [pc[k][m][d].mean for d in defects]
            ax.bar(xs, ys, width - 0.03, color=METHOD_COLORS[m], label=METHOD_LABEL[m])
        _style(ax)
        ax.set_xticks(range(len(defects)), defects)
        ax.set_ylim(0, 1.05)
        ax.set_title(f"K = {K_LABEL[k]}", color=INK, fontsize=10, loc="left")
    axes[0].set_ylabel("Test AP50 per class (mean of 3 seeds)", color=INK_2)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, ncol=3, loc="upper center", fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, facecolor="white")
    plt.close(fig)


VLM_METHODS = {
    "real": "Fine-tuned VLM, real only",
    "synthetic": "Fine-tuned VLM, + GenAI",
    "detector_real": "Detector masks → rule caption, real only",
    "detector_synthetic": "Detector masks → rule caption, + GenAI",
}
VLM_METRICS = {
    "test_type_acc": "Type",
    "test_loc_acc": "Location",
    "test_size_acc": "Size",
    "test_exact_acc": "Whole caption",
}

VERDICT = {"above": "better", "below": "worse", "on par": "within seed noise"}


def vlm_stats(rows: list[dict[str, str]], k: str) -> dict[str, dict[str, Stat]]:
    """Mean ± std over seeds of every caption metric, per method that was run."""
    out: dict[str, dict[str, Stat]] = {}
    for method in VLM_METHODS:
        mine = [r for r in rows if r["method"] == method and str(r["k"]) == k]
        if not mine:
            continue
        n_syn = int(mine[0].get("n_synthetic") or 0)
        stats = {m: stat(rows, method, k, m, n_syn) for m in VLM_METRICS}
        out[method] = {m: s for m, s in stats.items() if s is not None}
    return out


def vlm_markdown(stats: dict[str, dict[str, Stat]]) -> str:
    head = "| Captioner | " + " | ".join(VLM_METRICS.values()) + " |"
    lines = [head, "|---" * (len(VLM_METRICS) + 1) + "|"]
    for method, by_metric in stats.items():
        cells = [str(by_metric[m]) if m in by_metric else "—" for m in VLM_METRICS]
        lines.append(f"| {VLM_METHODS[method]} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def vlm_headline(stats: dict[str, dict[str, Stat]]) -> str:
    """One sentence: does adding GenAI images help the fine-tuned captioner (protocol rule)?"""
    if "real" not in stats or "synthetic" not in stats:
        return "Caption results are not complete yet."
    parts = []
    for m, name in VLM_METRICS.items():
        a, b = stats["synthetic"][m], stats["real"][m]
        verdict = VERDICT[compare(a, b)]
        parts.append(f"{name.lower()} {b.mean:.2f} → {a.mean:.2f} ({verdict})")
    return "Adding the GenAI images to the fine-tuned captioner: " + "; ".join(parts) + "."


def replace_block(text: str, name: str, body: str) -> str:
    """Replace the text between <!-- report:NAME --> and <!-- /report:NAME -->."""
    start, end = f"<!-- report:{name} -->", f"<!-- /report:{name} -->"
    if start not in text or end not in text:
        raise ValueError(f"README has no {start} ... {end} block")
    before, rest = text.split(start, 1)
    _, after = rest.split(end, 1)
    return f"{before}{start}\n{body}\n{end}{after}"


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--results-dir", type=Path, default=Path("results"))
    p.add_argument("--readme", type=Path, default=Path("README.md"))
    p.add_argument("--min-seeds", type=int, default=3)
    p.add_argument("--data-config", default="data")
    p.add_argument("--generate-config", default="generate")
    p.add_argument("--detector-config", default="detector")
    p.add_argument("--vlm-config", default="vlm")
    p.add_argument("--dry-run", action="store_true", help="print the report, write nothing")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    data_cfg, gen_cfg = load_config(args.data_config), load_config(args.generate_config)
    det_cfg = load_config(args.detector_config)
    res = args.results_dir
    k_values = [str(k) for k in get(data_cfg, "splits.k_values")]
    defects = list(get(data_cfg, "defect_types"))
    amounts = [int(n) for n in get(gen_cfg, "synthetic_amounts")]
    baseline = read_rows(res / Path(get(det_cfg, "paths.baseline_csv")).name)
    detector = read_rows(res / Path(get(det_cfg, "paths.detector_csv")).name)
    generation = read_rows(res / Path(get(gen_cfg, "paths.generation_csv")).name)
    quality = read_rows(res / Path(get(gen_cfg, "paths.quality_csv")).name)
    vlm_cfg = load_config(args.vlm_config)
    vlm_csv = res / Path(get(vlm_cfg, "paths.results_csv")).name
    vlm = vlm_stats(read_rows(vlm_csv) if vlm_csv.is_file() else [], str(get(vlm_cfg, "k")))
    vlm_md = f"{vlm_headline(vlm)}\n\n{vlm_markdown(vlm)}"

    table = main_table(baseline, detector, k_values, args.min_seeds)
    pc = per_class(baseline, detector, table, defects)
    head = headline(table)
    main_md = results_markdown(table)
    report = "\n\n".join(
        [
            "# DefectGen results (generated by `make report` from results/*.csv; do not edit)",
            f"**Headline:** {head}",
            "## Test mask mAP50, mean ± std over seeds 0, 1, 2",
            main_md,
            "## Full Phase 4 grid (val mean · test mean ± std)",
            grid_markdown(detector, k_values, amounts),
            "## Test AP50 per defect class (GenAI at its val-chosen amount)",
            per_class_markdown(pc, defects),
            "## Phase 3: generation and image quality (vs held-out real defects)",
            generation_markdown(generation, quality, k_values, defects),
            "## Phase 7: defect captions on real test images (accuracy, mean ± std over seeds)",
            vlm_md,
            "![mAP vs synthetic](plots/map_vs_synthetic.png)\n\n"
            "![per class](plots/per_class_ap.png)",
        ]
    )
    print(report)
    if args.dry_run:
        return 0
    (res / "report.md").write_text(report + "\n")
    plot_map_vs_synthetic(detector, k_values, amounts, res / "plots" / "map_vs_synthetic.png")
    plot_per_class(pc, defects, res / "plots" / "per_class_ap.png")
    if args.readme.is_file():
        text = replace_block(args.readme.read_text(), "headline", f"> **Headline result:** {head}")
        text = replace_block(text, "results", main_md)
        text = replace_block(text, "vlm", vlm_md)
        args.readme.write_text(text)
    print(f"[report] wrote {res / 'report.md'}, {res / 'plots'}, {args.readme}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
