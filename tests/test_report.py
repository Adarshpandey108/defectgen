import pytest

from defectgen.eval.report import (
    KResult,
    Stat,
    compare,
    headline,
    main,
    main_table,
    replace_block,
    results_markdown,
    significant,
    stat,
)
from defectgen.results import append_result

DEFECTS = ["color", "cut", "fold", "glue", "poke"]
K_VALUES = ["3", "5", "all"]


def _row(method, k, n, seed, val, test):
    row = {
        "run_id": f"leather-{method}-k{k}-n{n}-s{seed}",
        "seed": seed,
        "method": method,
        "k": k,
        "n_synthetic": n,
        "val_mask_map50": val,
        "test_mask_map50": test,
    }
    row.update({f"test_ap50_{d}": test for d in DEFECTS})
    return row


def _csvs(tmp_path):
    """baseline + detector CSVs where GenAI gains clearly only at K=5 (seed spread 0.01)."""
    real = {"3": 0.60, "5": 0.65, "all": 0.74}
    cp = {"3": 0.74, "5": 0.76, "all": 0.92}
    syn = {"3": 0.61, "5": 0.79, "all": 0.75}
    for s, jitter in enumerate((-0.01, 0.0, 0.01)):
        for k in K_VALUES:
            append_result(tmp_path / "baseline.csv", _row("real", k, 0, s, 0.5, real[k] + jitter))
            append_result(
                tmp_path / "baseline.csv", _row("copy_paste", k, 0, s, 0.5, cp[k] + jitter)
            )
            append_result(tmp_path / "detector.csv", _row("real", k, 0, s, 0.5, real[k] + jitter))
            for n, val in ((50, 0.6), (100, 0.7), (200, 0.4)):  # val always picks 100
                test = syn[k] + jitter if n == 100 else 0.99  # other amounts look great on TEST
                append_result(tmp_path / "detector.csv", _row("synthetic", k, n, s, val, test))
        append_result(tmp_path / "detector.csv", _row("both", "3", 100, s, 0.5, 0.75 + jitter))
    for d in DEFECTS:
        for k in K_VALUES:
            append_result(
                tmp_path / "generation.csv",
                {
                    "run_id": f"g-{d}-{k}",
                    "seed": 0,
                    "defect": d,
                    "k": k,
                    "accepted": 200,
                    "attempted": 250,
                    "accept_rate": 0.8,
                },
            )
            for m in ("synthetic", "copy_paste"):
                append_result(
                    tmp_path / "quality.csv",
                    {
                        "run_id": f"q-{m}-{d}-{k}",
                        "seed": 0,
                        "method": m,
                        "defect": d,
                        "k": k,
                        "kid_mean": 0.05,
                        "realfake_acc": 0.9,
                    },
                )


def test_stat_and_protocol_rule():
    rows = [
        {k: str(v) for k, v in _row("real", "3", 0, s, 0.5, t).items()}
        for s, t in enumerate((0.5, 0.6, 0.7))
    ]
    st = stat(rows, "real", "3")
    assert st.mean == pytest.approx(0.6) and st.std == pytest.approx(0.1) and st.n == 3
    assert stat(rows, "real", "5") is None
    a, b = Stat(0.80, 0.05, 3), Stat(0.70, 0.04, 3)
    assert significant(a, b) and compare(a, b) == "above" and compare(b, a) == "below"
    assert compare(Stat(0.80, 0.12, 3), b) == "on par"  # gain 0.10 < one of the stds


def test_main_table_uses_val_choice_not_test(tmp_path):
    _csvs(tmp_path)
    from defectgen.results import read_rows

    table = main_table(
        read_rows(tmp_path / "baseline.csv"), read_rows(tmp_path / "detector.csv"), K_VALUES, 3
    )
    assert [r.n_synthetic for r in table] == [100, 100, 100]
    assert table[1].synthetic.mean == pytest.approx(0.79)  # not the 0.99 test-only amounts
    assert table[0].both.mean == pytest.approx(0.75) and table[1].both is None


def _k(k, real, cp, syn, std=0.01):
    return KResult(k, Stat(real, std, 3), Stat(cp, std, 3), Stat(syn, std, 3), 100, None, 0)


def test_headline_reports_best_significant_gain_and_copy_paste():
    text = headline(
        [_k("3", 0.60, 0.74, 0.605), _k("5", 0.65, 0.76, 0.79), _k("all", 0.74, 0.92, 0.745)]
    )
    assert text.startswith("With 5 real defect images per class, adding 100 GenAI")
    assert "0.650 ± 0.010 to 0.790 ± 0.010" in text and "above copy-paste" in text
    assert "Copy-paste stays ahead of GenAI with 3 real and all real images." in text
    assert "With 3 real images: 0.600 ± 0.010 → 0.605 ± 0.010, within seed noise" in text


def test_headline_when_nothing_helps():
    text = headline([_k("3", 0.60, 0.70, 0.60), _k("5", 0.65, 0.70, 0.655)])
    assert text.startswith("Adding GenAI synthetic defects did not raise")


def test_results_markdown_rows():
    md = results_markdown([_k("3", 0.6, 0.7, 0.65)])
    assert (
        md.splitlines()[2]
        == "| 3 | 0.600 ± 0.010 | 0.700 ± 0.010 | 0.650 ± 0.010 (100/type) | not run |"
    )


def test_replace_block():
    text = "a\n<!-- report:x -->\nold\n<!-- /report:x -->\nb"
    assert replace_block(text, "x", "new") == "a\n<!-- report:x -->\nnew\n<!-- /report:x -->\nb"
    with pytest.raises(ValueError):
        replace_block("no markers", "x", "new")


def test_main_writes_report_plots_and_readme(tmp_path):
    _csvs(tmp_path)
    readme = tmp_path / "README.md"
    readme.write_text(
        "<!-- report:headline -->\n<!-- /report:headline -->\n"
        "<!-- report:results -->\n<!-- /report:results -->\n"
        "<!-- report:vlm -->\n<!-- /report:vlm -->\n"
    )
    args = ["--results-dir", str(tmp_path), "--readme", str(readme)]
    main([*args, "--dry-run"])
    assert not (tmp_path / "report.md").exists() and "Headline" not in readme.read_text()
    main(args)
    assert (tmp_path / "plots" / "map_vs_synthetic.png").stat().st_size > 0
    assert (tmp_path / "plots" / "per_class_ap.png").stat().st_size > 0
    assert "With 5 real defect images" in readme.read_text()
    assert "Caption results are not complete yet." in readme.read_text()  # no vlm.csv here
    assert "| fold | 200 / 250 (80%)" in (tmp_path / "report.md").read_text()


def _vlm_row(method, seed, type_acc, loc, size, exact, n_syn=0):
    return {
        "method": method,
        "k": "5",
        "n_synthetic": str(n_syn),
        "seed": str(seed),
        "test_type_acc": str(type_acc),
        "test_loc_acc": str(loc),
        "test_size_acc": str(size),
        "test_exact_acc": str(exact),
    }


def test_vlm_stats_table_and_headline():
    from defectgen.eval.report import vlm_headline, vlm_markdown, vlm_stats

    rows = [_vlm_row("real", s, 0.90, 0.40 + s / 100, 0.50, 0.55) for s in range(3)]
    rows += [_vlm_row("synthetic", s, 0.90, 0.80 + s / 100, 0.50, 0.75, 100) for s in range(3)]
    stats = vlm_stats(rows, "5")
    assert set(stats) == {"real", "synthetic"}  # methods never run are left out
    assert stats["synthetic"]["test_loc_acc"].mean == pytest.approx(0.81)
    md = vlm_markdown(stats)
    assert md.splitlines()[0] == "| Captioner | Type | Location | Size | Whole caption |"
    assert len(md.splitlines()) == 4
    head = vlm_headline(stats)
    assert "location 0.41 → 0.81 (better)" in head
    assert "type 0.90 → 0.90 (within seed noise)" in head
    assert vlm_headline({}) == "Caption results are not complete yet."
