"""The numbers in the legends of Supplementary Figs. 1 and 2 are those of the tables, the
occupancy copy is the one in results/, and Supplementary Fig. 1's page holds its current panels.
Standard library only; about a tenth of a second."""

import csv
import math
import os
import sys
from pathlib import Path
from statistics import median

REPO = Path(os.environ.get("REPO", Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(REPO / "scripts"))
F1, TABLES, FIG = REPO / "docs/figure1", REPO / "tables", REPO / "figures"


def rows(path, delimiter="\t"):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f, delimiter=delimiter))


def missing(name, phrases):
    text = (F1 / name).read_text(encoding="utf-8")
    return [p for p in phrases if p not in text]


def test_occupancy_copy_is_the_result():
    cols = ("alphabet", "n_letters", "database", "k_first_nullomer", "k_half_occupancy")
    copy = {
        tuple(r[c] for c in cols) for r in rows(TABLES / "suppfig1_kmer_occupancy.tsv")
    }
    source = {
        tuple(r[c] for c in cols)
        for r in rows(REPO / "results/kmer_occupancy/kmer_occupancy_summary.tsv")
        if r["database"] in ("human", "swissprot", "uniref50")
    }
    assert len(copy) == 72 and copy == source


def test_suppfig1_legend():
    shares = {
        r["alphabet"]: dict(
            zip(r["classes"].split(), map(float, r["class_shares"].split()))
        )
        for r in rows(TABLES / "suppfig1_24_values.csv", ",")
    }
    every = [(v, c) for d in shares.values() for c, v in d.items()]
    top, low = max(every)[0], min(every)[0]
    total = sum(
        int(r["count"])
        for r in rows(TABLES / "swissprot_2026_03_residue_counts.csv", ",")
    )

    calib = [
        r
        for r in rows(TABLES / "suppfig1_evalue_calibration_v060_by_setting.tsv")
        if r["set"] == "primary" and r["score_col"].endswith("_m")
    ]
    get = {
        (r["score_col"][:-2], r["setting"].split(".")[0], float(r["cutoff_log10"])): r
        for r in calib
    }
    ks = {
        s.split(".")[0]: int(s.split(".")[1][1:]) for s in {r["setting"] for r in calib}
    }

    def ratio(score, a, cut):
        return f"{float(get[score, a, cut]['R']):.2f}"

    def hits(a, cut):
        return f"{float(get['step', a, cut]['hits']):.0f} hits"

    sizes = {
        r["alphabet"]: (int(r["k_min"]), int(r["k_max"]))
        for r in rows(TABLES / "ksizes_to_test_24_alphabets.tsv")
    }
    outside = {a: k for a, k in ks.items() if not sizes[a][0] <= k <= sizes[a][1]}
    assert len(ks) == 22 and len(outside) == 9
    hp_out = {a for a in outside if a.startswith("hp_")}
    assert len(hp_out) == 6 and {outside[a] for a in hp_out} == {15, 16, 17}
    assert {sizes[a][0] for a in hp_out} == {18, 19, 20} or {
        min(sizes[a][0] for a in hp_out),
        max(sizes[a][0] for a in hp_out),
    } == {18, 20}

    ka = {a: float(get["ka", a, 0.0]["R"]) for a in ks}
    # settings above 1 anywhere: the legend must name every one
    assert {a for (s, a, _), r in get.items() if s == "step" and float(r["R"]) > 1} == {
        "gbmr7",
        "gbmr4",
        "polarity4",
        "hp_kyte_doolittle2",
        "aro_hyd_arg_chg_pol5",
    }
    assert {a for (s, a, _), r in get.items() if s == "run" and float(r["R"]) > 1} == {
        "gbmr7",
        "gbmr4",
    }
    assert not missing(
        "SuppFig1_caption.md",
        [
            f"from {-math.log2(top):.2f} bits ({100 * top:.1f}% of residues",
            f"to {-math.log2(low):.1f} bits ({100 * low:.1f}%, tryptophan)",
            f"{total:,} standard residues",
            f"{ratio('step', 'gbmr7', 0.0)} for gbmr7 (k = {ks['gbmr7']}) and {ratio('step', 'gbmr4', 0.0)} for gbmr4 (k = {ks['gbmr4']})",
            f"it is {ratio('step', 'gbmr7', -2.0)} and {ratio('step', 'gbmr4', -2.0)} for these two, and {ratio('step', 'polarity4', -2.0)} for polarity4 (k = {ks['polarity4']})",
            f"at {ratio('run', 'gbmr7', 0.0)} (E ≤ 1) and {ratio('run', 'gbmr7', -2.0)} (E ≤ 0.01), and for gbmr4 at E ≤ 0.01, at {ratio('run', 'gbmr4', -2.0)}",
            f"(k = {ks['hp_kyte_doolittle2']}) at {ratio('step', 'hp_kyte_doolittle2', -3.0)} (E ≤ 0.001, {hits('hp_kyte_doolittle2', -3.0)}) and {ratio('step', 'hp_kyte_doolittle2', -2.75)} (E ≤ 0.0018, {hits('hp_kyte_doolittle2', -2.75)})",
            f"(k = {ks['aro_hyd_arg_chg_pol5']}) at {ratio('step', 'aro_hyd_arg_chg_pol5', -2.75)} (E ≤ 0.0018, {hits('aro_hyd_arg_chg_pol5', -2.75)})",
            f"has {float(get['ka', 'gbmr4', 0.0]['hits']):.0f} chance hits at E ≤ 1 against {float(get['ka', 'gbmr4', 0.0]['expected']):,.0f} predicted",
            f"is {median(v for a, v in ka.items() if a != 'gbmr4'):.3f}, against {median(ka.values()):.3f} with it",
            "Nine of the 22 settings",
            *(
                f"{a} at k = {outside[a]} ({sizes[a][0]} to {sizes[a][1]})"
                for a in ("gbmr7", "wass14", "wwmj5")
            ),
        ],
    )


def test_suppfig2_legend():
    by = {
        (r["alphabet"], r["identity_bin"]): r
        for r in rows(TABLES / "sf1_pfam_class_agreement_by_identity.csv", ",")
        if r["identity_bin"] != "all"
    }
    bins = sorted(
        {b for _, b in by}, key=lambda b: float(by["protein20", b]["mean_identity"])
    )
    k = {key: float(r["kappa"]) for key, r in by.items()}
    gain = {key: v - k["protein20", key[1]] for key, v in k.items()}
    hp = sorted({a for a, _ in by if a.startswith("hp_")})
    assert (
        len(bins) == 10
        and len(hp) == 8
        and all(gain[a, b] > 0 for a in hp for b in bins)
    )
    assert all(
        float(by[a, b]["kappa_family_lo"])
        > float(by["protein20", b]["kappa_family_hi"])
        for a in hp
        for b in bins
    )
    assert all(max(bins, key=lambda b: gain[a, b]) == bins[2] for a in hp)
    n = [int(by["protein20", b]["n_pairs"]) for b in bins]
    lowest = sum(min(hp, key=lambda a: k[a, b]) == "hp_lehninger2" for b in bins)
    highest = sum(max(hp, key=lambda a: k[a, b]) == "hp_thomas_dill2" for b in bins)
    cys = [by["cys2", b] for b in bins]
    defined, zero = (
        sum(int(r[c]) for r in cys) for c in ("n_kappa_defined", "n_kappa_zero")
    )
    both = defined - zero
    nonzero = (
        sum(
            float(r["kappa_nonzero"])
            * (int(r["n_kappa_defined"]) - int(r["n_kappa_zero"]))
            for r in cys
        )
        / both
    )
    cys_gain = [gain["cys2", b] for b in bins]
    assert not missing(
        "SuppFig2_caption.md",
        [
            f"{sum(n):,} pairs, in 10-point identity bins",
            f"{n[0]} pairs at 10% identity or less, {n[8]} above 80% and at most 90%, and {n[9]} above 90%",
            f"in {lowest} of the 10 bins",
            f"in {highest} of the 10",
            f"{defined:,} of {sum(n):,} pairs that have a cysteine",
            f"In {zero:,} of these pairs",
            f"Over the {both:,} pairs where both sequences have a cysteine, mean κ is {nonzero:.2f} "
            f"({float(cys[2]['kappa_nonzero']):.2f} in the bin above 20% and at most 30% identity, "
            f"against {k['cys2', bins[2]]:.2f} for all {int(cys[2]['n_kappa_defined']):,} pairs there)",
            f"{int(cys[2]['n_kappa_defined']):,} for cys2 and {n[2]:,} for protein20",
            f"from −{-min(cys_gain):.3f} to {max(cys_gain):.3f}",
        ],
    )
    # the lines hidden by protein20's: within half its width (1.5 pt) of 0
    hidden = {
        a
        for a, _ in by
        if a != "protein20" and max(abs(gain[a, b]) for b in bins) < 0.003
    }
    assert hidden == {"uniprot18", "wass14"}


def test_suppfig1_page_holds_the_current_panels():
    import assemble_suppfig1_suppfig2 as page

    drawn = (F1 / "SuppFig1.svg").read_text(encoding="utf-8")
    for name, prefix in (
        ("acd", "acd_"),
        ("hp_residues_half", "b_"),
        ("evalue_full_width", "e_"),
    ):
        panel = (FIG / f"suppfig1_{name}.svg").read_text(encoding="utf-8")
        body = page.nest(panel, 0, 0, *page.size_pt(panel), prefix)
        body = body[body.index(">") + 1 :]
        assert (
            body in drawn
        ), f"SuppFig1.svg holds an older {name}: run assemble_suppfig1_suppfig2.py"
