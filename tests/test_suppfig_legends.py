"""The measured numbers in the legends of Supplementary Figs. 1 and 2 are those of the tables
(not commits, PR numbers or file names), the occupancy copy is the one in results/, the marks of
Supplementary Figs. 1e, 1f and 2a stand where their tables say, and both pages hold what their panels and
tables hold now.
Standard library only; about a tenth of a second."""

import csv
import hashlib
import json
import math
import os
import re
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from statistics import median

REPO = Path(os.environ.get("REPO", Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(REPO / "scripts"))
F1, TABLES, FIG = REPO / "docs/figure1", REPO / "tables", REPO / "figures"


def rows(path, delimiter="\t"):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f, delimiter=delimiter))


def missing(name, phrases, folder=F1):
    text = (folder / name).read_text(encoding="utf-8")
    return [p for p in phrases if p not in text]


SVG = "{http://www.w3.org/2000/svg}"


def groups(name):
    """The groups of a panel's SVG, by id. The plotting scripts name the marks."""
    root = ET.parse(FIG / name).getroot()
    return {g.get("id"): g for g in root.iter(f"{SVG}g") if g.get("id")}


def points(group):
    """The corners of a line or a box, or the place of a single mark, in the SVG's points."""
    path = group.find(f"{SVG}path")
    if path is None:
        return [(float(u.get("x")), float(u.get("y"))) for u in group.iter(f"{SVG}use")]
    n = [float(v) for v in re.findall(r"-?[\d.]+", path.get("d"))]
    return list(zip(n[::2], n[1::2]))


def box(group):
    """Left, top, right and bottom of a bar."""
    corners = points(group)
    (left, right), (top, bottom) = (sorted(set(side)) for side in zip(*corners))
    assert len(corners) == 4
    return left, top, right, bottom


def text_of(group):
    return "".join(group.find(f".//{SVG}text").itertext())


def axis(drawn, which, keep):
    """From a place in the SVG to a value on an axis, by its tick marks and their labels."""
    ticks = []
    for name, g in drawn.items():
        if re.fullmatch(rf"{which}tick_\d+", name) and keep(
            *points(g.find(f"{SVG}g"))[0]
        ):
            at = points(g.find(f"{SVG}g"))[0]["xy".index(which)]
            ticks.append((at, float(text_of(g).replace(",", ""))))
    (p0, v0), (p1, v1) = ticks[0], ticks[-1]

    def value(place):
        return v0 + (place - p0) * (v1 - v0) / (p1 - p0)

    assert len(ticks) > 2 and all(abs(value(p) - v) < 1e-3 * abs(v1) for p, v in ticks)
    return value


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


def test_figure1_copies_are_the_originals():
    """Figure 1 draws from copies of the tables. When an original changes, copy it to docs/figure1, change its
    sha256 in docs/figure1/verify.py and redraw Figure 1, or two figures show different values.
    """
    originals = {
        p.name: folder / p.name
        for folder in (TABLES, REPO / "docs/figure1b")
        for p in F1.glob("*.[ct]sv")
        if (folder / p.name).exists()
    }
    assert len(originals) == 8, sorted(originals)
    # as text: only docs/figure1 fixes its line endings, so on Windows the bytes differ
    old = [
        n
        for n, p in originals.items()
        if p.read_text(encoding="utf-8") != (F1 / n).read_text(encoding="utf-8")
    ]
    assert not old, f"docs/figure1 holds old copies of {old}"


def test_fig1c_counts():
    """Figure 1c's table, made by `sf1_pfam_class_agreement.py runs`, against three tables made without `runs`:
    `summarise`'s count at one k per alphabet, notebook 245's shares, rounded to three decimals, and
    notebook 275's shares for HP.
    """
    runs = {
        (r["alphabet"], r["identity_bin"], int(r["k"])): r
        for r in rows(TABLES / "fig1c_pairs_with_run_by_identity.tsv")
    }
    compared = []
    for r in rows(TABLES / "sf1_pfam_class_agreement.csv", ","):
        key = (r["alphabet"], "(0.2, 0.3]", int(r["kstar"]))
        if key in runs:
            assert runs[key]["n_with_run"] == r["n_reach_kstar"], key
            assert runs[key]["n_pairs"] == r["n_pairs"], key
            compared.append((key[0], key[2]))
    tested = {
        r["alphabet"]: range(int(r["k_min"]), int(r["k_max"]) + 1)
        for r in rows(TABLES / "ksizes_to_test_24_alphabets.tsv")
    }
    ours = ("protein20", "dayhoff6", "hp_lehninger2")
    assert compared == [
        (r["alphabet"], int(r["kstar"]))
        for r in rows(TABLES / "sf1_pfam_class_agreement.csv", ",")
        if r["alphabet"] in ours and int(r["kstar"]) in tested[r["alphabet"]]
    ]
    assert len(compared) >= 2
    n_compared = {}
    bins = {"20-30%": "(0.2, 0.3]", "30-40%": "(0.3, 0.4]"}
    for r in rows(TABLES / "245_reach_by_k.tsv"):
        key = (r["alphabet"], bins.get(r["identity_bin"]), int(r["k"]))
        if r["dataset"] == "Pfam" and key in runs:
            gap = float(runs[key]["share"]) - float(r["fraction_of_pairs_reachable"])
            assert abs(gap) <= 0.000501, key
            n_compared[key[0]] = n_compared.get(key[0], 0) + 1
    assert set(n_compared) == {"dayhoff6", "protein20"}
    # HP at every k to test: notebook 275's own count of the same 37,085 pairs
    nb275 = json.loads((FIG / "fig1_values.json").read_text(encoding="utf-8"))
    for k in tested["hp_lehninger2"]:
        ours_k = runs["hp_lehninger2", "(0.2, 0.3]", k]
        assert int(ours_k["n_pairs"]) == nb275["n_pairs"]
        assert (
            abs(float(ours_k["share"]) - nb275["fig1c"]["share_at_k"][str(k)]["real"])
            < 1e-6
        ), k
    identity = {
        (r["alphabet"], r["identity_bin"]): r
        for r in rows(TABLES / "sf1_pfam_class_agreement_by_identity.csv", ",")
    }
    assert set(runs) == {
        (a, b, k) for a, b in identity if a in ours and b != "all" for k in tested[a]
    }
    z = 1.959964
    for (alphabet, identity_bin, k), r in runs.items():
        n, total = int(r["n_with_run"]), int(r["n_pairs"])
        share, lo, hi = (float(r[c]) for c in ("share", "share_lo", "share_hi"))
        assert abs(share - n / total) < 1e-6, r
        # Wilson's interval, worked out again from the two counts
        middle = (share + z * z / (2 * total)) / (1 + z * z / total)
        half = z * math.sqrt(share * (1 - share) / total + (z / (2 * total)) ** 2)
        half /= 1 + z * z / total
        assert abs(lo - max(middle - half, 0)) < 2e-6, r
        assert abs(hi - min(middle + half, 1)) < 2e-6, r
        same = identity[alphabet, identity_bin]
        assert r["n_pairs"] == same["n_pairs"], r
        assert abs(float(r["mean_identity"]) - float(same["mean_identity"])) < 1e-9, r
        shorter = runs.get((alphabet, identity_bin, k - 1))
        assert shorter is None or int(shorter["n_with_run"]) >= n, r


def test_fig1c_family_intervals():
    """Whole families resampled, for the pairs of Figure 1c: the legend and the README give the widest."""
    runs, families = (
        {
            (r["alphabet"], r["identity_bin"], r["k"]): r
            for r in rows(TABLES / f"fig1c_{name}.tsv")
        }
        for name in ("pairs_with_run_by_identity", "family_intervals")
    )
    assert set(runs) == set(families)
    widest = []
    for key, r in families.items():
        lo, hi = float(r["family_lo"]), float(r["family_hi"])
        assert lo <= float(runs[key]["share"]) <= hi, key
        assert r["n_pairs"] == runs[key]["n_pairs"]
        assert int(r["n_families"]) <= int(r["n_pairs"]) <= 6 * int(r["n_families"])
        wilson = float(runs[key]["share_hi"]) - float(runs[key]["share_lo"])
        assert abs((hi - lo) / wilson - float(r["times_as_wide"])) < 0.02, key
        widest.append(float(r["times_as_wide"]))
    phrase = f"intervals up to {max(widest):.1f} times as wide"
    assert not missing("caption.md", [phrase]) and not missing("README.md", [phrase])


def test_ksizes_to_test_are_the_counted_ones():
    """The smallest and largest k to test, which Figure 1 a and c draw and its legend defines, against
    the k-mer counts: the first k at which some possible k-mer is missing from the human proteome, and the
    first at which under half of the possible k-mers occur in UniRef50."""
    counted = {
        (r["database"], r["alphabet"]): r
        for r in rows(REPO / "results/kmer_occupancy/kmer_occupancy_summary.tsv")
    }
    ksizes = rows(TABLES / "ksizes_to_test_24_alphabets.tsv")
    assert len(ksizes) == 24
    for r in ksizes:
        a = r["alphabet"]
        assert r["k_min"] == counted["human", a]["k_first_nullomer"], a
        assert r["k_max"] == counted["uniref50", a]["k_half_occupancy"], a


def test_older_suppfig1_legend_is_what_its_script_writes():
    """figures/SuppFig1_caption.md is put together from five files, two of them in docs/figure1."""
    import assemble_suppfig1

    written = (FIG / "SuppFig1_caption.md").read_text(encoding="utf-8")
    assert written == assemble_suppfig1.legend(), "run scripts/assemble_suppfig1.py"


def words(items):
    return ", ".join(items[:-1]) + " and " + items[-1]


def test_suppfig1_legend_counts_and_residues():
    classes = {
        r["alphabet"]: r["classes"].split()
        for r in rows(TABLES / "suppfig1_24_values.csv", ",")
    }
    hp = [a for a in classes if a.startswith("hp_")]
    assert len(classes) == 24 and len(hp) == 8
    # the hydrophobic class is the one with leucine; C can have a class of its own
    h = {a: set(next(c for c in classes[a] if "L" in c)) for a in hp}
    p = {
        a: set("".join(c for c in classes[a] if "L" not in c and c != "C")) for a in hp
    }
    residues = "ACDEFGHIKLMNPQRSTVWY"
    always_h = [x for x in residues if all(x in h[a] for a in hp)]
    always_p = [x for x in residues if all(x in p[a] for a in hp)]
    differ = [x for x in residues if x not in always_h + always_p]

    pairs = sum(
        int(r["n_pairs"])
        for r in rows(FIG / "suppfig1_24_alphabets_f_by_identity_kappa.csv", ",")
        if r["alphabet"] == "protein20"
    )
    release = {
        db: rows(REPO / f"results/kmer_occupancy/raw/{db}/input.tsv")[0]["release"]
        for db in ("human", "swissprot", "uniref50")
    }
    # The release of the k-mer counts, in all four legends that give it.
    all_three = (
        f"(UP000005640, release {release['human']}), Swiss-Prot ({release['swissprot']}) "
        f"and UniRef50 ({release['uniref50']})"
    )
    residue_counts = REPO / "results/kmer_occupancy/residue_counts_swissprot.tsv"
    n_residues = sum(int(r["count"]) for r in rows(residue_counts))
    later = f"in the later release {release['swissprot']}, which has {n_residues:,}."
    panel_c = [
        f"Swiss-Prot (release {release['swissprot']}) and UniRef50 ({release['uniref50']})",
        f"(UP000005640, release {release['human']}; counted the same way",
        later,
    ]
    assert not missing("suppfig1_24_alphabets_caption.md", panel_c, FIG)
    assert not missing("suppfig1_24_alphabets_l_caption.md", [all_three], FIG)
    assert not missing("SuppFig1_caption.md", [*panel_c, all_three], FIG)
    meta = json.loads(
        (REPO / "analysis/figure1d-v7/results/tables/analysis_meta.json").read_text(
            encoding="utf-8"
        )
    )
    manifest = json.loads(
        (REPO / "docs/figure1d-v7/settings_manifest.json").read_text(encoding="utf-8")
    )
    n_domains = int(manifest["database"].split(", ")[1].split()[0])
    assert len(meta["seeds"]) == 3 and meta["bootstrap"]["cluster"].startswith(
        "SCOP fold"
    )
    assert not missing(
        "SuppFig1_caption.md",
        [
            "The 24 amino-acid alphabets in Kmerseek",
            f"{words(always_h)} are hydrophobic in all eight alphabets",
            f"{words(always_p)} are polar in all eight",
            f"differ only in {words(differ)}",
            f"a mean over {pairs:,} Pfam-A",
            all_three,
            later,
            f"The queries are {meta['n_queries']:,} of these domains, each shuffled three times",
            f"against all {n_domains:,} real ones",
            f"the median over {len(meta['settings_used']['primary'])} Kmerseek settings",
            f"from {meta['bootstrap']['draws']:,} bootstrap draws that resample the "
            f"{meta['n_folds']['primary']} SCOP folds",
            "six two-letter HP alphabets at k = 15 to 17 (ranges start at 18 to 20)",
            "keep only pairs that share at least two *k*-mers",
        ],
    )
    main_nf = (REPO / "analysis/figure1d-v7/main.nf").read_text(encoding="utf-8")
    assert "--min-shared-kmers 2 " in main_nf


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


def test_suppfig1_tested_k_in_bits():
    """Panel e: the table follows from the UniRef50 counts and the classes, and the legend quotes it."""
    counts = {
        r["residue"]: int(r["count"])
        for r in rows(REPO / "results/kmer_occupancy/residue_counts_uniref50.tsv")
    }
    total = sum(counts.values())
    classes = {
        r["alphabet"]: r["classes"].split()
        for r in rows(TABLES / "suppfig1_24_values.csv", ",")
    }
    sizes = {r["alphabet"]: r for r in rows(TABLES / "ksizes_to_test_24_alphabets.tsv")}
    table = {r["alphabet"]: r for r in rows(TABLES / "suppfig1_tested_k_in_bits.tsv")}
    assert set(table) == set(classes) == set(sizes) and len(table) == 24
    # the open circle's k and the filled circle's k, from the k-mer counts
    seen = {
        (r["alphabet"], r["database"]): r
        for r in rows(TABLES / "suppfig1_kmer_occupancy.tsv")
    }
    for a, r in table.items():
        assert (
            r["k_min"] == seen[a, "human"]["k_first_nullomer"]
        ), "run scripts/plot_suppfig1_bits_range.py"
        assert (
            r["k_max"] == seen[a, "uniref50"]["k_half_occupancy"]
        ), "run scripts/plot_suppfig1_bits_range.py"
    h = {}
    for a, groups in classes.items():
        shares = [sum(counts[x] for x in g) / total for g in groups]
        h[a] = -sum(q * math.log2(q) for q in shares)
    line = 7 * h["protein20"]
    for a, r in table.items():
        assert (
            abs(float(r["H_uniref50"]) - h[a]) < 1e-9
        ), "run scripts/plot_suppfig1_bits_range.py"
        for end in ("k_min", "k_max"):
            assert r[end] == sizes[a][end], "run scripts/plot_suppfig1_bits_range.py"
            assert abs(float(r[f"bits_at_{end}"]) - int(r[end]) * h[a]) < 1e-9
        k = int(r["k_reaching_ref"])
        assert (k - 1) * h[a] < line - 1e-9 and k * h[a] >= line - 1e-9

    def quote(a, name):
        r = table[a]
        lo, hi = float(r["bits_at_k_min"]), float(r["bits_at_k_max"])
        return (
            f"{lo:.1f} to {hi:.1f} bits for {name} (k = {r['k_min']} to {r['k_max']})"
        )

    first = [
        table[a]["k_reaching_ref"] for a in ("protein20", "dayhoff6", "hp_lehninger2")
    ]
    within = {
        a for a, r in table.items() if int(r["k_reaching_ref"]) <= int(r["k_max"])
    }
    top = {a: float(r["bits_at_k_max"]) for a, r in table.items()}
    longest = max(table, key=lambda a: float(table[a]["bits_at_k_max"]))
    assert not missing(
        "SuppFig1_caption.md",
        [
            quote("protein20", "protein20"),
            quote("dayhoff6", "dayhoff6"),
            quote("hp_lehninger2", "hp_lehninger2"),
            quote("cys2", "cys2"),
            f"at {line:.2f} bits",
            f"{first[0]} for protein20, {first[1]} for dayhoff6 and {first[2]} for hp_lehninger2",
            f"The sizes to test for dayhoff6 end at k = {table['dayhoff6']['k_max']}",
            f"{total:,} standard residues in UniRef50, {math.log2(total):.2f} bits",
            f"at k = {table['hp_lehninger2']['k_min']}, the *k*-mer size in Fig. 1a",
            f"although {len(within) - 2} of them also reach the line",
            f"stop at {top['protein20']:.1f} and {top['hp_thomas_dill2']:.1f} bits",
        ],
    )
    assert {"protein20", "hp_lehninger2"} < within and "dayhoff6" not in within
    size = math.log2(total)
    past = {"hp_lehninger2", "hp_lehninger_c_nonpolar2", "hp_pbotc_1st_ed2"}
    assert {a for a in table if top[a] >= size} == past
    assert {table[a]["k_max"] for a in past} == {"34"}
    assert longest == "hp_lehninger2"


def test_suppfig1_tested_k_in_bits_drawn():
    """Panel e: every bar, circle, diamond, line and k in the drawing is that of the table."""
    table = {r["alphabet"]: r for r in rows(TABLES / "suppfig1_tested_k_in_bits.tsv")}
    drawn = groups("suppfig1_acde.svg")
    bits = axis(drawn, "x", lambda x, y: x > 400)  # d's axis ends before 380
    height = {}
    for a, r in table.items():
        lo, hi = float(r["bits_at_k_min"]), float(r["bits_at_k_max"])
        left, top, right, bottom = box(drawn[f"bits-bar-{a}"])
        height[a] = y = (top + bottom) / 2
        assert abs(bits(left) - lo) < 1e-3 and abs(bits(right) - hi) < 1e-3, a
        marks = {"open": lo, "filled": hi}
        if a == "hp_lehninger2":
            marks["square"] = lo
        if a in ("protein20", "dayhoff6", "hp_lehninger2"):
            marks["diamond"] = int(r["k_reaching_ref"]) * float(r["H_uniref50"])
        for mark, value in marks.items():
            [(px, py)] = points(drawn[f"bits-{mark}-{a}"])
            assert abs(bits(px) - value) < 1e-3 and abs(py - y) < 0.01, (a, mark)
        ks = {"open": "k_min", "filled": "k_max", "diamond": "k_reaching_ref"}
        for mark, column in ks.items():
            if mark in marks:
                assert text_of(drawn[f"bits-k-{mark}-{a}"]) == r[column], (a, mark)
    assert sum(i.startswith("bits-diamond-") for i in drawn) == 3
    assert sum(i.startswith("bits-square-") for i in drawn) == 1
    # each bar stands in the row that has its alphabet's name
    names = {}
    for t in ET.parse(FIG / "suppfig1_acde.svg").getroot().iter(f"{SVG}text"):
        if "".join(t.itertext()) in table:
            assert names.setdefault("".join(t.itertext()), t) is t
    below = [float(names[a].get("y")) - height[a] for a in table]
    assert max(below) - min(below) < 0.1 and 0 < min(below) < 3
    total = sum(
        int(r["count"])
        for r in rows(REPO / "results/kmer_occupancy/residue_counts_uniref50.tsv")
    )
    line = 7 * float(table["protein20"]["H_uniref50"])
    key = [
        f">{line:.2f} bits: a 7-letter protein20 <",
        f">{math.log2(total):.2f} bits: log2 of UniRef50's residues<",
        f"> = {table['hp_lehninger2']['k_min']}, the <",
    ]
    assert not missing("suppfig1_acde.svg", key, FIG)
    for name, value in (("dashed", line), ("dotted", math.log2(total))):
        assert all(
            abs(bits(x) - value) < 1e-3 for x, _ in points(drawn[f"bits-{name}"])
        )


def test_suppfig1_kappa():
    """Panel f: what the legend and the drawing say follows from the two tables."""
    by = {
        (r["alphabet"], r["identity_bin"]): r
        for r in rows(TABLES / "sf1_pfam_class_agreement_by_identity.csv", ",")
        if r["identity_bin"] != "all"
    }
    names = {a for a, _ in by}
    bins = sorted(
        {b for _, b in by}, key=lambda b: float(by["protein20", b]["mean_identity"])
    )
    k = {key: float(r["kappa"]) for key, r in by.items()}
    hp = [a for a in names if a.startswith("hp_")]
    grey = names - set(hp) - {"protein20", "dayhoff6"}
    assert len(by) == 240 and len(bins) == 10 and len(hp) == 8 and "cys2" in grey
    assert all(k[a, b] > k["protein20", b] for a in hp for b in bins)
    for b in bins:  # gbmr4 is the only grey line inside the band, and in every bin
        low, high = (f(k[a, b] for a in hp) for f in (min, max))
        assert [a for a in grey if low <= k[a, b] <= high] == ["gbmr4"]
    hidden = {
        a for a in grey if all(abs(k[a, b] - k["protein20", b]) < 0.003 for b in bins)
    }
    assert hidden == {"uniprot18", "wass14"}
    n = [int(by["protein20", b]["n_pairs"]) for b in bins]
    assert bins[2] == "(0.2, 0.3]"
    hp_k, ref_k = (k[a, bins[2]] for a in ("hp_lehninger2", "protein20"))
    others = [r for (a, _), r in by.items() if a != "cys2"]
    assert all(r["n_kappa_defined"] == r["n_pairs"] for r in others)
    cys2 = sum(int(by["cys2", b]["n_kappa_defined"]) for b in bins)

    pair = {r["alphabet"]: r for r in rows(TABLES / "sf1_ced9_bcl2_pfam_pair.csv", ",")}
    star = {a: float(r["kappa"]) for a, r in pair.items()}
    same = float(pair["protein20"]["observed_agreement"]) * 99
    assert {r["n_cols"] for r in pair.values()} == {"99"}
    assert abs(same - round(same)) < 1e-9
    legend = [
        f"The pairs are the {sum(n):,} of panel c",
        f"Grey lines are the {len(grey)} other alphabets, cys2 among them",
        "above protein20 (the 20 amino acids) in all ten bins",
        "uniprot18 and wass14 are within 0.003 of protein20 in every bin",
        f"mean κ is {hp_k:.3f} for hp_lehninger2 and {ref_k:.3f} for protein20",
        f"with {round(same)} identical amino acids in 99 aligned positions",
        f"κ is {star['hp_lehninger2']:.3f} in hp_lehninger2, {star['dayhoff6']:.3f} in dayhoff6 "
        f"and {star['protein20']:.3f} in protein20",
        f"its means use {cys2:,} of the pairs",
    ]
    assert not missing("SuppFig1_caption.md", legend)
    # the texts of the drawing that hold numbers
    drawn = [
        *(f">{x:,}<" for x in n),
        f">{sum(n):,} pairs of Pfam-A",
        f">{len(grey)} other alphabets<",
        f">range of the {len(hp)} HP alphabets<",
        "uniprot18 and wass14 (within 0.003)<",
        ">Mean κ<",
    ]
    assert not missing("suppfig1_kappa.svg", drawn, FIG)


def test_suppfig1_kappa_drawn():
    """Panel f: every line, star, bar and the band in the drawing are those of the tables."""
    by = {}
    for r in rows(TABLES / "sf1_pfam_class_agreement_by_identity.csv", ","):
        if r["identity_bin"] != "all":
            by.setdefault(r["alphabet"], []).append(r)
    drawn = groups("suppfig1_kappa.svg")
    x = axis(drawn, "x", lambda *_: True)
    kappa = axis(drawn, "y", lambda _, y: y < 180)  # the bars' axis starts below 184
    pairs = axis(drawn, "y", lambda _, y: y > 180)

    def close(got, wanted):
        assert len(got) == len(wanted)
        for (a, b), (c, d) in zip(sorted(got), sorted(wanted)):
            assert abs(a - c) < 1e-2 and abs(b - d) < 1e-4, ((a, b), (c, d))

    line = {}
    for a, rs in by.items():
        line[a] = [(100 * float(r["mean_identity"]), float(r["kappa"])) for r in rs]
        if a[:3] != "hp_" or a == "hp_lehninger2":  # the band shows the other seven
            close([(x(p), kappa(q)) for p, q in points(drawn[f"kappa-{a}"])], line[a])
    assert sum(i.startswith("kappa-") for i in drawn) == 17 + 1  # and the band
    # the band's outline: the lowest and highest HP alphabet in each bin
    band = drawn["kappa-band"].find(f"{SVG}defs")
    [(dx, dy)] = points(drawn["kappa-band"])
    outline = {(round(x(p + dx), 2), round(kappa(q + dy), 4)) for p, q in points(band)}
    hp = [sorted(b) for b in zip(*(sorted(line[a]) for a in line if a[:3] == "hp_"))]
    assert len(hp) == 10 and all(len(b) == 8 for b in hp)
    ends = {(round(p, 2), round(q, 4)) for b in hp for p, q in (b[0], b[-1])}
    assert outline == ends
    stars = [i for i in drawn if i.startswith("star-")]
    assert set(stars) == {"star-protein20", "star-dayhoff6", "star-hp_lehninger2"}
    for r in rows(TABLES / "sf1_ced9_bcl2_pfam_pair.csv", ","):
        if f"star-{r['alphabet']}" in stars:
            [(p, q)] = points(drawn[f"star-{r['alphabet']}"])
            close([(x(p), kappa(q))], [(2100 / 99, float(r["kappa"]))])
    for i, r in enumerate(
        sorted(by["protein20"], key=lambda r: float(r["mean_identity"]))
    ):
        left, top, right, bottom = box(drawn[f"pairs-{i}"])
        assert abs(x((left + right) / 2) - 100 * float(r["mean_identity"])) < 1e-2
        assert abs(pairs(top) - int(r["n_pairs"])) < 1 and abs(pairs(bottom)) < 1
        count = drawn[f"pairs-n-{i}"]
        assert text_of(count) == f"{int(r['n_pairs']):,}"
    # the three named alphabets have their colours of Figure 1
    figure1 = (F1 / "Figure1-v16.svg").read_text(encoding="utf-8").lower()
    colours = {
        "protein20": "#152d40",
        "dayhoff6": "#8b7a9f",
        "hp_lehninger2": "#c4a5b5",
    }
    for a, colour in colours.items():
        style = drawn[f"kappa-{a}"].find(f"{SVG}path").get("style")
        assert re.search(r"stroke: (#[0-9a-f]{6})", style).group(1) == colour, a
        assert colour in figure1, a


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
    assert all(gain["gbmr4", b] > gain["hp_lehninger2", b] for b in bins)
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
    others = {a for a, _ in by} - set(hp) - {"protein20", "cys2"}

    drawn = {
        name: [
            r
            for r in rows(FIG / f"suppfig1_24_alphabets_f_by_identity_{name}.csv", ",")
        ]
        for name in ("kappa", "gap")
    }
    # the CSVs behind the drawing hold the table's values, bin by bin in the same order
    for a in {a for a, _ in by}:
        kappa = [r for r in drawn["kappa"] if r["alphabet"] == a]
        gaps = [r for r in drawn["gap"] if r["alphabet"] == a]
        assert [int(r["n_pairs"]) for r in kappa] == n
        for b, r, g in zip(bins, kappa, gaps, strict=True):
            assert abs(float(r["mean_kappa"]) - k[a, b]) < 1e-9
            assert abs(float(g["gap"]) - gain[a, b]) < 1e-9
    page = (F1 / "SuppFig2.svg").read_text(encoding="utf-8")
    assert all(f">{x:,}<" in page for x in n), "SuppFig2.svg: other pair counts"

    checks = rows(TABLES / "suppfig2_gap_checks.csv", ",")
    td = [r for r in drawn["gap"] if r["alphabet"] == "hp_thomas_dill2"]
    wider = [
        (float(c["family_ci_high"]) - float(c["family_ci_low"]))
        / (float(r["ci_high"]) - float(r["ci_low"]))
        for c, r in zip(checks, td, strict=True)
    ]
    assert all(float(c["family_ci_low"]) > 0 for c in checks)
    moved = max(
        abs(float(c["gap_cys2_same_pairs"]) - float(c["gap_cys2_as_drawn"]))
        for c in checks
    )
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
            f"the largest change in a bin is {moved:.4f}",
            f"intervals {min(wider):.1f} to {max(wider):.1f} times as wide, and all ten stay above 0",
            f"grey lines are the {len(others)} other reduced alphabets",
            f"the pale rose band spans the {len(hp)} HP alphabets",
            "All 8 HP alphabets are above protein20 in all 10 bins",
            "is largest at 20% to 30% identity",
            "above protein20's in all ten bins",
            "uniprot18 and wass14, within 0.003 of 0 in every bin",
            f"gbmr4, which has four classes and is not an HP alphabet, is above hp_lehninger2 in all {len(bins)} "
            f"bins: mean κ is {k['gbmr4', bins[2]]:.3f} against {k['hp_lehninger2', bins[2]]:.3f} in the bin above 20%",
        ],
    )
    # the lines that protein20's 1.5 pt line covers in part
    hidden = {
        a
        for a, _ in by
        if a != "protein20" and max(abs(gain[a, b]) for b in bins) < 0.003
    }
    assert hidden == {"uniprot18", "wass14"}


def test_suppfig2_kappa_explained():
    """Panel a: its bars, brackets, numbers and key are those of the table and of Figure 1."""
    by = {
        r["alphabet"]: r
        for r in rows(TABLES / "sf1_pfam_class_agreement_by_identity.csv", ",")
        if r["identity_bin"] == "(0.2, 0.3]"
    }
    drawn = groups("suppfig2_kappa_explained.svg")
    x = axis(drawn, "x", lambda *_: True)

    def fill(group):
        style = group.find(f"{SVG}path").get("style")
        return re.search(r"fill: (#[0-9a-f]{6})", style).group(1)

    numbers, colour = {}, {}
    for a in ("hp_lehninger2", "protein20"):
        observed, chance = (
            100 * float(by[a][f"{which}_agreement"]) for which in ("observed", "chance")
        )
        gap, possible = observed - chance, 100 - chance
        numbers[a] = observed, chance, gap, possible, float(by[a]["kappa"])
        height = {}
        for part, ends in (
            ("chance", (0, chance)),
            ("beyond", (chance, observed)),
            ("rest", (observed, 100)),
        ):
            left, top, right, bottom = box(drawn[f"{part}-{a}"])
            assert abs(x(left) - ends[0]) < 0.01 and abs(x(right) - ends[1]) < 0.01
            height[part], colour[part, a] = bottom - top, fill(drawn[f"{part}-{a}"])
        assert abs(height["rest"] - height["beyond"]) < 0.01
        assert abs(height["chance"] - height["beyond"] / 2) < 0.01
        # from chance to 100, below the bar
        bracket = points(drawn[f"bracket-{a}"])
        for (place, y), end in zip(bracket, (chance, chance, 100, 100), strict=True):
            assert abs(x(place) - end) < 0.01 and y > bottom
        for label, words, at in (
            ("chance-label", f"{chance:.1f}% by chance", chance),
            ("observed-label", f"{observed:.1f}% observed", observed),
            ("bracket-label", f"{possible:.1f} points possible above chance", None),
            ("kappa-label", f"κ = {gap:.1f} / {possible:.1f} = {gap / possible:.2f}", None),
        ):  # fmt: skip
            assert text_of(drawn[f"{label}-{a}"]) == words
            if at is not None:
                text = drawn[f"{label}-{a}"].find(f".//{SVG}text")
                assert abs(x(float(text.get("x"))) - at) < 0.01, words
    # the key: chance, the two colours of agreement beyond chance, then the white part
    hp, aa = ("beyond", "hp_lehninger2"), ("beyond", "protein20")
    squares = [
        fill(g)
        for g in drawn["legend_1"].iter(f"{SVG}g")
        if (g.get("id") or "").startswith("patch_")
    ]
    assert squares == [colour["chance", "protein20"], colour[hp], colour[aa], "#ffffff"]
    assert colour["chance", "hp_lehninger2"] == colour["chance", "protein20"]
    assert colour["rest", "hp_lehninger2"] == colour["rest", "protein20"] == "#ffffff"
    figure1 = (F1 / "Figure1-v16.svg").read_text(encoding="utf-8").lower()
    assert colour[hp] in figure1 and colour[aa] in figure1

    hp_obs, hp_chance, hp_gap, hp_possible, hp_kappa = numbers["hp_lehninger2"]
    aa_obs, aa_chance, aa_gap, aa_possible, aa_kappa = numbers["protein20"]
    n = int(by["protein20"]["n_pairs"])
    assert int(by["hp_lehninger2"]["n_pairs"]) == n
    assert any(f"(n = {n:,})" in "".join(g.itertext()) for g in drawn.values())
    assert not missing(
        "SuppFig2_caption.md",
        [
            f"The {n:,} pairs with more than 20% and at most 30% sequence identity",
            f"expected by chance: {hp_chance:.1f}% for HP and {aa_chance:.1f}% for amino acids",
            f"Observed agreement is {hp_obs:.1f}% for HP and {aa_obs:.1f}% for amino acids",
            f"{hp_possible:.1f} percentage points for HP and {aa_possible:.1f} for amino acids",
            f"so {aa_obs:.1f} − {aa_chance:.1f} appears as {aa_gap:.1f}",
            f"gives {hp_gap / hp_possible:.3f} for HP and {aa_gap / aa_possible:.3f} for amino acids",
            f"gives {hp_kappa:.3f} and {aa_kappa:.3f}",
        ],
    )


def test_supplementary_pages_hold_the_current_panels():
    import assemble_suppfig1_suppfig2 as page

    for number, name, prefix in (
        (1, "acde", "acde_"),
        (1, "hp_residues_half", "b_"),
        (1, "kappa", "f_"),
        (1, "evalue_half", "g_"),
        (2, "kappa_explained", "a_"),
    ):
        drawn = (F1 / f"SuppFig{number}.svg").read_text(encoding="utf-8")
        panel = (FIG / f"suppfig{number}_{name}.svg").read_text(encoding="utf-8")
        body = page.nest(panel, 0, 0, *page.size_pt(panel), prefix)
        body = body[body.index(">") + 1 :]
        assert (
            body in drawn
        ), f"SuppFig{number}.svg holds an older {name}: run assemble_suppfig1_suppfig2.py"
    # each PDF and PNG was exported from the SVG beside it
    exports = dict(
        line.split("  ")[::-1]
        for line in (F1 / "SuppFig-pages.sha256").read_text().splitlines()
    )
    assert set(exports) == {
        f"SuppFig{i}.{e}" for i in "12" for e in ("svg", "pdf", "png")
    }
    for name, digest in exports.items():
        assert (
            hashlib.sha256((F1 / name).read_bytes()).hexdigest() == digest
        ), f"{name} is not the one that assemble_suppfig1_suppfig2.py wrote"
