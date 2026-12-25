"""The measured numbers in the legends of Supplementary Figs. 1 and 2 are those of the tables
(not commits, PR numbers or file names), the occupancy copy is the one in results/, the page
of Supplementary Fig. 1 holds its present panels (that of Supplementary Fig. 2 is read only for its
pair counts and its checksum), and the k values printed in Supplementary Fig. 1d and the older panel l
are those of the tables. For the older figure, figures/SuppFig1_caption.md and page 1 are what
assemble_suppfig1.py writes, and its other files match two sha256 lists, which show that a
file changed but not what is drawn in it.
Standard library only; about a tenth of a second."""

import csv
import hashlib
import json
import math
import re
import sys
from pathlib import Path
from statistics import median

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "scripts"))
F1, TABLES, FIG = REPO / "docs/figure1", REPO / "tables", REPO / "figures"


def rows(path, delimiter="\t"):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f, delimiter=delimiter))


def missing(name, phrases, folder=F1):
    text = (folder / name).read_text(encoding="utf-8")
    return [p for p in phrases if p not in text]


def test_occupancy_copy_is_the_result():
    cols = (
        "alphabet",
        "n_letters",
        "database",
        "k_first_nullpeptide",
        "k_half_occupancy",
    )
    copy = {
        tuple(r[c] for c in cols) for r in rows(TABLES / "suppfig1_kmer_occupancy.tsv")
    }
    source = {
        tuple(r[c] for c in cols)
        for r in rows(REPO / "results/kmer_occupancy/kmer_occupancy_summary.tsv")
        if r["database"] in ("human", "swissprot", "uniref50")
    }
    assert len(copy) == 72 and copy == source


def test_k_sizes_to_test_follow_from_the_counts():
    k = {
        (r["alphabet"], r["database"]): r
        for r in rows(TABLES / "suppfig1_kmer_occupancy.tsv")
    }
    sizes = rows(TABLES / "ksizes_to_test_24_alphabets.tsv")
    assert len(sizes) == 24
    for r in sizes:
        lo = int(k[r["alphabet"], "human"]["k_first_nullpeptide"])
        hi = int(k[r["alphabet"], "uniref50"]["k_half_occupancy"])
        got = [int(r[c]) for c in ("k_min", "k_max", "n_ksizes")]
        assert got == [lo, hi, hi - lo + 1], r["alphabet"]
    pairs = sum(int(r["n_ksizes"]) for r in sizes)
    phrase = f"{pairs} pairs of alphabet and k over the 24 alphabets"
    longer = (
        "In every alphabet both k values are the same or longer in Swiss-Prot than in human, "
        "and longer in UniRef50 than in Swiss-Prot."
    )
    assert not missing("suppfig1_24_alphabets_l_caption.md", [phrase, longer], FIG)
    for r in sizes:
        for c in ("k_first_nullpeptide", "k_half_occupancy"):
            human, swissprot, uniref50 = (
                int(k[r["alphabet"], db][c])
                for db in ("human", "swissprot", "uniref50")
            )
            assert human <= swissprot < uniref50, f"{r['alphabet']}: not as '{longer}'"


def test_printed_k_values_are_those_of_the_tables():
    """The numbers beside the circles, and the right column, in both drawings of the counts."""
    table = {
        (r["alphabet"], r["database"]): (
            r["k_first_nullpeptide"],
            r["k_half_occupancy"],
        )
        for r in rows(TABLES / "suppfig1_kmer_occupancy.tsv")
    }
    sizes = {r["alphabet"]: r for r in rows(TABLES / "ksizes_to_test_24_alphabets.tsv")}
    for name, script in (("acd", "24.py --sf1"), ("24_alphabets_l", "l.py")):
        svg = (FIG / f"suppfig1_{name}.svg").read_text(encoding="utf-8")
        texts = [
            (float(y), float(x), size, text)
            for size, x, y, text in re.findall(
                r'<text style="font-size: ([\d.]+)px[^"]*" x="([\d.]+)" y="([\d.]+)"[^>]*>([^<]*)</text>',
                svg,
            )
        ]
        names = {text: y for y, _, _, text in texts if text in sizes}
        again = f"suppfig1_{name}.svg: run plot_suppfig1_{script}"
        assert set(names) == set(sizes), again
        lines = {}
        for y, x, size, text in texts:
            if size == "5" and text.isdigit():
                lines.setdefault(y, []).append((x, text))
        lines = [tuple(t for _, t in sorted(v)) for _, v in sorted(lines.items())]
        by_row = sorted(names, key=names.get)
        dbs = ("human", "swissprot", "uniref50")
        want = [table[a, db] for a in by_row for db in dbs]
        assert lines == want, again
        right = {
            a: max((x, t) for y, x, _, t in texts if abs(y - names[a]) < 1)[1]
            for a in by_row
        }
        assert right == {
            a: r["n_ksizes"] if name == "acd" else f"{r['k_min']}–{r['k_max']}"
            for a, r in sizes.items()
        }, again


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
    # The release of the k-mer counts, in the legends of the panels that follow it.
    all_three = (
        f"(UP000005640, release {release['human']}), Swiss-Prot ({release['swissprot']}) "
        f"and UniRef50 ({release['uniref50']})"
    )
    residue_counts = REPO / "results/kmer_occupancy/residue_counts_swissprot.tsv"
    n_residues = sum(int(r["count"]) for r in rows(residue_counts))
    later = f"in the later release {release['swissprot']}, which has {n_residues:,}."
    # The older panel c is kept as drawn. Its k values are those of release 2026_04 (it was
    # drawn when Human and Swiss-Prot were 2026_03, with the same k values).
    panel_c = [
        "Swiss-Prot (release 2026_04) and UniRef50 (2026_04)",
        "(UP000005640, release 2026_04; counted the same way",
        "in the later release 2026_04, which has 209,193,658.",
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
    assert len(ks) == 22
    # The whole sentence, so that an entry which no longer belongs there is noticed too.
    hp_out = [a for a in outside if a.startswith("hp_") and a.endswith("2")]
    assert hp_out and all(outside[a] < sizes[a][0] for a in hp_out), "reword it"
    hp_k, hp_low = [outside[a] for a in hp_out], [sizes[a][0] for a in hp_out]
    count = dict(enumerate("zero one two three four five six seven eight nine".split()))

    def span(ks):
        return " to ".join(str(k) for k in sorted({min(ks), max(ks)}))

    settings_outside = (
        f"{str(count.get(len(outside), len(outside))).capitalize()} of the {len(ks)} settings "
        "use a k outside the *k*-mer sizes to test in panel d for their alphabet: "
        + "".join(
            f"{a} at k = {outside[a]} ({sizes[a][0]} to {sizes[a][1]}), "
            for a in sorted(set(outside) - set(hp_out))
        )
        + f"and {count.get(len(hp_out), len(hp_out))} two-letter HP "
        f"alphabet{'s' if len(hp_out) > 1 else ''} at k = {span(hp_k)} "
        f"(ranges start at {span(hp_low)})."
    )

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
            settings_outside,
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
        ],
    )
    # the lines that protein20's 1.5 pt line covers in part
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


def test_suppfig1_says_nullpeptide():
    drawings = [F1 / "SuppFig1.svg", *sorted(FIG.glob("suppfig1_*.svg"))]
    texts = {
        p.name: p.read_text(encoding="utf-8")
        for p in [*drawings, F1 / "SuppFig1_caption.md"]
    }
    assert all(
        "nullpeptide" in texts[p] for p in ("SuppFig1.svg", "SuppFig1_caption.md")
    )
    assert not [name for name, text in texts.items() if "nullomer" in text]


def test_older_legend_is_what_its_script_writes():
    import assemble_suppfig1

    assert (FIG / "SuppFig1_caption.md").read_text(
        encoding="utf-8"
    ) == assemble_suppfig1.legend(), "run assemble_suppfig1.py"


def test_older_figure_is_joined_from_its_present_pages():
    import assemble_suppfig1

    page = (FIG / "SuppFig1-page1.svg").read_text(encoding="utf-8")
    assert page == assemble_suppfig1.page1_svg(), "run assemble_suppfig1.py"
    listed = (FIG / "SuppFig1.sha256").read_text()
    assert listed == assemble_suppfig1.checksums(), "run assemble_suppfig1.py"


def test_older_panels_a_to_e_match_their_checksum_list():
    """Notices when one of the three files changed alone; it cannot see what is drawn in them."""
    listed = [
        line.split("  ")
        for line in (FIG / "suppfig1_24_alphabets.sha256").read_text().splitlines()
    ]
    assert [f for _, f in listed] == [
        f"suppfig1_24_alphabets.{e}" for e in ("svg", "pdf", "png")
    ]
    for digest, name in listed:
        assert (
            hashlib.sha256((FIG / name).read_bytes()).hexdigest() == digest
        ), f"{name} changed: export it again as assemble_suppfig1.py says"


def test_older_figure_stops_before_it_replaces_a_file(tmp_path, monkeypatch):
    """A listed file is missing: only the legend is written."""
    import pytest
    import assemble_suppfig1

    names = [p.name for p in assemble_suppfig1.joined_files()]
    monkeypatch.setattr(assemble_suppfig1, "FIG", tmp_path)
    monkeypatch.setattr(assemble_suppfig1, "OUT", tmp_path / "SuppFig1")
    monkeypatch.setattr(assemble_suppfig1, "legend", lambda: "legend")
    for name in names:
        if name != "suppfig1_24_alphabets_m.png":
            (tmp_path / name).write_bytes(b"old")
    with pytest.raises(SystemExit, match="missing .*suppfig1_24_alphabets_m.png"):
        assemble_suppfig1.main()
    assert {p.read_bytes() for p in tmp_path.iterdir()} == {b"old", b"legend"}


def test_older_figure_has_a_file_id_made_from_its_content(tmp_path):
    import assemble_suppfig1

    committed = (FIG / "SuppFig1.pdf").read_bytes()
    copy = tmp_path / "SuppFig1.pdf"
    copy.write_bytes(committed)
    assemble_suppfig1.fix_pdf_id(copy)
    assert (
        copy.read_bytes() == committed
    ), "assemble_suppfig1.py did not call fix_pdf_id()"
