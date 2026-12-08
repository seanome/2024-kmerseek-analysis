"""SCOPe40: could a plain sequence pattern have found the P-loop pairs that only kmerseek finds?

A pattern is treated as a search tool. A query domain that matches the pattern "hits" every
other domain that matches it (ordered pairs, no self pair). A pattern gives no score, so all
of a query's hits tie.

Patterns for the P-loop (Walker A) motif, loosest to strictest:
  GK[ST]            the last three residues of the motif
  G.{4}GK[ST]       the motif with a glycine at its first position
  [AG].{4}GK[ST]    PROSITE PS00017, ATP_GTP_A, "ATP/GTP-binding site motif A (P-loop)",
                    written there as [AG]-x(4)-G-K-[ST]. Read from
                    https://prosite.expasy.org/PS00017 on 2026-12-08. Its documentation page,
                    https://prosite.expasy.org/PDOC00017, marks it "PATTERN with a high
                    probability of occurrence!".

Pattern for the dinucleotide-binding (Rossmann fold) glycine-rich loop:
  G.G..G            the centre of the consensus xhxhGxGxxGxxxhxxh(x)8hxhE(D) in Dym and
                    Eisenberg 2001, Protein Science 10:1712, "Sequence-structure analysis of
                    FAD-containing proteins", https://pmc.ncbi.nlm.nih.gov/articles/PMC2253189/
                    (read 2026-12-08). The paper writes it GxGxxG.
  G.G..[GA]         the same with alanine allowed at the last glycine; the paper's Table 1
                    lists a GxGxxA form (hhhxGxGxxAxE) for one glutathione reductase family
                    member.

A pair is true when query and target share a SCOPe fold (labelled by the closest level they
share: family, superfamily or fold) and false when they are in different folds. Two readings
of a pattern's pairs are reported:
  every pair the pattern reports;
  pairs credited under the benchmark's rule, which counts a query's true hits only above its
  first different-fold hit. Hits tie, and ties go against the tool, as for the other tools.
  So a query is credited only if none of its hits is in a different fold.
The table also gives the count expected if each query's tied hits were put in random order:
true hits / (different-fold hits + 1), summed over queries.

Sequences are the SCOPe 2.08 40% set, lower-cased as in scripts/scope40_ploop_shared_kmers.py.
The file writes an upper-case X between the parts of a domain made of several chain
segments and a lower-case x for an unknown residue; "." matches both, as in that script. The
run prints how many matches include one.

Usage
  scope40_ploop_regex_test.py --scratch /private/tmp/claude-501/s/406856965584/scratchpad
  scope40_ploop_regex_test.py --figure-only      redraw from the tables

Outputs
  tables/scope40_ploop_regex_patterns.tsv        one row per pattern
  tables/scope40_ploop_regex_matched_groups.tsv  matched domains by fold and by superfamily
  tables/scope40_ploop_regex_true_pairs.tsv      true pairs: who finds them
  figures/scope40_ploop_regex_test.{svg,png}
"""
import argparse
import glob
import random
import re
import sys
from pathlib import Path

import polars as pl

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "notebooks"))

TABLES = REPO / "tables"
FIGURE = REPO / "figures" / "scope40_ploop_regex_test"
NAMES = TABLES / "scope40_superfamily_names.tsv"
LEVELS = ["family", "superfamily", "fold"]
PLOOP, NAD, FAD = "c.37.1", "c.2.1", "c.3.1"
PROSITE = "[AG].{4}GK[ST]"
ROSSMANN = "G.G..G"
# pattern as written in the tables and the figure, what it is for, where it comes from
PATTERNS = [
    ("GK[ST]", "P-loop", "last three residues of PROSITE PS00017"),
    ("G.{4}GK[ST]", "P-loop", "PROSITE PS00017 with glycine only at its first position"),
    (PROSITE, "P-loop", "PROSITE PS00017, https://prosite.expasy.org/PS00017"),
    (ROSSMANN, "dinucleotide-binding", "Dym and Eisenberg 2001, https://pmc.ncbi.nlm.nih.gov/articles/PMC2253189/"),
    ("G.G..[GA]", "dinucleotide-binding", "the same, with the GxGxxA form of its Table 1"),
]
N_TOP = 8
NUMBER_PT = 6


def read_fasta(path):
    seqs, name = {}, None
    for line in open(path):
        if line.startswith(">"):
            name = line[1:].split()[0]
            seqs[name] = []
        else:
            seqs[name].append(line.strip())
    return {k: "".join(v) for k, v in seqs.items()}


def true_pairs(path):
    return (pl.read_parquet(path).filter(pl.col("label").is_in(LEVELS))
            .select("query", "target").unique())


def label_expr():
    return (pl.when(pl.col("q_family") == pl.col("t_family")).then(pl.lit("family"))
            .when(pl.col("q_superfamily") == pl.col("t_superfamily")).then(pl.lit("superfamily"))
            .when(pl.col("q_fold") == pl.col("t_fold")).then(pl.lit("fold"))
            .otherwise(pl.lit("different fold")).alias("label"))


def all_pairs(dom):
    """Every ordered pair of the given domains, without self pairs, with its label."""
    q = dom.rename({c: "q_" + c for c in dom.columns}).rename({"q_domain": "query"})
    t = dom.rename({c: "t_" + c for c in dom.columns}).rename({"t_domain": "target"})
    return q.join(t, how="cross").filter(pl.col("query") != pl.col("target")).with_columns(label_expr())


def compute(scratch):
    S = Path(scratch)
    raw = read_fasta(S / "hits1206" / "astral-scopedom-seqres-gd-sel-gs-bib-40-2.08.fa")
    seqs = {k: v.lower() for k, v in raw.items()}
    dom = (pl.read_csv(S / "scope_domains.tsv", separator="\t")
           .rename({"domain_id": "domain", "scop_id": "family"})
           .with_columns(pl.col("family").str.split(".").list.slice(0, 3).list.join(".").alias("superfamily"),
                         pl.col("family").str.split(".").list.slice(0, 2).list.join(".").alias("fold")))
    assert dom.height == 15177 and set(dom["domain"]) == set(seqs), dom.height
    odd = sum(1 for s in seqs.values() if re.search(r"[^acdefghiklmnpqrstvwy]", s))
    brk = sum(1 for s in raw.values() if "X" in s)
    print(f"domains {dom.height}; sequences with a letter outside the 20 amino acids: {odd} "
          f"({brk} of them have the upper-case X that joins chain segments)")
    upper = sum(1 for s in raw.values() if re.search(r"[A-WYZ]", s))
    print(f"sequences with an upper-case residue letter before lower-casing: {upper}; "
          "the patterns are run lower-cased on lower-cased sequences")

    names = dict(pl.read_csv(NAMES, separator="\t", quote_char=None).select("superfamily", "name").iter_rows())

    tools = [S / "hits1206" / f"fixed.{t}.hits_to_first_fp.parquet"
             for t in ("foldseek", "foldseek_tm", "3di_sensitive", "3di_exact")]
    tools += [S / "fp" / "scored" / f"{t}.real.hits_to_first_fp.parquet"
              for t in ("tea_sensitive.default", "tea_exact.default", "mmseqs2_seqseq.s7.5")]
    assert len(tools) == 7
    by_tools = pl.concat([true_pairs(f) for f in tools]).unique().with_columns(pl.lit(True).alias("tools"))
    ks = sorted(glob.glob(str(S / "fp" / "kmerseek" / "kmerseek.*.hits_to_first_fp.parquet")))
    assert len(ks) == 16, len(ks)
    by_kmerseek = pl.concat([true_pairs(f) for f in ks]).unique().with_columns(pl.lit(True).alias("kmerseek"))

    # the benchmark's own labels agree with the labels worked out here from the SCOPe codes
    fs = pl.read_parquet(tools[0]).select("query", "target", "label").unique(["query", "target"])
    d2 = dom.select("domain", "family", "superfamily", "fold")
    chk = (fs.join(d2.rename({c: "q_" + c for c in d2.columns}), left_on="query", right_on="q_domain")
           .join(d2.rename({c: "t_" + c for c in d2.columns}), left_on="target", right_on="t_domain")
           .rename({"label": "theirs"}).with_columns(label_expr())
           .with_columns(pl.col("theirs").replace("fp", "different fold")))
    n_diff = chk.filter(pl.col("theirs") != pl.col("label")).height
    print(f"check: labels from SCOPe codes vs the labels in Foldseek's hit table: {n_diff} of {chk.height} differ")
    assert n_diff == 0

    detail = pl.read_csv(TABLES / "scope40_kmerseek_only_pairs_detail.tsv", separator="\t", infer_schema_length=None)
    assert detail.height == 2207
    summary = pl.read_csv(TABLES / "scope40_ploop_pairs_summary.tsv", separator="\t")
    expect_prosite = summary.filter(pl.col("q_walker_a_start").is_not_null()
                                    & pl.col("t_walker_a_start").is_not_null()).height
    on_motif = int(summary["shared_kmer_on_walker_a_in_both"].sum())
    print(f"summary table: {summary.height} pairs, PROSITE pattern in both {expect_prosite} "
          f"= {on_motif} with a shared k-mer on the motif + {expect_prosite - on_motif} without")

    n_sf = dict(dom.group_by("superfamily").len().iter_rows())
    n_fold = dict(dom.group_by("fold").len().iter_rows())
    print(f"{PLOOP} domains {n_sf[PLOOP]}; fold c.37 domains {n_fold['c.37']} "
          f"in {dom.filter(pl.col('fold') == 'c.37')['superfamily'].n_unique()} superfamily")
    rng = random.Random(0)
    shuffled = {}
    for k in sorted(seqs):
        letters = list(seqs[k])
        rng.shuffle(letters)
        shuffled[k] = "".join(letters)

    prow, grow, trow = [], [], []
    for pattern, motif, source in PATTERNS:
        rx = re.compile(pattern.lower())
        target_sf = [PLOOP] if motif == "P-loop" else [NAD, FAD]
        hit = {k: rx.search(s) for k, s in seqs.items()}
        matched = {k for k, m in hit.items() if m}
        over_break = sum(1 for k in matched if re.search(r"[Xx]", raw[k][hit[k].start():hit[k].end()]))
        n_shuffled = sum(1 for s in shuffled.values() if rx.search(s))
        md = dom.filter(pl.col("domain").is_in(list(matched)))
        row = dict(pattern=pattern, motif=motif, source=source, domains_total=dom.height,
                   domains_matching=md.height, domains_matching_after_shuffling_residues=n_shuffled,
                   first_matches_with_an_x=over_break)
        for sf in (PLOOP, NAD, FAD):
            row[f"{sf}_domains"] = n_sf[sf]
            row[f"{sf}_domains_matching"] = md.filter(pl.col("superfamily") == sf).height
        inside = md.filter(pl.col("superfamily").is_in(target_sf)).height
        row["matching_inside_target_superfamilies"] = inside
        row["matching_outside_target_superfamilies"] = md.height - inside
        row["folds_with_a_match"] = md["fold"].n_unique()
        row["superfamilies_with_a_match"] = md["superfamily"].n_unique()
        for level, totals in (("fold", n_fold), ("superfamily", n_sf)):
            g = md.group_by(level).len().sort(["len", level], descending=[True, False])
            for rank, (code, n) in enumerate(g.iter_rows(), 1):
                grow.append(dict(pattern=pattern, level=level, rank=rank, code=code,
                                 name=names.get(code, "") if level == "superfamily" else "",
                                 domains_matching=n, domains_in_group=totals[code],
                                 holds_the_target_superfamily=code in target_sf + [x.rsplit(".", 1)[0] for x in target_sf]))

        # the pairs the pattern reports
        pairs = all_pairs(md.select("domain", "family", "superfamily", "fold"))
        assert pairs.height == md.height * (md.height - 1)
        by_label = dict(pairs.group_by("label").len().iter_rows())
        n_true = sum(by_label.get(lv, 0) for lv in LEVELS)
        n_false = by_label.get("different fold", 0)
        assert n_true + n_false == pairs.height, "labels do not sum to the total"
        row.update(pairs_reported=pairs.height, pairs_same_family=by_label.get("family", 0),
                   pairs_same_superfamily=by_label.get("superfamily", 0), pairs_same_fold=by_label.get("fold", 0),
                   pairs_true=n_true, pairs_different_fold=n_false,
                   precision=round(n_true / pairs.height, 4))
        perq = pairs.group_by("query").agg((pl.col("label") != "different fold").sum().alias("t"),
                                           (pl.col("label") == "different fold").sum().alias("f"))
        clean = perq.filter(pl.col("f") == 0)
        row.update(queries=md.height, queries_with_no_different_fold_hit=clean.height,
                   true_pairs_credited_by_benchmark_rule=int(clean["t"].sum()),
                   true_pairs_expected_if_ties_ordered_at_random=round(
                       float((perq["t"] / (perq["f"] + 1)).sum()), 1))

        # the pairs only kmerseek finds
        both = pl.col("query").is_in(list(matched)) & pl.col("target").is_in(list(matched))
        row["kmerseek_only_pairs"] = detail.height
        row["kmerseek_only_pairs_reported"] = detail.filter(both).height
        for sf in (PLOOP, NAD, FAD):
            d = detail.filter(pl.col("superfamily") == sf)
            row[f"kmerseek_only_{sf}_pairs"] = d.height
            row[f"kmerseek_only_{sf}_pairs_reported"] = d.filter(both).height
        prow.append(row)
        if pattern == PROSITE:
            assert row[f"kmerseek_only_{PLOOP}_pairs_reported"] == expect_prosite, row
            print(f"check: PROSITE pattern in both proteins of {expect_prosite} of the 844 pairs, "
                  "the same count as the summary table")
            for r in summary.filter(pl.col("q_walker_a_start").is_not_null()
                                    & pl.col("t_walker_a_start").is_not_null()).sample(3, seed=1).iter_rows(named=True):
                mq, mt = hit[r["query"]], hit[r["target"]]
                assert (mq.start(), mt.start()) == (r["q_walker_a_start"], r["t_walker_a_start"])
                print(f"  hand check {r['query']} ({r['q_sccs']}) {mq.group().upper()} at {mq.start()}  |  "
                      f"{r['target']} ({r['t_sccs']}) {mt.group().upper()} at {mt.start()}  label {r['label']}")
                print(f"    query  ...{seqs[r['query']][max(0, mq.start() - 6):mq.end() + 6].upper()}...")
                print(f"    target ...{seqs[r['target']][max(0, mt.start() - 6):mt.end() + 6].upper()}...")

        # true pairs: who finds them. Scope "all" = every true pair the pattern reports;
        # the superfamily scopes = every true pair with its query in that superfamily.
        tp = (pairs.filter(pl.col("label") != "different fold").select("query", "target", "q_superfamily")
              .join(by_tools, on=["query", "target"], how="left").join(by_kmerseek, on=["query", "target"], how="left")
              .with_columns(pl.col("tools").fill_null(False), pl.col("kmerseek").fill_null(False)))
        clean_q = set(clean["query"])
        for scope in ["all superfamilies"] + target_sf:
            x = tp if scope == "all superfamilies" else tp.filter(pl.col("q_superfamily") == scope)
            if scope == "all superfamilies":
                universe = None
            else:
                u = all_pairs(dom.filter(pl.col("fold") == scope.rsplit(".", 1)[0]).select(
                    "domain", "family", "superfamily", "fold")).filter(pl.col("q_superfamily") == scope)
                assert (u["label"] != "different fold").all()
                u = (u.select("query", "target").join(by_tools, on=["query", "target"], how="left")
                     .join(by_kmerseek, on=["query", "target"], how="left"))
                universe = dict(n=u.height, tools=int(u["tools"].fill_null(False).sum()),
                                kmerseek=int(u["kmerseek"].fill_null(False).sum()),
                                either=u.filter(pl.col("tools").is_not_null() | pl.col("kmerseek").is_not_null()).height)
            trow.append(dict(
                pattern=pattern, query_superfamily=scope,
                true_pairs_pattern_reports=x.height,
                of_those_found_by_the_7_tools=int(x["tools"].sum()),
                of_those_found_only_by_kmerseek=x.filter(~pl.col("tools") & pl.col("kmerseek")).height,
                of_those_found_by_no_search=x.filter(~pl.col("tools") & ~pl.col("kmerseek")).height,
                true_pairs_pattern_credited_by_benchmark_rule=x.filter(pl.col("query").is_in(list(clean_q))).height,
                true_pairs_that_exist=universe["n"] if universe else None,
                found_by_the_7_tools=universe["tools"] if universe else None,
                found_by_kmerseek=universe["kmerseek"] if universe else None,
                found_by_the_7_tools_or_kmerseek=universe["either"] if universe else None))

    p, g, t = pl.DataFrame(prow), pl.DataFrame(grow), pl.DataFrame(trow, infer_schema_length=None)
    missing = sorted(set(g.filter((pl.col("level") == "superfamily") & (pl.col("rank") <= N_TOP)
                                  & (pl.col("name") == ""))["code"]))
    if missing:
        print("no name in", NAMES.name, "for:", " ".join(missing))
    p.write_csv(TABLES / "scope40_ploop_regex_patterns.tsv", separator="\t")
    g.filter(pl.col("rank") <= 25).write_csv(TABLES / "scope40_ploop_regex_matched_groups.tsv", separator="\t")
    t.write_csv(TABLES / "scope40_ploop_regex_true_pairs.tsv", separator="\t")
    with pl.Config(tbl_rows=60, tbl_cols=40, fmt_str_lengths=60, tbl_width_chars=250):
        for c0 in range(0, p.width, 7):
            print(p.select(["pattern"] + [c for c in p.columns[c0:c0 + 7] if c != "pattern"]))
        print(g.filter(pl.col("rank") <= N_TOP))
        print(t)


def draw():
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    import pubfig as pf

    p = pl.read_csv(TABLES / "scope40_ploop_regex_patterns.tsv", separator="\t")
    t = pl.read_csv(TABLES / "scope40_ploop_regex_true_pairs.tsv", separator="\t", infer_schema_length=None)
    names = dict(pl.read_csv(NAMES, separator="\t", quote_char=None).select("superfamily", "name").iter_rows())
    pl_rows = p.filter(pl.col("motif") == "P-loop").to_dicts()
    ross = p.filter(pl.col("pattern") == ROSSMANN).to_dicts()[0]
    tr = t.filter((pl.col("pattern") == PROSITE) & (pl.col("query_superfamily") == PLOOP)).to_dicts()[0]

    pf.use_style()
    mono = "Courier New"
    c_in, c_out = pf.OKABE_ITO["blue"], pf.GREY
    c_true, c_false = pf.OKABE_ITO["bluish_green"], pf.OKABE_ITO["vermillion"]
    c_rep = pf.OKABE_ITO["orange"]
    miss_kw = dict(facecolor="white", edgecolor="#555555", linewidth=0.5)
    fig = plt.figure(figsize=(pf.TWO_COLUMN_MM * pf.MM, 112 * pf.MM), layout="constrained")
    # Each row is its own sub-figure, so the two rows can hold different numbers of panels.
    top, bottom = fig.subfigures(2, 1, height_ratios=[1, 1.05])
    ax_a, ax_b, ax_c = top.subplots(1, 3)
    ax_d, ax_e = bottom.subplots(1, 2)
    y = list(range(len(pl_rows) - 1, -1, -1))
    labels = [r["pattern"] + ("\nPROSITE PS00017" if r["pattern"] == PROSITE else "") for r in pl_rows]

    def stack(ax, yy, parts, total_text=None, height=0.55, scale=1.0, min_share=0.09):
        """Stacked horizontal bar with each part's count written on it (beside it if thin)."""
        left, whole = 0, sum(n for n, _ in parts)
        for n, kw in parts:
            w = n * scale
            ax.barh(yy, w, left=left, height=height, **kw)
            dark = kw.get("facecolor") in (c_in, c_false)
            if n and w >= min_share * whole * scale:
                ax.text(left + w / 2, yy, f"{n:,}", ha="center", va="center", fontsize=NUMBER_PT,
                        color="white" if dark else "black")
            elif n:
                ax.annotate(f"{n:,}", (left + w / 2, yy + height / 2), xytext=(0, 5), textcoords="offset points",
                            ha="center", va="bottom", fontsize=NUMBER_PT,
                            arrowprops=dict(arrowstyle="-", color="black", linewidth=0.4, shrinkA=0, shrinkB=0))
            left += w
        if total_text:
            ax.annotate(total_text, (left, yy), xytext=(3, 0), textcoords="offset points", va="center",
                        ha="left", fontsize=NUMBER_PT)

    def pattern_ticks(ax, yy, labs):
        ax.set_yticks(yy, labs)
        for tick in ax.get_yticklabels():
            tick.set_fontfamily(mono)
            tick.set_multialignment("right")
        ax.set_ylim(min(yy) - 0.6, max(yy) + 0.75)

    # a. domains that match
    for r, yy in zip(pl_rows, y):
        stack(ax_a, yy, [(r[f"{PLOOP}_domains_matching"], dict(facecolor=c_in, linewidth=0)),
                         (r["matching_outside_target_superfamilies"], dict(facecolor=c_out, linewidth=0))],
              total_text=f"{r['domains_matching']:,}")
    pattern_ticks(ax_a, y, labels)
    ax_a.set_xlim(0, max(r["domains_matching"] for r in pl_rows) * 1.22)
    ax_a.set_xlabel(f"Domains that match, of {pl_rows[0]['domains_total']:,} (n)")
    ax_a.set_ylabel("Pattern")

    # b. the pairs each pattern reports, as shares of that pattern's pairs
    for r, yy in zip(pl_rows, y):
        stack(ax_b, yy, [(r["pairs_true"], dict(facecolor=c_true, linewidth=0)),
                         (r["pairs_different_fold"], dict(facecolor=c_false, linewidth=0))],
              scale=100 / r["pairs_reported"], min_share=0.2)
    ax_b.set_yticks(y, [""] * len(y))
    ax_b.set_ylim(*ax_a.get_ylim())
    ax_b.set_xlim(0, 100)
    ax_b.set_xlabel("Pairs the pattern reports (%)")

    # c. the 844 pairs only kmerseek finds
    n844 = pl_rows[0][f"kmerseek_only_{PLOOP}_pairs"]
    for r, yy in zip(pl_rows, y):
        k = r[f"kmerseek_only_{PLOOP}_pairs_reported"]
        stack(ax_c, yy, [(k, dict(facecolor=c_rep, linewidth=0)), (n844 - k, miss_kw)])
    ax_c.set_yticks(y, [""] * len(y))
    ax_c.set_ylim(*ax_a.get_ylim())
    ax_c.set_xlim(0, n844 * 1.02)
    ax_c.set_xlabel(f"True P-loop pairs only kmerseek finds,\nof {n844:,} (n)")

    # d. all true pairs with a P-loop query
    total = tr["true_pairs_that_exist"]
    rows_d = [("7 other tools together", tr["found_by_the_7_tools"]),
              ("kmerseek, 16 searches together", tr["found_by_kmerseek"]),
              ("PROSITE pattern,\nevery pair it reports", tr["true_pairs_pattern_reports"]),
              ("PROSITE pattern, pairs credited\nunder the benchmark's rule",
               tr["true_pairs_pattern_credited_by_benchmark_rule"])]
    yd = list(range(len(rows_d) - 1, -1, -1))
    ax_d.scatter([100 * n / total for _, n in rows_d], yd, s=16, c="black", linewidths=0, zorder=3, clip_on=False)
    for (_, n), yy in zip(rows_d, yd):
        ax_d.annotate(f"{100 * n / total:.1f}%  ({n:,})", (100 * n / total, yy), xytext=(5, 0),
                      textcoords="offset points", va="center", ha="left", fontsize=NUMBER_PT)
    ax_d.set_yticks(yd, [lab for lab, _ in rows_d])
    ax_d.set_ylim(-0.6, len(rows_d) - 0.4)
    ax_d.set_xlim(0, 100)
    ax_d.yaxis.grid(True, color="#e3e3e3", linewidth=0.3, zorder=0)
    ax_d.set_axisbelow(True)
    ax_d.set_xlabel(f"True pairs with a P-loop query that the search finds, of {total:,} (%)")
    ax_d.set_ylabel("Search")

    # e. the dinucleotide-binding pattern on the two other nucleotide-binding superfamilies
    rows_e = [(NAD, 1), (FAD, 0)]
    for sf, yy in rows_e:
        n, k = ross[f"kmerseek_only_{sf}_pairs"], ross[f"kmerseek_only_{sf}_pairs_reported"]
        stack(ax_e, yy, [(k, dict(facecolor=c_rep, linewidth=0)), (n - k, miss_kw)], total_text=f"{n:,} pairs",
              height=0.45, min_share=0.15)
    ax_e.set_yticks([yy for _, yy in rows_e], [f"{names[sf]}\n({ross[f'{sf}_domains_matching']} of "
                                               f"{ross[f'{sf}_domains']} domains match)" for sf, _ in rows_e])
    ax_e.set_ylim(-0.6, 2.35)
    ax_e.set_xlim(0, ross[f"kmerseek_only_{NAD}_pairs"] * 1.25)
    ax_e.set_xlabel("True pairs only kmerseek finds (n)")
    ax_e.set_ylabel("SCOP superfamily of the query")
    ax_e.text(0.99, 0.97, f"pattern {ROSSMANN}", transform=ax_e.transAxes, ha="right", va="top", fontfamily=mono)
    ax_e.text(0.99, 0.88, f"matches {ross['domains_matching']:,} of {ross['domains_total']:,} domains;\n"
              f"{100 * ross['precision']:.1f}% of the {ross['pairs_reported'] / 1e6:.1f} million pairs it reports are true",
              transform=ax_e.transAxes, ha="right", va="top", fontsize=NUMBER_PT)

    fig.canvas.draw()
    for ax, letter in ((ax_a, "a"), (ax_b, "b"), (ax_c, "c"), (ax_d, "d"), (ax_e, "e")):
        ticks = [tk.get_window_extent().x0 for tk in ax.get_yticklabels() if tk.get_text()]
        dx = (min(ticks) - ax.get_window_extent().x0) * 72 / fig.dpi - 10 if ticks else -8
        pf.panel_label(ax, letter, dx_pt=dx)

    handles = [
        Patch(facecolor=c_in, label=f"Domain in the P-loop superfamily ({pl_rows[0][f'{PLOOP}_domains']} domains)"),
        Patch(facecolor=c_out, label="Domain in another superfamily"),
        Patch(facecolor=c_true, label="Reported pair is true (same fold)"),
        Patch(facecolor=c_false, label="Reported pair is false (different folds)"),
        Patch(facecolor=c_rep, label="Pattern is in both proteins of the pair"),
        Patch(label="Pattern is missing from one or both", **miss_kw),
        Line2D([], [], marker="o", color="black", linestyle="", markersize=4, label="Share of true pairs found"),
    ]
    fig.legend(handles=handles, loc="outside upper center", ncol=4)
    pf.save(fig, FIGURE)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scratch", type=Path, default=Path("/private/tmp/claude-501/s/406856965584/scratchpad"))
    ap.add_argument("--figure-only", action="store_true")
    a = ap.parse_args()
    if not a.figure_only:
        compute(a.scratch)
    draw()


if __name__ == "__main__":
    main()
