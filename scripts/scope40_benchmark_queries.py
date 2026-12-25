"""Which SCOPe40 domains are queries in the Foldseek SCOPe40 benchmark, and why.

A domain can be a query if it passes three separate tests (bench.noselfhit.awk in
github.com/steineggerlab/foldseek-analysis, and queries() in
nextflow-runs/scope40-hitlists/bin/score_hitlist.py):
  family       its family has another domain
  superfamily  its superfamily has a domain in a different family
  fold         its fold has a domain in a different superfamily

Reads  data/SCOPe/scope_domains_2.08_astral40.tsv
       data/tea_scope40_rocx_files/{foldseek,mmseqs,3Di_exact,3Di_sensitive,tea_all,eba}.rocx
       (and the query names in every other .rocx file in that folder)
       data/foldseek-analysis/scop_lookup.fix.tsv  (SCOPe 2.01, the Foldseek paper's set)
Writes tables/scope40_benchmark_queries_{counts,by_class,missing_from_rocx}.tsv
       figures/scope40_benchmark_queries_scope208.{svg,png}

    conda run -n 2025-kmerseek-analysis python scripts/scope40_benchmark_queries.py
"""
import os
import sys
import warnings
from pathlib import Path

import pandas as pd
from matplotlib import font_manager
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch, Rectangle

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "notebooks"))
import pubfig as pf  # noqa: E402

DOMAINS = ROOT / "data/SCOPe/scope_domains_2.08_astral40.tsv"
DOMAINS_201 = ROOT / "data/foldseek-analysis/scop_lookup.fix.tsv"
ROCX_DIR = ROOT / "data/tea_scope40_rocx_files"
LEVELS = ["family", "superfamily", "fold"]
SCORE_FILES = ["foldseek", "mmseqs", "3Di_exact", "3Di_sensitive", "tea_all", "eba"]
QUERY, NON_QUERY = "d1naza_", "d1ja9a_"  # sperm whale myoglobin; a Rossmann-fold reductase
CLASS_NAMES = {"a": "all alpha", "b": "all beta", "c": "alpha/beta", "d": "alpha+beta",
               "e": "multi-domain", "f": "membrane, cell surface", "g": "small proteins"}
COLOUR = {"family": pf.OKABE_ITO["blue"], "superfamily": pf.OKABE_ITO["bluish_green"],
          "fold": pf.OKABE_ITO["orange"], "false": "#fbe6dc"}
BLACK, LIGHT = "#000000", "#c4c4c4"
MARK = {"family": "o", "superfamily": "s", "fold": "^"}  # shape as well as colour, for greyscale
STAR = 8  # size of the star that marks the example query


def add_tests(d):
    """How many other domains each domain can find at each level, and whether it passes each test."""
    d = d[["domain_id", "scop_id"]].copy()
    parts = d.scop_id.str.split(".")  # a.1.1.2 = class a, fold a.1, superfamily a.1.1, family a.1.1.2
    for i, lv in enumerate(["class", "fold", "superfamily", "family"], start=1):
        d[f"scop_{lv}"] = parts.str[:i].str.join(".")
    size = {lv: d.groupby(f"scop_{lv}")["domain_id"].transform("size") for lv in LEVELS}
    d["n_family"] = size["family"] - 1
    d["n_superfamily"] = size["superfamily"] - size["family"]
    d["n_fold"] = size["fold"] - size["superfamily"]
    for lv in LEVELS:
        d[f"has_{lv}"] = d[f"n_{lv}"] > 0
    d["is_query"] = d[[f"has_{lv}" for lv in LEVELS]].all(axis=1)
    return d


def missing_from_rocx(d, rocx_names):
    """Domains that pass the three tests but have no row in foldseek.rocx, with the reason."""
    miss = d[d.is_query & ~d.domain_id.isin(rocx_names)].copy()
    single_chain = add_tests(d[~d.domain_id.str.startswith("g")]).set_index("domain_id")
    families_with_rows = set(d.scop_family[d.domain_id.isin(rocx_names)])
    nothing_left = {"family": "its family has no other domain except multi-chain ones",
                    "superfamily": "its superfamily has no other family except of multi-chain domains",
                    "fold": "its fold has no other superfamily except of multi-chain domains"}

    def why(name, family):
        multi = name.startswith("g")
        lost = [] if multi else [nothing_left[lv] for lv in LEVELS if not single_chain.loc[name, f"has_{lv}"]]
        if lost:
            return "; ".join(lost)
        # If a relative has a row, this domain would have one too, had it been in the list.
        sure = "not" if family in families_with_rows else "probably not"
        return f"{'multi' if multi else 'single'}-chain domain; {sure} in the domain list foldseek.rocx was made from"

    miss["reason"] = [why(n, f) for n, f in zip(miss.domain_id, miss.scop_family)]
    return miss[["domain_id", "scop_id", "n_family", "n_superfamily", "n_fold", "reason"]].rename(columns={
        "n_family": "other_domains_in_family", "n_superfamily": "superfamily_domains_in_other_families",
        "n_fold": "fold_domains_in_other_superfamilies"})


def class_table(d):
    t = d.groupby("scop_class").agg(
        domains=("domain_id", "size"), folds=("scop_fold", "nunique"),
        fails_family=("has_family", lambda s: (~s).sum()), fails_superfamily=("has_superfamily", lambda s: (~s).sum()),
        fails_fold=("has_fold", lambda s: (~s).sum()), can_be_queries=("is_query", "sum")).reset_index()
    t.insert(1, "class_name", t.scop_class.map(CLASS_NAMES))
    return t


def count_table(d, rocx_names):
    n = len(d)
    fam, sf = d.has_family, d.has_superfamily
    rows = [("all domains", n)]
    rows += [(f"passes the {lv} test", int(d[f"has_{lv}"].sum())) for lv in LEVELS]
    rows += [(f"fails the {lv} test", int((~d[f"has_{lv}"]).sum())) for lv in LEVELS]
    rows += [("in order: passes family", int(fam.sum())),
             ("in order: passes family and superfamily", int((fam & sf).sum())),
             ("in order: passes all three (can be queries)", int(d.is_query.sum()))]
    for key, k in patterns(d):
        fails = [lv for lv, ok in zip(LEVELS, key) if not ok]
        rows.append((f"fails only: {', '.join(fails)}" if fails else "fails none", k))
    rows.append(("can be queries and in foldseek.rocx", int((d.is_query & d.domain_id.isin(rocx_names)).sum())))
    t = pd.DataFrame(rows, columns=["group", "domains"])
    t["percent_of_all"] = (100 * t.domains / n).round(1)
    return t


def group_sizes(d):
    """Domains in each domain's family, superfamily and fold, named as in the .rocx files."""
    cols = {"FAMCNT": "scop_family", "SFAMCNT": "scop_superfamily", "FOLDCNT": "scop_fold"}
    return pd.DataFrame({k: d.groupby(v).domain_id.transform("size") for k, v in cols.items()}).set_index(d.domain_id)


def read_scores():
    """The six score files, one row per query. tea_all.rocx is comma-separated, the others tab-separated."""
    return {f: pd.read_csv(ROCX_DIR / f"{f}.rocx", sep="[,\t]", engine="python") for f in SCORE_FILES}


def check_rule(d, scores):
    """Stop, before anything is written, unless the rule gives the query lists of all six score files."""
    if not d.domain_id.is_unique:
        raise ValueError(f"{DOMAINS.name} lists a domain twice")
    smaller = add_tests(d[~d.domain_id.str.startswith("g") & (d.domain_id != "d6a1ia1")])
    for f, r in scores.items():
        # tea_all and eba use the whole list, the other four a list without the multi-chain domains and d6a1ia1
        source = d if f in ("tea_all", "eba") else smaller
        expected = set(source.domain_id[source.is_query])
        if not r.NAME.is_unique:
            raise ValueError(f"{f}.rocx lists a query twice")
        if set(r.NAME) != expected:
            raise ValueError(f"the rule gives {len(expected):,} queries for {f}.rocx, which has {len(r):,}: "
                             f"{len(expected - set(r.NAME)):,} are missing and {len(set(r.NAME) - expected):,} are extra")


def misfits(r, sizes, extra):
    """How many scores at each level are not a whole number of matches over (matches to find + extra)."""
    to_find = {"FAM": sizes.FAMCNT - 1, "SFAM": sizes.SFAMCNT - sizes.FAMCNT, "FOLD": sizes.FOLDCNT - sizes.SFAMCNT}
    out = {}
    for col, n in to_find.items():
        whole = (r[col] * (n + extra)).round()
        # the files keep six significant digits; a blank score fails between()
        same = (whole / (n + extra)).map("{:.6g}".format) == r[col].map("{:.6g}".format)
        out[col] = int((~(same & whole.between(0, n))).sum())
    return out


def print_note_numbers(d, scores):
    """Print the numbers in docs/scope40_benchmark_queries.md that come from the score files and SCOPe 2.01."""
    eligible = set(d.domain_id[d.is_query])
    sizes = group_sizes(d)
    for f, r in scores.items():
        same = [g for g in SCORE_FILES if set(scores[g].NAME) == set(r.NAME)]
        print(f"{f}.rocx: {len(r):,} queries, {len(eligible - set(r.NAME))} of the domains that can be queries missing; "
              f"same queries as {', '.join(same)}")
        r = r.set_index("NAME")
        listed = sizes.loc[r.index]
        smaller = (r[sizes.columns] < listed).any(axis=1).sum()
        larger = (r[sizes.columns] > listed).any(axis=1).sum()
        print(f"  {smaller:,} queries with a group smaller than in the domain list, {larger:,} with a larger one")
        print(f"  family scores that are not matches found / matches to find: {misfits(r, r, extra=0)['FAM']:,}")
        for label, sz in [("the file's group sizes", r), ("the domain list's group sizes", listed)]:
            wrong = misfits(r, sz, extra=1)
            print(f"  scores that are not matches found / (matches to find + 1), with {label}: "
                  f"{wrong['SFAM']:,} superfamily, {wrong['FOLD']:,} fold")
        print(f"  highest score: superfamily {r.SFAM.max():.3f}, fold {r.FOLD.max():.3f}")
    lists = {}
    for path in sorted(ROCX_DIR.rglob("*.rocx")):
        names = frozenset(pd.read_csv(path, sep="[,\t]", engine="python", usecols=["NAME"]).NAME)
        lists.setdefault(names, []).append(str(path.relative_to(ROCX_DIR)))
    print(f"\n{sum(map(len, lists.values()))} score files use {len(lists)} query lists:")
    for names, files in sorted(lists.items(), key=lambda kv: -len(kv[0])):
        print(f"  {len(names):,}: {', '.join(files)}")

    r = scores["foldseek"].set_index("NAME")
    multi = d[d.domain_id.str.startswith("g")]
    print(f"\nmulti-chain domains: {len(multi)}; {multi.is_query.sum()} can be queries and have no row in foldseek.rocx; "
          f"{(~multi.is_query & multi.scop_fold.isin(d.scop_fold[d.domain_id.isin(r.index)])).sum()} "
          "others are in a fold that has a query")
    in_family = r[r.SCOP == "a.102.4.0"].FAMCNT.unique().tolist()
    print(f"a.102.4.0: {in_family} domains in foldseek.rocx, {(d.scop_id == 'a.102.4.0').sum()} in the domain list")
    rest = group_sizes(d[~d.domain_id.str.startswith("g") & (d.domain_id != "d6a1ia1")]).loc[r.index]
    print("groups that still differ without the multi-chain domains and d6a1ia1:")
    for col, depth in [("FAMCNT", 4), ("SFAMCNT", 3), ("FOLDCNT", 2)]:
        t = pd.DataFrame({"group": r.SCOP.str.split(".").str[:depth].str.join("."), "file": r[col], "list": rest[col]})
        for g in t[t.file != t.list].drop_duplicates().sort_values("group").itertuples():
            print(f"  {col} {g.group}: {g.file} in foldseek.rocx, {g.list} in the list")

    q = d[d.is_query]
    automated = q.scop_id.str.endswith(".0")
    named = d[~d.scop_id.str.endswith(".0")].groupby("scop_superfamily").scop_family.nunique()
    only_automated = ~automated & (q.scop_superfamily.map(named) == 1)
    print(f"\nqueries in a .0 family: {automated.sum():,}; others whose only other family is a .0 family: {only_automated.sum():,}")
    print(f"domains with another domain in the superfamily (notebook 066's rule): {(sizes.SFAMCNT > 1).sum():,}")
    old = add_tests(pd.read_csv(DOMAINS_201, sep="\t", names=["domain_id", "scop_id"]))
    print(f"SCOPe 2.01: {len(old):,} domains, {old.is_query.sum():,} can be queries")


def patterns(d):
    """[((family, superfamily, fold) passed, count)], queries first, then largest first."""
    c = d.groupby([f"has_{lv}" for lv in LEVELS]).size()
    return sorted(((tuple(map(bool, k)), int(v)) for k, v in c.items()),
                  key=lambda kv: (not all(kv[0]), -kv[1]))


# ---------------------------------------------------------------- drawing

def mm_axes(fig, x, y, w, h):
    """Axes whose data units are millimetres on the page, no frame."""
    fw, fh = (s / pf.MM for s in fig.get_size_inches())
    ax = fig.add_axes([x / fw, y / fh, w / fw, h / fh])
    ax.set(xlim=(0, w), ylim=(0, h))
    ax.axis("off")
    return ax


def box(ax, x0, y0, x1, y1, label, fill="white", size=6):
    ax.add_patch(FancyBboxPatch((x0, y0), x1 - x0, y1 - y0, boxstyle="round,pad=0,rounding_size=1",
                                facecolor=fill, edgecolor="#555555", linewidth=0.5))
    ax.text(x0 + 1.3, y1 - 1.1, label, va="top", ha="left", fontsize=size, linespacing=1.1)


def dots(ax, x0, y_top, n, ncol, level, step=3.3):
    for i in range(n):
        ax.plot(x0 + (i % ncol) * step, y_top - (i // ncol) * step, MARK[level], ms=5, mfc=COLOUR[level], mec="none")


def count_axis(ax, x0, y, scale, ticks):
    """Axis line, ticks and label under a set of bars that count domains."""
    ax.plot([x0, x0 + ticks[-1] * scale], [y, y], lw=0.5, color=BLACK, clip_on=False)
    for tick in ticks:
        ax.plot([x0 + tick * scale] * 2, [y, y - 0.8], lw=0.5, color=BLACK, clip_on=False)
        ax.text(x0 + tick * scale, y - 1.3, f"{tick:,}", ha="center", va="top")
    ax.text(x0 + ticks[-1] * scale / 2, y - 4, "Number of domains", fontsize=7, ha="center", va="top")


def draw_example(ax, d):
    q = d.set_index("domain_id").loc[QUERY]
    size = d.scop_family.value_counts()
    n_class = int((d.scop_class == q.scop_class).sum())
    n_fold = int((d.scop_fold == q.scop_fold).sum())
    n_sf = int((d.scop_superfamily == q.scop_superfamily).sum())
    pale, drawn = COLOUR["false"], []
    box(ax, 0.3, 0.3, 117.7, 70.7, f"All {len(d):,} SCOPe40 domains (SCOPe 2.08, under 40% sequence identity to each other)", fill=pale)
    ax.text(1.6, 1.8, f"Classes b to g: {len(d) - n_class:,} domains, all false matches", va="bottom")
    box(ax, 2.5, 6.2, 115.5, 66.2,
        f"Class a, all alpha proteins: {n_class:,} domains. "
        f"The {n_class - n_fold:,} in other folds are false matches", fill=pale)
    box(ax, 4.7, 8.4, 113.3, 61.5, f"Fold a.1, globin-like: {n_fold} domains, one mark each (star = the query)")
    box(ax, 6.9, 10.6, 86, 56.8, f"Superfamily a.1.1, globin-like: {n_sf} domains")
    box(ax, 88.2, 10.6, 111.1, 56.8, f"Superfamily a.1.2,\nalpha-helical\nferredoxin: {n_fold - n_sf} domains")

    def fam(sccs, name, x0, y0, x1, y1, ncol, level, star=False, lines=2):
        n = int(size[sccs])
        drawn.append(sccs)
        box(ax, x0, y0, x1, y1, f"{name} ({n})", size=5.5)
        y = y1 - 1.6 - 2.4 * lines - 1.4
        if star:
            ax.plot(x0 + 2.6, y, "*", ms=STAR, mfc=BLACK, mec="none")
            ax.text(x0 + 4.9, y, f"{QUERY}, sperm\nwhale myoglobin", fontsize=5.5, va="center", linespacing=1.1)
            y, n = y - 4.2, n - 1
        dots(ax, x0 + 2.6, y, n, ncol, level)

    fam("a.1.1.2", "Family a.1.1.2,\nglobins", 9, 12.8, 33.5, 52.2, 6, "family", star=True)
    fam("a.1.1.0", "Family a.1.1.0,\n\"automated matches\"", 35.3, 12.8, 59.8, 52.2, 6, "superfamily")
    fam("a.1.1.1", "a.1.1.1, truncated\nhemoglobin", 61.6, 39.8, 83.8, 52.2, 6, "superfamily")
    fam("a.1.1.3", "a.1.1.3, phycocyanin-\nlike", 61.6, 26.3, 83.8, 38.7, 6, "superfamily")
    fam("a.1.1.4", "a.1.1.4, nerve tissue\nmini-hemoglobin", 61.6, 12.8, 83.8, 25.2, 6, "superfamily")
    fam("a.1.2.1", "a.1.2.1", 90.3, 34.2, 109, 43.2, 5, "fold", lines=1)
    fam("a.1.2.2", "a.1.2.2", 90.3, 23.5, 109, 32.5, 5, "fold", lines=1)
    fam("a.1.2.0", "a.1.2.0", 90.3, 12.8, 109, 21.8, 5, "fold", lines=1)
    ax.text(36.6, 14.2, "SCOPe's name for\ndomains placed in a\nsuperfamily but in\nno true family", fontsize=5.5, linespacing=1.15)
    if set(drawn) != set(d.scop_family[d.scop_fold == q.scop_fold]):
        raise ValueError(f"the families drawn in panel a are not those of fold {q.scop_fold}")


def draw_why(ax, d):
    """Domains to find at each level, for a domain that is a query and one that is not."""
    domains = d.set_index("domain_id")
    cols = [(QUERY, "Myoglobin\n(globin-like\nfold, a.1)", 30.5), (NON_QUERY, "Reductase\n(Rossmann\nfold, c.2)", 47)]
    ax.text(0, 70.7, "Domains there are to find, at each level", fontsize=7, va="top")
    for name, label, x in cols:
        ax.text(x, 65, f"{name}\n{label}", va="top", ha="center", linespacing=1.15)
    for lv, label, y in zip(LEVELS, ["Same family", "Same superfamily,\nother family", "Same fold, other\nsuperfamily"],
                            [48, 40, 32]):
        ax.plot(1.2, y, MARK[lv], ms=5, mfc=COLOUR[lv], mec="none")
        ax.text(3.4, y, label, va="center", linespacing=1.1)
        for name, _, x in cols:
            n = int(domains.loc[name, f"n_{lv}"])
            ax.text(x, y, f"{n:,}", fontsize=7, va="center", ha="center", weight="bold" if n == 0 else "normal")
        ax.plot([0, 54], [y + 4, y + 4], lw=0.3, color="#bbbbbb")
    ax.plot([0, 54], [28, 28], lw=0.3, color="#bbbbbb")
    ax.text(3.4, 25, "Benchmark query?", va="center")
    ax.plot(26.6, 25, "*", ms=STAR, mfc=BLACK, mec="none")
    ax.text(28.5, 25, "yes", fontsize=7, va="center")
    ax.text(47, 25, "no", fontsize=7, va="center", ha="center")
    nsf = d.groupby("scop_fold").scop_superfamily.nunique()
    n_c2 = int((d.scop_fold == domains.loc[NON_QUERY, "scop_fold"]).sum())
    ax.text(0, 19.5, "The score at a level is the share of these domains\nfound before the first false match. (Foldseek's script\n"
            "divides by one more at the superfamily and fold\nlevels.) A domain with 0 to find is not used as a query.\n"
            f"All {n_c2} domains of fold c.2 are in one superfamily,\nso none is a query. {(nsf == 1).sum():,} of the {len(nsf):,} folds have\n"
            "only one superfamily here.",
            va="top", linespacing=1.25)


def draw_tests(fig, x, y, w, h, d, n_rocx, miss):
    """One row per combination of passed and failed tests."""
    ax = mm_axes(fig, x, y, w, h)
    n, pats = len(d), patterns(d)
    cx, bar0, scale = [9, 28, 47], 60, 40 / 6000
    ax.text(0, h, "Every domain takes all three tests. Is there another domain in the ...", fontsize=7, va="top")
    for c, lv, label in zip(cx, LEVELS, ["same family?", "same superfamily,\nother family?", "same fold, other\nsuperfamily?"]):
        ax.plot(c, h - 14.8, MARK[lv], ms=5, mfc=COLOUR[lv], mec="none")
        ax.text(c, h - 5, label, ha="center", va="top", linespacing=1.1)
        ax.text(c, h - 11.5, f"{int((~d[f'has_{lv}']).sum()):,} fail", ha="center", va="top", weight="bold")
    ax.text(bar0, h - 5, f"Domains with this combination\n(of {n:,})", va="top", linespacing=1.1)
    top, step = h - 19, 5
    for i, (key, k) in enumerate(pats):
        yy = top - i * step
        ax.plot([0, w], [yy + step / 2] * 2, lw=0.3, color="#bbbbbb")
        for c, ok in zip(cx, key):
            ax.text(c, yy, "yes" if ok else "no", ha="center", va="center",
                    weight="normal" if ok else "bold")
        ax.add_patch(Rectangle((bar0, yy - 1.5), k * scale, 3, fc=BLACK if all(key) else LIGHT, ec="none"))
        ax.text(bar0 + k * scale + 1, yy, f"{k:,} ({100 * k / n:.0f}%)", va="center")
    count_axis(ax, bar0, top - len(pats) * step + 1.8, scale, [0, 2000, 4000, 6000])
    n_q = pats[0][1]
    n_multi = int(miss.domain_id.str.startswith("g").sum())
    n_lost = int(miss.reason.str.startswith("its family").sum())
    other = miss.domain_id[miss.reason.str.startswith("single-chain")].tolist()
    ax.text(0, 0, f"{n_q:,} domains can be queries. The score files tea_all.rocx and eba.rocx use all of them; foldseek.rocx, mmseqs.rocx,\n"
            f"3Di_exact.rocx and 3Di_sensitive.rocx use {n_rocx:,}. The {n_q - n_rocx} missing are {n_multi} domains built from more than one chain (IDs\n"
            f"starting with g), {n_lost} whose family has no other domain except those, and {other[0]}. Most likely the {n_multi} and {other[0]} were\n"
            "not in the domain list those four files were made from.",
            va="bottom", linespacing=1.25)


def draw_classes(fig, x, y, w, h, d):
    ax = mm_axes(fig, x, y, w, h)
    ax.text(0, h, "Domains that can be queries, by SCOPe class", fontsize=7, va="top")
    g = d.groupby("scop_class").is_query.agg(["size", "sum"])
    scale, step, top = (w - 3) / 5000, 7.4, h - 7
    for i, (c, row) in enumerate(g.iterrows()):
        yy = top - i * step
        ax.text(0, yy, f"{c}, {CLASS_NAMES[c]}: {row['sum']:,} of {row['size']:,} ({100 * row['sum'] / row['size']:.0f}%)", va="center")
        ax.add_patch(Rectangle((0, yy - 4.4), row["size"] * scale, 2.6, fc=LIGHT, ec="none"))
        ax.add_patch(Rectangle((0, yy - 4.4), row["sum"] * scale, 2.6, fc=BLACK, ec="none"))
    count_axis(ax, 0, top - len(g) * step + 1.8, scale, [0, 1000, 2000, 3000, 4000, 5000])


def draw(d, n_rocx, miss, stem):
    pf.use_style()
    pf.plt.rcParams["font.size"] = 6  # panel headings pass 7
    if "DejaVu" in font_manager.findfont(font_manager.FontProperties(family=["sans-serif"])):
        warnings.warn("Arial, Helvetica and Liberation Sans are all missing: labels will run out of their boxes")
    fw, fh = pf.TWO_COLUMN_MM, 169
    fig = pf.plt.figure(figsize=(fw * pf.MM, fh * pf.MM))
    top = mm_axes(fig, 0, 0, fw, fh)
    n_q = int(d.is_query.sum())
    top.text(5, fh - 1.5, f"Only {n_q:,} of the {len(d):,} SCOPe40 domains ({100 * n_q / len(d):.0f}%) can be queries in "
             "Foldseek's benchmark, because a query needs something to find at all three levels", fontsize=7, va="top", weight="bold")
    def mark(level):
        return Line2D([], [], ls="", marker=MARK[level], ms=5, mfc=COLOUR[level], mec="none")
    top.legend([Line2D([], [], ls="", marker="*", ms=STAR, mfc=BLACK, mec="none"), mark("family"),
                mark("superfamily"), mark("fold"), Rectangle((0, 0), 1, 1, fc=COLOUR["false"], ec="#555555", lw=0.5)],
               ["Example query", "Family match", "Superfamily match: same superfamily, other family",
                "Fold match: same fold, other superfamily", "False match: other fold"],
               loc="upper left", bbox_to_anchor=(5 / fw, 1 - 5.5 / fh), ncol=5, frameon=False,
               handletextpad=0.3, columnspacing=1.0, borderpad=0)
    draw_example(mm_axes(fig, 5, 88, 118, 71), d)
    draw_why(mm_axes(fig, 128, 88, 54, 71), d)
    top.add_artist(top.legend_)  # the second legend would replace it
    top.legend([Rectangle((0, 0), 1, 1, fc=BLACK, ec="none"), Rectangle((0, 0), 1, 1, fc=LIGHT, ec="none")],
               ["Can be a query (yes to all three)", "Cannot be a query"],
               loc="upper left", bbox_to_anchor=(5 / fw, 84.5 / fh), ncol=4, frameon=False,
               handletextpad=0.4, columnspacing=1.5, borderpad=0)
    draw_tests(fig, 5, 3, 118, 76, d, n_rocx, miss)
    draw_classes(fig, 128, 10, 54, 69, d)
    for letter, x, y in [("a", 1, 159.2), ("b", 124.5, 159.2), ("c", 1, 79.3), ("d", 124.5, 79.3)]:
        top.text(x, y, letter, fontsize=8, weight="bold", va="top")
    assert n_q == patterns(d)[0][1]
    # the style's tight crop would add 0.5 mm on every side and pass the 183 mm limit
    # a fixed date and ids keep the SVG the same when the picture is the same
    os.environ.setdefault("SOURCE_DATE_EPOCH", "0")
    with pf.plt.rc_context({"savefig.bbox": "standard", "svg.hashsalt": "scope40_benchmark_queries"}):
        pf.save(fig, stem)


def main():
    d = add_tests(pd.read_csv(DOMAINS, sep="\t"))
    scores = read_scores()
    check_rule(d, scores)
    rocx = set(scores["foldseek"].NAME)
    miss = missing_from_rocx(d, rocx)
    counts = count_table(d, rocx)
    by_class = class_table(d)
    for name, t in [("counts", counts), ("by_class", by_class), ("missing_from_rocx", miss)]:
        t.to_csv(ROOT / f"tables/scope40_benchmark_queries_{name}.tsv", sep="\t", index=False)
        print(t.to_string(index=False), "\n")
    print_note_numbers(d, scores)
    draw(d, len(rocx), miss, ROOT / "figures/scope40_benchmark_queries_scope208")


if __name__ == "__main__":
    main()
