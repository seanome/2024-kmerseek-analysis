"""Which SCOPe40 domains are queries in the Foldseek SCOPe40 benchmark, and why.

A domain is a query if it passes three separate tests (bench.noselfhit.awk in
github.com/steineggerlab/foldseek-analysis, and domain_table() in scope40_curves.py, PR 232):
  family       its family has another domain
  superfamily  its superfamily has a domain in a different family
  fold         its fold has a domain in a different superfamily

Reads  data/SCOPe/scope_domains_2.08_astral40.tsv
       data/tea_scope40_rocx_files/{foldseek,mmseqs,3Di_exact,3Di_sensitive,tea_all,eba}.rocx
Writes tables/scope40_benchmark_queries_{counts,by_class,missing_from_rocx}.tsv
       figures/scope40_benchmark_queries_scope208.{svg,png}

    python scripts/scope40_benchmark_queries.py
"""
import sys
from pathlib import Path

import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch, Rectangle

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "notebooks"))
import pubfig as pf  # noqa: E402

DOMAINS = ROOT / "data/SCOPe/scope_domains_2.08_astral40.tsv"
ROCX = ROOT / "data/tea_scope40_rocx_files/foldseek.rocx"
LEVELS = ["family", "superfamily", "fold"]
SCORE_FILES = ["foldseek", "mmseqs", "3Di_exact", "3Di_sensitive", "tea_all", "eba"]
QUERY, NON_QUERY = "d1naza_", "d1ja9a_"  # sperm whale myoglobin; a Rossmann-fold reductase
CLASS_NAMES = {"a": "all alpha", "b": "all beta", "c": "alpha/beta", "d": "alpha+beta",
               "e": "multi-domain", "f": "membrane, cell surface", "g": "small proteins"}
COLOUR = {"family": pf.OKABE_ITO["blue"], "superfamily": pf.OKABE_ITO["bluish_green"],
          "fold": pf.OKABE_ITO["orange"], "false": pf.OKABE_ITO["vermillion"]}
BLACK, LIGHT = "#000000", "#c4c4c4"


def add_tests(d):
    """Partners each domain can find at each level, and whether it passes each test."""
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
    """Eligible domains that foldseek.rocx does not hold, with the reason."""
    miss = d[d.is_query & ~d.domain_id.isin(rocx_names)].copy()
    single_chain = add_tests(d[~d.domain_id.str.startswith("g")]).set_index("domain_id")

    def why(name):
        if name.startswith("g"):
            return "multi-chain domain; foldseek.rocx holds none"
        lost = [lv for lv in LEVELS if not single_chain.loc[name, f"has_{lv}"]]
        if lost:
            return f"its only {' and '.join(lost)} partners are multi-chain domains"
        return "not in the domain list foldseek.rocx was made from"

    miss["reason"] = miss.domain_id.map(why)
    return miss[["domain_id", "scop_id", "n_family", "n_superfamily", "n_fold", "reason"]]


def count_table(d, rocx_names):
    n = len(d)
    fam, sf, fo = (d[f"has_{lv}"] for lv in LEVELS)
    rows = [("all domains", n)]
    rows += [(f"passes the {lv} test", int(d[f"has_{lv}"].sum())) for lv in LEVELS]
    rows += [(f"fails the {lv} test", int((~d[f"has_{lv}"]).sum())) for lv in LEVELS]
    rows += [("in order: passes family", int(fam.sum())),
             ("in order: passes family and superfamily", int((fam & sf).sum())),
             ("in order: passes all three (eligible)", int((fam & sf & fo).sum()))]
    for key, k in patterns(d):
        fails = [lv for lv, ok in zip(LEVELS, key) if not ok]
        rows.append((f"fails only: {', '.join(fails)}" if fails else "fails none", k))
    rows.append(("eligible and in foldseek.rocx", int((d.is_query & d.domain_id.isin(rocx_names)).sum())))
    t = pd.DataFrame(rows, columns=["group", "domains"])
    t["percent_of_all"] = (100 * t.domains / n).round(1)
    return t


def group_sizes(d):
    """Domains in each domain's family, superfamily and fold, named as in the .rocx files."""
    cols = {"FAMCNT": "scop_family", "SFAMCNT": "scop_superfamily", "FOLDCNT": "scop_fold"}
    return pd.DataFrame({k: d.groupby(v).domain_id.transform("size") for k, v in cols.items()}).set_index(d.domain_id)


def print_note_numbers(d):
    """Print the numbers in docs/scope40_benchmark_queries.md that are in none of the tables."""
    # tea_all.rocx is comma-separated, the others tab-separated
    scores = {f: pd.read_csv(ROCX.with_name(f"{f}.rocx"), sep="[,\t]", engine="python") for f in SCORE_FILES}
    eligible = set(d.domain_id[d.is_query])
    for f, r in scores.items():
        same = [g for g in SCORE_FILES if set(scores[g].NAME) == set(r.NAME)]
        print(f"{f}.rocx: {len(r):,} queries, {len(eligible - set(r.NAME))} eligible domains missing; "
              f"same queries as {', '.join(same)}")
    sizes = group_sizes(d)
    multi = d[d.domain_id.str.startswith("g")]
    query_folds = d.scop_fold[d.domain_id.isin(scores["foldseek"].NAME)]
    print(f"multi-chain domains: {len(multi)}, {multi.scop_fold.isin(query_folds).sum()} of them in a fold with a foldseek.rocx query")
    for f, r in scores.items():
        r = r.set_index("NAME")
        smaller = (r[sizes.columns] < sizes.loc[r.index]).any(axis=1).sum()
        larger = (r[sizes.columns] > sizes.loc[r.index]).any(axis=1).sum()
        print(f"{f}.rocx: {smaller:,} queries with a group smaller than in the domain list, {larger:,} with a larger one")
    r = scores["foldseek"].set_index("NAME")
    rest = group_sizes(d[~d.domain_id.str.startswith("g") & (d.domain_id != "d6a1ia1")]).loc[r.index]
    folds = pd.DataFrame({"fold": r.SCOP.str.split(".").str[:2].str.join("."), "foldseek_rocx": r.FOLDCNT,
                          "domain_list": rest.FOLDCNT})[(r[rest.columns] != rest).any(axis=1)]
    print(f"without the multi-chain domains and d6a1ia1, {len(folds)} queries still have a different group size:")
    print(folds.drop_duplicates().sort_values("fold").to_string(index=False))
    q = d[d.is_query]
    automated = q.scop_id.str.endswith(".0")
    named = d[~d.scop_id.str.endswith(".0")].groupby("scop_superfamily").scop_family.nunique()
    only_automated = ~automated & (q.scop_superfamily.map(named) == 1)
    print(f"queries in a .0 family: {automated.sum():,}; others whose only other family is a .0 family: {only_automated.sum():,}")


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


def box(ax, x0, y0, x1, y1, label, fill="white", lw=0.5, size=6, weight="normal"):
    ax.add_patch(FancyBboxPatch((x0, y0), x1 - x0, y1 - y0, boxstyle="round,pad=0,rounding_size=1",
                                facecolor=fill, edgecolor="#555555", linewidth=lw))
    ax.text(x0 + 1.3, y1 - 1.1, label, va="top", ha="left", fontsize=size, weight=weight, linespacing=1.1)


def dots(ax, x0, y_top, n, ncol, colour, step=3.3):
    for i in range(n):
        ax.plot(x0 + (i % ncol) * step, y_top - (i // ncol) * step, "o", ms=5, mfc=colour, mec="none")


def draw_example(ax, d):
    q = d.set_index("domain_id").loc[QUERY]
    size = d.scop_family.value_counts()
    n_class = int((d.scop_class == q.scop_class).sum())
    n_fold = int((d.scop_fold == q.scop_fold).sum())
    n_sf = int((d.scop_superfamily == q.scop_superfamily).sum())
    pale = "#fbe6dc"
    box(ax, 0.3, 0.3, 117.7, 70.7, f"All {len(d):,} domains", fill=pale)
    ax.text(1.6, 1.8, f"Classes b to g: {len(d) - n_class:,} domains, all false matches", fontsize=6, va="bottom")
    box(ax, 2.5, 6.2, 115.5, 66.2,
        f"Class a, all alpha proteins: {n_class:,} domains. "
        f"The {n_class - n_fold:,} in other folds are false matches", fill=pale)
    box(ax, 4.7, 8.4, 113.3, 61.5, f"Fold a.1, globin-like: {n_fold} domains, drawn as one dot each")
    box(ax, 6.9, 10.6, 86, 56.8, f"Superfamily a.1.1, globin-like: {n_sf} domains")
    box(ax, 88.2, 10.6, 111.1, 56.8, f"Superfamily a.1.2,\nalpha-helical\nferredoxin: {n_fold - n_sf} domains")

    def fam(sccs, name, x0, y0, x1, y1, ncol, level, star=False, lines=2):
        n = int(size[sccs])
        box(ax, x0, y0, x1, y1, f"{name} ({n})", size=5.5)
        y = y1 - 1.6 - 2.4 * lines - 1.4
        if star:
            ax.plot(x0 + 2.6, y, "*", ms=8.5, mfc=BLACK, mec="none")
            ax.text(x0 + 4.9, y, f"{QUERY}, sperm\nwhale myoglobin", fontsize=5.5, va="center", linespacing=1.1)
            y, n = y - 4.2, n - 1
        dots(ax, x0 + 2.6, y, n, ncol, COLOUR[level])

    fam("a.1.1.2", "Family a.1.1.2,\nglobins", 9, 12.8, 33.5, 52.2, 6, "family", star=True)
    fam("a.1.1.0", "Family a.1.1.0,\nautomated matches", 35.3, 12.8, 59.8, 52.2, 6, "superfamily")
    fam("a.1.1.1", "a.1.1.1, truncated\nhemoglobin", 61.6, 39.8, 83.8, 52.2, 6, "superfamily")
    fam("a.1.1.3", "a.1.1.3, phycocyanin-\nlike", 61.6, 26.3, 83.8, 38.7, 6, "superfamily")
    fam("a.1.1.4", "a.1.1.4, nerve tissue\nmini-hemoglobin", 61.6, 12.8, 83.8, 25.2, 6, "superfamily")
    fam("a.1.2.1", "a.1.2.1", 90.3, 34.2, 109, 43.2, 5, "fold", lines=1)
    fam("a.1.2.2", "a.1.2.2", 90.3, 23.5, 109, 32.5, 5, "fold", lines=1)
    fam("a.1.2.0", "a.1.2.0", 90.3, 12.8, 109, 21.8, 5, "fold", lines=1)


def draw_why(ax, d):
    """Partners to find at each level, for a domain that is a query and one that is not."""
    t = d.set_index("domain_id")
    cols = [(QUERY, "Myoglobin\n(globin-like\nfold, a.1)", 30.5), (NON_QUERY, "Reductase\n(Rossmann\nfold, c.2)", 47)]
    ax.text(0, 70.7, "Domains there are to find, at each level", fontsize=7, va="top")
    for name, label, x in cols:
        ax.text(x, 65, f"{name}\n{label}", fontsize=6, va="top", ha="center", linespacing=1.15)
    for lv, label, y in zip(LEVELS, ["Same family", "Same superfamily,\nother family", "Same fold, other\nsuperfamily"],
                            [48, 40, 32]):
        ax.plot(1.2, y, "o", ms=5, mfc=COLOUR[lv], mec="none")
        ax.text(3.4, y, label, fontsize=6, va="center", linespacing=1.1)
        for name, _, x in cols:
            n = int(t.loc[name, f"n_{lv}"])
            ax.text(x, y, f"{n:,}", fontsize=7, va="center", ha="center", weight="bold" if n == 0 else "normal")
        ax.plot([0, 54], [y + 4, y + 4], lw=0.3, color="#bbbbbb")
    ax.plot([0, 54], [28, 28], lw=0.3, color="#bbbbbb")
    ax.add_patch(Rectangle((42.5, 28.9), 9, 6.2, fill=False, ec=BLACK, lw=1))
    ax.text(3.4, 25, "Benchmark query?", fontsize=6, va="center")
    ax.plot(26.6, 25, "*", ms=7, mfc=BLACK, mec="none")
    ax.text(28.5, 25, "yes", fontsize=7, va="center")
    ax.text(47, 25, "no", fontsize=7, va="center", ha="center")
    nsf = d.groupby("scop_fold").scop_superfamily.nunique()
    n_c2 = int((d.scop_fold == t.loc[NON_QUERY, "scop_fold"]).sum())
    ax.text(0, 19.5, "The score at a level is the share of these domains\nfound before the first false match. With 0 to find\n"
            f"there is no share to compute. All {n_c2} Rossmann-fold\ndomains are in one superfamily, so none is a query.\n"
            f"{(nsf == 1).sum():,} of the {len(nsf):,} folds have only one superfamily here.",
            fontsize=6, va="top", linespacing=1.25)


def draw_tests(fig, x, y, w, h, d, n_rocx, miss):
    """One row per combination of passed and failed tests."""
    ax = mm_axes(fig, x, y, w, h)
    n, pats = len(d), patterns(d)
    cx, bar0, scale = [9, 28, 47], 60, 40 / 6000
    ax.text(0, h, "Every domain takes all three tests. Is there another domain in the ...", fontsize=7, va="top")
    for c, lv, label in zip(cx, LEVELS, ["same family?", "same superfamily,\nother family?", "same fold, other\nsuperfamily?"]):
        ax.text(c, h - 5, label, fontsize=6, ha="center", va="top", linespacing=1.1)
        ax.text(c, h - 11.5, f"{int((~d[f'has_{lv}']).sum()):,} fail", fontsize=6, ha="center", va="top", weight="bold")
    ax.text(bar0, h - 5, f"Domains with this combination\n(of {n:,})", fontsize=6, va="top", linespacing=1.1)
    top, step = h - 19, 5
    for i, (key, k) in enumerate(pats):
        yy = top - i * step
        ax.plot([0, w - 8], [yy + step / 2] * 2, lw=0.3, color="#bbbbbb")
        for c, ok in zip(cx, key):
            ax.text(c, yy, "yes" if ok else "no", fontsize=6, ha="center", va="center",
                    weight="normal" if ok else "bold")
        ax.add_patch(Rectangle((bar0, yy - 1.5), k * scale, 3, fc=BLACK if all(key) else LIGHT, ec="none"))
        ax.text(bar0 + k * scale + 1, yy, f"{k:,} ({100 * k / n:.0f}%)", fontsize=6, va="center")
    n_q = pats[0][1]
    n_multi = int(miss.domain_id.str.startswith("g").sum())
    n_lost = int(miss.reason.str.startswith("its only").sum())
    other = miss.domain_id[miss.reason.str.startswith("not in")].tolist()
    assert n_multi + n_lost + len(other) == n_q - n_rocx and len(other) == 1
    ax.text(0, 0, f"{n_q:,} domains can be queries. The benchmark file foldseek.rocx has {n_rocx:,} of them. The {n_q - n_rocx} missing are "
            f"{n_multi} domains\nbuilt from more than one chain (IDs starting with g; the file has none), {n_lost} whose only family "
            f"partners were such\ndomains, and {other[0]}, which is not in the domain list the file was made from.",
            fontsize=6, va="bottom", linespacing=1.25)


def draw_classes(fig, x, y, w, h, d):
    ax = mm_axes(fig, x, y, w, h)
    ax.text(0, h, "Queries in each SCOPe class", fontsize=7, va="top")
    g = d.groupby("scop_class").is_query.agg(["size", "sum"])
    scale, step, top = (w - 1) / g["size"].max(), 7.4, h - 7
    for i, (c, r) in enumerate(g.iterrows()):
        yy = top - i * step
        ax.text(0, yy, f"{c}, {CLASS_NAMES[c]}: {r['sum']:,} of {r['size']:,} ({100 * r['sum'] / r['size']:.0f}%)",
                fontsize=6, va="center")
        ax.add_patch(Rectangle((0, yy - 4.4), r["size"] * scale, 2.6, fc=LIGHT, ec="none"))
        ax.add_patch(Rectangle((0, yy - 4.4), r["sum"] * scale, 2.6, fc=BLACK, ec="none"))


def draw(d, n_rocx, miss, stem):
    pf.use_style()
    fig = pf.plt.figure(figsize=(pf.TWO_COLUMN_MM * pf.MM, 160 * pf.MM))
    top = mm_axes(fig, 0, 0, 183, 160)
    n_q = int(d.is_query.sum())
    top.text(5, 158.5, f"Only {n_rocx:,} of the {len(d):,} SCOPe 2.08 40% domains ({100 * n_rocx / len(d):.0f}%) are benchmark "
             "queries, because a query needs something to find at all three levels", fontsize=7, va="top", weight="bold")
    q = d.set_index("domain_id").loc[QUERY]
    n_false = len(d) - 1 - int(q.n_family + q.n_superfamily + q.n_fold)

    def dot(c):
        return Line2D([], [], ls="", marker="o", ms=5, mfc=c, mec="none")
    top.legend([Line2D([], [], ls="", marker="*", ms=8, mfc=BLACK, mec="none"), dot(COLOUR["family"]),
                dot(COLOUR["superfamily"]), dot(COLOUR["fold"]), Rectangle((0, 0), 1, 1, fc="#fbe6dc", ec="#555555", lw=0.5)],
               ["Query", f"Family match ({int(q.n_family)})", f"Superfamily match: same superfamily, other family ({int(q.n_superfamily)})",
                f"Fold match: same fold, other superfamily ({int(q.n_fold)})", f"False match: other fold ({n_false:,})"],
               loc="upper left", bbox_to_anchor=(5 / 183, 154.5 / 160), ncol=5, fontsize=6, frameon=False,
               handletextpad=0.3, columnspacing=1.0, borderpad=0)
    draw_example(mm_axes(fig, 5, 79, 118, 71), d)
    draw_why(mm_axes(fig, 128, 79, 54, 71), d)
    top.legend_.set_zorder(5)
    top.add_artist(top.legend_)
    top.legend([Rectangle((0, 0), 1, 1, fc=BLACK, ec="none"), Rectangle((0, 0), 1, 1, fc=LIGHT, ec="none")],
               ["Can be a query (yes to all three)", "Cannot be a query"],
               loc="upper left", bbox_to_anchor=(5 / 183, 75.5 / 160), ncol=4, fontsize=6, frameon=False,
               handletextpad=0.4, columnspacing=1.5, borderpad=0)
    draw_tests(fig, 5, 3, 118, 67, d, n_rocx, miss)
    draw_classes(fig, 128, 10, 54, 60, d)
    for letter, x, y in [("a", 1, 150.2), ("b", 124.5, 150.2), ("c", 1, 70.3), ("d", 124.5, 70.3)]:
        top.text(x, y, letter, fontsize=8, weight="bold", va="top")
    assert n_q == patterns(d)[0][1]
    pf.save(fig, stem)


def main():
    d = add_tests(pd.read_csv(DOMAINS, sep="\t"))
    rocx = set(pd.read_csv(ROCX, sep="\t").NAME)
    assert d.domain_id.is_unique and rocx <= set(d.domain_id[d.is_query])
    miss = missing_from_rocx(d, rocx)
    counts = count_table(d, rocx)
    by_class = d.groupby("scop_class").agg(
        domains=("domain_id", "size"), folds=("scop_fold", "nunique"),
        fails_family=("has_family", lambda s: (~s).sum()), fails_superfamily=("has_superfamily", lambda s: (~s).sum()),
        fails_fold=("has_fold", lambda s: (~s).sum()), eligible=("is_query", "sum")).reset_index()
    by_class.insert(1, "class_name", by_class.scop_class.map(CLASS_NAMES))
    for name, t in [("counts", counts), ("by_class", by_class), ("missing_from_rocx", miss)]:
        t.to_csv(ROOT / f"tables/scope40_benchmark_queries_{name}.tsv", sep="\t", index=False)
        print(t.to_string(index=False), "\n")
    print_note_numbers(d)
    draw(d, len(rocx), miss, ROOT / "figures/scope40_benchmark_queries_scope208")


if __name__ == "__main__":
    main()
