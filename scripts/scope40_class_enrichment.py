"""SCOPe40: which SCOP classes each search program's true pairs are concentrated in.

A SCOP class is the first letter of a SCOP code (a, b, c, d, e, f, g). A true pair is a
hit in the query's own family, superfamily or fold that ranks above the query's first hit
in a different fold; all 15,177 SCOPe 2.08 domains (40% identity set) are queries. Both
domains of a true pair share a fold, so they share a class.

For each program, class and level (family, superfamily, fold, and the three together):

  n_found            true pairs found with the query in that class
  n_possible         ordered (query, target) pairs, target != query, that could be found:
                     same family (family level), same superfamily but different family
                     (superfamily level), same fold but different superfamily (fold level)
  share_found        n_found / n_possible
  share_of_program   n_found / the program's n_found over all classes at that level
  share_of_possible  n_possible / n_possible over all classes at that level
  enrichment         share_of_program / share_of_possible. 1 means the class gets its
                     expected part of the program's true pairs, 2 means twice as many.

Inputs
  --true-pairs      folder of <name>.true_pairs.parquet (columns query, target, label), copied
                    from Sherlock /scratch/users/olgabot/scope/results-scope40-hitlists/curves/
  --domains         table with columns domain_id, scop_id
  --best-searches   table with no header: alphabet, k, setting, score. Each alphabet's best
                    kmerseek search at superfamily level
  nextflow-runs/scope40-hitlists/curves/tasks_true_pairs.tsv   names of all searches expected

Output
  tables/scope40_class_enrichment.tsv
"""
import argparse
import re
import sys
from pathlib import Path

import polars as pl

REPO = Path(__file__).resolve().parents[1]
TASKS = REPO / "nextflow-runs" / "scope40-hitlists" / "curves" / "tasks_true_pairs.tsv"
OUT = REPO / "tables" / "scope40_class_enrichment.tsv"
TOOLS = ["foldseek", "foldseek_tm", "3di_sensitive", "3di_exact", "tea_sensitive", "tea_exact", "mmseqs2"]
LEVELS = ["family", "superfamily", "fold"]
ALL_LEVELS = "all"
FOLDSEEK_TRUE_PAIRS = 635_527
KMERSEEK_NAME = re.compile(r"^kmerseek\.(?P<alphabet>[^.]+)\.k(?P<k>\d+)\.(?P<setting>.+)$")


def read_domains(path):
    dom = pl.read_csv(path, separator="\t").select("domain_id", "scop_id")
    parts = pl.col("scop_id").str.split(".")
    dom = dom.with_columns(
        parts.list.get(0).alias("class"),
        parts.list.slice(0, 2).list.join(".").alias("fold_id"),
        parts.list.slice(0, 3).list.join(".").alias("superfamily_id"),
        pl.col("scop_id").alias("family_id"),
    )
    assert dom["domain_id"].is_unique().all()
    assert dom["scop_id"].str.count_matches(r"\.").eq(3).all(), "a SCOP code without four fields"
    return dom


def possible_pairs(dom):
    """Ordered pairs that could be found, per class and level."""

    def within(group):  # ordered pairs of two different domains in the same group
        sizes = dom.group_by("class", group).len()
        return sizes.group_by("class").agg((pl.col("len") * (pl.col("len") - 1)).sum().alias(group))

    counts = within("family_id").join(within("superfamily_id"), on="class").join(within("fold_id"), on="class")
    counts = counts.select(
        "class",
        pl.col("family_id").alias("family"),
        (pl.col("superfamily_id") - pl.col("family_id")).alias("superfamily"),
        (pl.col("fold_id") - pl.col("superfamily_id")).alias("fold"),
    )
    long = counts.unpivot(index="class", variable_name="level", value_name="n_possible")
    total = long.group_by("class").agg(pl.col("n_possible").sum()).with_columns(pl.lit(ALL_LEVELS).alias("level"))
    return pl.concat([long, total.select(long.columns)])


def found_pairs(path, dom):
    """True pairs found per class and level, after checking every row against the domain table."""
    pairs = pl.read_parquet(path)
    assert set(pairs["label"].unique()) <= set(LEVELS), pairs["label"].unique()
    assert pairs.select(pl.struct("query", "target").is_unique().all()).item(), f"{path.name}: repeated pair"
    cls = dom.select("domain_id", "class", "fold_id", "superfamily_id", "family_id")
    joined = pairs.join(cls.rename(lambda c: "query" if c == "domain_id" else f"q_{c}"), on="query", how="left").join(
        cls.rename(lambda c: "target" if c == "domain_id" else f"t_{c}"), on="target", how="left"
    )
    assert joined["q_class"].null_count() == 0, f"{path.name}: query not in the domain table"
    assert joined["t_class"].null_count() == 0, f"{path.name}: target not in the domain table"
    assert (joined["q_class"] == joined["t_class"]).all(), f"{path.name}: a pair spans two classes"
    assert (joined["query"] != joined["target"]).all(), f"{path.name}: a domain paired with itself"
    # the label agrees with the two SCOP codes
    expected = (
        pl.when(pl.col("q_family_id") == pl.col("t_family_id"))
        .then(pl.lit("family"))
        .when(pl.col("q_superfamily_id") == pl.col("t_superfamily_id"))
        .then(pl.lit("superfamily"))
        .when(pl.col("q_fold_id") == pl.col("t_fold_id"))
        .then(pl.lit("fold"))
    )
    assert joined.select((expected == pl.col("label")).all()).item(), f"{path.name}: label disagrees with SCOP codes"
    long = joined.group_by(pl.col("q_class").alias("class"), pl.col("label").alias("level")).len("n_found")
    total = long.group_by("class").agg(pl.col("n_found").sum()).with_columns(pl.lit(ALL_LEVELS).alias("level"))
    return pl.concat([long, total.select(long.columns)]), pairs.height


def choose_kmerseek(found_names, best_path, superfamily_found):
    """For each alphabet, the search that stands for it, and whether that is its best search."""
    best = pl.read_csv(best_path, separator="\t", has_header=False, new_columns=["alphabet", "k", "setting", "score"])
    best_name = {r["alphabet"]: f"kmerseek.{r['alphabet']}.k{r['k']}.{r['setting']}" for r in best.iter_rows(named=True)}
    by_alphabet = {}
    for name in found_names:
        m = KMERSEEK_NAME.match(name)
        if m:
            by_alphabet.setdefault(m["alphabet"], []).append(name)
    chosen = {}
    for alphabet, names in by_alphabet.items():
        if best_name.get(alphabet) in names:
            chosen[alphabet] = (best_name[alphabet], True)
        else:  # the finished search with the most true pairs at superfamily level
            chosen[alphabet] = (max(names, key=lambda n: superfamily_found[n]), False)
    return chosen, best_name


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--true-pairs", type=Path, required=True)
    parser.add_argument("--domains", type=Path, required=True)
    parser.add_argument("--best-searches", type=Path, required=True)
    args = parser.parse_args()

    dom = read_domains(args.domains)
    classes = sorted(dom["class"].unique())
    print(f"{dom.height} domains; classes {' '.join(classes)}")
    print(dom.group_by("class").len("n_domains").sort("class"))
    possible = possible_pairs(dom)
    print("pairs that could be found, per class and level")
    print(possible.pivot(on="level", index="class", values="n_possible").sort("class"))

    expected_names = [line.split("\t")[0] for line in TASKS.read_text().splitlines() if line.strip()]
    present = {p.name.removesuffix(".true_pairs.parquet"): p for p in sorted(args.true_pairs.glob("*.true_pairs.parquet"))}
    unknown = sorted(set(present) - set(expected_names))
    assert not unknown, f"files not named in {TASKS.name}: {unknown}"
    names = [n for n in expected_names if n in present]
    assert all(t in present for t in TOOLS), "a tool's true-pairs file is missing"

    grid = pl.DataFrame({"class": classes}).join(pl.DataFrame({"level": LEVELS + [ALL_LEVELS]}), how="cross")
    tables, superfamily_found = [], {}
    for name in names:
        found, n_rows = found_pairs(present[name], dom)
        t = grid.join(found, on=["class", "level"], how="left").with_columns(pl.col("n_found").fill_null(0))
        t = t.join(possible, on=["class", "level"], how="left")
        assert t["n_possible"].null_count() == 0
        assert (t["n_found"] <= t["n_possible"]).all(), f"{name}: more found than possible"
        assert t.filter(pl.col("level") == ALL_LEVELS)["n_found"].sum() == n_rows
        superfamily_found[name] = t.filter(pl.col("level") == "superfamily")["n_found"].sum()
        tables.append(t.with_columns(pl.lit(name).alias("program")))
    table = pl.concat(tables)

    foldseek_total = table.filter((pl.col("program") == "foldseek") & (pl.col("level") == ALL_LEVELS))["n_found"].sum()
    assert foldseek_total == FOLDSEEK_TRUE_PAIRS, foldseek_total
    print(f"check: Foldseek true pairs over the three levels = {foldseek_total} (expected {FOLDSEEK_TRUE_PAIRS})")
    print("check: n_found <= n_possible in every row; every query and target is in the domain table;")
    print("       both domains of every pair share a class; every label agrees with the two SCOP codes")

    over = ["program", "level"]
    table = table.with_columns(
        pl.col("n_found").sum().over(over).alias("program_n_found"),
        pl.col("n_possible").sum().over(over).alias("level_n_possible"),
    ).with_columns(
        # null where no pair could be found (class e has no fold-level pairs): no share, no enrichment
        pl.when(pl.col("n_possible") > 0).then(pl.col("n_found") / pl.col("n_possible")).alias("share_found"),
        # null, not 0, when the program found nothing at this level
        pl.when(pl.col("program_n_found") > 0).then(pl.col("n_found") / pl.col("program_n_found")).alias("share_of_program"),
        (pl.col("n_possible") / pl.col("level_n_possible")).alias("share_of_possible"),
    ).with_columns(
        pl.when(pl.col("n_possible") > 0).then(pl.col("share_of_program") / pl.col("share_of_possible")).alias("enrichment")
    )
    # the same number a second way: the class's share found over the program's overall share found
    second = table.filter((pl.col("program_n_found") > 0) & (pl.col("n_possible") > 0)).with_columns(
        (pl.col("share_found") / (pl.col("program_n_found") / pl.col("level_n_possible"))).alias("second_way")
    )
    worst = second.select(((pl.col("enrichment") - pl.col("second_way")).abs() / pl.col("second_way").clip(1e-300)).max()).item()
    assert worst < 1e-9, worst
    print(f"check: enrichment = share_found / program's overall share_found in all {second.height} rows "
          f"(largest relative difference {worst:.1e})")

    chosen, best_name = choose_kmerseek(names, args.best_searches, superfamily_found)
    stands_for = {search: is_best for search, is_best in chosen.values()}
    meta = []
    for name in names:
        m = KMERSEEK_NAME.match(name)
        meta.append({
            "program": name,
            "tool": "kmerseek" if m else name,
            "alphabet": m["alphabet"] if m else None,
            "k": int(m["k"]) if m else None,
            "setting": m["setting"] if m else None,
            "is_alphabet_best_at_superfamily": (best_name.get(m["alphabet"]) == name) if m else None,
            "shown_for_alphabet": (name in stands_for) if m else None,
        })
    table = pl.DataFrame(meta).join(table, on="program", how="left", maintain_order="left")
    table = table.select(
        "program", "tool", "alphabet", "k", "setting", "is_alphabet_best_at_superfamily", "shown_for_alphabet",
        "level", "class", "n_found", "n_possible", "share_found", "share_of_program", "share_of_possible", "enrichment",
    )
    assert table.height == len(names) * len(classes) * 4
    OUT.parent.mkdir(exist_ok=True)
    table.write_csv(OUT, separator="\t", float_precision=6)
    print(f"wrote {OUT.relative_to(REPO)}: {table.height} rows, {len(names)} programs "
          f"({len(TOOLS)} tools, {len(names) - len(TOOLS)} kmerseek searches)")

    print("kmerseek search shown for each alphabet")
    for alphabet in sorted(chosen):
        search, is_best = chosen[alphabet]
        note = "the alphabet's best search" if is_best else f"NOT the best: {best_name.get(alphabet, 'none listed')} is not finished"
        print(f"  {alphabet}\t{search}\t{note}")
    missing = sorted(set(best_name) - set(chosen))
    print(f"alphabets with no finished true-pairs file ({len(missing)}), left out: {', '.join(missing) or 'none'}")
    not_yet = [n for n in expected_names if n not in present]
    print(f"searches not finished yet: {len(not_yet)} of {len(expected_names)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
