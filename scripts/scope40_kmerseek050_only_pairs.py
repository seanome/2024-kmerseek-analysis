"""SCOPe40, kmerseek 0.5.0: true pairs a kmerseek search finds that none of seven other tools finds.

A pair is a query and a target in the same family, superfamily or fold. A search "finds" it
when it ranks the target above the query's first different-fold hit. For each kmerseek 0.5.0
search listed in nextflow-runs/scope40-hitlists/curves/tasks_true_pairs.tsv, this counts the
pairs it finds that none of the seven other tools finds (Foldseek, Foldseek-TM, 3Di sensitive
and exact, TEA sensitive and exact, MMseqs2 -s 7.5). All 15,177 domains are queries.

Chance level: the same search run again with shuffled queries (each query shuffled on its
own, dipeptide counts kept) and with reversed queries (each query written backwards),
against the real targets. A shuffled or reversed query keeps the name of the real query it
was made from, so its hits are labelled family, superfamily or fold by that query's place in
SCOPe. Such a pair is counted by the same rule as a real one: it counts when none of the
seven tools finds that query-target pair with the REAL query. The count says how many
"only kmerseek" pairs a search gives when the query is no relative of anything.

A search with no shuffled-query or no reversed-query file gets no row for that query set:
the count is missing, not zero. Those searches are named on stderr and their cells are
empty (null) in the table printed at the end.

Inputs: files with columns query, target, label (family, superfamily or fold)
  --true-pairs  folder with kmerseek.<alphabet>.k<k>.<setting>.true_pairs.parquet
                (written by `make true-pairs-sbatch` in nextflow-runs/scope40-hitlists)
  --controls    folder with kmerseek_shuffled.<same>.true_pairs.parquet and
                kmerseek_reversed.<same>.true_pairs.parquet (written by
                `make true-pairs-controls-sbatch`); default: the --true-pairs folder
  --tools       folder with <tool>.true_pairs.parquet for each name in --tool-names
                (may be the same folder)

Output: tables/scope40_kmerseek050_only_pairs.tsv, with the columns of
tables/scope40_kmerseek_only_pairs.tsv (the kmerseek 0.4.0 table), one row per search,
query set and level:
  setting, alphabet, queries (real, shuffled or reversed), level, pairs_found,
  pairs_no_other_tool_finds, pairs_found_by_any_other_tool
"""
import argparse
import sys
from pathlib import Path

import polars as pl

REPO = Path(__file__).resolve().parents[1]
TABLE = REPO / "tables" / "scope40_kmerseek050_only_pairs.tsv"
LEVELS = ["family", "superfamily", "fold"]
TOOLS = ["foldseek", "foldseek_tm", "3di_sensitive", "3di_exact", "tea_sensitive", "tea_exact", "mmseqs2"]
END = ".true_pairs.parquet"
# Query set -> the first part of its file names. The control names are the ones
# nextflow-runs/scope40-hitlists/curves/tasks_true_pairs_controls.tsv gives its tasks.
PREFIX = {"real": "kmerseek", "shuffled": "kmerseek_shuffled", "reversed": "kmerseek_reversed"}
CONTROLS = ["shuffled", "reversed"]


def true_pairs(path):
    t = pl.read_parquet(path, columns=["query", "target", "label"])
    odd = t.filter(~pl.col("label").is_in(LEVELS)).height
    assert odd == 0, f"{path}: {odd} rows whose label is not one of {LEVELS}"
    assert t.select("query", "target").is_duplicated().sum() == 0, f"{path}: a pair is listed twice"
    return t


def count(true_dir, tools_dir, tool_names, controls_dir=None):
    controls_dir = controls_dir or true_dir
    missing = [t for t in tool_names if not (tools_dir / f"{t}{END}").exists()]
    assert not missing, f"no true-pairs file in {tools_dir} for: {', '.join(missing)}"
    # Pairs the other tools find, always with the real queries.
    by_tools = (pl.concat([true_pairs(tools_dir / f"{t}{END}") for t in tool_names])
                .select("query", "target").unique())
    files = sorted(true_dir.glob(f"{PREFIX['real']}.*{END}"))
    assert files, f"no {PREFIX['real']}.*{END} in {true_dir}"
    searches = [f.name.removeprefix(f"{PREFIX['real']}.").removesuffix(END) for f in files]
    rows, no_file = [], {q: [] for q in CONTROLS}
    for setting in searches:
        for queries, prefix in PREFIX.items():
            path = (true_dir if queries == "real" else controls_dir) / f"{prefix}.{setting}{END}"
            if not path.exists():
                no_file[queries].append(setting)  # real always exists: it came from the glob
                continue
            found = true_pairs(path)
            only = found.join(by_tools, on=["query", "target"], how="anti")
            for lv in LEVELS:
                rows.append(dict(setting=setting, alphabet=setting.split(".")[0], queries=queries, level=lv,
                                 pairs_found=(found["label"] == lv).sum(),
                                 pairs_no_other_tool_finds=(only["label"] == lv).sum(),
                                 pairs_found_by_any_other_tool=by_tools.height))
    for queries in CONTROLS:
        if no_file[queries]:
            print(f"MISSING, not zero: {len(no_file[queries])} of {len(searches)} searches have no "
                  f"{queries}-query file in {controls_dir}, so no {queries} rows: "
                  f"{', '.join(no_file[queries])}", file=sys.stderr)
        # A control file whose real search is not here would otherwise be dropped silently.
        prefix = f"{PREFIX[queries]}."
        orphans = sorted(f.name.removeprefix(prefix).removesuffix(END)
                         for f in controls_dir.glob(f"{prefix}*{END}")
                         if f.name.removeprefix(prefix).removesuffix(END) not in searches)
        if orphans:
            print(f"not counted: {len(orphans)} {queries}-query files in {controls_dir} have no "
                  f"real-query file in {true_dir}: {', '.join(orphans)}", file=sys.stderr)
    return pl.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--true-pairs", type=Path, required=True)
    ap.add_argument("--controls", type=Path, default=None,
                    help="folder of the shuffled-query and reversed-query files; default: --true-pairs")
    ap.add_argument("--tools", type=Path, required=True)
    ap.add_argument("--tool-names", default=",".join(TOOLS), help="comma-separated; default: the seven tools")
    ap.add_argument("--out", type=Path, default=TABLE)
    a = ap.parse_args()
    t = count(a.true_pairs, a.tools, a.tool_names.split(","), a.controls)
    t.write_csv(a.out, separator="\t")
    n = t.group_by("queries").agg(pl.col("setting").n_unique())
    print("searches with a count, by query set: "
          + ", ".join(f"{q} {dict(n.iter_rows()).get(q, 0)}" for q in PREFIX))
    lacking = [q for q in CONTROLS if q not in set(t["queries"].unique())]
    if lacking:
        # Measured with kmerseek 0.4.0 (tables/scope40_kmerseek_only_pairs.tsv): shuffled
        # queries gave 897 such pairs against 2,207 real over 16 searches, and for
        # hp_thomas_dill2 80 to 92 real against 68 to 72 shuffled, which is chance level.
        print(f"READ WITH CARE: no {' or '.join(lacking)}-query counts yet, so the real-query counts "
              "below are NOT evidence that kmerseek finds these pairs for a biological reason. With "
              "kmerseek 0.4.0, shuffled queries gave 897 such pairs against 2,207 real over 16 "
              "searches, and for hp_thomas_dill2 80 to 92 real against 68 to 72 shuffled (chance level).")
    # Side by side: one row per search, one column per query set and level. null = no file.
    wide = (t.with_columns((pl.col("queries") + " " + pl.col("level")).alias("column"))
            .pivot(on="column", index="setting", values="pairs_no_other_tool_finds"))
    with pl.Config(tbl_rows=200, tbl_cols=20, tbl_width_chars=220):
        print(wide)


if __name__ == "__main__":
    main()
