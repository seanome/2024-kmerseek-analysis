"""SCOPe40, kmerseek 0.5.0: true pairs a kmerseek search finds that none of seven other tools finds.

A pair is a query and a target in the same family, superfamily or fold. A search "finds" it
when it ranks the target above the query's first different-fold hit. For each kmerseek 0.5.0
search listed in nextflow-runs/scope40-hitlists/curves/tasks_true_pairs.tsv, this counts the
pairs it finds that none of the seven other tools finds (Foldseek, Foldseek-TM, 3Di sensitive
and exact, TEA sensitive and exact, MMseqs2 -s 7.5). All 15,177 domains are queries.

Where a search with shuffled queries exists (kmerseek_shuffled.<search>), the same count for
it says how many such pairs come up by chance. A search with no shuffled file gets real
rows only, and is named on stderr.

Inputs: the files `make true-pairs-sbatch` writes (nextflow-runs/scope40-hitlists), each
with columns query, target, label (family, superfamily or fold)
  --true-pairs  folder with kmerseek.<alphabet>.k<k>.<setting>.true_pairs.parquet and,
                optionally, kmerseek_shuffled.<same>.true_pairs.parquet
  --tools       folder with <tool>.true_pairs.parquet for each name in --tool-names
                (may be the same folder)

Output: tables/scope40_kmerseek050_only_pairs.tsv, with the columns of
tables/scope40_kmerseek_only_pairs.tsv (the kmerseek 0.4.0 table):
  setting, alphabet, queries (real or shuffled), level, pairs_found,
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


def true_pairs(path):
    t = pl.read_parquet(path, columns=["query", "target", "label"])
    odd = t.filter(~pl.col("label").is_in(LEVELS)).height
    assert odd == 0, f"{path}: {odd} rows whose label is not one of {LEVELS}"
    assert t.select("query", "target").is_duplicated().sum() == 0, f"{path}: a pair is listed twice"
    return t


def count(true_dir, tools_dir, tool_names):
    missing = [t for t in tool_names if not (tools_dir / f"{t}{END}").exists()]
    assert not missing, f"no true-pairs file in {tools_dir} for: {', '.join(missing)}"
    by_tools = (pl.concat([true_pairs(tools_dir / f"{t}{END}") for t in tool_names])
                .select("query", "target").unique())
    files = sorted(true_dir.glob(f"kmerseek.*{END}"))
    assert files, f"no kmerseek.*{END} in {true_dir}"
    rows, no_shuffled = [], []
    for f in files:
        setting = f.name.removeprefix("kmerseek.").removesuffix(END)
        shuffled = f.with_name(f"kmerseek_shuffled.{setting}{END}")
        if not shuffled.exists():
            no_shuffled.append(setting)
        for queries, path in (("real", f), ("shuffled", shuffled)):
            if not path.exists():
                continue
            found = true_pairs(path)
            only = found.join(by_tools, on=["query", "target"], how="anti")
            for lv in LEVELS:
                rows.append(dict(setting=setting, alphabet=setting.split(".")[0], queries=queries, level=lv,
                                 pairs_found=(found["label"] == lv).sum(),
                                 pairs_no_other_tool_finds=(only["label"] == lv).sum(),
                                 pairs_found_by_any_other_tool=by_tools.height))
    if no_shuffled:
        print(f"{len(no_shuffled)} of {len(files)} searches have no shuffled-query file, so no "
              f"count of pairs found by chance: {', '.join(no_shuffled)}", file=sys.stderr)
    return pl.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--true-pairs", type=Path, required=True)
    ap.add_argument("--tools", type=Path, required=True)
    ap.add_argument("--tool-names", default=",".join(TOOLS), help="comma-separated; default: the seven tools")
    ap.add_argument("--out", type=Path, default=TABLE)
    a = ap.parse_args()
    t = count(a.true_pairs, a.tools, a.tool_names.split(","))
    t.write_csv(a.out, separator="\t")
    with pl.Config(tbl_rows=200, tbl_width_chars=160):
        print(t.pivot(on=["queries", "level"], index="setting", values="pairs_no_other_tool_finds"))


if __name__ == "__main__":
    main()
