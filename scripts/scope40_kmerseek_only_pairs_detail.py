"""SCOPe40: one row per true pair that only kmerseek 0.4.0 finds, with both domains described.

Inputs, the same two folders as scripts/scope40_kmerseek_only_pairs.py
  --collect    folder copied from Sherlock /scratch/users/olgabot/scope/results-scope40-hitlists:
               kmerseek/kmerseek.<setting>.hits_to_first_fp.parquet, kmerseek_shuffled.<setting>...,
               scored/{tea_sensitive,tea_exact}.default.real..., mmseqs2_seqseq.s7.5.real...
  --structure  folder of fixed.<tool>.hits_to_first_fp.parquet, and by default also
               fixed.foldseek.hits.tsv.gz and the SCOPe40 FASTA
  --fasta      astral-scopedom-seqres-gd-sel-gs-bib-40-2.08.fa (default: in --structure)
  --foldseek-hits  Foldseek's full hit list (default: fixed.foldseek.hits.tsv.gz in --structure)

Output
  tables/scope40_kmerseek_only_pairs_detail.tsv
"""
import argparse
from pathlib import Path

import polars as pl

REPO = Path(__file__).resolve().parents[1]
TABLE = REPO / "tables" / "scope40_kmerseek_only_pairs_detail.tsv"
LEVELS = ["family", "superfamily", "fold"]


def tp(path):
    return pl.read_parquet(path).filter(pl.col("label").is_in(LEVELS)).select("query", "target", "label").unique(["query", "target"])


ap = argparse.ArgumentParser()
ap.add_argument("--collect", type=Path, required=True)
ap.add_argument("--structure", type=Path, required=True)
ap.add_argument("--fasta", type=Path)
ap.add_argument("--foldseek-hits", type=Path)
a = ap.parse_args()
FASTA = a.fasta or a.structure / "astral-scopedom-seqres-gd-sel-gs-bib-40-2.08.fa"
FOLDSEEK_HITS = a.foldseek_hits or a.structure / "fixed.foldseek.hits.tsv.gz"

tools = [a.structure / f"fixed.{t}.hits_to_first_fp.parquet" for t in ("foldseek", "foldseek_tm", "3di_sensitive", "3di_exact")]
tools += [a.collect / "scored" / f"{t}.real.hits_to_first_fp.parquet" for t in ("tea_sensitive.default", "tea_exact.default", "mmseqs2_seqseq.s7.5")]
by_tools = pl.concat([tp(f) for f in tools]).select("query", "target").unique()


def only(prefix):
    out = []
    for f in sorted((a.collect / "kmerseek").glob(f"{prefix}.*.hits_to_first_fp.parquet")):
        setting = f.name.removeprefix(prefix + ".").removesuffix(".hits_to_first_fp.parquet")
        out.append(tp(f).join(by_tools, on=["query", "target"], how="anti").with_columns(
            pl.lit(setting).alias("setting"), pl.lit(setting.split(".")[0]).alias("alphabet")))
    return pl.concat(out)


real, shuf = only("kmerseek"), only("kmerseek_shuffled")
print("rows", real.height, shuf.height)


def per_pair(x):
    return x.group_by("query", "target", "label").agg(pl.col("setting").n_unique().alias("n_settings"),
                                                       pl.col("alphabet").n_unique().alias("n_alphabets"),
                                                       pl.col("setting").sort().str.join(";").alias("settings"))


pr, ps = per_pair(real), per_pair(shuf)
print("pairs", pr.height, ps.height)
for name, x in (("real", pr), ("shuffled", ps)):
    print(name, "by number of alphabets that find the pair")
    print(x.group_by("n_alphabets").agg(pl.len(), *[(pl.col("label") == l).sum().alias(l) for l in LEVELS]).sort("n_alphabets"))

# descriptions and lengths
recs, name, seq = {}, None, []
for line in open(FASTA):
    if line.startswith(">"):
        if name:
            recs[name][2] = len("".join(seq))
        p = line[1:].rstrip().split(" ", 3)
        name, seq = p[0], []
        recs[name] = [p[1], p[3] if len(p) > 3 else "", 0]
    else:
        seq.append(line.strip())
recs[name][2] = len("".join(seq))
d = pl.DataFrame([(k, v[0], v[1], v[2]) for k, v in recs.items()], schema=["id", "sccs", "desc", "length"], orient="row")
pr = (pr.join(d.rename({"id": "query", "sccs": "q_sccs", "desc": "q_desc", "length": "q_len"}), on="query")
      .join(d.rename({"id": "target", "sccs": "t_sccs", "desc": "t_desc", "length": "t_len"}), on="target")
      .with_columns(pl.col("q_sccs").str.slice(0, 1).alias("class"),
                    pl.col("q_sccs").str.split(".").list.slice(0, 3).list.join(".").alias("superfamily")))
print("by class, real pairs"); print(pr.group_by("class").agg(pl.len(), (pl.col("n_alphabets") >= 2).sum().alias("ge2_alphabets")).sort("class"))
print("top superfamilies");
with pl.Config(tbl_rows=25, fmt_str_lengths=60, tbl_width_chars=200):
    print(pr.group_by("superfamily").agg(pl.len(), pl.col("query").n_unique().alias("queries"), pl.col("q_desc").first()).sort("len", descending=True).head(20))
print("domain length: median query", pr["q_len"].median(), "target", pr["t_len"].median(), "all domains", d["length"].median())

# is the pair in Foldseek's full hit list at all, and at what rank?
fs = pl.read_csv(FOLDSEEK_HITS, separator="\t", has_header=False, new_columns=["query", "target", "bits", "evalue"])
fs = fs.filter(pl.col("query") != pl.col("target")).group_by("query", "target").agg(pl.col("bits").max())
fs = fs.with_columns(pl.col("bits").rank("ordinal", descending=True).over("query").alias("fs_rank"))
fp1 = pl.read_parquet(a.structure / "fixed.foldseek.hits_to_first_fp.parquet").filter(pl.col("label") == "fp").select("query", pl.col("rank").alias("fs_first_fp_rank"))
pr = pr.join(fs.select("query", "target", "fs_rank", pl.col("bits").alias("fs_bits")), on=["query", "target"], how="left").join(fp1, on="query", how="left")
print("pairs absent from Foldseek's hit list:", pr["fs_rank"].null_count(), "of", pr.height)
print(pr.group_by("label").agg(pl.len(), pl.col("fs_rank").is_null().sum().alias("not_in_foldseek_list"),
                               pl.col("fs_rank").median().alias("median_fs_rank_when_listed"), pl.col("fs_first_fp_rank").median()))
# query and target break ties, so the rows come out in the same order on every run
pr = pr.sort(["n_alphabets", "n_settings", "query", "target"], descending=[True, True, False, False])
pr.write_csv(TABLE, separator="\t")
with pl.Config(tbl_rows=30, fmt_str_lengths=70, tbl_width_chars=260, tbl_cols=20):
    print(pr.select("query", "target", "label", "q_sccs", "t_sccs", "n_alphabets", "n_settings", "q_len", "t_len", "fs_rank", "fs_first_fp_rank", "q_desc").head(30))
