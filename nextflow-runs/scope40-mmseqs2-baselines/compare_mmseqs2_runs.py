#!/usr/bin/env python3
"""Score every MMseqs2 SCOPe40 search we have the same way, and draw them side by side.

Each run's hit list is scored twice:
  - with ../scope40-hitlists/bin/score_hitlist.py (hits sorted by bit score; among equal bit
    scores, false positives first), the scorer the rest of the repo uses;
  - with Foldseek's own bench.noselfhit.awk (steineggerlab/foldseek-analysis,
    scopbenchmark/scripts), which walks the hits in the order MMseqs2 wrote them (by E-value).
Both use Foldseek's denominators (family size - 1, superfamily size - (family size - 1),
fold size - (superfamily size - 1)), which is what the .rocx files from the TEA authors hold.
The *_repo_lol columns are the same scorer on LoL-align's denominators (the query left out
of the superfamily and fold counts), the scale the rest of the repo reports.
The mean is over the 5,713 benchmark queries: the NAME column of
data/tea_scope40_rocx_files/foldseek.rocx.

A run with no hit list of ours (the TEA authors' mmseqs.rocx) enters with its .rocx only.

Usage:
  compare_mmseqs2_runs.py --runs runs.tsv --domains scope_domains.tsv \
      --awk bench.noselfhit.awk --queries-rocx ../../data/tea_scope40_rocx_files/foldseek.rocx \
      --hits-dir $SCRATCH/scope/results-scope40-mmseqs2-baselines/full --out-dir results/
runs.tsv columns: run, label, hits (file name in --hits-dir, or empty), rocx (path from the repo
  root, or empty), mmseqs_version, domains, command, source.
"""

import argparse
import subprocess
import sys
import tempfile
from pathlib import Path

import polars as pl

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "scope40-hitlists" / "bin"))
sys.path.insert(0, str(HERE.parents[1] / "notebooks"))
import score_hitlist as sh  # noqa: E402

LEVELS = ("family", "superfamily", "fold")
ROCX_COL = {"family": "FAM", "superfamily": "SFAM", "fold": "FOLD"}


def read_rocx(rocx: Path, qids: pl.Series) -> pl.DataFrame:
    return pl.read_csv(rocx, separator="\t").filter(pl.col("NAME").is_in(qids.implode()))


def mean_rocx(r: pl.DataFrame) -> dict:
    return {"n": r.height, **{lvl: r[ROCX_COL[lvl]].mean() for lvl in LEVELS}}


def agreement(r: pl.DataFrame, ref: pl.DataFrame, run: str) -> pl.DataFrame:
    """Per-query agreement of one run's awk scores with a reference .rocx (the TEA authors')."""
    j = r.join(ref, on="NAME", suffix="_ref")
    return pl.DataFrame([{
        "run": run, "level": lvl, "n_queries": j.height,
        "frac_queries_identical": ((j[c] - j[f"{c}_ref"]).abs() < 1e-9).mean(),
        "frac_queries_within_0.05": ((j[c] - j[f"{c}_ref"]).abs() < 0.05).mean(),
        "pearson_r": j.select(pl.corr(c, f"{c}_ref")).item()}
        for lvl, c in ROCX_COL.items() if lvl != "fold"])


def awk_score(hits: Path, domains: Path, awk: Path, qids: pl.Series) -> pl.DataFrame:
    with tempfile.TemporaryDirectory() as tmp:
        lookup = Path(tmp) / "lookup.tsv"
        pl.read_csv(domains, separator="\t").select("domain_id", "scop_id").write_csv(
            lookup, separator="\t", include_header=False)
        rocx = Path(tmp) / "out.rocx"
        # MMseqs2 writes each query's hits by E-value; the awk takes them in that order.
        with rocx.open("wb") as out:
            unzip = subprocess.Popen(["gzip", "-dc", str(hits)], stdout=subprocess.PIPE)
            subprocess.run(["awk", "-f", str(awk), str(lookup), "-"], stdin=unzip.stdout, stdout=out, check=True)
            unzip.stdout.close()
            if unzip.wait() != 0:
                raise RuntimeError(f"gzip -dc {hits} failed")
        return read_rocx(rocx, qids)


def repo_score(hits: Path, domains: Path, qids: pl.Series, run: str) -> tuple[dict, pl.DataFrame]:
    dom = sh.read_domains(domains, None)
    lab = sh.label_hits(sh.read_hits(hits, "bits", ["query", "target", "bits", "evalue"]), dom, True)
    res = sh.score(lab, sh.queries(dom), "mmseqs2", run).filter(pl.col("query").is_in(qids.implode()))
    out = {"n": res.filter(pl.col("level") == "family").height}
    for lvl in LEVELS:
        out[lvl] = res.filter(pl.col("level") == lvl)["sensitivity_foldseek_script"].mean()
        out[f"{lvl}_lol"] = res.filter(pl.col("level") == lvl)["sensitivity"].mean()
    n_hits = res.filter(pl.col("level") == "family").select(
        pl.col("n_hits").median().alias("median_hits"),
        pl.col("first_fp_index").is_null().sum().alias("queries_without_fp"))
    return out, n_hits


def figure(table: pl.DataFrame, stem: Path) -> None:
    import matplotlib.pyplot as plt
    import pubfig as pf

    pf.use_style()
    t = table.with_row_index("y")
    fig, axs = pf.figure(pf.TWO_COLUMN_MM, 14 + 7 * t.height, ncols=3, sharey=True)
    marks = {"repo": ("o", pf.OKABE_ITO["blue"], "score_hitlist.py (ties: false positive first)"),
             "awk": ("|", pf.OKABE_ITO["vermillion"], "Foldseek's awk (hits in MMseqs2's order)"),
             "rocx": ("s", pf.GREY, "TEA authors' .rocx file")}
    for ax, lvl, letter in zip(axs, LEVELS, "abc"):
        for key, (m, c, lab) in marks.items():
            col = f"{lvl}_{key}"
            d = t.filter(pl.col(col).is_not_null())
            ax.scatter(d[col], d["y"], marker=m, color=c, label=lab if lvl == "family" else None,
                       s=18 if m != "|" else 60, zorder=3)
        for y in t["y"]:
            ax.axhline(y, color="#dddddd", lw=0.3, zorder=0)
        ax.set_xlabel(f"Mean sensitivity, {lvl}")
        hi = max(t[f"{lvl}_{k}"].max() or 0 for k in marks if f"{lvl}_{k}" in t.columns)
        ax.set_xlim(0, hi * 1.1)
        pf.panel_label(ax, letter)
    axs[0].set_yticks(t["y"], t["label"])
    axs[0].invert_yaxis()
    pf.shared_legend(fig, ncol=3)
    pf.save(fig, str(stem), formats=("pdf", "svg", "png"))
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", type=Path, required=True)
    ap.add_argument("--domains", type=Path, required=True)
    ap.add_argument("--awk", type=Path, required=True)
    ap.add_argument("--queries-rocx", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--hits-dir", type=Path, default=Path("."),
                    help="folder the runs table's hits file names are relative to")
    a = ap.parse_args()
    qids = pl.read_csv(a.queries_rocx, separator="\t")["NAME"]
    runs = pl.read_csv(a.runs, separator="\t", infer_schema=False).fill_null("")
    ref_rows = runs.filter(pl.col("rocx") != "")
    ref = read_rocx(HERE.parents[1] / ref_rows["rocx"][0], qids) if ref_rows.height else None
    rows, agree = [], []
    for r in runs.iter_rows(named=True):
        row = {k: r[k] for k in ("run", "label", "mmseqs_version", "domains", "command", "source")}
        if r["hits"]:
            hits = a.hits_dir / r["hits"]
            rep, extra = repo_score(hits, a.domains, qids, r["run"])
            awk_rows = awk_score(hits, a.domains, a.awk, qids)
            awk = mean_rocx(awk_rows)
            if ref is not None:
                agree.append(agreement(awk_rows, ref, r["run"]))
            row |= {"n_queries": rep["n"], **{f"{lvl}_repo": rep[lvl] for lvl in LEVELS},
                    **{f"{lvl}_repo_lol": rep[f"{lvl}_lol"] for lvl in LEVELS},
                    **{f"{lvl}_awk": awk[lvl] for lvl in LEVELS}, **extra.row(0, named=True)}
        if r["rocx"]:
            rx = mean_rocx(read_rocx(HERE.parents[1] / r["rocx"], qids))
            row |= {"n_queries": rx["n"], **{f"{lvl}_rocx": rx[lvl] for lvl in LEVELS}}
        rows.append(row)
        print(r["run"], {k: round(v, 4) for k, v in row.items() if isinstance(v, float)}, file=sys.stderr)
    table = pl.DataFrame(rows, infer_schema_length=None)
    cols = ["run", "label", "n_queries"] + [f"{lvl}_{k}" for k in ("repo", "awk", "rocx", "repo_lol") for lvl in LEVELS] + [
        "median_hits", "queries_without_fp", "mmseqs_version", "domains", "command", "source"]
    table = table.select([c for c in cols if c in table.columns])
    a.out_dir.mkdir(parents=True, exist_ok=True)
    table.write_csv(a.out_dir / "mmseqs2_scope40_runs.tsv", separator="\t", float_precision=4)
    if agree:
        pl.concat(agree).write_csv(a.out_dir / "mmseqs2_scope40_agreement_with_tea_file.tsv",
                                   separator="\t", float_precision=3)
    figure(table, a.out_dir / "mmseqs2_scope40_runs")


if __name__ == "__main__":
    main()
