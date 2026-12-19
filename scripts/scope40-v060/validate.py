"""Check the committed 0.6 tables and exports against independent counts."""

import gzip
import json
import sys
from pathlib import Path

import polars as pl
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
import scope40_ploop_shared_kmers_figure as motif

OUT = ROOT / "docs/scope40-v060"


def table(name):
    return pl.read_csv(OUT / (name + ".tsv"), separator="\t", infer_schema_length=None)


def main():
    with gzip.open(OUT / "settings.tsv.gz", "rb") as handle:
        scores = pl.read_csv(handle.read(), separator="\t")
    assert scores.height == 1696 * 3
    assert scores.select("alphabet", "ksize", "setting", "level").is_duplicated().sum() == 0
    best = (
        scores.filter(pl.col("level") == "superfamily").sort("auc_ref_db", descending=True).unique("alphabet")
    )
    selections = json.loads((OUT / "selections.json").read_text())
    expected = {f"{r['alphabet']}.k{r['ksize']}.{r['setting']}" for r in best.iter_rows(named=True)}
    assert expected == set(selections["curves"])
    pairs = table("scope40_kmerseek_only_pairs_detail")
    assert pairs.select("query", "target").is_duplicated().sum() == 0
    sf = table("scope40_kmerseek_only_pairs_by_superfamily")
    assert sf["real_only"].sum() == pairs.height
    assert sf["shuffled_only"].null_count() == sf.height
    summary = table("scope40_ploop_pairs_summary")
    ploop = pairs.filter(pl.col("superfamily") == "c.37.1")
    assert set(ploop.select("query", "target").iter_rows()) == set(
        summary.select("query", "target").iter_rows()
    )
    counts = motif.pair_counts(summary, expected=None)
    kmers = table("scope40_ploop_shared_kmers")
    on_motif = (
        kmers.filter(pl.col("overlaps_walker_a_in_query") & pl.col("overlaps_walker_a_in_target"))
        .select("query", "target")
        .unique()
        .height
    )
    assert on_motif == counts[motif.ON_MOTIF]
    classes = table("scope40_class_enrichment")
    good = classes.filter((pl.col("n_possible") > 0) & (pl.col("enrichment") > 0))
    overall = classes.group_by("program", "level").agg(
        pl.col("n_found").sum().alias("found"), pl.col("n_possible").sum().alias("possible")
    )
    check = good.join(overall, on=["program", "level"])
    error = check.select(
        (
            pl.col("enrichment")
            - (pl.col("n_found") / pl.col("n_possible")) / (pl.col("found") / pl.col("possible"))
        )
        .abs()
        .max()
    ).item()
    assert error < 0.00001
    exports = []
    for path in sorted(OUT.glob("*.png")):
        with Image.open(path) as image:
            assert image.mode == "P", path
        svg = path.with_suffix(".svg").read_text()
        assert "<text" in svg and "'Arial'" in svg
        pdf = path.with_suffix(".pdf").read_bytes()
        assert b"/FontFile2" in pdf and b"DejaVu" not in pdf
        exports.append(path.stem)
    assert len(exports) == 6
    curves = table("scope40_roc_curves")
    assert curves["name"].n_unique() == 30
    assert curves.group_by("name").agg(pl.struct("curve", "level").n_unique().alias("n"))["n"].eq(6).all()
    result = dict(
        settings=scores.select("alphabet", "ksize", "setting").n_unique(),
        alphabets=scores["alphabet"].n_unique(),
        scored_searches=sum(1 for line in (OUT / "tasks.txt").read_text().splitlines() if line.strip()),
        curve_series=30,
        unique_pairs=pairs.height,
        ploop_pairs=summary.height,
        motif_counts=counts,
        enrichment_formula_max_error=error,
        exports=exports,
        missing_original_examples=json.loads((OUT / "missing_original_examples.json").read_text()),
        shuffled_controls="not available",
    )
    (OUT / "validation.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
