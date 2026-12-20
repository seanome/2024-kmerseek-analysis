"""Rebuild PR 230's figures with 0.6 data, using its original drawing functions."""

import argparse
import gzip
import hashlib
import importlib
import json
import sys
from pathlib import Path

import polars as pl

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(REPO / "notebooks"))
OUT = REPO / "docs/scope40-v060"
VERSION = "0.6.0"

# Keep the original SVG/PNG exports and also supply a submission-ready PDF.
import pubfig

_original_save = pubfig.save


def save_formats(fig, stem, formats=("svg", "png", "pdf")):
    _original_save(fig, stem, formats=formats)
    # These are categorical plots; antialiasing can exceed pubfig's colour limit.
    if "png" in formats:
        from PIL import Image

        path = Path(stem).with_suffix(".png")
        with Image.open(path) as image:
            dpi = image.info.get("dpi")
            palette = image.convert("RGBA").quantize(256, method=Image.Quantize.FASTOCTREE)
        palette.save(path, optimize=True, **({"dpi": dpi} if dpi else {}))


pubfig.save = save_formats


def aggregate():
    m = importlib.import_module("scope40_tools_and_kmerseek_settings")
    m.VERSION = VERSION
    m.FIGURE = OUT / "scope40_tools_and_kmerseek_settings"
    old = pl.read_csv(m.TABLE, separator="\t", infer_schema_length=None)
    with gzip.open(OUT / "settings.tsv.gz", "rb") as f:
        settings = pl.read_csv(f.read(), separator="\t", infer_schema_length=None)
    assert settings.height == 1696 * 3
    rows = []
    for r in settings.iter_rows(named=True):
        rows.append(
            dict(
                kind=f"kmerseek {VERSION}",
                name="kmerseek",
                input="sequence",
                alphabet=r["alphabet"],
                ksize=r["ksize"],
                setting=r["setting"],
                ranked_by=r["score"],
                level=r["level"],
                n_queries=r["n_queries_ref"],
                sensitivity=r["auc_ref_db"],
                paper_file=None,
            )
        )
    km = pl.DataFrame(rows, schema=old.schema)
    t = pl.concat([old.filter(pl.col("kind") == "other tool"), km])
    t.write_csv(OUT / "scope40_tools_and_kmerseek_settings.tsv", separator="\t")
    for level in ("family", "superfamily"):
        m.draw(t, level)


def collect_curves(inputs):
    import tempfile

    m = importlib.import_module("scope40_roc_curves")
    selected = json.loads((OUT / "selections.json").read_text())["curves"]
    m.TABLE = OUT / "scope40_roc_curves.tsv"
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        for name in list(m.TOOLS) + ["kmerseek." + s for s in selected]:
            source = inputs / ("curves" if name.startswith("kmerseek.") else "tools")
            for suffix in (".per_query.parquet", ".precision_recall.tsv"):
                path = source / (name + suffix)
                assert path.exists(), path
                (tmp / path.name).symlink_to(path)
        m.collect(tmp, REPO / "data/tea_scope40_rocx_files")
    # Check independently against the aggregate family AUC; the trapezoid differs
    # from a mean by at most one endpoint divided by twice the query count.
    ref = m.read_rocx(REPO / "data/tea_scope40_rocx_files/foldseek.rocx")["NAME"]
    with gzip.open(OUT / "settings.tsv.gz", "rb") as f:
        scores = pl.read_csv(f.read(), separator="\t", infer_schema_length=None)
    checks = []
    for setting in selected:
        alphabet, k, penalty = setting.split(".", 2)
        d = pl.read_parquet(inputs / "curves" / f"kmerseek.{setting}.per_query.parquet")
        d = d.filter(pl.col("query").is_in(ref.implode()))
        assert d.height == d["query"].n_unique() == 5713
        mean = (d["tp_family"] / d["famn"]).mean()
        expected = scores.filter(
            (pl.col("alphabet") == alphabet)
            & (pl.col("ksize") == int(k[1:]))
            & (pl.col("setting") == penalty)
            & (pl.col("level") == "family")
        )["auc_ref_db"].item()
        assert abs(mean - expected) < 0.0002, (setting, mean, expected)
        checks.append(dict(setting=setting, mean=mean, aggregate_auc=expected, difference=mean - expected))
    pl.DataFrame(checks).write_csv(OUT / "family_score_checks.tsv", separator="\t")


def collect_classes(inputs, domains):
    m = importlib.import_module("scope40_class_enrichment")
    dom = m.read_domains(domains)
    possible = m.possible_pairs(dom)
    selected = json.loads((OUT / "selections.json").read_text())["curves"]
    old = pl.read_csv(REPO / "tables/scope40_class_enrichment.tsv", separator="\t", infer_schema_length=None)
    frames = []
    for setting in selected:
        name = "kmerseek." + setting
        found, total = m.found_pairs(inputs / "curves" / (name + ".true_pairs.parquet"), dom)
        t = possible.join(found, on=["class", "level"], how="left").with_columns(
            pl.col("n_found").fill_null(0)
        )
        assert (t["n_found"] <= t["n_possible"]).all()
        assert t.filter(pl.col("level") == "all")["n_found"].sum() == total
        t = t.with_columns(
            pl.col("n_found").sum().over("level").alias("total_found"),
            pl.col("n_possible").sum().over("level").alias("total_possible"),
        )
        t = t.with_columns(
            pl.when(pl.col("n_possible") > 0)
            .then(pl.col("n_found") / pl.col("n_possible"))
            .alias("share_found"),
            pl.when(pl.col("total_found") > 0)
            .then(pl.col("n_found") / pl.col("total_found"))
            .alias("share_of_program"),
            (pl.col("n_possible") / pl.col("total_possible")).alias("share_of_possible"),
        )
        t = t.with_columns(
            pl.when(pl.col("n_possible") > 0)
            .then(pl.col("share_of_program") / pl.col("share_of_possible"))
            .alias("enrichment")
        )
        alphabet, k, penalty = setting.split(".", 2)
        t = t.with_columns(
            program=pl.lit(name),
            tool=pl.lit("kmerseek"),
            alphabet=pl.lit(alphabet),
            k=pl.lit(int(k[1:])),
            setting=pl.lit(penalty),
            is_alphabet_best_at_superfamily=pl.lit(True),
            shown_for_alphabet=pl.lit(True),
        )
        frames.append(t.select(old.columns).cast(old.schema))
    tools = old.filter(pl.col("tool") != "kmerseek")
    table = pl.concat([tools, *frames])
    assert table.height == 30 * 7 * 4
    table.write_csv(OUT / "scope40_class_enrichment.tsv", separator="\t")


def collect_pairs(inputs, fasta):
    m = importlib.import_module("scope40_roc_curves")
    selected = json.loads((OUT / "selections.json").read_text())["only_pairs"]
    by_tools = (
        pl.concat([pl.read_parquet(inputs / "tools" / f"{n}.true_pairs.parquet") for n in m.TOOLS])
        .select("query", "target")
        .unique()
    )
    frames = []
    for setting in selected:
        t = pl.read_parquet(inputs / "curves" / f"kmerseek.{setting}.true_pairs.parquet")
        assert t.select("query", "target").is_duplicated().sum() == 0
        frames.append(
            t.join(by_tools, on=["query", "target"], how="anti").with_columns(
                setting=pl.lit(setting), alphabet=pl.lit(setting.split(".")[0])
            )
        )
    detail = (
        pl.concat(frames)
        .group_by("query", "target", "label")
        .agg(
            pl.col("setting").n_unique().alias("n_settings"),
            pl.col("alphabet").n_unique().alias("n_alphabets"),
            pl.col("setting").sort().str.join(";").alias("settings"),
        )
    )
    records = {}
    for line in fasta.read_text().splitlines():
        if line.startswith(">"):
            fields = line[1:].split(" ", 3)
            name = fields[0]
            records[name] = {
                "id": name,
                "sccs": fields[1],
                "desc": fields[3] if len(fields) > 3 else "",
                "sequence": "",
            }
        else:
            records[name]["sequence"] += line.strip()
    meta = pl.DataFrame(
        [dict(id=k, sccs=r["sccs"], desc=r["desc"], length=len(r["sequence"])) for k, r in records.items()]
    )
    for col, prefix in [("query", "q"), ("target", "t")]:
        detail = detail.join(
            meta.rename(
                {"id": col, "sccs": prefix + "_sccs", "desc": prefix + "_desc", "length": prefix + "_len"}
            ),
            on=col,
        )
    detail = detail.with_columns(
        pl.col("q_sccs").str.slice(0, 1).alias("class"),
        pl.col("q_sccs").str.split(".").list.slice(0, 3).list.join(".").alias("superfamily"),
    )
    # Compare score thresholds directly so tied true/false hits are not given arbitrary ranks.
    sys.path.insert(0, str(REPO / "nextflow-runs/scope40-hitlists/bin"))
    scoring = importlib.import_module("scope40_curves")
    domains = pl.DataFrame({"domain_id": list(records), "scop_id": [r["sccs"] for r in records.values()]})
    domains.write_csv(OUT / "scope_domains.tsv", separator="\t")
    dom = scoring.domain_table(OUT / "scope_domains.tsv")
    fs = scoring.label(
        scoring.read_hits(
            inputs / "foldseek.default.real.hits.tsv.gz",
            "bits",
            ["query", "target", "bits", "evalue"],
            dom,
            True,
            True,
        ),
        dom,
    )
    ids = dom.select("idx", "domain_id")
    fs = fs.join(ids.rename({"idx": "q", "domain_id": "query"}), on="q").join(
        ids.rename({"idx": "t", "domain_id": "target"}), on="t"
    )
    cutoff = (
        fs.filter(pl.col("label") == 0)
        .group_by("query")
        .agg(pl.col("score").max().alias("fs_first_fp_score"))
    )
    detail = detail.join(
        fs.select("query", "target", pl.col("score").alias("fs_score")), on=["query", "target"], how="left"
    ).join(cutoff, on="query", how="left")
    assert detail.filter(
        pl.col("fs_score").is_not_null()
        & ((pl.col("fs_score") > pl.col("fs_first_fp_score")) | pl.col("fs_first_fp_score").is_null())
    ).is_empty()
    detail = detail.sort("query", "target")
    detail.write_csv(OUT / "scope40_kmerseek_only_pairs_detail.tsv", separator="\t")
    sf = (
        dom.select(pl.col("domain_id").alias("query"), "superfamily")
        .join(detail.select("query", "target"), on="query", how="left")
        .group_by("superfamily")
        .agg(pl.col("target").count().alias("real_only"))
        .with_columns(pl.lit(None, dtype=pl.Int64).alias("shuffled_only"))
    )
    sf.write_csv(OUT / "scope40_kmerseek_only_pairs_by_superfamily.tsv", separator="\t")
    return detail


def collect_motifs(fasta):
    m = importlib.import_module("scope40_ploop_shared_kmers")
    pairs = pl.read_csv(
        OUT / "scope40_kmerseek_only_pairs_detail.tsv", separator="\t", infer_schema_length=None
    )
    n = pairs.filter(pl.col("superfamily") == "c.37.1").height
    sys.argv = [
        str(m.__file__),
        "--fasta",
        str(fasta),
        "--pairs",
        str(OUT / "scope40_kmerseek_only_pairs_detail.tsv"),
        "--outdir",
        str(OUT),
        "--expected-count",
        str(n),
    ]
    m.main()


def draw_all():
    m = importlib.import_module("scope40_roc_curves")
    m.KMERSEEK = {"kmerseek": f"kmerseek {VERSION}"}
    m.FIGURE = OUT / "scope40_roc_curves"
    m.draw(pl.read_csv(OUT / "scope40_roc_curves.tsv", separator="\t"))
    m = importlib.import_module("scope40_class_enrichment_figure")
    m.VERSION = VERSION
    m.TABLE = OUT / "scope40_class_enrichment.tsv"
    m.FIGURE = OUT / "scope40_class_enrichment"
    m.main()
    m = importlib.import_module("scope40_kmerseek_only_pairs_where")
    m.FIGURE = OUT / "scope40_kmerseek_only_pairs_where"
    detail = pl.read_csv(
        OUT / "scope40_kmerseek_only_pairs_detail.tsv", separator="\t", infer_schema_length=None
    )
    sf = pl.read_csv(
        OUT / "scope40_kmerseek_only_pairs_by_superfamily.tsv", separator="\t", infer_schema_length=None
    )
    real = dict(detail.group_by("n_alphabets").len().sort("n_alphabets").iter_rows())
    counts = {}
    for lv in m.LEVELS:
        d = detail.filter(pl.col("label") == lv)
        counts[lv] = dict(
            not_reported=d["fs_score"].null_count(),
            below=d.filter(pl.col("fs_score") < pl.col("fs_first_fp_score")).height,
            above=d.filter(pl.col("fs_score") == pl.col("fs_first_fp_score")).height,
        )
        assert sum(counts[lv].values()) == d.height
    names = dict(
        pl.read_csv(m.NAMES, separator="\t", quote_char=None).select("superfamily", "name").iter_rows()
    )
    missing = set(sf.sort("real_only", descending=True).head(m.N_TOP)["superfamily"]) - set(names)
    assert not missing, missing
    m.draw(sf, real, counts, sum(d["above"] for d in counts.values()), names, shuffled_available=False)
    m = importlib.import_module("scope40_ploop_shared_kmers_figure")
    m.FIGURE = OUT / "scope40_ploop_shared_kmers"
    summary = pl.read_csv(OUT / "scope40_ploop_pairs_summary.tsv", separator="\t", infer_schema_length=None)
    kmers = pl.read_csv(OUT / "scope40_ploop_shared_kmers.tsv", separator="\t", infer_schema_length=None)
    present = set(summary.select("query", "target").iter_rows())
    missing = [(q, t) for q, t, _ in m.EXAMPLES if (q, t) not in present]
    (OUT / "missing_original_examples.json").write_text(json.dumps(missing, indent=2) + "\n")
    reference = pl.read_csv(
        REPO / "tables/scope40_ploop_pairs_summary.tsv", separator="\t", infer_schema_length=None
    )
    m.draw(summary, kmers, expected=None, example_reference=reference)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--aggregate-only", action="store_true")
    ap.add_argument("--inputs", type=Path)
    ap.add_argument(
        "--fasta",
        type=Path,
        default=Path.home() / "data/scope/astral-scopedom-seqres-gd-sel-gs-bib-40-2.08.fa",
    )
    args = ap.parse_args()
    if args.inputs:
        raw = args.inputs / "scope40_v060_auc.tsv"
        digest = hashlib.sha256(raw.read_bytes()).hexdigest()
        assert digest == "71d51f367481d1c46648fc3fef536c849dee5baa34a7a433265677e56e2d10e4", digest
        manifest = {
            "aggregate_sha256": digest,
            "figure_source_commit": "ff7d1ad265ebd4848eda84c3e3502b788b4acf4b",
            "search_image": "olgabot/kmerseek:0.6.0-rc1-py",
            "binary_version": "0.6.0",
            "scoring_job": "56234742",
            "exact_scoring_correction_job": "56235967",
            "fasta_sha256": hashlib.sha256(args.fasta.read_bytes()).hexdigest(),
            "shuffled_controls": "unavailable",
            "inputs": {},
        }
        for path in sorted(args.inputs.rglob("*")):
            if path.is_file() and not (path.parent.name == "tools" and path.name.startswith("kmerseek")):
                manifest["inputs"][str(path.relative_to(args.inputs))] = hashlib.sha256(
                    path.read_bytes()
                ).hexdigest()
        (OUT / "provenance.json").write_text(json.dumps(manifest, indent=2) + "\n")
    aggregate()
    if not args.aggregate_only:
        if args.inputs:
            collect_curves(args.inputs)
            collect_pairs(args.inputs, args.fasta)
            collect_classes(args.inputs, OUT / "scope_domains.tsv")
            collect_motifs(args.fasta)
        draw_all()


if __name__ == "__main__":
    main()
