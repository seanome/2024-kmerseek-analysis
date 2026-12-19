#!/usr/bin/env python3
"""Class agreement between aligned Pfam seed residues, for all 24 amino-acid alphabets.

Supplementary Figure 1 (SF1) support for the Figure 1 Results sentence on H/P encoding.
For each aligned pair and each alphabet:

* observed agreement: share of aligned positions (both residues standard) whose two
  residues fall in the same class;
* chance agreement: the share expected from the two sequences' class compositions alone,
  sum over classes of f_query(c) * f_target(c) (notebooks/hp_conservation_utils.py:194);
* Cohen's kappa: (observed - chance) / (1 - chance). 0 is the agreement expected by
  chance, 1 is every aligned position in the same class. Undefined when chance is 1.

The per-pair numbers come from hp_conservation_utils.pair_stats, the same function and
arguments (n_shuffle=1, its default random seed) that scripts/plot_suppfig1_24.py uses,
and means with 95% intervals from hp_conservation_utils.bootstrap_mean_ci (500
resamples, seed 0).

Three steps:

    # 1. per-pair statistics, every pair at every identity (run on Sherlock, not a laptop)
    python scripts/sf1_pfam_class_agreement.py pairs \
        --pairs 230_pfam_seed_pair_alignments.parquet --out sf1_pfam_pair_class_agreement.parquet
    # 2. tables: the 20-30% identity claim, by identity, and the entropy comparison
    python scripts/sf1_pfam_class_agreement.py summarise --per-pair sf1_pfam_pair_class_agreement.parquet
    # 3. the figure, from the table written in step 2
    python scripts/sf1_pfam_class_agreement.py figure

The pairs parquet is made by scripts/pfam_seed_pair_alignments.py from Pfam-A 38.2
Pfam-A.seed.gz (up to 6 random pairs per family, random seed 0).
"""

from __future__ import annotations

import argparse
import math
import re
import sys
import multiprocessing as mp
from pathlib import Path

import numpy as np
import polars as pl

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "notebooks"))
import hp_conservation_utils as hc  # noqa: E402

VALUES_24 = REPO / "tables/suppfig1_24_values.csv"
RS_SOURCE = REPO / "tables/suppfig1_alphabets_source.rs"
SWISSPROT_COUNTS = REPO / "tables/swissprot_2026_03_residue_counts.csv"
TABLE = REPO / "tables/sf1_pfam_class_agreement.csv"
TABLE_BY_IDENTITY = REPO / "tables/sf1_pfam_class_agreement_by_identity.csv"
TABLE_ENTROPY = REPO / "tables/sf1_alphabet_entropy_seed_length.csv"
FIG_STEM = REPO / "figures/sf1_pfam_class_agreement"
# Supplementary Fig. 1f: the per-identity panels, a second page after a-e
SFIG1_F_STEM = REPO / "figures/suppfig1_24_alphabets_f"
STANDARD = "ACDEFGHIKLMNPQRSTVWY"
MIN_COLS = 50  # aligned standard-residue positions, as in plot_suppfig1_24.py
ID_LO, ID_HI = 0.2, 0.3  # identity > 20% and <= 30%
ID_EDGES = [i / 10 for i in range(11)]  # 10-point identity bins, right-closed
REF_K = 7  # protein20 seed length used as the reference in the entropy table
ADDED = [
    "massspec18",
    "aro_hyd_chg_pol4",
    "aro_hyd_arg_chg_pol5",
    "hp_pbotc_1st_ed_hpc3",
    "cys2",
]


def check(ok: bool, msg: str) -> None:
    if not ok:
        raise SystemExit("STOP: " + msg)


def register_alphabets() -> list[str]:
    """Add the 5 alphabets hp_conservation_utils lacks, the same way plot_suppfig1_24 does.

    Returns all 24 names in the order of tables/suppfig1_24_values.csv, after checking
    that every alphabet's classes there match the classes used to score it.
    """
    source = RS_SOURCE.read_text()
    classes = {
        name.lower(): re.findall(r'"([A-Z]+)"', body)
        for name, body in re.findall(
            r"const (\w+)_CLUSTERS: &\[&str\] =\s*&\[(.*?)\];", source, re.S
        )
    }
    classes["hp_pbotc_1st_ed_hpc3"] = ["AFILMPVWY", "DEGHKNQRST", "C"]
    classes["cys2"] = ["C", "ADEFGHIKLMNPQRSTVWY"]
    for name in ADDED:
        check(sorted("".join(classes[name])) == sorted(STANDARD), f"{name} classes")
        hc.TABLES[name] = hc._table(classes[name])
        hc.SIZES[name] = len(classes[name])
    values = pl.read_csv(VALUES_24)
    names = values["alphabet"].to_list()
    check(len(set(names)) == 24, "expected 24 alphabets in suppfig1_24_values.csv")
    for name, cl in values.select("alphabet", "classes").iter_rows():
        tab = hc.TABLES[name]
        groups = {}
        for r in STANDARD:
            groups.setdefault(int(tab[ord(r)]), set()).add(r)
        check(
            {frozenset(g) for g in groups.values()}
            == {frozenset(c) for c in cl.split()},
            f"{name}: scoring table classes differ from suppfig1_24_values.csv",
        )
    return names


# ---------------------------------------------------------------------------
# 1. per-pair statistics
# ---------------------------------------------------------------------------
_NAMES: list[str] = []


def _init() -> None:
    global _NAMES
    _NAMES = register_alphabets()


def _chunk(rows: list[tuple[int, str, str]]) -> list[tuple]:
    out = []
    for pair_id, q, t in rows:
        for r in hc.pair_stats(q, t, alphabets=_NAMES, n_shuffle=1):
            out.append(
                (
                    pair_id,
                    r["alphabet"],
                    r["n_cols"],
                    r["agree"],
                    r["expected"],
                    r["kappa"],
                    r["longest_run"],
                )
            )
    return out


def cmd_pairs(a: argparse.Namespace) -> None:
    pairs = pl.read_parquet(a.pairs).with_row_index("pair_id")
    if a.limit:
        pairs = pairs.head(a.limit)
    rows = list(pairs.select("pair_id", "qaln", "taln").iter_rows())
    chunks = [rows[i : i + 500] for i in range(0, len(rows), 500)]
    print(
        f"{len(rows):,} pairs in {len(chunks)} chunks, {a.workers} workers", flush=True
    )
    # spawn, not fork: forking after polars has started its threads can deadlock (Linux).
    with mp.get_context("spawn").Pool(a.workers, initializer=_init) as pool:
        parts = []
        for i, part in enumerate(pool.imap(_chunk, chunks)):
            parts.extend(part)
            if i % 50 == 0:
                print(f"chunk {i + 1}/{len(chunks)}", flush=True)
    stats = pl.DataFrame(
        parts,
        schema={
            "pair_id": pl.UInt32,
            "alphabet": pl.String,
            "n_cols": pl.Int64,
            "observed_agreement": pl.Float64,
            "chance_agreement": pl.Float64,
            "kappa": pl.Float64,
            "longest_run": pl.Int64,
        },
        orient="row",
    )
    meta = pairs.select("pair_id", "family", "query", "target", "seqid_ali")
    out = meta.join(stats, on="pair_id", how="inner").sort("pair_id", "alphabet")
    check(out["alphabet"].n_unique() == 24, "not all 24 alphabets scored")
    out.write_parquet(a.out)
    print(f"wrote {a.out}: {out.height:,} rows, {out['pair_id'].n_unique():,} pairs")


# ---------------------------------------------------------------------------
# 2. tables
# ---------------------------------------------------------------------------
def summarise_group(g: pl.DataFrame) -> dict:
    """Means over pairs, with 500-resample bootstrap 95% intervals."""
    obs, ol, oh = hc.bootstrap_mean_ci(g["observed_agreement"].to_numpy())
    exp, el, eh = hc.bootstrap_mean_ci(g["chance_agreement"].to_numpy())
    kap = g["kappa"].to_numpy()
    k, kl, kh = hc.bootstrap_mean_ci(kap)
    return dict(
        n_pairs=g.height,
        n_kappa_defined=int(np.isfinite(kap).sum()),
        observed_agreement=obs,
        observed_agreement_lo=ol,
        observed_agreement_hi=oh,
        chance_agreement=exp,
        chance_agreement_lo=el,
        chance_agreement_hi=eh,
        kappa=k,
        kappa_lo=kl,
        kappa_hi=kh,
    )


def entropy_table(values: pl.DataFrame) -> pl.DataFrame:
    counts = dict(pl.read_csv(SWISSPROT_COUNTS).iter_rows())
    log2_n = math.log2(sum(counts.values()))
    rows = []
    for name, cl in values.select("alphabet", "classes").iter_rows():
        p = np.array([sum(counts[r] for r in c) for c in cl.split()], dtype=float)
        p /= p.sum()
        rows.append(
            dict(
                alphabet=name,
                n_letters=len(p),
                bits_sum_squares=-math.log2(float((p * p).sum())),
                bits_shannon=float(-(p * np.log2(p)).sum()),
            )
        )
    t = pl.DataFrame(rows)
    ref = t.filter(pl.col("alphabet") == "protein20").row(0, named=True)
    return t.with_columns(
        # k at which one chance match is expected in Swiss-Prot: ceil(log2 N / bits)
        (log2_n / pl.col("bits_sum_squares"))
        .ceil()
        .cast(pl.Int64)
        .alias("kstar_sum_squares"),
        (log2_n / pl.col("bits_shannon")).ceil().cast(pl.Int64).alias("kstar_shannon"),
        # k carrying as many bits as protein20 at k = 7
        (REF_K * ref["bits_sum_squares"] / pl.col("bits_sum_squares"))
        .ceil()
        .cast(pl.Int64)
        .alias("k_same_bits_as_protein20_k7_sum_squares"),
        (REF_K * ref["bits_shannon"] / pl.col("bits_shannon"))
        .ceil()
        .cast(pl.Int64)
        .alias("k_same_bits_as_protein20_k7_shannon"),
        pl.lit(log2_n).alias("log2_swissprot_residues"),
    )


def mean_identity_by_bin(kept: pl.DataFrame) -> pl.DataFrame:
    """Mean pair identity (0-1) in each 10-point bin and over all pairs, one row each.

    Pairs are counted once (protein20 rows), so the x position of a bin in the
    by-identity figure is the identity its pairs really have, not the bin's middle.
    """
    one = kept.filter(pl.col("alphabet") == "protein20")
    by_bin = (
        one.with_columns(
            pl.col("seqid_ali")
            .cut(ID_EDGES[1:-1], left_closed=False)
            .cast(pl.String)
            .alias("identity_bin")
        )
        .group_by("identity_bin")
        .agg(pl.col("seqid_ali").mean().alias("mean_identity"))
    )
    total = pl.DataFrame(
        {"identity_bin": ["all"], "mean_identity": [float(one["seqid_ali"].mean())]}
    )
    return pl.concat([by_bin, total])


def cmd_summarise(a: argparse.Namespace) -> None:
    names = register_alphabets()
    values = pl.read_csv(VALUES_24)
    per = pl.read_parquet(a.per_pair)
    n_all = per["pair_id"].n_unique()
    kept = per.filter(pl.col("n_cols") >= MIN_COLS)
    claim = kept.filter((pl.col("seqid_ali") > ID_LO) & (pl.col("seqid_ali") <= ID_HI))
    print(f"pairs scored: {n_all:,}")
    print(f"  >= {MIN_COLS} aligned positions: {kept['pair_id'].n_unique():,}")
    print(
        f"  and identity > {ID_LO:.0%}, <= {ID_HI:.0%}: {claim['pair_id'].n_unique():,}"
    )
    print(
        f"  identity filter alone: "
        f"{per.filter((pl.col('seqid_ali') > ID_LO) & (pl.col('seqid_ali') <= ID_HI))['pair_id'].n_unique():,}"
    )

    meta = values.select("alphabet", "n_letters", "classes", "kstar")
    rows = []
    for name in names:
        g = claim.filter(pl.col("alphabet") == name)
        ks = meta.filter(pl.col("alphabet") == name)["kstar"][0]
        reach = int((g["longest_run"] >= ks).sum())
        rows.append(
            dict(alphabet=name, **summarise_group(g), kstar=ks, n_reach_kstar=reach)
        )
    table = meta.drop("kstar").join(pl.DataFrame(rows), on="alphabet")
    cols = [
        "alphabet",
        "n_letters",
        "classes",
        "n_pairs",
        "n_kappa_defined",
        "observed_agreement",
        "chance_agreement",
        "kappa",
        "kappa_lo",
        "kappa_hi",
    ]
    table = table.select(cols + [c for c in table.columns if c not in cols])
    table.write_csv(TABLE)
    print(f"wrote {TABLE}")

    # Compare with the existing figure table.
    old = values.select(
        "alphabet",
        "pfam_n_pairs",
        "pfam_n_kappa",
        "pfam_kappa",
        "pfam_kappa_lo",
        "pfam_kappa_hi",
        "pfam_n_reach_kstar",
    )
    cmp = table.join(old, on="alphabet").with_columns(
        (pl.col("kappa") - pl.col("pfam_kappa")).alias("d_kappa"),
        (pl.col("kappa_lo") - pl.col("pfam_kappa_lo")).alias("d_lo"),
        (pl.col("kappa_hi") - pl.col("pfam_kappa_hi")).alias("d_hi"),
    )
    with pl.Config(tbl_rows=30, tbl_cols=20, tbl_width_chars=250):
        print(
            cmp.select(
                "alphabet",
                "n_pairs",
                "pfam_n_pairs",
                "n_kappa_defined",
                "pfam_n_kappa",
                "kappa",
                "pfam_kappa",
                "d_kappa",
                "d_lo",
                "d_hi",
                "n_reach_kstar",
                "pfam_n_reach_kstar",
            )
        )

    # Every identity level, 10-point bins, plus all pairs together.
    binned = kept.with_columns(
        pl.col("seqid_ali")
        .cut(ID_EDGES[1:-1], left_closed=False)
        .cast(pl.String)
        .alias("identity_bin")
    )
    rows = []
    for (b, name), g in sorted(binned.group_by("identity_bin", "alphabet")):
        rows.append(dict(identity_bin=b, alphabet=name, **summarise_group(g)))
    for name in names:
        rows.append(
            dict(
                identity_bin="all",
                alphabet=name,
                **summarise_group(kept.filter(pl.col("alphabet") == name)),
            )
        )
    pl.DataFrame(rows).join(
        mean_identity_by_bin(kept), on="identity_bin", how="left"
    ).write_csv(TABLE_BY_IDENTITY)
    print(f"wrote {TABLE_BY_IDENTITY}")

    ent = entropy_table(values)
    ent.write_csv(TABLE_ENTROPY)
    print(f"wrote {TABLE_ENTROPY}")

    if a.check_19:
        cross_check_19(per, Path(a.check_19))


def cross_check_19(per: pl.DataFrame, path: Path) -> None:
    """Per-pair values against notebook 230's own table (19 alphabets, same pairs)."""
    old = pl.read_parquet(path).select(
        "query", "target", "family", "alphabet", "n_cols", "agree", "expected", "kappa"
    )
    j = per.join(old, on=["family", "query", "target", "alphabet"], how="inner")
    print(
        f"cross-check vs {path.name}: {j.height:,} matched rows "
        f"({old.height:,} in that file)"
    )
    for col_new, col_old in [
        ("n_cols", "n_cols"),
        ("observed_agreement", "agree"),
        ("chance_agreement", "expected"),
        ("kappa", "kappa"),
    ]:
        d = (j[col_new].cast(pl.Float64) - j[col_old].cast(pl.Float64)).abs()
        print(f"  {col_new}: max |difference| {d.max()}")


# ---------------------------------------------------------------------------
# 3. figure
# ---------------------------------------------------------------------------
def cmd_figure(a: argparse.Namespace) -> None:
    sys.path.insert(0, str(REPO / "scripts"))
    import sf1_pfam_class_agreement_figure as fig

    main = pl.read_csv(a.table)
    fig.draw(main, Path(a.stem))
    by_id = pl.read_csv(a.table_by_identity)
    fig.draw_by_identity(by_id, main, Path(a.stem_by_identity))
    pair = REPO / "tables/sf1_ced9_bcl2_pfam_pair.csv"
    fig.draw_vs_identity(
        by_id,
        Path(str(FIG_STEM) + "_vs_identity"),
        pl.read_csv(pair) if pair.exists() else None,
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("pairs")
    p.add_argument("--pairs", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--limit", type=int, default=0)
    p.set_defaults(func=cmd_pairs)
    s = sub.add_parser("summarise")
    s.add_argument("--per-pair", required=True)
    s.add_argument("--check-19", default="", help="notebook 230's per-pair table")
    s.set_defaults(func=cmd_summarise)
    f = sub.add_parser("figure")
    f.add_argument("--table", default=str(TABLE))
    f.add_argument("--stem", default=str(FIG_STEM))
    f.add_argument("--table-by-identity", default=str(TABLE_BY_IDENTITY))
    f.add_argument("--stem-by-identity", default=str(SFIG1_F_STEM))
    f.set_defaults(func=cmd_figure)
    a = ap.parse_args()
    a.func(a)


if __name__ == "__main__":
    main()
