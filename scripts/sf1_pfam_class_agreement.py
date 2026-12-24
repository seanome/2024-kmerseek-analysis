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
resamples of pairs, seed 0), the method of panel d of the older figures/SuppFig1.pdf. Up to 6
pairs come from one Pfam family, so kappa also gets an interval from resampling whole
families (cluster_bootstrap_mean_ci, kappa_family_lo/hi), which is wider.

Observed and chance agreement are averaged over the same pairs as kappa: the pairs where
kappa is defined (chance < 1). Only cys2 has many pairs without a cysteine, where
chance is 1 and kappa is undefined; n_pairs counts all pairs, n_kappa_defined the ones
averaged. The kappa column is the mean of each pair's kappa, which is not the kappa of
the mean observed and mean chance shares. The two agree within 0.004 for every alphabet
but cys2: a cys2 pair with a cysteine in one sequence only has observed = chance, so
kappa exactly 0 (n_kappa_zero), and pulls the mean down. n_kappa_zero tests == 0 on
floats: exact for cys2, but by rounding it misses one pair each for hp_lehninger2 (7, not 6)
and hp_kyte_doolittle2 (5, not 4) over all pairs. kappa_nonzero is the mean over
the other pairs; for cys2 those are the pairs where both sequences have a cysteine.

Known limit, kept as notebook 230 has it: scripts/pfam_seed_pair_alignments.py scores a
column where both seed rows hold a lowercase insert residue as aligned. 305 of the
37,085 pairs at 20-30% identity have such columns; leaving them out moves mean kappa by
less than 0.0001 for every alphabet (measured in the second code review, 2026-12-19).

Three steps:

    # 1. per-pair statistics, every pair at every identity (run on Sherlock, not a laptop)
    python scripts/sf1_pfam_class_agreement.py pairs \
        --pairs 230_pfam_seed_pair_alignments.parquet --out sf1_pfam_pair_class_agreement.parquet
    # 2. tables: the 20-30% identity claim, by identity, and the entropy comparison
    python scripts/sf1_pfam_class_agreement.py summarise --per-pair sf1_pfam_pair_class_agreement.parquet \
        --check-19 230_pfam_seed_pair_class_agreement.parquet
    # 3. the figures, from the tables written in step 2, into a folder of your own
    python scripts/sf1_pfam_class_agreement.py figure --stem /tmp/sf1/sf1_pfam_class_agreement

Figure 1c has its own table, from the same per-pair parquet:

    python scripts/sf1_pfam_class_agreement.py runs --per-pair sf1_pfam_pair_class_agreement.parquet

It compares the file's sha256 with the committed run's (below) and stops if they differ. That
compares bytes, not rows. Of the polars versions tried, 1.31.0, 1.33.0 and 1.34.0 write the
committed bytes; 1.22.0, 1.24.0 and 1.27.1 write the same rows in other bytes, and so can reading
the file and writing it again. Such a file is refused.

The committed figures/sf1_pfam_class_agreement.* and figures/suppfig1_24_alphabets_f.* are
older drawings, kept as they are: the same values, but with cys2 among the 2-3 letter
alphabets. Step 3 now draws cys2 last, in a group named "control".

The pairs parquet is made by scripts/pfam_seed_pair_alignments.py from Pfam-A 38.2
Pfam-A.seed.gz (up to 6 random pairs per family, random seed 0).

The committed tables come from Sherlock job 56446214 (2026-12-18), run with an earlier
version of this script; its per-pair parquet is 70.7 MB, sha256
cb424180a07d565ed344e01ac9ec037d4c0679ea6727276058bfc26bc0cdde64. `pairs` at
this version gives identical rows on the first 2,000 pairs, and `summarise` at this
version rebuilds all three tables byte for byte from that parquet.
"""

from __future__ import annotations

import argparse
import hashlib
import math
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
TABLE_RUNS = REPO / "tables/fig1c_pairs_with_run_by_identity.tsv"
TABLE_RUNS_FAMILIES = REPO / "tables/fig1c_family_intervals.tsv"
KSIZES = REPO / "tables/ksizes_to_test_24_alphabets.tsv"
PER_PAIR_SHA256 = "cb424180a07d565ed344e01ac9ec037d4c0679ea6727276058bfc26bc0cdde64"
RUN_ALPHABETS = ["protein20", "dayhoff6", "hp_lehninger2"]  # the three of Figure 1c
# Panel f of the older figures/SuppFig1.pdf: the per-identity panels, a second page after a-e
SFIG1_F_STEM = REPO / "figures/suppfig1_24_alphabets_f"
STANDARD = "ACDEFGHIKLMNPQRSTVWY"
MIN_COLS = 50  # aligned standard-residue positions, as in plot_suppfig1_24.py
ID_LO, ID_HI = 0.2, 0.3  # identity > 20% and <= 30%
EXPECTED_KEPT = 148_482  # pairs with >= 50 positions in the Pfam-A 38.2 sample (seed 0)
TOL = 1e-5  # suppfig1_19_values.csv keeps 5 decimals, so its kappa values differ by up to 5e-6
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
    sys.path.insert(0, str(REPO / "scripts"))
    import plot_suppfig1_24 as s1

    # every class read from the alphabets.rs snapshot, none typed by hand
    classes = s1.source_classes(RS_SOURCE.read_text())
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
    # Check the alphabets here first: a Pool whose initializer raises restarts its
    # workers forever, so a failed check inside _init would hang until walltime.
    register_alphabets()
    pairs = pl.read_parquet(a.pairs).with_row_index("pair_id")
    if a.limit:
        pairs = pairs.head(a.limit)
    # read every column the output needs before scoring, so a missing one fails now
    meta = pairs.select("pair_id", "family", "query", "target", "seqid_ali")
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
    out = meta.join(stats, on="pair_id", how="inner").sort("pair_id", "alphabet")
    check(out["alphabet"].n_unique() == 24, "not all 24 alphabets scored")
    out.write_parquet(a.out)
    print(f"wrote {a.out}: {out.height:,} rows, {out['pair_id'].n_unique():,} pairs")


# ---------------------------------------------------------------------------
# 2. tables
# ---------------------------------------------------------------------------
def summarise_group(g: pl.DataFrame) -> dict:
    """Means over the pairs where kappa is defined, with bootstrap 95% intervals.

    Observed, chance and kappa use the same pairs. kappa is the mean of each pair's
    kappa, not (mean observed - mean chance) / (1 - mean chance); see the module
    docstring for why the two differ for cys2. Intervals resample pairs (500, seed 0);
    kappa also gets one resampling whole Pfam families.
    """
    d = g.filter(pl.col("kappa").is_not_null() & pl.col("kappa").is_not_nan())
    obs, ol, oh = hc.bootstrap_mean_ci(d["observed_agreement"].to_numpy())
    exp, el, eh = hc.bootstrap_mean_ci(d["chance_agreement"].to_numpy())
    kap = d["kappa"].to_numpy()
    k, kl, kh = hc.bootstrap_mean_ci(kap)
    _, fl, fh = hc.cluster_bootstrap_mean_ci(kap, d["family"].to_list(), n_boot=500)
    return dict(
        n_pairs=g.height,
        n_kappa_defined=d.height,
        observed_agreement=obs,
        observed_agreement_lo=ol,
        observed_agreement_hi=oh,
        chance_agreement=exp,
        chance_agreement_lo=el,
        chance_agreement_hi=eh,
        kappa=k,
        kappa_lo=kl,
        kappa_hi=kh,
        kappa_family_lo=fl,
        kappa_family_hi=fh,
        n_kappa_zero=int((kap == 0).sum()),
        kappa_nonzero=float(kap[kap != 0].mean()) if (kap != 0).any() else math.nan,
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
        # round first: 7 * b / b can come out 7.000000000000001, and ceil would give 8
        (REF_K * ref["bits_sum_squares"] / pl.col("bits_sum_squares"))
        .round(9)
        .ceil()
        .cast(pl.Int64)
        .alias("k_same_bits_as_protein20_k7_sum_squares"),
        (REF_K * ref["bits_shannon"] / pl.col("bits_shannon"))
        .round(9)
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

    if a.check_19:
        cross_check_19(per, Path(a.check_19))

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

    # Compare with the existing figure table, and stop before writing anything if the
    # pairs, the kappa means or the seed-reach counts differ (a trial run on a subset
    # must not replace the committed tables).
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
    check(cmp.height == 24, f"{cmp.height} alphabets matched the saved table, not 24")
    compared = [
        "n_pairs",
        "pfam_n_pairs",
        "n_kappa_defined",
        "pfam_n_kappa",
        "n_reach_kstar",
        "pfam_n_reach_kstar",
        "d_kappa",
        "d_lo",
        "d_hi",
    ]
    # a missing or NaN value must not count as a match (polars all() and max() skip them)
    check(
        cmp.select(compared).null_count().sum_horizontal().item() == 0
        and not cmp.select(pl.col("d_kappa", "d_lo", "d_hi").is_nan().any())
        .sum_horizontal()
        .item(),
        "a value is missing or NaN in the comparison with suppfig1_24_values.csv",
    )
    check(
        (cmp["n_pairs"] == cmp["pfam_n_pairs"]).all()
        and (cmp["n_kappa_defined"] == cmp["pfam_n_kappa"]).all()
        and (cmp["n_reach_kstar"] == cmp["pfam_n_reach_kstar"]).all(),
        "pair, defined-kappa or seed-reach counts differ from suppfig1_24_values.csv",
    )
    worst = cmp.select(
        pl.max_horizontal(pl.col("d_kappa", "d_lo", "d_hi").abs()).max()
    ).item()
    check(worst <= TOL, f"kappa or its interval differs by {worst:.2g} > {TOL}")
    n_kept = kept["pair_id"].n_unique()
    check(
        n_kept == EXPECTED_KEPT,
        f"{n_kept:,} pairs with >= {MIN_COLS} positions, expected {EXPECTED_KEPT:,} "
        "(the whole Pfam-A 38.2 sample); a subset must not replace the tables",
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
    by_id = pl.DataFrame(rows).join(
        mean_identity_by_bin(kept), on="identity_bin", how="left"
    )
    check(
        by_id.height == 11 * 24 and by_id["identity_bin"].n_unique() == 11,
        f"expected 10 identity bins + all for 24 alphabets, got {by_id.height} rows",
    )
    check(by_id["mean_identity"].null_count() == 0, "a bin has no mean identity")
    claim_rows = by_id.filter(pl.col("identity_bin") == "(0.2, 0.3]").drop(
        "identity_bin", "mean_identity"
    )
    check(
        claim_rows.sort("alphabet").equals(
            table.select(claim_rows.columns).sort("alphabet")
        ),
        "the >20-30% bin differs from the claim table",
    )
    ent = entropy_table(values)

    # every check has passed: write the three tables together
    out_dir = Path(a.tables_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for t, path in [(table, TABLE), (by_id, TABLE_BY_IDENTITY), (ent, TABLE_ENTROPY)]:
        t.write_csv(out_dir / path.name)
        print(f"wrote {out_dir / path.name}")


def cross_check_19(per: pl.DataFrame, path: Path) -> None:
    """Stop unless every per-pair value equals notebook 230's (19 alphabets, same pairs).

    Old columns are renamed before the join, so no name is shared; NaN must sit in the
    same rows on both sides (polars max() would skip a NaN on one side only).
    """
    pairs = [
        ("n_cols", "n_cols"),
        ("observed_agreement", "agree"),
        ("chance_agreement", "expected"),
        ("kappa", "kappa"),
        ("longest_run", "longest_run"),
    ]
    old = (
        pl.read_parquet(path)
        .select("query", "target", "family", "alphabet", *[o for _, o in pairs])
        .rename({o: f"{o}_230" for _, o in pairs})
    )
    j = per.join(old, on=["family", "query", "target", "alphabet"], how="inner")
    print(
        f"cross-check vs {path.name}: {j.height:,} matched rows "
        f"({old.height:,} in that file)"
    )
    check(j.height == old.height, "not every notebook 230 row found a match")
    for new, o in pairs:
        x = j[new].cast(pl.Float64).to_numpy()
        y = j[f"{o}_230"].cast(pl.Float64).to_numpy()
        nan_mismatch = int((np.isnan(x) != np.isnan(y)).sum())
        both = ~np.isnan(x) & ~np.isnan(y)
        worst = float(np.abs(x[both] - y[both]).max()) if both.any() else 0.0
        print(
            f"  {new} vs {o}: max |difference| {worst}, "
            f"NaN on one side only: {nan_mismatch}, NaN on both: {int((~both).sum() - nan_mismatch)}"
        )
        check(nan_mismatch == 0 and worst == 0.0, f"{new} differs from notebook 230")


# ---------------------------------------------------------------------------
# Figure 1c: pairs with a run of at least k positions in the same class
# ---------------------------------------------------------------------------
def cmd_runs(a: argparse.Namespace) -> None:
    """Share of pairs whose longest run of consecutive aligned positions in the same class
    is at least k, per identity bin, for every k to test of three alphabets.

    The denominator is every pair in the bin with at least MIN_COLS aligned positions.

    Wilson's intervals count pairs as independent, but up to six come from one family. A second
    table, TABLE_RUNS_FAMILIES, has the intervals from resampling whole families instead, and
    how many times as wide they are.
    """
    sys.path.insert(0, str(REPO / "scripts"))
    from plot_suppfig1_24 import wilson

    digest = hashlib.sha256(Path(a.per_pair).read_bytes()).hexdigest()
    check(
        digest == PER_PAIR_SHA256,
        f"{a.per_pair} has sha256 {digest}, and the committed run's per-pair table has {PER_PAIR_SHA256}. "
        "Bytes are compared, so the same rows written by another polars version are refused too: use the committed run's file",
    )
    kept = (
        pl.read_parquet(a.per_pair)
        .filter(
            (pl.col("n_cols") >= MIN_COLS) & pl.col("alphabet").is_in(RUN_ALPHABETS)
        )
        .with_columns(
            pl.col("seqid_ali")
            .cut(ID_EDGES[1:-1], left_closed=False)
            .cast(pl.String)
            .alias("identity_bin")
        )
    )
    check(kept["longest_run"].null_count() == 0, "a pair has no longest run")
    saved = (
        pl.read_csv(TABLE_BY_IDENTITY)
        .filter(
            (pl.col("identity_bin") != "all") & pl.col("alphabet").is_in(RUN_ALPHABETS)
        )
        .select("identity_bin", "alphabet", "mean_identity", "n_pairs")
    )
    counts = kept.group_by("identity_bin", "alphabet").agg(pl.len().alias("n"))
    both = saved.join(
        counts, on=["identity_bin", "alphabet"], how="full", coalesce=True
    )
    check(
        both.height == 30
        and both.null_count().sum_horizontal().item() == 0
        and (both["n"] == both["n_pairs"]).all(),
        f"pairs per bin differ from {TABLE_BY_IDENTITY.name}",
    )
    ksizes = {r["alphabet"]: r for r in pl.read_csv(KSIZES, separator="\t").to_dicts()}
    parts = []
    for name in RUN_ALPHABETS:
        ks = list(range(ksizes[name]["k_min"], ksizes[name]["k_max"] + 1))
        t = hc.frac_run_at_least(
            kept.filter(pl.col("alphabet") == name), ["identity_bin"], ks
        )
        parts.append(t.with_columns(pl.lit(name).alias("alphabet")))
    order = {name: i for i, name in enumerate(RUN_ALPHABETS)}
    rows = []
    for r in (
        pl.concat(parts)
        .join(saved, on=["identity_bin", "alphabet"])
        .sort("mean_identity", pl.col("alphabet").replace_strict(order), "k")
        .iter_rows(named=True)
    ):
        n_with_run = round(r["frac"] * r["n"])
        check(
            abs(n_with_run / r["n"] - r["frac"]) < 1e-9,
            "a share is not a count of pairs",
        )
        lo, hi = wilson(n_with_run, r["n"])
        rows.append(
            dict(
                identity_bin=r["identity_bin"],
                mean_identity=r["mean_identity"],
                alphabet=r["alphabet"],
                k=r["k"],
                n_pairs=r["n"],
                n_with_run=n_with_run,
                share=round(r["frac"], 6),
                share_lo=round(max(lo, 0.0), 6),
                share_hi=round(min(hi, 1.0), 6),
            )
        )
    table = pl.DataFrame(rows)
    expected = 10 * sum(
        ksizes[n]["k_max"] - ksizes[n]["k_min"] + 1 for n in RUN_ALPHABETS
    )
    check(table.height == expected, f"{table.height} rows, expected {expected}")
    table.write_csv(a.out, separator="\t")
    print(f"wrote {a.out}: {table.height} rows")

    groups = {
        key: (g["longest_run"].to_numpy(), g["family"].to_list())
        for key, g in kept.sort("pair_id").group_by("alphabet", "identity_bin")
    }
    families = []
    for r in rows:
        run, family = groups[r["alphabet"], r["identity_bin"]]
        share, lo, hi = hc.cluster_bootstrap_mean_ci(run >= r["k"], family)
        check(
            abs(share - r["n_with_run"] / r["n_pairs"]) < 1e-9,
            "a share differs from the first table",
        )
        wide = wilson(r["n_with_run"], r["n_pairs"])
        families.append(
            dict(
                {c: r[c] for c in ("identity_bin", "alphabet", "k", "n_pairs")},
                n_families=len(set(family)),
                family_lo=round(lo, 6),
                family_hi=round(hi, 6),
                times_as_wide=round((hi - lo) / (wide[1] - wide[0]), 3),
            )
        )
    widest = pl.DataFrame(families)
    widest.write_csv(a.out_families, separator="\t")
    print(
        f"wrote {a.out_families}: at most {widest['times_as_wide'].max()} times as wide"
    )


# ---------------------------------------------------------------------------
# 3. figure
# ---------------------------------------------------------------------------
def cmd_figure(a: argparse.Namespace) -> None:
    sys.path.insert(0, str(REPO / "scripts"))
    import sf1_pfam_class_agreement_figure as fig

    # read and check every input before the first figure is written
    main = pl.read_csv(a.table)
    by_id = pl.read_csv(a.table_by_identity)
    fig.check_inputs(main, by_id)
    fig.check_captions(main, by_id)
    frozen = (REPO / "figures").resolve()
    for s in (a.stem, a.stem_by_identity):
        if s and Path(s).resolve().parent == frozen:
            raise SystemExit(
                "STOP: figures/ holds the older drawings; use another folder"
            )
    # The by-identity figure goes next to --stem unless named: a trial with a scratch
    # --stem must not redraw the committed figures from the trial's tables.
    stem = Path(a.stem)
    by_id_stem = Path(a.stem_by_identity or stem.parent / SFIG1_F_STEM.name)
    by_id_stem.parent.mkdir(parents=True, exist_ok=True)
    stem.parent.mkdir(parents=True, exist_ok=True)
    fig.draw(main, stem)
    fig.draw_by_identity(by_id, main, by_id_stem)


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
    s.add_argument("--tables-dir", default=str(REPO / "tables"))
    s.set_defaults(func=cmd_summarise)
    r = sub.add_parser("runs")
    r.add_argument("--per-pair", required=True)
    r.add_argument("--out", default=str(TABLE_RUNS))
    r.add_argument("--out-families", type=Path, default=TABLE_RUNS_FAMILIES)
    r.set_defaults(func=cmd_runs)
    f = sub.add_parser("figure")
    f.add_argument("--table", default=str(TABLE))
    # no default: the committed figures are older drawings, kept as they are
    f.add_argument("--stem", required=True, help="where to write, without a suffix")
    f.add_argument("--table-by-identity", default=str(TABLE_BY_IDENTITY))
    # default: next to --stem
    f.add_argument("--stem-by-identity", default="")
    f.set_defaults(func=cmd_figure)
    a = ap.parse_args()
    a.func(a)


if __name__ == "__main__":
    main()
