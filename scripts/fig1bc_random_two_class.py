#!/usr/bin/env python3
"""Random two-class alphabet control for Figure 1b-c.

Would any split of the 20 amino acids into two classes of about hp_lehninger2's sizes
keep as much agreement in Pfam seed pairs as the HP alphabets do? This script changes
the alphabet only. It never shuffles a sequence.

1. ``alphabets``: 200 random two-class alphabets (numpy default_rng(0)). The class
   holding A must hold between 50% and 56% of Swiss-Prot residues
   (tables/swissprot_2026_03_residue_counts.csv), or its partner must. A split equal to
   a two-class hp_* alphabet in tables/suppfig1_24_values.csv, or to one already kept,
   is skipped. Writes tables/random_two_class_alphabets.tsv.
2. ``score``: every Pfam seed pair, scored with hp_conservation_utils.pair_stats
   (n_shuffle=0: kappa, observed and chance do not use the shuffles) for the 200 random
   alphabets and the eight hp_* alphabets. Pairs with fewer than 50 aligned positions
   with a standard amino acid in both sequences are left out. Bins are 10 points of
   identity, each leaving out its lower edge and including its upper edge (polars cut,
   left_closed=False), as in scripts/sf1_pfam_class_agreement.py and
   scripts/fig1bc_pfam_identity.py. Means are over the pairs where kappa is defined
   (chance < 1), for kappa, observed and chance alike, as in that script's
   summarise_group. Writes the bin means, and the hp_* per-pair rows for checking.
3. ``summarise``: checks hp_lehninger2's bin means against the Figure 1b-c v3 table,
   then writes, per bin, the median and the 2.5th and 97.5th percentiles over the 200
   random alphabets, and for each hp_* alphabet how many of the 200 its mean kappa
   exceeds. Writes tables/random_two_class_summary.tsv.

    python scripts/fig1bc_random_two_class.py alphabets
    python scripts/fig1bc_random_two_class.py score --pairs 230_pfam_seed_pair_alignments.parquet \\
        --out tables/random_two_class_by_identity.tsv --workers 8
    python scripts/fig1bc_random_two_class.py summarise
"""

from __future__ import annotations

import argparse
import multiprocessing as mp
import resource
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import polars as pl

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "notebooks"))
import hp_conservation_utils as hc

STANDARD = "ACDEFGHIKLMNPQRSTVWY"
COUNTS = REPO / "tables/swissprot_2026_03_residue_counts.csv"
VALUES_24 = REPO / "tables/suppfig1_24_values.csv"
ALPHABETS = REPO / "tables/random_two_class_alphabets.tsv"
BY_ID = REPO / "tables/random_two_class_by_identity.tsv"
SUMMARY = REPO / "tables/random_two_class_summary.tsv"
V3 = REPO / "figures/sf1_pfam_class_agreement_vs_identity_v3.tsv"

N_RANDOM = 200
SEED = 0
SHARE_LO, SHARE_HI = 0.50, 0.56  # larger class's share of residues, both ends kept
MIN_COLS = 50
ID_BREAKS = [i / 10 for i in range(1, 10)]  # same edges as sf1_pfam_class_agreement.py
N_BINS = len(ID_BREAKS) + 1
TOL = 0.0005  # hp_lehninger2 bin means must equal the v3 figure table this closely


def check(ok: bool, msg: str) -> None:
    if not ok:
        raise SystemExit("STOP: " + msg)


def bin_labels() -> list[str]:
    """The ten bin labels polars cut gives, read from one value inside each bin."""
    mids = pl.Series([i / 10 + 0.05 for i in range(N_BINS)])
    return [str(x) for x in mids.cut(ID_BREAKS, left_closed=False).to_list()]


# ---------------------------------------------------------------------------
# 1. alphabets
# ---------------------------------------------------------------------------
def hp_alphabets() -> dict[str, list[str]]:
    """The eight hp_* alphabets, as classes, from tables/suppfig1_24_values.csv."""
    v = pl.read_csv(VALUES_24).filter(pl.col("alphabet").str.starts_with("hp_"))
    out = {a: c.split() for a, c in v.select("alphabet", "classes").iter_rows()}
    check(len(out) == 8, f"expected 8 hp_* alphabets, got {sorted(out)}")
    for name, cl in out.items():
        check(sorted("".join(cl)) == sorted(STANDARD), f"{name}: not 20 residues")
    return out


def cmd_alphabets(a: argparse.Namespace) -> None:
    counts = dict(pl.read_csv(COUNTS).select("residue", "count").iter_rows())
    check(sorted(counts) == sorted(STANDARD), "residue counts need the 20 residues")
    total = sum(counts.values())
    hp2 = {
        frozenset([frozenset(c) for c in cl])
        for cl in hp_alphabets().values()
        if len(cl) == 2
    }
    check(len(hp2) == 6, f"expected 6 two-class hp_* alphabets, got {len(hp2)}")
    rng = np.random.default_rng(SEED)
    letters = np.array(list(STANDARD))
    kept: list[tuple[str, str, float]] = []
    seen: set[frozenset] = set()
    draws = skipped_empty = skipped_share = skipped_hp = skipped_dup = 0
    while len(kept) < N_RANDOM:
        labels = rng.integers(0, 2, size=20)
        draws += 1
        first = labels == labels[0]  # the class that holds A
        a_cls, other = "".join(letters[first]), "".join(letters[~first])
        if not other:
            skipped_empty += 1
            continue
        share = sum(counts[r] for r in a_cls) / total
        s = max(share, 1 - share)
        if not SHARE_LO <= s <= SHARE_HI:
            skipped_share += 1
            continue
        split = frozenset([frozenset(a_cls), frozenset(other)])
        if split in hp2:
            skipped_hp += 1
            continue
        if split in seen:
            skipped_dup += 1
            continue
        seen.add(split)
        kept.append((a_cls, other, s))
    out = pl.DataFrame(
        {
            "name": [f"rand2_{i:03d}" for i in range(N_RANDOM)],
            "class_with_A": [k[0] for k in kept],
            "other_class": [k[1] for k in kept],
            "larger_share": [k[2] for k in kept],
        }
    )
    # CHECK: 200 rows; every share in the window; no duplicates; none an hp_* split
    check(out.height == N_RANDOM, "not 200 alphabets")
    check(
        out["larger_share"].is_between(SHARE_LO, SHARE_HI).all(), "share outside window"
    )
    splits = {
        frozenset([frozenset(x), frozenset(y)])
        for x, y in out.select("class_with_A", "other_class").iter_rows()
    }
    check(len(splits) == N_RANDOM, "duplicate split")
    check(not (splits & hp2), "a random split equals an hp_* alphabet")
    check(all(x.startswith("A") for x in out["class_with_A"]), "A not in first class")
    out.write_csv(ALPHABETS, separator="\t", float_precision=6)
    print(
        f"{draws} draws: {skipped_empty} one class empty, {skipped_share} share outside "
        f"{SHARE_LO}-{SHARE_HI}, {skipped_hp} equal to an hp_* alphabet, "
        f"{skipped_dup} repeats; kept {out.height}"
    )
    print(
        f"larger_share {out['larger_share'].min():.4f} to {out['larger_share'].max():.4f}"
    )
    print(f"wrote {ALPHABETS}")


# ---------------------------------------------------------------------------
# 2. score
# ---------------------------------------------------------------------------
_NAMES: list[str] = []
_HP: list[str] = []


def register() -> tuple[list[str], list[str]]:
    """Add the eight hp_* and the 200 random alphabets to hc.TABLES and hc.SIZES."""
    hp = hp_alphabets()
    for name, cl in hp.items():
        tab = hc._table(cl)
        if name in hc.TABLES:  # same classes as the library's own table, if it has one
            check(
                all(
                    (hc.TABLES[name][ord(x)] == hc.TABLES[name][ord(y)])
                    == (tab[ord(x)] == tab[ord(y)])
                    for x in STANDARD
                    for y in STANDARD
                ),
                f"{name}: classes differ from hp_conservation_utils",
            )
        hc.TABLES[name] = tab
        hc.SIZES[name] = len(cl)
    rand = pl.read_csv(ALPHABETS, separator="\t")
    check(rand.height == N_RANDOM, f"{ALPHABETS} needs {N_RANDOM} rows")
    for name, x, y in rand.select("name", "class_with_A", "other_class").iter_rows():
        hc.TABLES[name] = hc._table([x, y])
        hc.SIZES[name] = 2
    return list(hp) + rand["name"].to_list(), list(hp)


def _init() -> None:
    global _NAMES, _HP
    _NAMES, _HP = register()
    # n_shuffle=0 leaves the *_null outputs as the mean of an empty list (nan, with a
    # warning per call); this script does not read them.
    warnings.filterwarnings("ignore", message="Mean of empty slice")
    warnings.filterwarnings(
        "ignore", message="invalid value encountered in scalar divide"
    )


def _chunk(rows: list[tuple[int, int, str, str]]) -> tuple:
    """Bin sums for every alphabet, and per-pair rows for the hp_* alphabets."""
    k = len(_NAMES)
    n_pairs = np.zeros((k, N_BINS), dtype=np.int64)
    n_def = np.zeros((k, N_BINS), dtype=np.int64)
    s_kappa = np.zeros((k, N_BINS))
    s_obs = np.zeros((k, N_BINS))
    s_chance = np.zeros((k, N_BINS))
    hp_rows = []
    for pair_id, b, q, t in rows:
        if b is None:  # numpy reads arr[i, None] as every bin, so a missing identity would count everywhere
            # not SystemExit: in a pool worker that would leave the pool waiting for ever
            raise ValueError(f"pair {pair_id} has no identity bin (seqid_ali missing)")
        stats = hc.pair_stats(q, t, alphabets=_NAMES, n_shuffle=0)
        if not stats or stats[0]["n_cols"] < MIN_COLS:
            continue
        for i, r in enumerate(stats):
            n_pairs[i, b] += 1
            if not np.isnan(r["kappa"]):
                n_def[i, b] += 1
                s_kappa[i, b] += r["kappa"]
                s_obs[i, b] += r["agree"]
                s_chance[i, b] += r["expected"]
            if r["alphabet"] in _HP:
                hp_rows.append(
                    (
                        pair_id,
                        r["alphabet"],
                        r["n_cols"],
                        r["agree"],
                        r["expected"],
                        r["kappa"],
                    )
                )
    return n_pairs, n_def, s_kappa, s_obs, s_chance, hp_rows


def cmd_score(a: argparse.Namespace) -> None:
    check(
        not a.limit or Path(a.out).resolve() != BY_ID.resolve(),
        "--limit needs its own --out, or it would replace the full table",
    )
    names, _ = register()  # check the alphabets here, before the pool starts
    labels = bin_labels()
    pairs = pl.read_parquet(a.pairs).with_row_index("pair_id")
    if a.limit:
        pairs = pairs.head(a.limit)
    pairs = pairs.with_columns(
        pl.col("seqid_ali")
        .cut(ID_BREAKS, left_closed=False, labels=[str(i) for i in range(N_BINS)])
        .cast(pl.String)
        .cast(pl.Int64)
        .alias("bin")
    )
    rows = list(pairs.select("pair_id", "bin", "qaln", "taln").iter_rows())
    chunks = [rows[i : i + 250] for i in range(0, len(rows), 250)]
    print(
        f"{len(rows):,} pairs x {len(names)} alphabets in {len(chunks)} chunks, "
        f"{a.workers} workers",
        flush=True,
    )
    t0 = time.time()
    k = len(names)
    tot = [np.zeros((k, N_BINS), dtype=np.int64) for _ in range(2)] + [
        np.zeros((k, N_BINS)) for _ in range(3)
    ]
    hp_rows = []
    # spawn, not fork: forking after polars has started its threads can deadlock
    with mp.get_context("spawn").Pool(a.workers, initializer=_init) as pool:
        for i, part in enumerate(pool.imap(_chunk, chunks)):
            for acc, x in zip(tot, part[:5]):
                acc += x
            hp_rows.extend(part[5])
            if i % 50 == 0:
                print(
                    f"chunk {i + 1}/{len(chunks)}, {time.time() - t0:.0f} s", flush=True
                )
    n_pairs, n_def, s_kappa, s_obs, s_chance = tot
    secs = time.time() - t0
    print(
        f"scored in {secs:.1f} s wall: {secs / len(rows) * 1e3:.2f} ms per pair, "
        f"{secs * a.workers / (len(rows) * k) * 1e6:.1f} CPU-us per pair and alphabet",
        flush=True,
    )
    check((n_pairs == n_pairs[0]).all(), "alphabets kept different pairs")
    with np.errstate(divide="ignore", invalid="ignore"):
        out = pl.DataFrame(
            {
                "alphabet": np.repeat(names, N_BINS),
                "identity_bin": labels * k,
                "n_pairs": n_pairs.ravel(),
                "n_kappa_defined": n_def.ravel(),
                "mean_kappa": (s_kappa / n_def).ravel(),
                "mean_observed_pct": (100 * s_obs / n_def).ravel(),
                "mean_chance_pct": (100 * s_chance / n_def).ravel(),
            }
        )
    out.write_csv(a.out, separator="\t")
    hp = pl.DataFrame(
        hp_rows,
        schema={
            "pair_id": pl.UInt32,
            "alphabet": pl.String,
            "n_cols": pl.Int64,
            "agree": pl.Float64,
            "expected": pl.Float64,
            "kappa": pl.Float64,
        },
        orient="row",
    )
    hp = pairs.select("pair_id", "family", "query", "target", "seqid_ali").join(
        hp, on="pair_id", how="inner"
    )
    hp_out = Path(a.out).with_name(Path(a.out).stem + "_hp_per_pair.parquet")
    hp.write_parquet(hp_out)
    print(f"kept {int(n_pairs[0].sum()):,} pairs with >= {MIN_COLS} positions")
    print(f"wrote {a.out} ({out.height} rows) and {hp_out} ({hp.height:,} rows)")
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    print(f"main process max RSS (KB on Linux, bytes on macOS): {rss}")


# ---------------------------------------------------------------------------
# 3. summarise
# ---------------------------------------------------------------------------
def cmd_summarise(a: argparse.Namespace) -> None:
    by = pl.read_csv(BY_ID, separator="\t")
    rand_names = pl.read_csv(ALPHABETS, separator="\t")["name"].to_list()
    hp_names = list(hp_alphabets())
    labels = bin_labels()
    check(by.height == (N_RANDOM + 8) * N_BINS, f"{BY_ID}: expected 2,080 rows")

    # CHECK: hp_lehninger2 bin means equal the v3 figure's table in every bin
    v3 = pl.read_csv(V3, separator="\t").filter(pl.col("alphabet") == "hp_lehninger2")
    mine = by.filter(pl.col("alphabet") == "hp_lehninger2").join(
        v3, on="identity_bin", how="inner"
    )
    check(mine.height == N_BINS, "hp_lehninger2: bins do not match the v3 table")
    check((mine["n_pairs"] == mine["n_pairs_right"]).all(), "hp_lehninger2 pair counts")
    diffs = {
        "kappa": (mine["mean_kappa"] - mine["mean_kappa_right"]).abs().max(),
        "observed share": (
            mine["mean_observed_pct"] / 100 - mine["mean_observed_share"]
        )
        .abs()
        .max(),
        "chance share": (mine["mean_chance_pct"] / 100 - mine["mean_chance_share"])
        .abs()
        .max(),
    }
    for what, d in diffs.items():
        print(f"hp_lehninger2 vs v3 table, largest difference in mean {what}: {d:.2e}")
        check(d <= TOL, f"hp_lehninger2 mean {what} differs from v3 by {d}")

    rows = []
    for b in labels:
        r = by.filter(pl.col("identity_bin") == b)
        rk = r.filter(pl.col("alphabet").is_in(rand_names))
        check(rk.height == N_RANDOM, f"bin {b}: expected 200 random alphabets")
        kap = rk["mean_kappa"].to_numpy()
        obs = rk["mean_observed_pct"].to_numpy()
        check(np.isfinite(kap).all() and np.isfinite(obs).all(), f"bin {b}: nan mean")
        n = int(rk["n_pairs"][0])
        rows.append(
            {
                "identity_bin": b,
                "alphabet": "random_200",
                "n_pairs": n,
                "mean_kappa": None,
                "kappa_median": float(np.median(kap)),
                "kappa_p2_5": float(np.percentile(kap, 2.5)),
                "kappa_p97_5": float(np.percentile(kap, 97.5)),
                "observed_pct_median": float(np.median(obs)),
                "observed_pct_p2_5": float(np.percentile(obs, 2.5)),
                "observed_pct_p97_5": float(np.percentile(obs, 97.5)),
                "n_random_exceeded": None,
            }
        )
        for h in hp_names:
            hk = float(r.filter(pl.col("alphabet") == h)["mean_kappa"][0])
            rows.append(
                {
                    "identity_bin": b,
                    "alphabet": h,
                    "n_pairs": n,
                    "mean_kappa": hk,
                    "kappa_median": None,
                    "kappa_p2_5": None,
                    "kappa_p97_5": None,
                    "observed_pct_median": None,
                    "observed_pct_p2_5": None,
                    "observed_pct_p97_5": None,
                    "n_random_exceeded": int((hk > kap).sum()),
                }
            )
    out = pl.DataFrame(rows)
    out.write_csv(SUMMARY, separator="\t")
    print(f"wrote {SUMMARY} ({out.height} rows)")
    with pl.Config(tbl_rows=100, tbl_cols=12, tbl_width_chars=220):
        print(out)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("alphabets").set_defaults(func=cmd_alphabets)
    s = sub.add_parser("score")
    s.add_argument("--pairs", required=True)
    s.add_argument("--out", default=str(BY_ID))
    s.add_argument("--workers", type=int, default=1)
    s.add_argument("--limit", type=int, default=0, help="score only the first N pairs")
    s.set_defaults(func=cmd_score)
    sub.add_parser("summarise").set_defaults(func=cmd_summarise)
    a = p.parse_args()
    a.func(a)


if __name__ == "__main__":
    main()
