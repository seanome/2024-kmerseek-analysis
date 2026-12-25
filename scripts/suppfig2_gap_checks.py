#!/usr/bin/env python3
"""Two checks on the gaps drawn in Supplementary Fig. 2b, for its legend.

1. hp_thomas_dill2 minus protein20. Up to 6 pairs come from one Pfam family, so the drawn
   intervals, from resampling pairs, are too narrow. Here whole families are resampled
   (hp_conservation_utils.cluster_bootstrap_mean_ci, 1,000 draws, seed 0).
2. cys2 minus protein20. The drawn gap takes cys2 over the pairs with a cysteine and
   protein20 over every pair. Here both use the pairs with a cysteine.

    python scripts/suppfig2_gap_checks.py [--per-pair FILE]

Reads the per-pair table of scripts/sf1_pfam_class_agreement.py pairs and the drawn gaps
(figures/suppfig1_24_alphabets_f_by_identity_gap.csv). Writes tables/suppfig2_gap_checks.csv.
Stops if a recomputed gap differs from the drawn one.
"""

import argparse
import sys
from pathlib import Path

import polars as pl

REPO = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(REPO / "notebooks"), str(REPO / "scripts")]
import hp_conservation_utils as hc  # noqa: E402
import sf1_pfam_class_agreement_figure_by_identity as by_id  # noqa: E402

OUT = REPO / "tables/suppfig2_gap_checks.csv"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--per-pair", type=Path, default=by_id.PER_PAIR)
    t = by_id.load(p.parse_args().per_pair)
    names = [by_id.TD, "protein20", "cys2"]
    wide = (
        t.filter(pl.col("alphabet").is_in(names))
        .select("pair_id", "family", "bin", "alphabet", "kappa")
        .pivot(on="alphabet", index=["pair_id", "family", "bin"], values="kappa")
    )
    drawn = pl.read_csv(f"{by_id.STEM}_gap.csv", infer_schema_length=None)
    gaps = by_id.by_alphabet(drawn, "gap")
    rows = []
    for i, name in enumerate(by_id.BINS):
        g = wide.filter(pl.col("bin") == i).sort("pair_id")
        hp, lo, hi = hc.cluster_bootstrap_mean_ci(
            (g[by_id.TD] - g["protein20"]).to_numpy(), g["family"]
        )
        with_cys = g.filter(pl.col("cys2").is_not_null())
        same_pairs = with_cys["cys2"].mean() - with_cys["protein20"].mean()
        as_drawn = with_cys["cys2"].mean() - g["protein20"].mean()
        for got, want in ((hp, gaps[by_id.TD][i]), (as_drawn, gaps["cys2"][i])):
            if abs(got - want) > 1e-9:
                raise SystemExit(f"STOP: {name}: gap {got} is not the drawn {want}")
        rows.append(
            (name, g.height, g["family"].n_unique(), hp, lo, hi)
            + (with_cys.height, as_drawn, same_pairs)
        )
    columns = (
        "identity_bin n_pairs n_families gap_hp_thomas_dill2 family_ci_low family_ci_high "
        "n_pairs_with_cysteine gap_cys2_as_drawn gap_cys2_same_pairs"
    ).split()
    out = pl.DataFrame(rows, schema=columns, orient="row")
    out.write_csv(OUT)
    print(out)


if __name__ == "__main__":
    main()
