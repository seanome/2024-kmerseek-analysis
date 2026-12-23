#!/usr/bin/env python3
"""Which k-size each alphabet needs to carry the same bits per k-mer as `cys2`.

Notebook 365 found `cys2` ahead of the cysteine-spacing regex on Arthropoda queries and
behind it on Mollusca ones. That leaves the obvious question open: is the Arthropoda lead
about cysteine, or would any two-letter alphabet at k20 do the same? A fair comparison has
to hold the k-mer's information content fixed, because a 2-letter k20 k-mer and a
20-letter k20 k-mer are not the same object.

This writes `tables/cys_frameworks/matched_bits.csv`: for every alphabet, the k that comes
closest to each `cys2` k-size in bits, under `ksize * log2(letters)`.

It also prints the same ladder under two other definitions of "bits", because they
disagree so completely that the choice has to be stated rather than assumed:

- Shannon entropy over Swiss-Prot's real residue frequencies. `cys2` carries 0.106 bits a
  residue there, not 1, because cysteine is 1.4% of Swiss-Prot. Matching `cys2` k28 then
  needs k=1 in every alphabet of 4 letters or more, so this definition gives no ladder.
- The chance that a query residue and a Swiss-Prot residue land on the same letter, which
  is what sets how many targets a k-mer hits. `cys2` carries 0.327 bits a residue on that
  measure, and matching `cys2` k28 needs protein20 k2.

Only the first gives a usable ladder, and it is the one the existing `cys2` and `cys_hp3`
k-sizes were already chosen on. The other two are printed so the reader can see what is
being set aside: on any measure that uses real residue frequencies, a `cys2` k-mer holds
very little, and that `cys2` works at all on Arthropoda is a result rather than a given.

Run on the Mac, where the notebook library is importable:

    python3 scripts/cys_matched_bits_settings.py
"""

from __future__ import annotations

import collections
import math
import sys
from pathlib import Path

import polars as pl

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "notebooks"))

import cys_framework_utils as cfu  # noqa: E402
import ortholog_analysis_utils as ou  # noqa: E402

OUT = ROOT / "tables" / "cys_frameworks" / "matched_bits.csv"
FIG = ROOT / "figures" / "365_matched_bits_ladder_other_alphabets_vs_cys2"
PHYLUM = Path.home() / "data" / "cys-frameworks" / "phylum"
CLADES = ["Arthropoda", "Cnidaria", "Mollusca"]
CYS2_KSIZES = (16, 20, 24, 28)


def residue_groups(moltype: str) -> list[str]:
    """kmerseek's own grouping for this alphabet, as sorted residue strings."""
    clusters = ou.KMERSEEK_ALPHABET_CLUSTERS[moltype]
    if isinstance(clusters, dict):
        by_symbol = collections.defaultdict(str)
        for residue, symbol in sorted(clusters.items()):
            by_symbol[symbol] += residue
        return [by_symbol[symbol] for symbol in sorted(by_symbol)]
    return ["".join(sorted(group)) for group in clusters]


def check_hard_coded_letters() -> None:
    """`cfu.ALPHABET_LETTERS` is hand-written; this is what stops it drifting."""
    for moltype, (letters, cys_alone) in cfu.ALPHABET_LETTERS.items():
        groups = residue_groups(moltype)
        assert len(groups) == letters, (
            f"{moltype}: cys_framework_utils says {letters} letters, "
            f"kmerseek's table has {len(groups)}"
        )
        assert ("C" in groups) == cys_alone, (
            f"{moltype}: cys_framework_utils says cysteine alone is {cys_alone}, "
            f"kmerseek's groups are {groups}"
        )


def query_residue_frequencies() -> dict[str, float]:
    """Residue frequencies of the query peptides themselves, all three phyla together."""
    counts = collections.Counter()
    for clade in CLADES:
        table = PHYLUM / f"phylum.{clade}.query_table.tsv"
        for peptide in pl.read_csv(table, separator="\t")["peptide"]:
            counts.update(peptide)
    total = sum(v for k, v in counts.items() if k in ou.AA_FREQUENCIES)
    return {k: counts.get(k, 0) / total for k in ou.AA_FREQUENCIES}


def symbol_frequencies(
    moltype: str, residue_freq: dict[str, float]
) -> dict[int, float]:
    groups = residue_groups(moltype)
    out = collections.defaultdict(float)
    total = sum(residue_freq[r] for g in groups for r in g if r in residue_freq)
    for i, group in enumerate(groups):
        out[i] = sum(residue_freq.get(r, 0.0) for r in group) / total
    return dict(out)


def shannon_bits(moltype: str, residue_freq: dict[str, float]) -> float:
    p = symbol_frequencies(moltype, residue_freq)
    return -sum(v * math.log2(v) for v in p.values() if v > 0)


def match_bits(moltype: str, query_freq, database_freq) -> float:
    """Bits from the chance a query residue and a database residue share a letter."""
    q = symbol_frequencies(moltype, query_freq)
    d = symbol_frequencies(moltype, database_freq)
    return -math.log2(sum(q.get(s, 0.0) * d.get(s, 0.0) for s in set(q) | set(d)))


def draw_ladder(table: pl.DataFrame) -> None:
    """Which k each alphabet needs to carry the same bits per k-mer as a cys2 setting."""
    import matplotlib.pyplot as plt  # imported here so the table can be built headless

    sys.path.insert(0, str(ROOT / "notebooks"))
    import pubfig as pf

    pf.use_style()
    # Rows run from the coarsest alphabet to the finest, with cys2 on its own at the top:
    # it is the setting being matched, not one of the alphabets being tried.
    rows = ["cys2", None] + sorted(
        (m for m in cfu.ALPHABET_LETTERS if m != "cys2"),
        key=lambda m: (cfu.ALPHABET_LETTERS[m][0], m),
    )
    colour = {
        True: pf.OKABE_ITO["vermillion"],  # cysteine has a letter to itself
        False: pf.OKABE_ITO["blue"],  # it shares one
    }
    # One legend entry per meaning, taken from the first row that carries it.
    first_of_kind = {"cys2"}
    for cys_alone in (True, False):
        for moltype in rows:
            if (
                moltype
                and moltype != "cys2"
                and cfu.ALPHABET_LETTERS[moltype][1] is cys_alone
            ):
                first_of_kind.add(moltype)
                break
    fig, ax = pf.figure(pf.TWO_COLUMN_MM, 86)
    labels, ys = [], []
    for i, moltype in enumerate(rows):
        y = -i
        ys.append(y)
        if moltype is None:
            labels.append("")
            continue
        letters, cys_alone = cfu.ALPHABET_LETTERS[moltype]
        labels.append(f"{moltype}  ({letters} letters)")
        ax.axhline(y, color="#dddddd", lw=0.3, zorder=0)
        sub = table.filter(pl.col("alphabet") == moltype).sort("ksize")
        ax.plot(
            sub["ksize"],
            [y] * sub.height,
            "o" if cys_alone else "s",
            ms=5,
            color=colour[cys_alone],
            mfc=colour[cys_alone] if moltype == "cys2" else "white",
            label=(
                (
                    "cys2, the setting being matched"
                    if moltype == "cys2"
                    else (
                        "cysteine has a letter to itself"
                        if cys_alone
                        else "cysteine shares a letter with other residues"
                    )
                )
                if moltype in first_of_kind
                else None
            ),
        )
        for row in sub.iter_rows(named=True):
            ax.annotate(
                f"k{row['ksize']}",
                (row["ksize"], y),
                xytext=(0, 4),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=5,
                color=colour[cys_alone],
            )
    ax.set_yticks(ys, labels)
    ax.set_ylim(-len(rows) + 0.3, 1.6)
    ax.set_xlim(0, 30)
    ax.set_xticks(range(0, 31, 2))
    ax.set_xticks(range(0, 31), minor=True)
    ax.set_xlabel("k-mer size that carries those bits (residues)")
    # The worst rounding gap is read off the table rather than written in by hand: it was
    # given as "within 2 bits" while protein20 k6 sits 2.07 bits under cys2 k28's 28. A
    # cys2 k-mer of k residues holds k bits, so the cys2 k-size it is matched to is also
    # the target in bits.
    worst, worst_row = 0.0, ""
    for row in table.filter(pl.col("alphabet") != "cys2").iter_rows(named=True):
        for cys2_k in str(row["matched_to_cys2_ksize"]).split(","):
            gap = abs(row["bits_per_kmer"] - float(cys2_k))
            if gap > worst:
                worst = gap
                worst_row = (
                    f"{row['alphabet']} k{row['ksize']} is {row['bits_per_kmer']:.2f} bits "
                    f"against cys2 k{cys2_k.strip()}'s {float(cys2_k):.0f}"
                )
    ax.set_title(
        "A k-mer of k residues in an alphabet of L letters can hold k x log2(L) bits. Each row "
        "gives the k that\nbrings that alphabet to the same bits as a cys2 k-mer of 16, 20, 24 "
        "or 28 residues: the marks in a row\nstand for those four cys2 settings, left to right. "
        f"Rounding to a whole k leaves each within {worst:.2f} bits\n({worst_row}), and can put "
        "two cys2 settings on one k: protein20 k6 is the nearest k to both cys2 k24 and k28.",
        fontsize=6,
        loc="left",
    )
    pf.shared_legend(fig, ncol=3, frameon=False)
    pf.save(fig, FIG, formats=("pdf", "png"))
    print(f"wrote {FIG}.png")


def main() -> None:
    check_hard_coded_letters()
    moltypes = list(cfu.ALPHABET_LETTERS)
    table = pl.DataFrame(cfu.matched_settings(moltypes, CYS2_KSIZES)).with_columns(
        n_letters=pl.col("alphabet").replace_strict(
            {m: n for m, (n, _) in cfu.ALPHABET_LETTERS.items()}, return_dtype=pl.Int64
        ),
        cysteine_has_its_own_letter=pl.col("alphabet").replace_strict(
            {m: c for m, (_, c) in cfu.ALPHABET_LETTERS.items()},
            return_dtype=pl.Boolean,
        ),
    )
    OUT.parent.mkdir(parents=True, exist_ok=True)
    table.write_csv(OUT)
    pl.Config.set_tbl_rows(60)
    pl.Config.set_tbl_width_chars(170)
    print(f"wrote {OUT}")
    print(table)
    draw_ladder(table)

    if not PHYLUM.exists():
        print(f"\nno query tables at {PHYLUM}; the other two measures need them")
        return
    query_freq = query_residue_frequencies()
    swissprot = ou.SWISSPROT_AA_FREQUENCIES
    print(
        f"\ncysteine is {query_freq['C']:.1%} of the query peptides' residues and "
        f"{swissprot['C']:.1%} of Swiss-Prot's"
    )
    other = []
    for moltype in moltypes:
        per_shannon = shannon_bits(moltype, swissprot)
        per_match = match_bits(moltype, query_freq, swissprot)
        row = {
            "alphabet": moltype,
            "bits_per_residue_uniform": round(
                math.log2(cfu.ALPHABET_LETTERS[moltype][0]), 3
            ),
            "bits_per_residue_shannon_swissprot": round(per_shannon, 3),
            "bits_per_residue_match_probability": round(per_match, 3),
        }
        for cys2_k in CYS2_KSIZES:
            row[f"k_shannon_for_cys2_k{cys2_k}"] = max(
                1, round(cys2_k * shannon_bits("cys2", swissprot) / per_shannon)
            )
            row[f"k_match_for_cys2_k{cys2_k}"] = max(
                1, round(cys2_k * match_bits("cys2", query_freq, swissprot) / per_match)
            )
        other.append(row)
    print("\nthe two measures this script does not use:")
    print(pl.DataFrame(other))


if __name__ == "__main__":
    main()
