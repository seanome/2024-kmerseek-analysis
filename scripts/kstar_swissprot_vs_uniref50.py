#!/usr/bin/env python3
"""Seed length k* for all 24 alphabets under Swiss-Prot 2026_03 and UniRef50 2026_04.

B = -log2(sum over classes of share^2)   (chance-match bits per letter)
k* = ceil(log2(N) / B), N = the database's standard residues (database_manifest.tsv).

Swiss-Prot shares: class_shares in tables/suppfig1_24_values.csv.
UniRef50 shares: count / total count in docs/figure1b/class_frequencies.tsv.
class_shares has 6 decimals, so the last digit of B_swissprot can be off by up to 3; no k*
depends on it.
Writes tables/kstar_swissprot_vs_uniref50.tsv. Only its B_uniref50 column is drawn, by
scripts/plot_suppfig1_24.py without --sf1 (panel b).
"""

from __future__ import annotations

import csv
import math
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
VALUES = REPO / "tables/suppfig1_24_values.csv"
MANIFEST = REPO / "docs/figure1b/database_manifest.tsv"
CLASSES = REPO / "docs/figure1b/class_frequencies.tsv"
OUT = REPO / "tables/kstar_swissprot_vs_uniref50.tsv"
CHECKS = {"protein20": (7, 9), "hp_lehninger2": (28, 34), "cys2": (690, 718)}


def bits(shares: list[float]) -> float:
    return -math.log2(sum(q * q for q in shares))


def main() -> None:
    with VALUES.open() as fh:
        values = list(csv.DictReader(fh))
    with MANIFEST.open() as fh:
        manifest = {r["dataset"]: r for r in csv.DictReader(fh, delimiter="\t")}
    n_sp = int(manifest["Swiss-Prot"]["standard_residues"])
    n_u50 = int(manifest["UniRef50"]["standard_residues"])
    uniref: dict[str, list[tuple[str, int]]] = {}
    with CLASSES.open() as fh:
        for r in csv.DictReader(fh, delimiter="\t"):
            if r["dataset"] == "UniRef50":
                uniref.setdefault(r["alphabet"], []).append(
                    (r["residues"], int(r["count"]))
                )

    rows = []
    for v in values:
        name = v["alphabet"]
        classes = v["classes"].split()
        u = uniref[name]
        if {frozenset(c) for c in classes} != {frozenset(c) for c, _ in u}:
            raise SystemExit(f"STOP: classes of {name} differ between the two tables")
        b_sp = bits([float(q) for q in v["class_shares"].split()])
        total = sum(n for _, n in u)
        b_u50 = bits([n / total for _, n in u])
        k_sp = math.ceil(math.log2(n_sp) / b_sp)
        k_u50 = math.ceil(math.log2(n_u50) / b_u50)
        if k_sp != int(v["kstar"]):
            raise SystemExit(f"STOP: {name} k* {k_sp} differs from csv {v['kstar']}")
        rows.append(
            {
                "alphabet": name,
                "n_letters": int(v["n_letters"]),
                "B_swissprot": f"{b_sp:.6f}",
                "kstar_swissprot": k_sp,
                "B_uniref50": f"{b_u50:.6f}",
                "kstar_uniref50": k_u50,
                "kstar_change": k_u50 - k_sp,
            }
        )
    if len(rows) != 24:
        raise SystemExit(f"STOP: expected 24 alphabets, found {len(rows)}")
    by_name = {r["alphabet"]: r for r in rows}
    for name, (sp, u50) in CHECKS.items():
        got = (by_name[name]["kstar_swissprot"], by_name[name]["kstar_uniref50"])
        print(f"check {name}: expected {sp}->{u50}, got {got[0]}->{got[1]}")
        if got != (sp, u50):
            raise SystemExit(f"STOP: {name} k* is {got[0]}->{got[1]}, expected {sp}->{u50}")
    rows.sort(key=lambda r: (-r["n_letters"], r["alphabet"]))
    with OUT.open("w", newline="") as fh:
        w = csv.DictWriter(
            fh, fieldnames=list(rows[0]), delimiter="\t", lineterminator="\n"
        )
        w.writeheader()
        w.writerows(rows)
    changed = [r for r in rows if r["kstar_change"]]
    top = max(rows, key=lambda r: r["kstar_change"])
    print(f"N Swiss-Prot {n_sp:,}; N UniRef50 {n_u50:,}")
    print(
        f"{len(changed)} of {len(rows)} alphabets change; largest: {top['alphabet']} "
        f"{top['kstar_swissprot']} -> {top['kstar_uniref50']} (+{top['kstar_change']})"
    )
    print(f"wrote {OUT.relative_to(REPO)}")


if __name__ == "__main__":
    main()
