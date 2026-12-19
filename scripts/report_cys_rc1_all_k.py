#!/usr/bin/env python3
"""Write all completed k-size counts and plot links from the checked summary."""

import argparse
from pathlib import Path
import polars as pl

CLADES = ["Arthropoda", "Cnidaria", "Mollusca"]


def report(summary, out):
    data = pl.read_csv(summary)
    alphabets = (
        data.filter(pl.col("alphabet") != "phmmer")["alphabet"]
        .unique()
        .sort()
        .to_list()
    )
    lines = [
        "![All-k analysis workflow](workflow.png)",
        "",
        "```mermaid",
        '%%{init: {"theme": "base", "themeVariables": {"lineColor": "#2D7A8F", "fontFamily": "Arial, Helvetica, sans-serif", "fontSize": "15px"}}}%%',
        "flowchart LR",
        ' A["504 completed RC1 searches"] --> B["Count queries below E threshold"]',
        ' B --> C["All 168 alphabet and k settings"]',
        " classDef neutral fill:#F6F7F5,stroke:#5E6663,color:#111111",
        " class A,B,C neutral",
        "```",
        "",
        "# RC1 retrieval across every requested k-size",
        "",
        "All ten alphabets and all 168 requested settings are included for each of the three phyla (504 searches).",
        "The plots and tables count queries with at least one target carrying the Swiss-Prot Toxin keyword.",
        "A query counts once even when it matches several regions or targets.",
        "",
        "The denominators are all 1,231 Arthropoda, 235 Cnidaria and 3,655 Mollusca queries.",
        "Queries shorter than k stay in the denominator. The CSV also includes the number long enough to seed each setting.",
        "",
        "Blue is kmerseek region E-value; grey is phmmer full-sequence E-value.",
        "Solid lines use E ≤1; dashed lines use E ≤10. Every plotted point is a completed search, including zero-hit searches.",
        "",
        "![All k-sizes, first five alphabets](swissprot_all_k_n_toxin_hit_1.png)",
        "![All k-sizes, next five alphabets](swissprot_all_k_n_toxin_hit_2.png)",
        "",
        "## Highest toxin retrieval at E ≤1",
        "",
        "These maxima are selected after seeing all k-sizes. They are descriptive, not performance estimates on an independent test set.",
        "",
        "| Alphabet | Arthropoda | Cnidaria | Mollusca |",
        "|---|---:|---:|---:|",
    ]
    for a in alphabets:
        values = []
        for clade in CLADES:
            subset = data.filter(
                (pl.col("alphabet") == a)
                & (pl.col("clade") == clade)
                & (pl.col("evalue") == 1)
            )
            maximum = subset["n_toxin_hit"].max()
            ks = (
                subset.filter(pl.col("n_toxin_hit") == maximum)["ksize"]
                .sort()
                .to_list()
            )
            values.append(
                f'{maximum}/{subset["n_queries"][0]} at k=' + ",".join(map(str, ks))
            )
        lines.append("| " + a + " | " + " | ".join(values) + " |")
    lines += [
        "",
        "## Counts at every k-size",
        "",
        "Each entry is the number of queries finding a toxin-labelled target at **E ≤1 / E ≤10**.",
        "The phmmer comparison uses the same held-out reference for that phylum.",
        "",
    ]
    baseline = data.filter(pl.col("alphabet") == "phmmer")
    for clade in CLADES:
        x = baseline.filter(pl.col("clade") == clade)
        counts = [x.filter(pl.col("evalue") == t)["n_toxin_hit"][0] for t in (1, 10)]
        lines.append(
            f'- {clade}: phmmer {counts[0]} / {counts[1]} of {x["n_queries"][0]} queries.'
        )
    for a in alphabets:
        subset = data.filter(pl.col("alphabet") == a)
        lines += [
            "",
            "### " + a,
            "",
            "| k | Arthropoda | Cnidaria | Mollusca |",
            "|---:|---:|---:|---:|",
        ]
        for k in subset["ksize"].unique().sort():
            values = []
            for clade in CLADES:
                x = subset.filter((pl.col("ksize") == k) & (pl.col("clade") == clade))
                values.append(
                    " / ".join(
                        str(x.filter(pl.col("evalue") == t)["n_toxin_hit"][0])
                        for t in (1, 10)
                    )
                )
            lines.append("| " + str(k) + " | " + " | ".join(values) + " |")
    lines += [
        "",
        "## Matches to targets without the toxin keyword",
        "",
        "Queries can appear in both target groups. Absence of the keyword does not prove a target is a false positive.",
        "",
        "![Other targets, first five alphabets](swissprot_all_k_n_other_hit_1.png)",
        "![Other targets, next five alphabets](swissprot_all_k_n_other_hit_2.png)",
        "",
        "## Interpretation and validation",
        "",
        "This measures retrieval at an E-value threshold. It does not measure top-10 ranking, homology precision,",
        "recall against all true homologs, or E-value calibration. The two tools compute different E-values.",
        "Infinite and NaN values do not pass a threshold; finite, nonnegative values are used.",
        "",
        "The run used kmerseek v0.6.0-rc1, source `7fc717401f1b08f7454641ded436677ac0b9efb8`,",
        "with `--pr-same-from region-length-scaled`. This release candidate excludes PR 173.",
        "Inputs are from `$SCRATCH/cys-rc1-20261217/ten-alphabets`.",
        "The 24 summary batches ran under Nextflow head job 56236138, using 8 CPUs and 48 GB per task.",
        "",
        "The collector checks all 504 requested search outputs plus three phmmer outputs, with no duplicates or missing settings.",
        "It checks 1,521 summary rows against 865,449 per-query rows and reproduces all 99 prior midpoint summary rows.",
        "Input size and modification time are checked before and after reading. Provenance includes every source file and the query-table checksum.",
        "",
        "[All counts, including E ≤0.01 and length eligibility](swissprot_all_k_summary.csv)",
        "· [Per-query minima](swissprot_all_k_per_query.parquet)",
        "· [Input provenance](provenance.json)",
        "",
        "Reproduce with `summarize_cys_rc1_preliminary.py --selection all` on Sherlock, then",
        "`collect_cys_rc1_all_k.py`, `plot_cys_rc1_all_k.py` and `report_cys_rc1_all_k.py` from `scripts/`.",
        "",
    ]
    out.write_text("\n".join(lines))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    a = parser.parse_args()
    report(a.summary, a.out)
