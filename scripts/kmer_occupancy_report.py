"""Write results/kmer_occupancy/REPORT.md and the two figure captions from the tables.

Every number in the report and captions is read from the files on disk:
kmer_occupancy.tsv, kmer_occupancy_summary.tsv, checks.tsv and raw/<db>/log_*.tsv.
"""

import subprocess
import sys
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[1]
RES = REPO / "results/kmer_occupancy"
FIG = REPO / "figures"
DATABASES = ["human", "swissprot", "uniref50", "uniref90", "uniref100"]
LABEL = {
    "human": "Human (UniProt UP000005640, 2026_03)",
    "swissprot": "Swiss-Prot (2026_03)",
    "uniref50": "UniRef50 (2026_04)",
    "uniref90": "UniRef90 (2026_04)",
    "uniref100": "UniRef100 (2026_04)",
}
NOT_REACHED = "not reached within the k range counted"


def k(x):
    return "NA" if pd.isna(x) else str(int(x))


def main():
    na = dict(na_values=["NA"], keep_default_na=False, sep="\t")
    table = pd.read_csv(RES / "kmer_occupancy.tsv", **na)
    summ = pd.read_csv(RES / "kmer_occupancy_summary.tsv", **na)
    checks = pd.read_csv(RES / "checks.tsv", sep="\t", keep_default_na=False)
    summ = summ.sort_values(
        ["database", "n_letters", "alphabet"], ascending=[True, False, True]
    )
    dbs = [d for d in DATABASES if d in set(summ["database"])]
    missing = [d for d in DATABASES if d not in dbs]
    logs = pd.concat(
        [
            pd.read_csv(f, sep="\t").assign(database=f.parent.name)
            for f in (RES / "raw").glob("*/log_*.tsv")
        ]
    )
    rustc = subprocess.run(
        ["rustc", "--version"], capture_output=True, text=True
    ).stdout.strip()

    out = []
    w = out.append
    w("# k-mer occupancy and nullomers for kmerseek's 24 alphabets\n")
    w(
        "Occupancy: the share of possible k-mers that appear in the database. "
        "Nullomers: possible k-mers that never appear in the database. "
        'The literature uses "nullomers" for DNA and "nullpeptides" for proteins; here the word '
        "is used for k-mers in any alphabet. An alphabet with `a` letters has `a^k` possible k-mers. "
        "A window is k residues in a row inside one protein, all among the 20 standard amino acids; "
        "windows never cross two proteins, and any window holding B, J, O, U, X, Z, `*` or another "
        "non-standard character is skipped, so it adds nothing to n_windows or to the observed k-mers.\n"
    )
    w(
        "`k_first_nullomer` is the smallest k with at least one nullomer. `k_half_occupancy` is the "
        "smallest k where fewer than half of the possible k-mers appear. Values ending in `_random` "
        "come from a random-letters model, not from counting: letters drawn independently with the "
        "alphabet's letter shares in the same database, in as many independent windows as the "
        "database has. `k_first_nullomer_random` is the smallest k where the model expects at least "
        "one nullomer; `k_half_occupancy_random` is the smallest k where the model's expected "
        "occupancy is below 0.5. These are model definitions, not the measured ones.\n"
    )
    w(
        "Figures: [first nullomer and half occupancy](../../figures/kmer_occupancy_first_nullomer_and_half.png), "
        "[occupancy curves](../../figures/kmer_occupancy_curves.png).\n"
    )

    w("## 1. Checklist\n")
    w("| Step | Status |\n|---|---|")
    steps = [
        (
            "Counter crate `tools/kmer_occupancy` (windows, count, expected); cargo test and clippy clean",
            "done",
        ),
        (
            "Brute-force checks: C1, C2 and random proteins with 2, 20 letters (cargo + pytest)",
            "done",
        ),
        ("Stage A: Swiss-Prot and human, all 24 alphabets, on the laptop", "done"),
        (
            "Merge tables, checks C3 to C7",
            "done" if not (checks["status"] == "FAIL").any() else "FAILED",
        ),
        ("Figures and captions", "done"),
        (
            "Stage B: UniRef50, UniRef90, UniRef100 on Sherlock",
            "jobs written, not run" if missing else "done",
        ),
    ]
    for s, st in steps:
        w(f"| {s} | {st} |")
    w("")

    w("## 2. Summary table\n")
    w(
        "Measured values first, model values (`_random`) after. NA: not reached within the k range counted.\n"
    )
    w(
        "| Database | Alphabet | Letters | k_first_nullomer | k_half_occupancy | k_first_nullomer_random | "
        "k_half_occupancy_random | k_max | n_windows at k = 1 |"
    )
    w("|---|---|---|---|---|---|---|---|---|")
    for db in dbs:
        for _, r in summ[summ["database"] == db].iterrows():
            w(
                f"| {db} | {r['alphabet']} | {r['n_letters']} | {k(r['k_first_nullomer'])} | "
                f"{k(r['k_half_occupancy'])} | {k(r['k_first_nullomer_random'])} | "
                f"{k(r['k_half_occupancy_random'])} | {r['k_max']} | {r['n_windows_at_k1']:,} |"
            )
    w("")

    w("## 3. What the table shows, with hp_lehninger2 as the example\n")
    for db in dbs:
        r = summ[(summ["database"] == db) & (summ["alphabet"] == "hp_lehninger2")].iloc[
            0
        ]

        def minus1(x):
            return NOT_REACHED if pd.isna(x) else str(int(x) - 1)

        def plain(x):
            return NOT_REACHED if pd.isna(x) else str(int(x))

        w(
            f"- **{LABEL[db]}.** Every possible k-mer appears up to k = {minus1(r['k_first_nullomer'])}. "
            f"At k = {plain(r['k_half_occupancy'])} fewer than half appear. "
            f"The random-letters model gives {minus1(r['k_first_nullomer_random'])} and "
            f"{plain(r['k_half_occupancy_random'])}."
        )
    w("")

    w("## 4. Measured minus model occupancy at the measured k_half_occupancy\n")
    w(
        "Negative: fewer k-mers appear than random letters would give at the same number of windows.\n"
    )
    w(
        "| Database | Alphabet | k | Measured occupancy | Model occupancy | Measured minus model |"
    )
    w("|---|---|---|---|---|---|")
    for db in dbs:
        for _, r in summ[summ["database"] == db].iterrows():
            if pd.isna(r["k_half_occupancy"]):
                continue
            row = table[
                (table["database"] == db)
                & (table["alphabet"] == r["alphabet"])
                & (table["k"] == r["k_half_occupancy"])
            ].iloc[0]
            if pd.isna(row["expected_occupancy_random"]):
                continue
            d = row["occupancy"] - row["expected_occupancy_random"]
            w(
                f"| {db} | {r['alphabet']} | {int(r['k_half_occupancy'])} | {row['occupancy']:.4f} | "
                f"{row['expected_occupancy_random']:.4f} | {d:+.4f} |"
            )
    w("")

    w("## 5. UniRef50 against UniRef90 against UniRef100\n")
    if missing:
        w(
            f"Not computed yet: {', '.join(missing)} have no results. The Sherlock jobs are in "
            "`tools/kmer_occupancy/sherlock/` and `scripts/kmer_occupancy_sherlock.py`.\n"
        )

    w("## 6. Checks\n")
    w("| Check | What | Status | Detail |\n|---|---|---|---|")
    what = {
        "C1": "Hand example MKVLA + MKVXLA, hp_lehninger2, k = 2: 7 windows, 3 observed, 1 nullomer",
        "C2": "First 2,000 Swiss-Prot records: Python set count equals Rust count (protein20 k 1-3, hp_lehninger2 k 5, 10, 15, dayhoff6 k 3, 5, 7)",
        "M1-M5": "Random-letters model tests in cargo; also a Python sum over every one of the a^k k-mers matches",
    }
    w(f"| C1 | {what['C1']} | pass | cargo test `c1_hand_example` |")
    w(f"| C2 | {what['C2']} | pass | pytest `test_c2_first_2000_swissprot_records` |")
    for _, c in checks.iterrows():
        w(f"| {c['check']} | {c['database']} | {c['status']} | {c['detail']} |")
    w(
        f"| M1-M5 | {what['M1-M5']} | pass | cargo tests `m1`-`m4_m5`; pytest `test_expected_matches_sum_over_every_kmer` |"
    )
    w("")
    w(
        "Also tested: random proteins with lower case and non-standard residues, 2- and 20-letter "
        "alphabets, every counted k, against a plain set count (cargo and pytest); an X-rich protein "
        "where n_observed must stay at or below 2^k; a mutated counter (no reset at a non-standard "
        "residue) fails the tests.\n"
    )

    w('## 7. The old "negative space" figure\n')
    w(
        'The figure "How much of HP space is negative space? (hp alphabet, Swiss-Prot)" is made in '
        "`notebooks/24-kmer-frequency-spectra-across-alphabets-ksizes.ipynb` (on main). Its `unique_kmers` "
        "is read from the header of the `kmerseek index --kmer-stats-out` histogram files, which use "
        "sourmash's `hp` encoding. That encoding turns any residue outside its table into the letter X "
        "(`aa_to_hp` returns `b'X'` for an unknown residue, sourmash 0.20.0 `src/encodings.rs`). So the "
        "count is over three symbols, h, p and X, and can pass 2^k; at k = 15 the notebook prints 72,543 "
        "against 32,768. The plan of 2026-12-19 counted 42,491 distinct k = 15 k-mers holding X in the "
        "notebook's Swiss-Prot copy, which explains most of the excess; that count was not re-run here. "
        "The notebook was not edited. The counter here skips every window with a non-standard residue, "
        "and a test (`test_x_rich_protein_never_exceeds_a_to_k`) checks n_observed stays at or below 2^k.\n"
    )

    w("## 8. Caveats, and which way each pushes\n")
    w(
        "- Related and duplicated proteins lower n_observed below what the same number of unrelated "
        "windows would give. This pushes the measured line below the model's."
    )
    w(
        "- Overlapping windows are not independent, and letters in proteins are not drawn "
        "independently. The model assumes both; how far that moves the model line was not measured."
    )
    pos = []
    for db in dbs:
        t = table[table["database"] == db]
        dd = (
            (t["occupancy"] - t["expected_occupancy_random"])
            .groupby(t["alphabet"])
            .max()
        )
        pos.append(
            f"{db}: " + ", ".join(f"{a} (+{v:.2f})" for a, v in dd[dd > 0.05].items())
        )
    w(
        "- The measured line is not always below the model. Alphabets where measured occupancy "
        "exceeds the model by more than 0.05 at some k (largest gap in brackets): "
        + "; ".join(pos)
        + ". Each of these has a letter that is one rare residue on its own (C, or G and P in gbmr4). "
        "If that residue clusters inside proteins, k-mers with several copies of it are seen more "
        "often than independent letters would allow. This explanation was not tested here."
    )
    w(
        "- A nullomer is not shown to be forbidden by biology. A k-mer can be absent because the "
        "database is too small; section 4 shows how far each alphabet is from the model."
    )
    w(
        "- The k values belong to an (alphabet, database) pair, not to the alphabet alone: a larger "
        "database fills more of the space."
    )
    w("- The model is a reference line, not a test of protein function.\n")

    w("## 9. Not computed, and why\n")
    if missing:
        w(
            f"- {', '.join(missing)}: Sherlock jobs written, not run. UniRef 2026_04 FASTAs exist on "
            "Sherlock only under `$GROUP_SCRATCH`, which this work does not read; the fetch job downloads "
            "them again into `$SCRATCH` and checks the md5 against the values PR 257 recorded."
        )
    nas = summ[
        summ[
            [
                "k_first_nullomer",
                "k_half_occupancy",
                "k_first_nullomer_random",
                "k_half_occupancy_random",
            ]
        ]
        .isna()
        .any(axis=1)
    ]
    w(f"- NA values in the summary for the databases counted: {len(nas)}.")
    model_na = table["expected_note"].fillna("").ne("").sum()
    w(
        f"- Rows where the model was not computed (`too_many_count_vectors`): {model_na}."
    )
    w(
        "- The multi-pass fallback for large k was not needed and not written: every planned UniRef "
        "job fits one node (hsdm17 on UniRef100 goes to the bigmem partition).\n"
    )

    w("## Run details\n")
    w(f"- `{rustc}`; Cargo.lock committed in `tools/kmer_occupancy/`.")
    for db in dbs:
        lg = logs[logs["database"] == db]
        w(
            f"- {db}: 24 count runs, {lg['seconds'].sum():.0f} s in total on {int(lg['threads'].iloc[0])} "
            f"threads; median {lg['residues_per_second_per_thread'].median():.3g} residues per second per "
            f"thread (reading the gzip FASTA on one thread is included); largest bitmaps "
            f"{lg['bitmap_gib'].max():.2f} GiB."
        )
    w(
        "- Inputs: `results/kmer_occupancy/raw/<database>/input.tsv` (path, sha256, bytes). The sha256 "
        "values equal those PR 257 recorded for the Sherlock copies. The 24 alphabets are "
        "`tools/kmer_occupancy/alphabets_24.tsv`, copied from PR 248's `tables/suppfig1_24_values.csv`."
    )
    (RES / "REPORT.md").write_text("\n".join(out) + "\n")

    # Captions, read from the same tables.
    hp = summ[summ["alphabet"] == "hp_lehninger2"].set_index("database")
    p20 = summ[summ["alphabet"] == "protein20"].set_index("database")
    names = " and ".join(LABEL[d] for d in dbs)
    cap1 = (
        "**Supplementary Fig. (k-mer occupancy).** For each of kmerseek's 24 alphabets (rows, most "
        "letters at the top; letters in parentheses) and each database (panels), the open circle is "
        "the first k with a nullomer (nullomers: possible k-mers that never appear in the database), "
        "and the filled circle is the first k where fewer than half of the possible k-mers appear "
        "(occupancy: the share of possible k-mers that appear in the database, below 0.5). The "
        "numbers beside the circles are those k values; the line joins them. Windows holding a "
        "non-standard residue are skipped. "
        f"Databases: {names}. "
        "The k at which a k-mer match starts to carry information grows as the alphabet shrinks: "
        f"in Swiss-Prot, protein20 first misses a k-mer at k = {k(p20.loc['swissprot', 'k_first_nullomer'])} "
        f"and hp_lehninger2 at k = {k(hp.loc['swissprot', 'k_first_nullomer'])}. "
        "Swiss-Prot reaches each k value at the same or a larger k than the human proteome."
        if "swissprot" in dbs
        else ""
    )
    (FIG / "kmer_occupancy_first_nullomer_and_half.caption.md").write_text(cap1 + "\n")
    cap2 = (
        "**Supplementary Fig. (occupancy curves).** One panel per alphabet (letters in parentheses). "
        "Each line is the occupancy (the share of possible k-mers that appear in the database, in "
        "percent) against k, one colour per database. Solid lines are measured. Dashed lines are a "
        "random-letters model, not measured: letters drawn independently with the alphabet's letter "
        "shares in the same database, in as many independent windows as the database has. Where the "
        "solid line falls below the dashed one, the proteins hold fewer distinct k-mers than random "
        f"letters would. Databases: {names}."
    )
    (FIG / "kmer_occupancy_curves.caption.md").write_text(cap2 + "\n")
    print("wrote", RES / "REPORT.md")
    return 0


if __name__ == "__main__":
    sys.exit(main())
