"""Write results/kmer_occupancy/REPORT.md and the three figure captions from the tables.

The counts, k values, releases, run times and check results are read from files:
kmer_occupancy.tsv, kmer_occupancy_summary.tsv, checks.tsv, alphabets_24.tsv, and input.tsv
and log_*.tsv in the raw folders. These parts are typed into this script instead:

* the comparison with PR 257's checksums and counts, made by hand on 2026-12-22 and printed
  only for the releases it was made on (COMPARED);
* the numbers about notebook 24 in section 7;
* the statuses of the cargo and pytest checks (C1, C2, M1-M5, clippy, the mutated counter).
  They were run by hand, and the report says so. This script does not re-run them.
"""

import argparse
import sys
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
from kmer_occupancy_merge import CHECKS, find_folder, read_tsv  # noqa: E402
from kmer_occupancy_run import DATABASES, DEFAULT_ALPHABETS  # noqa: E402

LAPTOP = ["human", "swissprot"]
UNIREF = ["uniref50", "uniref90", "uniref100"]
NAME = {
    "human": "Human (UniProt UP000005640, {})",
    "swissprot": "Swiss-Prot ({})",
    "uniref50": "UniRef50 ({})",
    "uniref90": "UniRef90 ({})",
    "uniref100": "UniRef100 ({})",
}
# Releases whose sha256 or md5 and 20 residue counts were compared with PR 257's files
# (docs/figure1b/counts/ at commit 87989bf8) by hand on 2026-12-22. All were equal.
COMPARED = {
    "human": "2026_03",
    "swissprot": "2026_03",
    "uniref50": "2026_04",
    "uniref90": "2026_04",
    "uniref100": "2026_04",
}
WINDOW = (
    "A window is k residues in a row inside one protein; windows holding anything other than "
    "the 20 standard amino acids are skipped. "
)
NOT_REACHED = "not reached within the k range counted"
BY_HAND = "done; run by hand, status not read from a file"
PASS_BY_HAND = "pass when run by hand"


def k(x):
    return "NA" if pd.isna(x) else str(int(x))


def and_list(items):
    """a / a and b / a, b and c."""
    items = list(items)
    return " and ".join([", ".join(items[:-1])] * bool(items[:-1]) + items[-1:])


def smaller_than_a_bigger_alphabet(s):
    """Alphabets whose k_first_nullomer is below that of an alphabet with more letters."""
    return [
        (r["alphabet"], int(r["k_first_nullomer"]))
        for _, r in s.iterrows()
        if (
            s["k_first_nullomer"][s["n_letters"] > r["n_letters"]]
            > r["k_first_nullomer"]
        ).any()
    ]


def never_falls(summ, dbs):
    """True if both measured k values were reached in every one of dbs, and neither is
    smaller in a database than in the one before it, for any alphabet."""
    for col in ["k_first_nullomer", "k_half_occupancy"]:
        wide = summ.pivot(index="alphabet", columns="database", values=col)[dbs]
        steps = wide.diff(axis=1).iloc[:, 1:]
        if wide.isna().any(axis=None) or (steps < 0).any(axis=None):
            return False
    return True


def uniref_section(w, table, summ):
    """Report section 5: the three UniRef levels side by side."""
    levels = UNIREF
    t = table.set_index(["alphabet", "database", "k"])
    half = summ.set_index(["alphabet", "database"])["k_half_occupancy"]
    w(
        "UniRef50 and UniRef90 are UniRef100 with similar sequences merged at 50% and 90% identity. "
        "k is the k_half_occupancy measured in UniRef100. Where that k was not counted in all "
        "three levels, the table uses the largest k counted in all three and says so.\n"
    )
    w(
        "| Alphabet | k | Quantity | UniRef50 | UniRef90 | UniRef100 | UniRef50 / UniRef100 |"
    )
    w("|---|---|---|---|---|---|---|")
    falls = []
    for name in ["hp_lehninger2", "dayhoff6", "protein20"]:
        at_half = half[(name, "uniref100")]
        # Each level stops at its own k_max, so take the largest k all three reached.
        shared = min(
            table[(table["alphabet"] == name) & (table["database"] == d)]["k"].max()
            for d in levels
        )
        kk = int(shared) if pd.isna(at_half) else min(int(at_half), int(shared))
        shown_k = str(kk)
        if kk != at_half:
            shown_k += f" (largest k counted in all three; k_half_occupancy in UniRef100 is {k(at_half)})"
        ratio = {}
        for q in ["n_windows", "n_observed"]:
            v = [
                int(t.loc[(name, d, kk), q]) if (name, d, kk) in t.index else None
                for d in levels
            ]
            ratio[q] = None if None in (v[0], v[2]) else v[0] / v[2]
            shown = " | ".join("NA" if x is None else f"{x:,}" for x in v)
            r = "NA" if ratio[q] is None else f"{ratio[q]:.2f}"
            w(f"| {name} | {shown_k} | {q} | {shown} | {r} |")
        if None not in ratio.values():
            falls.append(
                f"{name} (k = {kk}): windows fall by {1 - ratio['n_windows']:.0%}, "
                f"observed k-mers by {1 - ratio['n_observed']:.0%}"
            )
    w("")
    w("From UniRef100 to UniRef50: " + "; ".join(falls) + ".\n")
    broken = []
    for name in summ["alphabet"].unique():
        p = table[table["alphabet"] == name].pivot(
            index="k", columns="database", values="n_observed"
        )
        p = p[levels].dropna()
        bad = p[(p["uniref50"] > p["uniref90"]) | (p["uniref90"] > p["uniref100"])]
        if len(bad):
            broken.append(f"{name} at k = {', '.join(str(x) for x in bad.index)}")
    w(
        "n_observed(UniRef50) <= n_observed(UniRef90) <= n_observed(UniRef100) at every k counted in "
        "all three: "
        + (
            f"holds for all {summ['alphabet'].nunique()} alphabets."
            if not broken
            else "broken for " + "; ".join(broken) + "."
        )
        + "\n"
    )


def main(argv=None):
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--results", type=Path, default=REPO / "results/kmer_occupancy")
    p.add_argument(
        "--raw",
        type=Path,
        nargs="+",
        help="the --raw folders the merge was given (default: <results>/raw)",
    )
    p.add_argument("--figures", type=Path, default=REPO / "figures")
    args = p.parse_args(argv)
    raw = args.raw or [args.results / "raw"]
    na = dict(na_values=["NA"], keep_default_na=False, sep="\t")
    table = pd.read_csv(args.results / "kmer_occupancy.tsv", **na)
    summ = pd.read_csv(args.results / "kmer_occupancy_summary.tsv", **na)
    checks = pd.read_csv(args.results / "checks.tsv", sep="\t", keep_default_na=False)
    summ = summ.sort_values(
        ["database", "n_letters", "alphabet"], ascending=[True, False, True]
    )
    dbs = [d for d in DATABASES if d in set(summ["database"])]
    no_laptop = [d for d in LAPTOP if d not in dbs]
    no_uniref = [d for d in UNIREF if d not in dbs]
    n_alphabets = summ["alphabet"].nunique()
    release = dict(zip(table["database"], table["database_release"]))
    label = {d: NAME[d].format(release[d]) for d in dbs}
    logs, inputs = {}, {}
    for db in dbs:
        folder = find_folder(raw, db)
        if folder is None:
            sys.exit(f"{db} is in the tables but not under --raw {raw}")
        inputs[db] = read_tsv(folder / "input.tsv")[0]
        if inputs[db]["release"] != release[db]:
            sys.exit(
                f"{folder} holds release {inputs[db]['release']}, but the tables have "
                f"{release[db]}: give the --raw folders the merge was given"
            )
        logs[db] = pd.concat(
            [pd.read_csv(f, sep="\t") for f in sorted(folder.glob("log_*.tsv"))]
        )

    out = []
    w = out.append
    w(f"# k-mer occupancy and nullomers for kmerseek's {n_alphabets} alphabets\n")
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
        "`n_windows` is the number of windows in the database at one k. `n_observed` is the number "
        "of different k-mers seen in them. `k_max` is the largest k counted: the first k where the "
        "database has fewer windows than half of the possible k-mers, so that occupancy must be "
        "below half there, or an earlier k if the memory limit was reached.\n"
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
        "Figures: [human, Swiss-Prot and UniRef50 in one plot](../../figures/kmer_occupancy_compare_databases.png), "
        "[first nullomer and half occupancy](../../figures/kmer_occupancy_first_nullomer_and_half.png), "
        "[occupancy curves](../../figures/kmer_occupancy_curves.png).\n"
    )

    w("## 1. Checklist\n")
    not_pass = checks[checks["status"] != "pass"]
    if (checks["status"] == "FAIL").any():
        merge_status = "FAILED"
    elif len(not_pass):
        merge_status = "done, but without a pass: " + ", ".join(
            f"{c['check']} ({c['status']})" for _, c in not_pass.iterrows()
        )
    else:
        merge_status = "done"
    w("| Step | Status |\n|---|---|")
    steps = [
        (
            "Counter crate `tools/kmer_occupancy` (windows, count, expected); cargo test and clippy clean",
            BY_HAND,
        ),
        (
            "Brute-force checks: C1, C2 and random proteins with 2, 20 letters (cargo + pytest)",
            BY_HAND,
        ),
        (
            f"Stage A: Swiss-Prot and human, all {n_alphabets} alphabets, on the laptop",
            f"no results for {and_list(no_laptop)}" if no_laptop else "done",
        ),
        (
            "Merge tables, checks C3 to C8",
            merge_status,
        ),
        ("Figures and captions", "done"),
        (
            "Stage B: UniRef50, UniRef90, UniRef100 on Sherlock",
            f"no results for {and_list(no_uniref)}" if no_uniref else "done",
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
            f"- **{label[db]}.** Every possible k-mer appears up to k = {minus1(r['k_first_nullomer'])}. "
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
    if no_uniref:
        w(
            f"Not computed: there are no results for {and_list(no_uniref)}. The Sherlock jobs are in "
            "`tools/kmer_occupancy/sherlock/` and `scripts/kmer_occupancy_sherlock.py`.\n"
        )
    else:
        uniref_section(w, table, summ)

    w("## 6. Checks\n")
    w("| Check | What | Status | Detail |\n|---|---|---|---|")
    what = {
        "C1": "Hand example MKVLA + MKVXLA, hp_lehninger2, k = 2: 7 windows, 3 observed, 1 nullomer",
        "C2": "First 2,000 Swiss-Prot records: Python set count equals Rust count (protein20 k 1-3, hp_lehninger2 k 5, 10, 15, dayhoff6 k 3, 5, 7)",
        "M1-M5": "Random-letters model tests in cargo; also a Python sum over every one of the a^k k-mers matches",
    }
    w(f"| C1 | {what['C1']} | {PASS_BY_HAND} | cargo test `c1_hand_example` |")
    w(
        f"| C2 | {what['C2']} | {PASS_BY_HAND} | pytest `test_c2_first_2000_swissprot_records` |"
    )
    for _, c in checks.iterrows():
        where = "all databases" if c["database"] == "all" else label.get(c["database"])
        w(
            f"| {c['check']} | {CHECKS[c['check']]} ({where or c['database']}) | "
            f"{c['status']} | {c['detail']} |"
        )
    w(
        f"| M1-M5 | {what['M1-M5']} | {PASS_BY_HAND} | cargo tests `m1`-`m4_m5`; pytest `test_expected_matches_sum_over_every_kmer` |"
    )
    w("")
    w(
        "Also tested: random proteins with lower case and non-standard residues, 2- and 20-letter "
        "alphabets, every counted k, against a plain set count (cargo and pytest); an X-rich protein "
        "where n_observed must stay at or below 2^k; a mutated counter (no reset at a non-standard "
        "residue) fails the tests.\n"
    )
    w(
        "C3 to C8 are read from `checks.tsv`, which the merge script writes. C1, C2, M1-M5 and the "
        "tests in the paragraph above were run by hand; this report does not re-run them or read "
        "their result from a file. C2 needs the Swiss-Prot file "
        "(`~/data/uniprot/uniprot_sprot.2026_03.fasta.gz`) and is skipped on a machine without it.\n"
    )

    w('## 7. The old "negative space" figure\n')
    w(
        'The figure "How much of HP space is negative space? (hp alphabet, Swiss-Prot)" is made in '
        "`notebooks/24-kmer-frequency-spectra-across-alphabets-ksizes.ipynb` (on main). Its `unique_kmers` "
        "is read from the header of the `kmerseek index --kmer-stats-out` histogram files, which use "
        "sourmash's `hp` encoding. That encoding turns any residue outside its table into the letter X "
        "(`aa_to_hp` returns `b'X'` for an unknown residue, sourmash 0.20.0 `src/encodings.rs`). So the "
        "count is over three symbols, h, p and X, and can pass 2^k; at k = 15 the notebook prints 72,543 "
        "against 32,768, which is 39,775 too many. A count made on 2026-12-19 while planning this work "
        "found 42,491 distinct k = 15 k-mers holding X in the notebook's Swiss-Prot copy. That is "
        "enough to account for the excess, but the numbers do not match exactly: 32,768 + 42,491 = "
        "75,259, which is 2,716 more than the notebook's 72,543. The difference was not traced, and "
        "the count was not re-run here. "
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
        "independently. The model treats both as independent. How much of the gap between measured "
        "and model comes from this was not measured."
    )
    pos = []
    over = {}
    top_gap = {}
    for db in dbs:
        t = table[table["database"] == db]
        dd = (
            (t["occupancy"] - t["expected_occupancy_random"])
            .groupby(t["alphabet"])
            .max()
        )
        above = [f"{a} (+{v:.2f})" for a, v in dd[dd > 0.05].items()]
        pos.append(f"{db}: " + (", ".join(above) or "none"))
        over[db] = set(dd[dd > 0.05].index)
        for a, v in dd.items():
            if a not in top_gap or v > top_gap[a][0]:
                top_gap[a] = (v, db)
    # Which alphabets have C as a letter on its own, read from the alphabet table.
    alpha = pd.read_csv(DEFAULT_ALPHABETS, sep="\t", comment="#")
    c_alone = {
        r["alphabet"] for _, r in alpha.iterrows() if "C" in r["classes"].split()
    }
    n_letters = dict(zip(alpha["alphabet"], alpha["n_letters"]))
    listed = sorted(set.union(*over.values()))
    every = sorted(set.intersection(*over.values()))
    c_every = [a for a in every if a in c_alone]
    c_some = [a for a in listed if a in c_alone and a not in every]
    c_never = sorted(c_alone - set(listed))
    other_every = [a for a in every if a not in c_alone]
    other_some = [a for a in listed if a not in c_alone and a not in every]
    sizes = sorted({int(n_letters[a]) for a in c_every})
    cys = (
        f"C is a letter on its own in {len(c_alone)} of the {len(alpha)} alphabets. "
        f"{len(c_every)} of them pass 0.05 in every database"
    )
    if c_every:
        cys += f" ({', '.join(c_every)}; {' or '.join(str(x) for x in sizes)} letters each)"
    if c_some:
        cys += f", {len(c_some)} in some databases only ({', '.join(c_some)})"
    cys += (
        f", and {len(c_never)} in none. "
        "If C clusters inside proteins, k-mers with several copies of it are seen more often than "
        "independent letters would allow. That was not tested here"
    )
    if other_every or other_some:
        cys += ", and it cannot explain every alphabet listed: "
    cys += "; ".join(
        f"{a} has no letter that is C alone and passes 0.05 in every database "
        f"(largest gap +{top_gap[a][0]:.2f}, in {top_gap[a][1]})"
        for a in other_every
    )
    if other_some:
        cys += (
            "; " if other_every else ""
        ) + f"{', '.join(other_some)} also have no letter that is C alone"
    cys += "."
    w(
        "- The measured line is not always below the model. Alphabets where measured occupancy "
        "exceeds the model by more than 0.05 at some k (largest gap in brackets): "
        + "; ".join(pos)
        + ". "
        + cys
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
    if no_laptop:
        w(f"- {and_list(no_laptop)}: no results under the folders merged.")
    if no_uniref:
        w(
            f"- {and_list(no_uniref)}: no results under the folders merged. The Sherlock jobs are "
            "submitted with `scripts/kmer_occupancy_sherlock.py`."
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
        f"- Rows where the model was not computed: {model_na}. The model adds up one term for each "
        "way k residues can be shared out among the letters, and is skipped above 1e9 terms "
        "(marked `too_many_count_vectors` in the table)."
    )
    w(
        "- The multi-pass fallback for large k was not needed and not written: every planned UniRef "
        "job fits one node (hsdm17 on UniRef100 goes to the bigmem partition).\n"
    )

    w("## Run details\n")
    w(
        "- Cargo.lock is committed in `tools/kmer_occupancy/`. The Sherlock build job, whose binary "
        "made the UniRef counts, loads `rust/1.90.0`. The compiler of the laptop runs (human, "
        "Swiss-Prot) was not recorded."
    )
    for db in dbs:
        lg = logs[db]
        threads = and_list(str(t) for t in sorted(set(lg["threads"])))
        w(
            f"- {db}: {len(lg)} count runs, {lg['seconds'].sum():.0f} s in total on {threads} "
            f"threads; median {lg['residues_per_second_per_thread'].median():.3g} residues per second per "
            f"thread (reading the FASTA on one thread is included); largest bitmaps "
            f"{lg['bitmap_gib'].max():.2f} GiB."
        )
    hashed = [d for d in dbs if inputs[d]["sha256"] != "not_computed"]
    unhashed = [d for d in dbs if d not in hashed]
    note = "- Inputs: `input.tsv` in each database's raw folder has the release, path and size"
    if hashed:
        note += f", and the sha256 for {and_list(hashed)}"
    if unhashed:
        note += f". No sha256 was computed for {and_list(unhashed)}"
    w(note + ".")
    same = [d for d in dbs if COMPARED[d] == release[d]]
    if same:
        note = "- Compared by hand on 2026-12-22 with the files of PR 257 (commit 87989bf8): "
        if [d for d in same if d in LAPTOP]:
            note += f"the sha256 of {and_list(d for d in same if d in LAPTOP)} is the same, and "
        note += f"the 20 residue counts of {and_list(same)} are the same."
        if [d for d in same if d in UNIREF]:
            note += (
                " For UniRef, the download job stops unless the md5 of the .gz is the one PR 257 "
                "recorded; its own record of that stayed on Sherlock's scratch disk."
            )
        w(note)
    w(
        f"- The {len(alpha)} alphabets are `tools/kmer_occupancy/alphabets_24.tsv`, copied from PR 248's "
        "`tables/suppfig1_24_values.csv`."
    )

    # Captions, read from the same tables.
    captions = {}
    hp = summ[summ["alphabet"] == "hp_lehninger2"].set_index("database")
    p20 = summ[summ["alphabet"] == "protein20"].set_index("database")
    names = ", ".join(label[d] for d in dbs)
    cap1 = (
        f"**Supplementary Fig. (k-mer occupancy).** For each of kmerseek's {n_alphabets} alphabets (rows, most "
        "letters at the top; letters in parentheses) and each database (panels), the open circle is "
        "the first k with a nullomer (nullomers: possible k-mers that never appear in the database), "
        "and the filled circle is the first k where fewer than half of the possible k-mers appear "
        "(occupancy: the share of possible k-mers that appear in the database, below 0.5). The "
        "numbers beside the circles are those k values; the line joins them. The k axis is spaced by "
        f"ratio: the step from 5 to 10 is as wide as the step from 10 to 20. {WINDOW}"
        f"Databases: {names}."
    )
    if "swissprot" in dbs:
        sp = summ[summ["database"] == "swissprot"]
        below = [f"{a} ({v})" for a, v in smaller_than_a_bigger_alphabet(sp)]
        cap1 += (
            " The first k with a nullomer is mostly larger in alphabets with fewer letters: in "
            f"Swiss-Prot it is {k(p20.loc['swissprot', 'k_first_nullomer'])} for protein20 and "
            f"{k(hp.loc['swissprot', 'k_first_nullomer'])} for hp_lehninger2."
        )
        if below:
            cap1 += (
                f" The exceptions in Swiss-Prot, where an alphabet with more letters has a larger k, "
                f"are {and_list(below)}."
            )
        two = sp[sp["n_letters"] == 2].set_index("alphabet")["k_first_nullomer"]
        rest = two.drop("cys2")
        cap1 += (
            " This k depends on the letter shares as well as on the number of letters: cys2, with "
            f"2 letters, first misses a k-mer at k = {k(two['cys2'])}, and the {len(rest)} other "
            f"alphabets with 2 letters at k = {k(rest.min())} to {k(rest.max())}."
        )
        if "human" in dbs and never_falls(summ, ["human", "swissprot"]):
            cap1 += " Swiss-Prot reaches each k value at the same or a larger k than the human proteome."
    captions["kmer_occupancy_first_nullomer_and_half"] = cap1
    cmp_dbs = [d for d in ["human", "swissprot", "uniref50"] if d in dbs]
    span = "; ".join(
        f"{label[d]}, {k(hp.loc[d, 'k_first_nullomer'])} and {k(hp.loc[d, 'k_half_occupancy'])}"
        for d in cmp_dbs
    )
    cap3 = (
        f"**Supplementary Fig. (k-mer occupancy across databases).** Rows are kmerseek's {n_alphabets} alphabets, "
        "with the number of letters in parentheses. Each row has one line per database, in the colour "
        "of that database. Open circle: the first k with a nullomer (nullomers: possible k-mers that "
        "never appear in the database). Filled circle: the first k where occupancy (the share of "
        "possible k-mers that appear in the database) is below half. The numbers are those k values. "
        "The k axis is spaced by ratio: the step from 5 to 10 is as wide as the step from 10 to 20. "
        f"{WINDOW}For hp_lehninger2 the two k values are: {span}."
    )
    if len(cmp_dbs) > 1 and never_falls(summ, cmp_dbs):
        cap3 += " In every alphabet, both k values are the same or larger in each larger database."
    if cmp_dbs:  # the figure is not drawn without one of them
        captions["kmer_occupancy_compare_databases"] = cap3
    cap2 = (
        "**Supplementary Fig. (occupancy curves).** One panel per alphabet (letters in parentheses). "
        "Each line is the occupancy (the share of possible k-mers that appear in the database, in "
        "percent) against k, one colour per database. Solid lines are measured. Dashed lines are a "
        "random-letters model, not measured: letters drawn independently with the alphabet's letter "
        "shares in the same database, in as many independent windows as the database has. "
        f"{WINDOW}The grey line marks half of the possible k-mers. "
        "Each database's lines stop at the first k where it has fewer windows than half of the "
        "possible k-mers; larger k were not counted. Where the "
        "solid line falls below the dashed one, the proteins hold fewer distinct k-mers than random "
        f"letters would. Databases: {names}."
    )
    captions["kmer_occupancy_curves"] = cap2

    # Everything is written at the end, so a failure above leaves the old files together.
    (args.results / "REPORT.md").write_text("\n".join(out) + "\n")
    for name, text in captions.items():
        (args.figures / f"{name}.caption.md").write_text(text + "\n")
    print("wrote", args.results / "REPORT.md", "and", len(captions), "captions")
    return 0


if __name__ == "__main__":
    sys.exit(main())
