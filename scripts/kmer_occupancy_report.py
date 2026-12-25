"""Write results/kmer_occupancy/REPORT.md and the three figure captions from the tables.

The counts, k values, releases, run times and check results are read from files:
kmer_occupancy.tsv, kmer_occupancy_summary.tsv, checks.tsv, alphabets_24.tsv, and input.tsv
and log_*.tsv in the raw folders. These parts are typed into this script instead:

* the comparison with PR 286's checksums and counts, made by hand on 2026-12-23 and printed
  only for databases whose counts and FASTA are still the ones compared (COMPARED);
* the job, commit, date and compiler that made the counts, printed only for databases whose
  logs, of every alphabet, are still the ones from that job (RUN_LOG);
* the numbers about notebook 24 in section 7;
* the statuses of the cargo and pytest checks (C1, C2, M1-M5, clippy, the mutated counter).
  They were run by hand, and the report says so. This script does not re-run them.
"""

import argparse
import hashlib
import sys
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
from kmer_occupancy_merge import CHECKS, find_folder, read_tsv  # noqa: E402
from kmer_occupancy_run import (  # noqa: E402
    C2_FASTA,
    COMPARE,
    DATABASES,
    DEFAULT_ALPHABETS,
    TABLES,
    count_problem,
    read_alphabets,
    refuse_old_names,
)

SMALL_DATABASES = ["human", "swissprot"]
UNIREF = ["uniref50", "uniref90", "uniref100"]
NAME = {
    "human": "Human (UniProt UP000005640, {})",
    "swissprot": "Swiss-Prot ({})",
    "uniref50": "UniRef50 ({})",
    "uniref90": "UniRef90 ({})",
    "uniref100": "UniRef100 ({})",
}
# What was compared by hand on 2026-12-23 with PR 286's files (docs/figure1b/counts/ at commit
# 46d9287d), and was equal: the sha256 of the human and Swiss-Prot FASTA files, and the 20
# residue counts of all five databases (kept here as the sha256 of residue_counts_<db>.tsv).
COMPARED_FASTA = {
    "human": "9ff6719ed2f8cd86614277fec86e729d26c3cd1f8edd95e8f8d44b219f9bee01",
    "swissprot": "ee99d69f61547d4730fb5e3f71fa574447fbf51f7e841704a3b0f18b98321ac5",
}
COMPARED = {
    "human": "6c0df3c3bfd228c7d5b8a2e5b1001371fb8147c781ed136edbd2bed93ce0147b",
    "swissprot": "b8ae7121a93e9af590ef8583c704186e70e2103a727f25eb903abc4097b3fcb0",
    "uniref50": "759ddbfdba34c2ea25c50d15cd793f5c5e3a62eca9cee5616065e777a8981ec1",
    "uniref90": "b7f1d1b8099c6902d7c18a9850e9d8b1fff50bca9c7762f26369d68fee2dce0d",
    "uniref100": "dfa8f4cfd381b5a07e28ddd51090566c34880e7084054f03f77519189d2de51e",
}
# run_log_sum() of the logs, which hold the run times, for the counts whose job is known. After a
# recount, replace the sum and the job's facts in the "Run details" section, or delete the entry.
RUN_LOG = {
    "human": "b33fde5983fb53f22cc626656cf966ea6fde0e13f99bd07f73bc140abf1fd241",
    "swissprot": "90ebe33eb0b8ca54ede18928c0d969b7f325fb3d2d58b9c56799850d077bd435",
    "uniref50": "e79023feb3a7dd29738942701d11da4b42c5eacacd58d1d40c08f88a0b78b7d3",
    "uniref90": "6a9ba8879ccd853e9b40982f1d66d34c2ca732e71dc98b5122c3e9def84bfaec",
    "uniref100": "d34cfb4cec4f92400ce2952d9c229b0311f92f35fdad98812da08469dc2147e5",
}
# Alphabets that the text uses as examples.
EXAMPLES = ["protein20", "dayhoff6", "hp_lehninger2", "cys2"]
WINDOW = (
    "A window is k residues in a row inside one protein; windows holding anything other than "
    "the 20 standard amino acids are skipped. "
)
BY_HAND = "done; run by hand, status not read from a file"
PASS_BY_HAND = "pass when run by hand"


def run_log_sum(folder, names):
    """One sha256 over the logs of all these alphabets."""
    total = hashlib.sha256()
    for name in sorted(names):
        total.update(f"{name}\n".encode() + (folder / f"log_{name}.tsv").read_bytes())
    return total.hexdigest()


def k(x):
    return "NA" if pd.isna(x) else str(int(x))


def reached(x):
    """A k value for a sentence."""
    return "not reached" if pd.isna(x) else str(int(x))


def all_appear(first_nullpeptide, k_max, some="every possible k-mer appears"):
    if pd.isna(first_nullpeptide):
        return f"{some} at every k counted (up to k = {k_max})"
    return f"{some} up to k = {int(first_nullpeptide) - 1}"


def half_gone(half, k_max):
    if pd.isna(half):
        return f"at least half still appear at k = {k_max}, the largest k counted"
    return f"at k = {int(half)} fewer than half appear"


def change_section(w, change, summ, table, release):
    """What the last recount changed, for databases whose tables are still that recount."""
    k_columns = [c for c in summ.columns if c.startswith("k_")]
    nullpeptides = {
        (r["database"], r["alphabet"], str(r["k"])): str(r["n_nullpeptides"])
        for _, r in table.iterrows()
    }

    def count(r, when):
        n, first = r[f"n_nullpeptides_{when}"], "k_first_nullpeptide"
        if n == "NA":
            return "none found"
        same = r[f"{first}_old"] == r[f"{first}_new"]
        return f"{int(n):,}" + ("" if same else f" at k = {r[f'{first}_{when}']}")

    absent = [
        d for d in summ["database"].unique() if d not in {r["database"] for r in change}
    ]
    if absent:
        print(
            f"change_from_last_release.tsv has no rows for {and_list(absent)}. That is right for a "
            "database whose release did not change; the report says nothing about a change in it"
        )
    for db, t in summ.groupby("database", sort=False):
        if db in absent:
            continue
        rows = {r["alphabet"]: r for r in change if r["database"] == db}
        now = {r["alphabet"]: r for _, r in t.iterrows()}
        if set(rows) != set(now) or any(
            r["new_release"] != release[db]
            or any(r[f"{c}_new"] != k(now[a][c]) for c in k_columns)
            or r["n_nullpeptides_new"]
            != nullpeptides.get((db, a, r["k_first_nullpeptide_new"]), "NA")
            for a, r in rows.items()
        ):
            print(
                f"the rows of {db} in change_from_last_release.tsv are not those of the "
                "present tables: the report leaves them out"
            )
            continue
        old = {r["old_release"] for r in rows.values()}
        moved = {
            a: [
                f"{c} {r[f'{c}_old']} to {r[f'{c}_new']}"
                for c in k_columns
                if r[f"{c}_old"] != r[f"{c}_new"]
            ]
            for a, r in rows.items()
        }
        moved = [f"{a} ({', '.join(ks)})" for a, ks in moved.items() if ks]
        fewer = [
            r
            for r in rows.values()
            if r["n_nullpeptides_old"] != r["n_nullpeptides_new"]
        ]
        text = f"Change in {db} from release {and_list(sorted(old))} to {release[db]}: "
        if moved:
            text += f"k values of section 2 changed in {'; '.join(moved)}."
        else:
            text += "no alphabet changed in any of the k values of section 2."
        if fewer:
            text += (
                " The number of nullpeptides at the first k with one changed in "
                + "; ".join(
                    f"{r['alphabet']} ({count(r, 'old')} to {count(r, 'new')})"
                    for r in fewer
                )
            )
            text += "."
        same = [
            f"{r['alphabet']} ({count(r, 'old')} and {count(r, 'new')})"
            for r in rows.values()
            if r["n_nullpeptides_old"] == r["n_nullpeptides_new"]
            and r["k_first_nullpeptide_old"] != r["k_first_nullpeptide_new"]
        ]
        if same:
            text += (
                " The number of nullpeptides at the first k with one is the same in "
                f"{'; '.join(same)}."
            )
        w(text + " Every alphabet is in `change_from_last_release.tsv`.\n")


def compare_with_raw(folder, db, table):
    """Stop unless the tables hold the counts that are in the raw folder."""
    cols = ["k", "n_windows", "n_observed"]
    for name, t in table[table["database"] == db].groupby("alphabet"):
        problem = count_problem(folder, name)
        if problem:
            sys.exit(f"{folder}: the count of {name} is {problem}")
        raw = [
            [int(r[c]) for c in cols] for r in read_tsv(folder / f"count_{name}.tsv")
        ]
        if raw != t[cols].values.tolist():
            sys.exit(
                f"the tables do not hold the {name} counts in {folder}. Run "
                "scripts/kmer_occupancy_merge.py again; the report was not written."
            )


def and_list(items):
    """a / a and b / a, b and c."""
    items = list(items)
    return " and ".join([", ".join(items[:-1])] * bool(items[:-1]) + items[-1:])


def smaller_than_a_bigger_alphabet(s):
    """Alphabets whose k_first_nullpeptide is below that of an alphabet with more letters."""
    return [
        (r["alphabet"], int(r["k_first_nullpeptide"]))
        for _, r in s.iterrows()
        if (
            s["k_first_nullpeptide"][s["n_letters"] > r["n_letters"]]
            > r["k_first_nullpeptide"]
        ).any()
    ]


def never_falls(summ, dbs):
    """True if both measured k values were reached in every one of dbs, and neither is
    smaller in a database than in the one before it, for any alphabet."""
    for col in ["k_first_nullpeptide", "k_half_occupancy"]:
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
    p.add_argument(
        "--alphabets-file",
        type=Path,
        default=DEFAULT_ALPHABETS,
        help="the file the merge was given",
    )
    args = p.parse_args(argv)
    refuse_old_names(
        args.results,
        [*TABLES, "nullpeptides_numpy_check.tsv", "change_from_last_release.tsv"],
    )
    raw = args.raw or [args.results / "raw"]
    na = dict(na_values=["NA"], keep_default_na=False, sep="\t")
    # As text, because pandas would read the label 2026.10 as the number 2026.1.
    table = pd.read_csv(
        args.results / "kmer_occupancy.tsv", dtype={"database_release": str}, **na
    )
    summ = pd.read_csv(args.results / "kmer_occupancy_summary.tsv", **na)
    checks = pd.read_csv(args.results / "checks.tsv", sep="\t", keep_default_na=False)
    summ = summ.sort_values(
        ["database", "n_letters", "alphabet"], ascending=[True, False, True]
    )
    dbs = [d for d in DATABASES if d in set(summ["database"])]
    no_small = [d for d in SMALL_DATABASES if d not in dbs]
    no_uniref = [d for d in UNIREF if d not in dbs]
    n_alphabets = summ["alphabet"].nunique()
    lacking = set(EXAMPLES) - set(summ["alphabet"])
    if lacking:
        sys.exit(
            f"the report's text needs these alphabets: {and_list(sorted(lacking))}"
        )
    groups = {
        name: classes for name, _n, classes in read_alphabets(args.alphabets_file)
    }
    unknown = set(summ["alphabet"]) - set(groups)
    if unknown:
        sys.exit(f"{args.alphabets_file} has no {and_list(sorted(unknown))}")
    alphabets_path = args.alphabets_file.resolve()
    if alphabets_path.is_relative_to(REPO):
        alphabets_path = alphabets_path.relative_to(REPO)
    hydrophobic, polar = groups["hp_lehninger2"].split()
    what_is_an_alphabet = (
        "An alphabet sorts the 20 standard amino acids into groups and writes every residue as "
        "the letter of its group. hp_lehninger2, for example, has two letters: hydrophobic "
        f"({hydrophobic}) and polar ({polar}). The groups of every alphabet are in "
        f"`{alphabets_path}`. "
    )
    release = dict(zip(table["database"], table["database_release"]))
    label = {d: NAME[d].format(release[d]) for d in dbs}
    logs, inputs, downloads, known_run = {}, {}, set(), set()
    for db in dbs:
        folder = find_folder(raw, db, list(summ["alphabet"].unique()))
        if folder is None:
            sys.exit(f"{db} is in the tables but not under --raw {raw}")
        inputs[db] = read_tsv(folder / "input.tsv")[0]
        if inputs[db]["release"] != release[db]:
            sys.exit(
                f"{folder} holds release {inputs[db]['release']}, but the tables have "
                f"{release[db]}: give the --raw folders the merge was given"
            )
        compare_with_raw(folder, db, table)
        if (folder / "download_record.tsv").exists():
            downloads.add(db)
        names_here = summ[summ["database"] == db]["alphabet"]
        if run_log_sum(folder, names_here) == RUN_LOG.get(db):
            known_run.add(db)
        logs[db] = pd.concat(
            [pd.read_csv(folder / f"log_{a}.tsv", sep="\t") for a in names_here]
        )
    cmp_dbs = [d for d in COMPARE if d in dbs]
    figures = {
        "kmer_occupancy_compare_databases": f"{and_list(label[d].split(' (')[0] for d in cmp_dbs)} in one plot",
        "kmer_occupancy_first_nullpeptide_and_half": "first nullpeptide and half occupancy",
        "kmer_occupancy_curves": "occupancy curves",
    }
    if not cmp_dbs:  # that figure is not drawn without one of them
        del figures["kmer_occupancy_compare_databases"]
    no_figure = [f for f in figures if not (args.figures / f"{f}.png").exists()]

    out = []
    w = out.append
    w(f"# k-mer occupancy and nullpeptides for kmerseek's {n_alphabets} alphabets\n")
    w(
        "A k-mer is a run of k letters. Occupancy: the share of possible k-mers that appear in the database. "
        "Nullpeptides: possible k-mers that never appear in the database. "
        "Georgakopoulos-Soares and others (2021, doi:10.1186/s13059-021-02459-z) use this word for proteins "
        'and "nullomer" for DNA; some papers say "nullomer" for proteins too. '
        'Here "nullpeptide" is used for k-mers in any alphabet, '
        "also when a letter stands for a group of amino acids. "
        + what_is_an_alphabet
        + "An alphabet with `a` letters has `a^k` possible k-mers. "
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
        "`k_first_nullpeptide` is the smallest k with at least one nullpeptide. `k_half_occupancy` is the "
        "smallest k where fewer than half of the possible k-mers appear. Values ending in `_random` "
        "come from a random-letters model, not from counting: letters drawn independently with the "
        "alphabet's letter shares (the fraction of the residues that each letter covers) in the same "
        "database, in as many independent windows as the "
        "database has. `k_first_nullpeptide_random` is the smallest k where the model expects at least "
        "one nullpeptide; `k_half_occupancy_random` is the smallest k where the model's expected "
        "occupancy is below 0.5. These are model definitions, not the measured ones.\n"
    )
    w(
        "Figures: "
        + ", ".join(f"[{text}](../../figures/{f}.png)" for f, text in figures.items())
        + ".\n"
    )

    w("## 1. Checklist\n")
    not_pass = checks[checks["status"] != "pass"]
    if len(not_pass):  # the merge writes no tables when a check fails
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
            f"Counts of Swiss-Prot and human, all {n_alphabets} alphabets",
            f"no results for {and_list(no_small)}" if no_small else "done",
        ),
        (
            "Merge tables, checks C3 to C10",
            merge_status,
        ),
        (
            "Figures",
            (
                f"missing: {and_list(no_figure)}"
                if no_figure
                else "drawn; this script does not check that they are newer than the tables"
            ),
        ),
        (
            f"Counts of UniRef50, UniRef90 and UniRef100, all {n_alphabets} alphabets",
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
        "| Database | Alphabet | Letters | k_first_nullpeptide | k_half_occupancy | k_first_nullpeptide_random | "
        "k_half_occupancy_random | k_max | n_windows at k = 1 |"
    )
    w("|---|---|---|---|---|---|---|---|---|")
    for db in dbs:
        for _, r in summ[summ["database"] == db].iterrows():
            w(
                f"| {db} | {r['alphabet']} | {r['n_letters']} | {k(r['k_first_nullpeptide'])} | "
                f"{k(r['k_half_occupancy'])} | {k(r['k_first_nullpeptide_random'])} | "
                f"{k(r['k_half_occupancy_random'])} | {r['k_max']} | {r['n_windows_at_k1']:,} |"
            )
    w("")

    w("## 3. What the table shows, with hp_lehninger2 as the example\n")
    for db in dbs:
        r = summ[(summ["database"] == db) & (summ["alphabet"] == "hp_lehninger2")].iloc[
            0
        ]
        w(
            f"- **{label[db]}.** Measured: {all_appear(r['k_first_nullpeptide'], r['k_max'])}; "
            f"{half_gone(r['k_half_occupancy'], r['k_max'])}. In the random-letters model: "
            f"{all_appear(r['k_first_nullpeptide_random'], r['k_max'], 'less than one nullpeptide is expected')}; "
            f"{half_gone(r['k_half_occupancy_random'], r['k_max'])}."
        )
    w("")

    w("## 4. Measured minus model occupancy at the measured k_half_occupancy\n")
    w(
        "Negative: fewer k-mers appear than random letters would give at the same number of windows. "
        "The difference is taken before rounding, so it can differ by 0.0001 from the "
        "difference of the two printed values.\n"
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
        "C1": "Hand example MKVLA + MKVXLA, hp_lehninger2, k = 2: 7 windows, 3 observed, 1 nullpeptide",
        "C2": f"First 2,000 records of Swiss-Prot {Path(C2_FASTA).parent.name}: Python set count equals Rust count (protein20 k 1-3, hp_lehninger2 k 5, 10, 15, dayhoff6 k 3, 5, 7)",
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
        "C3 to C10 are read from `checks.tsv`, which the merge script writes. C1, C2, M1-M5 and the "
        "tests in the paragraph above were run by hand; this report does not re-run them or read "
        "their result from a file. C2 needs the Swiss-Prot file "
        f"(`{C2_FASTA}`) and is skipped on a machine without it, "
        "which includes GitHub's.\n"
    )
    numpy_file = args.results / "nullpeptides_numpy_check.tsv"
    small = [d for d in SMALL_DATABASES if d in dbs]
    if small and not numpy_file.exists():
        print(f"no {numpy_file}: the report leaves out the second count")
    if numpy_file.exists() and small:
        # The present tables at the first k with a nullpeptide; the only k the numpy count is for.
        want = {}
        for _, r in table[table["n_nullpeptides"] > 0].sort_values("k").iterrows():
            key = (r["database"], r["alphabet"])
            want.setdefault(key, (r["k"], r["n_windows"], r["n_nullpeptides"]))
        checked = {}
        for r in read_tsv(numpy_file):
            key = (r["database"], r["alphabet"])
            got = tuple(int(r[c]) for c in ("k", "n_windows", "n_nullpeptides"))
            if (
                r["database"] in small
                and r["fasta_sha256"] == inputs[r["database"]]["sha256"]
                and key in want
                and got[0] == want[key][0]
            ):
                checked[key] = got
        covered = {d: sum(key[0] == d for key in checked) for d in small}
        n_names = {d: int((summ["database"] == d).sum()) for d in small}
        if checked:
            where = and_list(
                f"{d} ({covered[d]} of {n_names[d]} alphabets)"
                for d in small
                if covered[d]
            )
            equal = sum(got == want[key] for key, got in checked.items())
            w(
                f"A second count, made with numpy from the same FASTA files, covers {where}, at each "
                "alphabet's first k with a nullpeptide. The number of windows and the number of "
                f"nullpeptides equal the tables in {equal} of {len(checked)} cases. "
                "`nullpeptides_numpy_check.tsv`, from `scripts/kmer_occupancy_check_nullpeptides.py`, has "
                "the counts and the first 20 nullpeptides. In those, each letter is the first amino "
                "acid of its group and stands for the whole group.\n"
            )
        if not all(covered.values()):
            w(
                "There is no numpy count of the present files of "
                f"{and_list(d for d in small if not covered[d])}.\n"
            )

    change_file = args.results / "change_from_last_release.tsv"
    if change_file.exists():
        change_section(w, read_tsv(change_file), summ, table, release)
    else:
        print(f"no {change_file}: the report does not say what changed")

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

    w("## 8. Caveats\n")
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
    groups = {a: groups[a] for a in groups if a in set(summ["alphabet"])}
    c_alone = {a for a, classes in groups.items() if "C" in classes.split()}
    n_letters = {a: len(classes.split()) for a, classes in groups.items()}
    listed = sorted(set.union(*over.values()))
    every = sorted(set.intersection(*over.values()))
    c_every = [a for a in every if a in c_alone]
    c_some = [a for a in listed if a in c_alone and a not in every]
    c_never = sorted(c_alone - set(listed))
    other_every = [a for a in every if a not in c_alone]
    other_some = [a for a in listed if a not in c_alone and a not in every]
    sizes = sorted({int(n_letters[a]) for a in c_every})
    cys = (
        f"C is a letter on its own in {len(c_alone)} of the {n_alphabets} alphabets. "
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
        "- A nullpeptide is not shown to be forbidden by biology. A k-mer can be absent because the "
        "database is too small; section 4 shows how far each alphabet is from the model."
    )
    w(
        "- The k values belong to an (alphabet, database) pair, not to the alphabet alone: a larger "
        "database fills more of the space."
    )
    w("- The model is a reference line, not a test of protein function.\n")

    w("## 9. Not computed, and why\n")
    if no_small:
        w(f"- {and_list(no_small)}: no results under the folders merged.")
    if no_uniref:
        w(
            f"- {and_list(no_uniref)}: no results under the folders merged. The Sherlock jobs are "
            "submitted with `scripts/kmer_occupancy_sherlock.py`."
        )
    k_columns = [c for c in summ.columns if c.startswith(("k_first", "k_half"))]
    nas = int(summ[k_columns].isna().sum().sum())
    w(f"- NA values in the summary for the databases counted: {nas}.")
    model_na = table["expected_note"].fillna("").ne("").sum()
    w(
        f"- Rows where the model was not computed: {model_na}. The model adds up one term for each "
        "way k residues can be shared out among the letters, and is skipped above 1e9 terms "
        "(marked `too_many_count_vectors` in the table).\n"
    )

    w("## Run details\n")
    w(
        "- Cargo.lock is committed in `tools/kmer_occupancy/`. The bitmaps below are the counter's "
        "memory: one bit per possible k-mer, saying whether it was seen."
    )
    known_uniref = [d for d in UNIREF if d in known_run]
    if known_uniref:
        w(
            f"- The counts of {and_list(known_uniref)} were made on Sherlock, Stanford's computing "
            "cluster, by the program from the build job, which loads `rust/1.90.0`."
        )
    known_small = [d for d in SMALL_DATABASES if d in known_run]
    if known_small:
        w(
            f"- The counts of {and_list(known_small)} were made in job 56836062 on Sherlock"
            + ("" if known_uniref else ", Stanford's computing cluster,")
            + " on 2026-12-23, by the program built in that job from commit b3e744fa with `rust/1.90.0`."
        )
    unknown_run = [d for d in dbs if d not in known_run]
    if unknown_run:
        w(
            f"- This script has no record of which job or computer counted {and_list(unknown_run)} "
            "(`RUN_LOG` in `scripts/kmer_occupancy_report.py`)."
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
    same_fasta = [d for d in dbs if COMPARED_FASTA.get(d) == inputs[d]["sha256"]]
    same = []
    for d in dbs:
        counted = (args.results / f"residue_counts_{d}.tsv").read_bytes()
        if hashlib.sha256(counted).hexdigest() == COMPARED.get(d):
            same.append(d)
    if same:
        note = (
            "- Compared by hand on 2026-12-23 with the files of PR 286 (commit 46d9287d), which were "
            f"counted with seqkit: the 20 residue counts of {and_list(same)} are the same."
        )
        if same_fasta:
            note += (
                f" Both PRs read the same downloaded files of {and_list(same_fasta)}, so this "
                "checks the counting, not the download."
            )
        if "swissprot" in same_fasta:
            note += (
                " The md5 (a checksum) of the Swiss-Prot file is the one in UniProt's `RELEASE.metalink`; "
                "for the human file no published md5 was compared."
            )
        w(note)
    uniref = [d for d in dbs if d in UNIREF]
    if uniref:
        source = "typed into `tools/kmer_occupancy/sherlock/fetch_uniref.sbatch`"
        if {release[d] for d in uniref} == {"2026_04"}:
            source = "PR 257 recorded"
        note = f"- UniRef: the download job stops unless the md5 of the .gz is the one {source}."
        with_record = [d for d in uniref if d in downloads]
        without = [d for d in uniref if d not in downloads]
        if with_record:
            note += f" `download_record.tsv` in the raw folder has it for {and_list(with_record)}."
        if without:
            note += f" The record of that was not copied here for {and_list(without)}."
        w(note)
    note = f"- The groups of the {n_alphabets} alphabets are in `{alphabets_path}`"
    if args.alphabets_file.resolve() == DEFAULT_ALPHABETS.resolve():
        note += ", copied from PR 248's `tables/suppfig1_24_values.csv`"
    w(note + ".")

    # Captions, read from the same tables.
    captions = {}
    hp = summ[summ["alphabet"] == "hp_lehninger2"].set_index("database")
    names = ", ".join(label[d] for d in dbs)
    cap1 = (
        f"**Supplementary Fig. (k-mer occupancy).** For each of kmerseek's {n_alphabets} alphabets (rows, most "
        "letters at the top; letters in parentheses) and each database (panels), the open circle is "
        "the first k with a nullpeptide (nullpeptides: possible k-mers, runs of k letters, that never appear in the database), "
        "and the filled circle is the first k where fewer than half of the possible k-mers appear "
        "(occupancy: the share of possible k-mers that appear in the database, below 0.5). The "
        "numbers beside the circles are those k values; the line joins them. The k axis is spaced by "
        "ratio: the step from 5 to 10 is as wide as the step from 10 to 20. "
        f"{what_is_an_alphabet}{WINDOW}Databases: {names}."
    )
    if "swissprot" in dbs:
        sp = summ[summ["database"] == "swissprot"]
        below = [f"{a} ({v})" for a, v in smaller_than_a_bigger_alphabet(sp)]
        first = sp.set_index("alphabet")["k_first_nullpeptide"]
        if first["protein20"] < first["hp_lehninger2"]:  # False when one is NA
            cap1 += (
                " The first k with a nullpeptide is mostly larger in alphabets with fewer letters: in "
                f"Swiss-Prot it is {k(first['protein20'])} for protein20 and "
                f"{k(first['hp_lehninger2'])} for hp_lehninger2."
            )
        if below:
            cap1 += (
                " In Swiss-Prot, an alphabet with more letters has a larger k than "
                f"{and_list(below)}."
            )
        two = sp[sp["n_letters"] == 2].set_index("alphabet")["k_first_nullpeptide"]
        rest = two.drop("cys2")
        if not two.isna().any():
            cap1 += (
                " This k depends on the letter shares (the fraction of the residues that each letter "
                "covers) as well as on the number of letters: cys2, with "
                f"2 letters, first misses a k-mer at k = {k(two['cys2'])}, and the {len(rest)} other "
                f"alphabets with 2 letters at k = {k(rest.min())} to {k(rest.max())}."
            )
        if "human" in dbs and never_falls(summ, ["human", "swissprot"]):
            cap1 += " Swiss-Prot reaches each k value at the same or a larger k than the human proteome."
    captions["kmer_occupancy_first_nullpeptide_and_half"] = cap1
    span = "; ".join(
        f"{label[d]}, {reached(hp.loc[d, 'k_first_nullpeptide'])} and "
        f"{reached(hp.loc[d, 'k_half_occupancy'])}"
        for d in cmp_dbs
    )
    top_to_bottom = ""
    if len(cmp_dbs) > 1:
        top_to_bottom = ", from top to bottom " + and_list(
            label[d].split(" (")[0] for d in cmp_dbs
        )
    cap3 = (
        f"**Supplementary Fig. (k-mer occupancy across databases).** Rows are kmerseek's {n_alphabets} alphabets, "
        "with the number of letters in parentheses. Each row has one line per database, in the colour "
        f"of that database{top_to_bottom}. Open circle: the first k with a nullpeptide (nullpeptides: possible k-mers, runs of k letters, that "
        "never appear in the database). Filled circle: the first k where occupancy (the share of "
        "possible k-mers that appear in the database) is below half. The numbers are those k values. "
        "The k axis is spaced by ratio: the step from 5 to 10 is as wide as the step from 10 to 20. "
        f"{what_is_an_alphabet}{WINDOW}For hp_lehninger2 the two k values are: {span}."
    )
    if len(cmp_dbs) > 1 and never_falls(summ, cmp_dbs):
        cap3 += " In every alphabet, both k values are the same or larger in each larger database."
    if cmp_dbs:  # the figure is not drawn without one of them
        captions["kmer_occupancy_compare_databases"] = cap3
    cap2 = (
        "**Supplementary Fig. (occupancy curves).** One panel per alphabet (letters in parentheses). "
        "Each line is the occupancy (the share of possible k-mers, runs of k letters, that appear in the database, in "
        "percent) against k, one colour per database. Solid lines are measured. Dashed lines, in a "
        "paler shade of the same colour, are a random-letters model, not measured: letters drawn "
        "independently with the alphabet's letter shares (the fraction of the residues that each "
        "letter covers) in the same database, in as many independent windows as the database has. "
        f"{what_is_an_alphabet}{WINDOW}The grey line marks half of the possible k-mers. "
        "Each database's lines stop at the first k where it has fewer windows than half of the "
        "possible k-mers; larger k were not counted. "
    )
    limited = summ[summ["stop_reason"] == "memory_limit"]
    if len(limited):
        cap2 += "These stop earlier, at the memory limit of the count: "
        cap2 += "; ".join(
            f"{label[d]}, {and_list(limited[limited['database'] == d]['alphabet'])}"
            for d in dbs
            if d in set(limited["database"])
        )
        cap2 += ". "
    if {"uniref90", "uniref100"} <= set(dbs):
        cap2 += "UniRef100's solid line is the widest, and the other databases' lines are drawn over it"
        both = table.pivot(
            index=["alphabet", "k"], columns="database", values="occupancy"
        )
        gap = (100 * (both["uniref100"] - both["uniref90"])).dropna()
        if gap.min() >= 0 and gap.max() <= 5:
            cap2 += (
                ", because UniRef90's measured values are the same or at most "
                f"{gap.max():.1f} percentage points lower"
            )
        cap2 += ". "
    order = [
        table.pivot(index=["alphabet", "k"], columns="database", values=v)
        for v in ["occupancy", "expected_occupancy_random"]
    ]
    if len(dbs) > 1 and all(
        (o[b] - o[a]).dropna().min() >= 0 for o in order for a, b in zip(dbs, dbs[1:])
    ):
        cap2 += (
            "At every k, occupancy is the same or larger in each larger database, for the solid "
            "lines and for the dashed ones, so the lines are, from left to right, "
            f"{and_list(label[d].split(' (')[0] for d in dbs)}. "
        )
    close = table[(table["database"] == "uniref100") & (table["alphabet"] == "gbmr7")]
    apart = 100 * (close["expected_occupancy_random"] - close["occupancy"])
    if "uniref90" in dbs and 0 < apart.max() <= 5:
        worst = close.loc[apart.idxmax()]
        cap2 += (
            "In gbmr7, UniRef100's two lines are too close to compare by eye: they are furthest "
            f"apart at k = {worst['k']}, {100 * worst['occupancy']:.1f}% measured and "
            f"{100 * worst['expected_occupancy_random']:.1f}% in the model. "
        )
    if {"uniref50", "uniref90", "uniref100"} <= set(dbs):
        cap2 += (
            "UniRef50 and UniRef90 are UniRef100 with similar sequences merged at 50% and 90% "
            "identity. "
        )
    cap2 += (
        "Where a line is hidden, another line lies almost on top of it. "
        "Where the solid line is above the dashed one, the proteins hold more distinct k-mers than "
        "random letters would; where it is below, fewer. Where a database's two lines cross, the "
        "measured count goes from above the model's to below it, or the reverse, between one k and "
        f"the next; the crossing marks no special k. Databases: {names}."
    )
    captions["kmer_occupancy_curves"] = cap2

    # Everything is written at the end, so a failure above leaves the old files together.
    args.figures.mkdir(parents=True, exist_ok=True)
    (args.results / "REPORT.md").write_text("\n".join(out) + "\n")
    for name, text in captions.items():
        (args.figures / f"{name}.caption.md").write_text(text + "\n")
    print("wrote", args.results / "REPORT.md", "and", len(captions), "captions")
    return 0


if __name__ == "__main__":
    sys.exit(main())
