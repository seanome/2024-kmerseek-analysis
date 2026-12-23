"""Tables for the Figure 1d regression cases (regression.sbatch output).

For every search (kind x rule) this script:

1. rebuilds Pr(same), A, alpha, B, w and L for every unchained region row from the two
   sequences (kmerseek_pr_same), and the run E-value and, where K is known, the
   Karlin-Altschul E-value; then reports how far each is from what kmerseek wrote;
2. picks the three notebook 344 regions and writes one row per case, kind and rule with
   p, A, L, span, alpha, B, w, raw run E-value, step-adjusted run E-value
   (raw x (1 - p) / ln(1 / p)), KA E-value, region_evalue and the calls at 0.01, 1 and 10;
3. writes the residues of each region with both match lines.

Usage: regression_table.py --search-dir DIR --decoys decoys.fa --database human.fa --out-dir DIR
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import polars as pl

import kmerseek_pr_same as kp

ALPHABET = "hp_lehninger2"
K = 19
PENALTY = 2.0
FIXED_KA = {"k": 0.0008, "r_database": 0.738}  # notebook 344's fit, kmerseek search.rs NB344_KA
RULES = ["pair", "region", "region-scaled", "region-length-scaled"]
KINDS = ["fixedK", "ownfit", "exact"]
CUTOFFS = [0.01, 1.0, 10.0]

# The notebook 344 regions, 0-based (start, target_start), as notebook 344 printed them
# (section 3; 1-based 1058/716, 46/870, 4/104) and as kmerseek's tests pin them
# (search.rs nb344_regions). Exact searches take the pair's longest run instead, as
# kmerseek's eln_fmn2_exact_best_run does.
CASES = [
    ("DSPP decoy x TBC1D10B", "Q9NZW4__dipeptide_r2", "TB10B_HUMAN", 1057, 715),
    ("elastin decoy x FMN2", "P15502__dipeptide_r2", "FMN2_HUMAN", 45, 869),
    ("A0A0G2JKW9 decoy x SRSF11", "A0A0G2JKW9__dipeptide_r4", "SRS11_HUMAN", 3, 103),
]

# Earlier values, to compare against. Checks, not truths.
HISTORICAL = [
    # case, kind, rule, column, value, source
    ("DSPP decoy x TBC1D10B", "fixedK", "region", "region_run_evalue", 7.5, "kmerseek PR 175 body table"),
    ("DSPP decoy x TBC1D10B", "fixedK", "region-length-scaled", "region_run_evalue", 3.9, "kmerseek PR 175 body table"),
    ("DSPP decoy x TBC1D10B", "fixedK", "region-scaled", "region_run_evalue", 1.7e-4, "kmerseek PR 175 body table"),
    ("elastin decoy x FMN2", "fixedK", "region", "region_run_evalue", 1.4e6, "kmerseek PR 175 body table"),
    ("elastin decoy x FMN2", "fixedK", "region-length-scaled", "region_run_evalue", 1.4e6, "kmerseek PR 175 body table"),
    ("elastin decoy x FMN2", "fixedK", "region-scaled", "region_run_evalue", 37850.0, "kmerseek PR 175 body table"),
    ("DSPP decoy x TBC1D10B", "fixedK", "region-scaled", "region_pr_same", 0.5946443836869596, "search.rs test region_scaled_calls_the_dspp..."),
    ("DSPP decoy x TBC1D10B", "fixedK", "region-scaled", "region_run_evalue", 1.7259507283101446e-4, "search.rs test region_scaled_calls_the_dspp..."),
    ("DSPP decoy x TBC1D10B", "fixedK", "region-scaled", "region_ka_evalue", 1070.7477556862211, "search.rs test region_scaled_calls_the_dspp..."),
    ("elastin decoy x FMN2", "fixedK", "region-scaled", "region_pr_same", 0.7136159417481317, "search.rs test region_scaled_calls_the_dspp..."),
    ("elastin decoy x FMN2", "fixedK", "region-scaled", "region_run_evalue", 37850.29004315043, "search.rs test region_scaled_calls_the_dspp..."),
    ("elastin decoy x FMN2", "fixedK", "region-scaled", "region_evalue", 32126.22081462186, "search.rs test region_scaled_calls_the_dspp..."),
    ("elastin decoy x FMN2", "exact", "region", "region_pr_same", 0.7764515430454585, "search.rs test eln_fmn2_exact_run_under_each_region_rule"),
    ("elastin decoy x FMN2", "exact", "region", "region_run_evalue", 517.9878507024121, "search.rs test eln_fmn2_exact_run_under_each_region_rule"),
    ("elastin decoy x FMN2", "exact", "region-scaled", "region_run_evalue", 0.5024853931426377, "search.rs test eln_fmn2_exact_run_under_each_region_rule"),
    ("elastin decoy x FMN2", "exact", "region-length-scaled", "region_pr_same", 0.7705952970898058, "search.rs test eln_fmn2_exact_run_under_each_region_rule"),
    ("elastin decoy x FMN2", "exact", "region-length-scaled", "region_run_evalue", 337.3800777617938, "search.rs test eln_fmn2_exact_run_under_each_region_rule"),
    ("elastin decoy x FMN2", "exact", "region-length-scaled", "region_evalue", 297.0029449770891, "search.rs test eln_fmn2_exact_run_under_each_region_rule"),
    ("DSPP decoy x TBC1D10B", "fixedK", "pair", "region_run_evalue", 4.18e-10, "notebook 344 (kmerseek 0.3.1, whole-protein Pr(same))"),
    ("DSPP decoy x TBC1D10B", "fixedK", "pair", "region_ka_evalue", 3.674725595660137e-4, "notebook 344 (kmerseek 0.3.1, whole-protein Pr(same))"),
    ("DSPP decoy x TBC1D10B", "fixedK", "pair", "region_pr_same", 0.477, "notebook 344 (kmerseek 0.3.1, whole-protein Pr(same))"),
    ("elastin decoy x FMN2", "fixedK", "pair", "region_run_evalue", 25.3, "notebook 344 (kmerseek 0.3.1, whole-protein Pr(same))"),
    ("elastin decoy x FMN2", "fixedK", "pair", "region_ka_evalue", 1.6259612497966465e-18, "notebook 344 (kmerseek 0.3.1, whole-protein Pr(same))"),
    ("elastin decoy x FMN2", "fixedK", "pair", "region_pr_same", 0.565, "notebook 344 (kmerseek 0.3.1, whole-protein Pr(same))"),
    ("A0A0G2JKW9 decoy x SRSF11", "fixedK", "pair", "region_run_evalue", 1.27e-4, "notebook 344 (kmerseek 0.3.1, whole-protein Pr(same))"),
    ("A0A0G2JKW9 decoy x SRSF11", "fixedK", "pair", "region_ka_evalue", 0.011456155443064364, "notebook 344 (kmerseek 0.3.1, whole-protein Pr(same))"),
    ("A0A0G2JKW9 decoy x SRSF11", "fixedK", "pair", "region_pr_same", 0.424, "notebook 344 (kmerseek 0.3.1, whole-protein Pr(same))"),
]


def read_fasta(path: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    name = None
    with open(path) as fh:
        for line in fh:
            line = line.strip()
            if line.startswith(">"):
                name = line[1:].split()[0]
                if name in out:
                    raise ValueError(f"duplicate id {name} in {path}")
                out[name] = ""
            elif name is not None:
                out[name] += line
    return out


def read_regions(path: Path) -> pl.DataFrame:
    df = pl.read_csv(path, infer_schema_length=0)  # all strings; empty stays null
    num = ["region_start", "region_end", "target_start", "target_end", "region_length",
           "region_n_mismatches", "region_n_chained", "region_run_length", "db_n_targets"]
    flt = ["region_pr_same", "region_run_evalue", "region_ka_evalue", "region_evalue", "region_ka_bits"]
    return df.with_columns([pl.col(c).cast(pl.Int64) for c in num] + [pl.col(c).cast(pl.Float64) for c in flt])


def rel(a, b) -> float | None:
    if a is None or b is None:
        return None
    if a == b:
        return 0.0
    return abs(a - b) / max(abs(a), abs(b))


class Encoder:
    def __init__(self, sequences: dict[str, str]):
        self.seqs = sequences
        self.cache: dict[str, str] = {}

    def __call__(self, name: str) -> str:
        if name not in self.cache:
            self.cache[name] = kp.class_sequence(self.seqs[name], ALPHABET)
        return self.cache[name]


def rebuild(row: dict, enc: Encoder, n_db: float, ka: dict | None, rule: str) -> dict:
    """Everything kmerseek_pr_same can rebuild for one region row."""
    q, t = enc(row["query_name"].split()[0]), enc(row["target_name"].split()[0])
    pair = kp.pair_classes(q, t)
    parts = kp.region_parts(q, t, row["region_start"], row["region_end"], row["target_start"], pair) if pair else None
    run_length = kp.longest_agreeing_run(q, t, row["region_start"], row["region_end"], row["target_start"], ALPHABET)
    out = {"m": len(q), "A": None, "alpha": None, "B": None, "w": None, "p_rebuilt": None,
           "L_rebuilt": run_length, "run_evalue_rebuilt": None, "ka_evalue_rebuilt": None}
    if parts is not None:
        p = parts.pr_same(rule)
        out.update(A=parts.n_agree, alpha=parts.alpha, B=parts.overlap, w=parts.w, p_rebuilt=p)
        if row["region_run_length"]:
            out["run_evalue_rebuilt"] = kp.run_evalue(p, row["region_run_length"], len(q), n_db, row["db_n_targets"])
        if ka is not None and row["region_n_chained"] == 1:
            out["ka_evalue_rebuilt"] = kp.ka_evalue(p, row["region_length"], row["region_n_mismatches"], PENALTY,
                                                    ka["k"], ka["r_database"], len(q), n_db)
    return out


def residues_text(case: str, kind: str, rule: str, row: dict, raw: dict[str, str], enc: Encoder) -> str:
    qn, tn = row["query_name"].split()[0], row["target_name"].split()[0]
    s, e, ts = row["region_start"], row["region_end"], row["target_start"]
    qa, ta = raw[qn][s:e].upper(), raw[tn][ts:ts + (e - s)].upper()
    qc, tc = enc(qn)[s:e], enc(tn)[ts:ts + (e - s)]
    same = "".join("|" if a == b else " " for a, b in zip(qa, ta))
    same_c = "".join("|" if a == b else " " for a, b in zip(qc, tc))
    lines = [f"{case}, {kind}, {rule}: {sum(c == '|' for c in same)} of {len(qa)} identical, "
             f"{sum(c == '|' for c in same_c)} of {len(qc)} same class (h: AFGILMPVWY, p: CDEHKNQRST)"]
    for i in range(0, len(qa), 60):
        lines += [f"  query  {s + i + 1:>5} {qa[i:i + 60]} {min(s + i + 60, e)}",
                  f"               {same[i:i + 60]}",
                  f"  target {ts + i + 1:>5} {ta[i:i + 60]} {min(ts + i + 60, ts + e - s)}",
                  f"  hp     {s + i + 1:>5} {qc[i:i + 60]}",
                  f"               {same_c[i:i + 60]}",
                  f"  hp     {ts + i + 1:>5} {tc[i:i + 60]}", ""]
    return "\n".join(lines)


def calls(value, prefix: str) -> dict:
    return {f"{prefix}_le_{c:g}": (None if value is None else value <= c) for c in CUTOFFS}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--search-dir", type=Path, required=True)
    ap.add_argument("--decoys", type=Path, required=True)
    ap.add_argument("--database", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    raw = read_fasta(args.database) | read_fasta(args.decoys)
    enc = Encoder(raw)
    checks, case_rows, text = [], [], []
    for kind in KINDS:
        for rule in RULES:
            path = args.search_dir / f"regions.{kind}.{rule}.csv"
            df = read_regions(path)
            # n, the database residues kmerseek stores (index.rs:1054), read back from the
            # first row with a run E-value: E = ((1-p) m n + N (m-1) + n) p^L.
            first = df.filter(pl.col("region_run_evalue").is_not_null() & (pl.col("region_run_evalue") > 0)).row(0, named=True)
            m = len(enc(first["query_name"].split()[0]))
            p, L, N = first["region_pr_same"], first["region_run_length"], first["db_n_targets"]
            n_db = (first["region_run_evalue"] / p**L - N * (m - 1)) / ((1 - p) * m + 1)
            n_db = float(round(n_db))
            ka = FIXED_KA if kind == "fixedK" else None
            rebuilt = [row | rebuild(row, enc, n_db, ka, rule) for row in df.iter_rows(named=True)]
            r = pl.DataFrame(rebuilt, infer_schema_length=None)
            single = r.filter(pl.col("region_n_chained") == 1)
            p_diff = [abs(a - b) for a, b in zip(single["region_pr_same"], single["p_rebuilt"]) if a is not None and b is not None]
            e_rel = [x for x in (rel(a, b) for a, b in zip(single["region_run_evalue"], single["run_evalue_rebuilt"])) if x is not None]
            k_rel = [x for x in (rel(a, b) for a, b in zip(single["region_ka_evalue"], single["ka_evalue_rebuilt"])) if x is not None]
            ka_presence = sum((a is None) != (b is None) for a, b in zip(single["region_ka_evalue"], single["ka_evalue_rebuilt"])) if ka else None
            checks.append({
                "kind": kind, "rule": rule, "rows": r.height, "pairs": r.select("query_name", "target_name").n_unique(),
                "unchained_rows": single.height,
                "rows_p_compared": len(p_diff), "max_abs_p_diff": max(p_diff, default=None),
                "rows_p_missing_one_side": sum((a is None) != (b is None) for a, b in zip(single["region_pr_same"], single["p_rebuilt"])),
                "rows_L_differ": sum(a != b for a, b in zip(single["region_run_length"], single["L_rebuilt"])),
                "rows_run_e_compared": len(e_rel), "max_rel_run_e_diff": max(e_rel, default=None),
                "rows_ka_compared": len(k_rel) if ka else None, "max_rel_ka_diff": max(k_rel, default=None) if ka else None,
                "rows_ka_present_one_side": ka_presence,
                "n_database_residues": n_db, "db_n_targets": N,
                "sources": ",".join(sorted(set(x for x in r["region_evalue_source"] if x))),
            })
            for case, qn, tn, start, tstart in CASES:
                pair_rows = [x for x in rebuilt if x["query_name"].split()[0] == qn and tn in x["target_name"]]
                found = "nb344 coordinates"
                if kind == "exact":
                    pick = max(pair_rows, key=lambda x: (x["region_run_length"] or 0), default=None)
                    found = "longest run of the pair"
                else:
                    pick = next((x for x in pair_rows if (x["region_start"], x["target_start"]) == (start, tstart)), None)
                    if pick is None and pair_rows:
                        pick = min(pair_rows, key=lambda x: x["region_evalue"] if x["region_evalue"] is not None else math.inf)
                        found = "NOT at nb344 coordinates; lowest region_evalue of the pair"
                if pick is None:
                    case_rows.append({"case": case, "kind": kind, "rule": rule, "found": "pair not reported"})
                    continue
                pr = pick["region_pr_same"]
                raw_e = pick["region_run_evalue"]
                step_e = None if raw_e is None or pr is None else raw_e * kp.run_step_factor(pr)
                row = {
                    "case": case, "kind": kind, "rule": rule, "found": found,
                    "pair_regions": len(pair_rows),
                    "query_start_1based": pick["region_start"] + 1, "query_end": pick["region_end"],
                    "target_start_1based": pick["target_start"] + 1, "target_end": pick["target_end"],
                    "span": pick["region_length"], "n_mismatches": pick["region_n_mismatches"],
                    "n_chained": pick["region_n_chained"],
                    "L": pick["region_run_length"], "A": pick["A"], "alpha": pick["alpha"], "B": pick["B"], "w": pick["w"],
                    "m": pick["m"], "L_over_k": None if pick["region_run_length"] is None else pick["region_run_length"] / K,
                    "A_over_k": None if pick["A"] is None else pick["A"] / K,
                    "p_reported": pr, "p_rebuilt": pick["p_rebuilt"],
                    "raw_run_evalue": raw_e, "raw_run_evalue_rebuilt": pick["run_evalue_rebuilt"],
                    "step_factor": None if pr is None else kp.run_step_factor(pr),
                    "step_adjusted_run_evalue": step_e,
                    "ka_evalue": pick["region_ka_evalue"], "ka_evalue_rebuilt": pick["ka_evalue_rebuilt"],
                    "region_evalue": pick["region_evalue"], "region_evalue_source": pick["region_evalue_source"],
                    **calls(raw_e, "raw"), **calls(step_e, "step"), **calls(pick["region_ka_evalue"], "ka"),
                    **calls(pick["region_evalue"], "region_evalue"),
                }
                case_rows.append(row)
                text.append(residues_text(case, kind, rule, pick, raw, enc))

    checks_df = pl.DataFrame(checks, infer_schema_length=None)
    cases_df = pl.DataFrame(case_rows, infer_schema_length=None)
    hist = pl.DataFrame(HISTORICAL, schema=["case", "kind", "rule", "column", "earlier_value", "source"], orient="row")
    col_map = {"region_run_evalue": "raw_run_evalue", "region_ka_evalue": "ka_evalue",
               "region_pr_same": "p_reported", "region_evalue": "region_evalue"}
    hist_rows = []
    for h in hist.iter_rows(named=True):
        match = cases_df.filter((pl.col("case") == h["case"]) & (pl.col("kind") == h["kind"]) & (pl.col("rule") == h["rule"]))
        now = match[col_map[h["column"]]][0] if match.height and col_map[h["column"]] in match.columns else None
        hist_rows.append(h | {"release_value": now, "ratio_release_to_earlier": None if now is None else now / h["earlier_value"]})
    checks_df.write_csv(args.out_dir / "reconstruction_check.tsv", separator="\t")
    cases_df.write_csv(args.out_dir / "regression_cases.tsv", separator="\t")
    pl.DataFrame(hist_rows, infer_schema_length=None).write_csv(args.out_dir / "historical_checks.tsv", separator="\t")
    (args.out_dir / "regression_residues.txt").write_text("\n".join(text))
    with pl.Config(tbl_rows=100, tbl_cols=30, fmt_str_lengths=40, tbl_width_chars=250):
        print(checks_df)
        print(cases_df.select("case", "kind", "rule", "found", "span", "L", "A", "w", "p_reported", "p_rebuilt",
                              "raw_run_evalue", "step_adjusted_run_evalue", "ka_evalue", "region_evalue_source"))


if __name__ == "__main__":
    main()
