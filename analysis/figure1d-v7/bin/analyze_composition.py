#!/usr/bin/env python3
"""Composition-rule study tables (Figure 1d supplement; analysis plan "Composition-rule study",
spec section 5), from the reduce_regions_lc.py outputs of composition_search.sbatch.

    analyze_composition.py --searches $BASE/composition-rules/searches \
        --domains scope_domains.tsv --queries queries_5713.txt \
        --query-fastas real=queries.real.fa shuffled_seed1=queries.shuffled_seed1.fa \
        --target-fasta scope40.ids.fa --labels-dir data/figure1d-v7/lowcomplexity/labels \
        --out data/figure1d-v7/lowcomplexity/composition

Writes (TSV):
  coverage_by_rule.tsv      rows, pairs, queries, KA coverage, fit line and the Pr(same) rebuild
                            check per setting, rule and query set; region counts against the
                            region-length-scaled search of the same setting
  sampled_regions_by_rule.tsv  the 1-in-1000 coordinate sample compared between rules
  shuffled_ratios.tsv       chance hits H (self pair excluded) and H / (N t) per setting, rule,
                            score and cut-off, N = 5,713
  raw_vs_step.tsv           run against step-adjusted run at a fixed rule
  bins_long.tsv             region counts and chance hits by A/k, L/k, w, span and SEG bin
                            (one dimension at a time), with the at-risk denominators
  bins_a_by_seg.tsv         A/k by SEG bin, the two-way table for the supplement
  hits_lc.tsv               per query set, setting, rule, score and cut-off (quarter decades
                            from 0.001 to 10): hits per query,
                            split by the SEG bin and class make-up of the minimising region,
                            and family, superfamily and fold recovery
  matched_burden.tsv        held-out recovery at matched false hits per query (5 fold groups)
  relatives_gained_lost.tsv relatives and chance matches within the cut-off under one rule and
                            not under region-length-scaled, counts
  examples.tsv              paired examples, with the residues of the minimising regions
  concentration.tsv         share of chance hits from the top 1% of queries and the top 10
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import polars as pl

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[2] / "scripts" / "figure1d-v7" / "lowcomplexity"))
import calibration as cal  # noqa: E402
import region_features as rf  # noqa: E402

SETTINGS = ["hp_lehninger2.k15.c2", "gbmr4.k13.c_max", "protein20.k4.c_max", "dayhoff6.k6.c_max"]
RULES = ["pair", "region", "region-scaled", "region-length-scaled"]
REF_RULE = "region-length-scaled"
QUERY_SETS = ["shuffled_seed1", "real"]
O_COLS = ["run_o", "step_o", "ka_o"]
M_COLS = ["run_m", "step_m", "ka_m"]
CUTS = [x / 4 for x in range(-12, 5)]
TABLE_CUTS = [-3.0, -2.0, -1.0, 0.0, 1.0]
BURDENS = [0.01, 0.1, 1.0]
SEED = 20261219
CAP = 1000.0
LEVELS = ("family", "superfamily", "fold")
DIMS = ["chained", "a_over_k", "l_over_k", "w_bin", "span_bin", "seg_bin"]


def seg_class(col: pl.Expr) -> pl.Expr:
    return (pl.when(col.is_null()).then(pl.lit("missing")).when(col == 0).then(pl.lit("0"))
            .when(col < 0.5).then(pl.lit("(0,0.5)")).otherwise(pl.lit(">=0.5")))


def dom_class(col: pl.Expr) -> pl.Expr:
    return (pl.when(col.is_null()).then(pl.lit("missing")).when(col < 0.6).then(pl.lit("[0,0.6)"))
            .when(col < 0.8).then(pl.lit("[0.6,0.8)")).otherwise(pl.lit(">=0.8")))


def files(base: Path, rule: str, qs: str, setting: str) -> dict[str, Path]:
    d = base / rule / qs
    return {k: d / f"{setting}.{k}" for k in ("summary.json", "lc_summary.json", "pairs.parquet",
                                             "lc_pairs.parquet", "lc_bins.parquet", "queries.parquet",
                                             "fit.txt", "regions_sample.parquet", "status")}


def complete(f: dict[str, Path]) -> bool:
    """Both summaries written, both programs exited 0 (a failed kmerseek still leaves an
    empty-stream summary behind), and the job got past its row-count check: fit.txt is written
    only after kmerseek's row count matches the reducer's."""
    return (f["summary.json"].exists() and f["lc_summary.json"].exists() and f["status"].exists()
            and f["status"].read_text().startswith("kmerseek=0 reducer=0") and f["fit.txt"].exists())


def load_pairs(f: dict[str, Path]) -> pl.DataFrame:
    """Pair minima with the minimising region's features for each operational score."""
    p = pl.read_parquet(f["pairs.parquet"], columns=["query", "target"] + O_COLS + M_COLS)
    feats = []
    for s in ("run", "step", "ka"):
        feats += [f"{s}_seg_max", f"{s}_dominant_max", f"{s}_A", f"{s}_region_run_length", f"{s}_w",
                  f"{s}_B", f"{s}_span", f"{s}_region_pr_same", f"{s}_region_start", f"{s}_region_end",
                  f"{s}_target_start", f"{s}_target_end", f"{s}_seg_q", f"{s}_seg_t"]
    lp = pl.read_parquet(f["lc_pairs.parquet"], columns=["query", "target"] + feats)
    return p.join(lp, on=["query", "target"], how="left")


def coverage(base, out):
    rows = []
    for setting in SETTINGS:
        for qs in QUERY_SETS:
            for rule in RULES:
                f = files(base, rule, qs, setting)
                if not complete(f):
                    rows.append({"setting": setting, "query_set": qs, "rule": rule, "complete": False})
                    continue
                s = json.loads(f["summary.json"].read_text())
                c = json.loads(f["lc_summary.json"].read_text())
                q = pl.read_parquet(f["queries.parquet"]).select(pl.all().exclude("query").sum()).row(0, named=True)
                rows.append({
                    "setting": setting, "query_set": qs, "rule": rule, "complete": True,
                    "rows_read": s["rows_read"], "queries_with_rows": s["queries_with_rows"],
                    "pairs_total": s["pairs_total"], "n_regions_chain": q["n_regions_chain"],
                    "n_regions_ka": q["n_regions_ka"], "n_regions_kachain": q["n_regions_kachain"],
                    "n_regions_matched": q["n_regions_matched"],
                    "frac_regions_ka": q["n_regions_ka"] / max(q["n_regions"], 1),
                    "n_src_run_step": q["n_src_run_step"],
                    "step_check_n_bad": s["step_check"]["n_bad"],
                    "p_rebuild_compared": c["n_p_compared"], "p_rebuild_bad": c["n_p_bad"],
                    "p_rebuild_max_abs_diff": c["max_abs_diff_p"], "p_missing_rebuilt": c["n_p_missing_rebuilt"],
                    "spot_rows": c["n_spot"], "spot_max_abs_diff": c["spot_max_abs_diff"],
                    "rule_in_csv": ",".join(c["rules_seen"]), "db_n_targets": ",".join(map(str, c["db_n_targets"])),
                    "frac_A_equals_proxy": c["n_a_equals_proxy"] / max(c["n_rows"], 1),
                    "fit_line": f["fit.txt"].read_text().strip()[:200] if f["fit.txt"].exists() else "",
                    "status": f["status"].read_text().strip() if f["status"].exists() else "",
                })
    cov = pl.DataFrame(rows, infer_schema_length=None)
    ref = (cov.filter(pl.col("rule") == REF_RULE)
           .select("setting", "query_set", pl.col("rows_read").alias("ref_rows"), pl.col("pairs_total").alias("ref_pairs"),
                   pl.col("n_regions_chain").alias("ref_chain")))
    cov = cov.join(ref, on=["setting", "query_set"], how="left").with_columns(
        (pl.col("rows_read") - pl.col("ref_rows")).alias("rows_minus_rls"),
        (pl.col("pairs_total") - pl.col("ref_pairs")).alias("pairs_minus_rls"),
        (pl.col("n_regions_chain") - pl.col("ref_chain")).alias("chain_regions_minus_rls"),
    ).drop("ref_rows", "ref_pairs", "ref_chain")
    cov.write_csv(out / "coverage_by_rule.tsv", separator="\t")

    # The 1-in-1000 coordinate sample (hash of coordinates, not of scores) between rules.
    samp = []
    key = ["query", "target", "region_start", "region_end", "target_start", "target_end", "region_n_chained"]
    for setting in SETTINGS:
        for qs in QUERY_SETS:
            ref = None
            for rule in [REF_RULE] + [r for r in RULES if r != REF_RULE]:
                f = files(base, rule, qs, setting)
                if not complete(f):
                    continue
                d = pl.read_parquet(f["regions_sample.parquet"]).filter(pl.col("sampled")).select(key).unique()
                if rule == REF_RULE:  # comes first; without it the two counts stay empty
                    ref = d
                samp.append({"setting": setting, "query_set": qs, "rule": rule, "n_sampled": d.height,
                             "only_here": None if ref is None else d.join(ref, on=key, how="anti").height,
                             "only_in_rls": None if ref is None else ref.join(d, on=key, how="anti").height})
    pl.DataFrame(samp, infer_schema_length=None).write_csv(out / "sampled_regions_by_rule.tsv", separator="\t")
    return cov


def shuffled_ratios(base, queries, out):
    rows = []
    for setting in SETTINGS:
        for rule in RULES:
            f = files(base, rule, "shuffled_seed1", setting)
            if not complete(f):
                continue
            p = pl.read_parquet(f["pairs.parquet"], columns=["query", "target"] + O_COLS + M_COLS)
            for keep, label in ((pl.col("query") != pl.col("target"), "no_self"), (None, "with_self")):
                h = cal.hits_per_query(p, queries, CUTS, O_COLS + M_COLS, keep=keep)
                r = cal.ratio(h, len(queries))
                for rr in r.iter_rows(named=True):
                    rows.append({"setting": setting, "rule": rule, "self": label, **rr})
    tab = pl.DataFrame(rows).with_columns((pl.col("expected") < 20).alias("sparse"))
    tab.write_csv(out / "shuffled_ratios.tsv", separator="\t")
    t = tab.filter((pl.col("self") == "no_self") & pl.col("cutoff_log10").is_in(TABLE_CUTS))
    wide = (t.select("setting", "rule", "score_col", "cutoff_log10", "H", "R")
            .pivot(on="score_col", index=["setting", "rule", "cutoff_log10"], values=["H", "R"]))
    wide = wide.with_columns((pl.col("R_step_o") / pl.col("R_run_o")).alias("step_over_run_o"),
                             (pl.col("R_step_m") / pl.col("R_run_m")).alias("step_over_run_m"))
    wide.sort(["setting", "rule", "cutoff_log10"]).write_csv(out / "raw_vs_step.tsv", separator="\t")
    return tab


def bins_tables(base, out, n_queries):
    long, two = [], []
    for setting in SETTINGS:
        for qs in QUERY_SETS:
            for rule in RULES:
                f = files(base, rule, qs, setting)
                if not complete(f):
                    continue
                b = pl.read_parquet(f["lc_bins.parquet"])
                num = [c for c in b.columns if c not in DIMS]
                tot = b.select([pl.col(c).sum() for c in num]).row(0, named=True)
                for dim in DIMS:
                    g = b.group_by(dim).agg([pl.col(c).sum() for c in num if c not in ("n_pairs", "n_queries")])
                    g = g.rename({dim: "bin"}).with_columns(pl.col("bin").cast(pl.Utf8), pl.lit(dim).alias("dimension"))
                    for s in ("run", "step", "ka"):
                        for t in ("le0.01", "le0.1", "le1", "le10"):
                            c = f"n_{s}_{t}"
                            g = g.with_columns((pl.col(c) / max(tot[c], 1)).alias(f"share_{s}_{t}"),
                                               (pl.col(c) / n_queries).alias(f"per_query_{s}_{t}"))
                    long.append(g.with_columns(pl.lit(setting).alias("setting"), pl.lit(qs).alias("query_set"),
                                               pl.lit(rule).alias("rule")))
                g2 = b.group_by(["a_over_k", "seg_bin"]).agg([pl.col(c).sum() for c in num if c not in ("n_pairs", "n_queries")])
                two.append(g2.with_columns(pl.lit(setting).alias("setting"), pl.lit(qs).alias("query_set"),
                                           pl.lit(rule).alias("rule")))
    lead = ["setting", "query_set", "rule", "dimension", "bin"]
    L = pl.concat(long, how="diagonal_relaxed")
    L.select(lead + [c for c in L.columns if c not in lead]).sort(lead).write_csv(out / "bins_long.tsv", separator="\t")
    T = pl.concat(two, how="diagonal_relaxed")
    lead2 = ["setting", "query_set", "rule", "a_over_k", "seg_bin"]
    T.select(lead2 + [c for c in T.columns if c not in lead2]).sort(lead2).write_csv(out / "bins_a_by_seg.tsv", separator="\t")


def true_pair_totals(domains, queries):
    sizes = {lvl: domains.group_by(f"scop_{lvl}").len() for lvl in LEVELS}
    db = (domains.select("domain_id", "scop_family", "scop_superfamily", "scop_fold")
          .join(sizes["family"].rename({"len": "n_fam"}), on="scop_family")
          .join(sizes["superfamily"].rename({"len": "n_sf"}), on="scop_superfamily")
          .join(sizes["fold"].rename({"len": "n_fold"}), on="scop_fold")
          .filter(pl.col("domain_id").is_in(queries)))
    return {"family": int((db["n_fam"] - 1).sum()), "superfamily": int((db["n_sf"] - db["n_fam"]).sum()),
            "fold": int((db["n_fold"] - db["n_sf"]).sum())}


def hits_lc(base, domains, queries, totals, out):
    """Hits per query at fixed cut-offs, with the low-complexity split and recovery."""
    rows = []
    nq = len(queries)
    for setting in SETTINGS:
        for rule in RULES:
            for qs in QUERY_SETS:
                f = files(base, rule, qs, setting)
                if not complete(f):
                    continue
                p = load_pairs(f).filter(pl.col("query") != pl.col("target"))
                if qs == "real":
                    p = cal.classify_pairs(p, domains)
                    false = p.filter(pl.col("relation") == "different_fold")
                else:
                    false = p
                for col in O_COLS + M_COLS:
                    s = col.split("_")[0]
                    for x in CUTS:
                        t = 10.0 ** x
                        hit = false.filter(pl.col(col) <= t)
                        row = {"query_set": qs, "setting": setting, "rule": rule, "score_col": col, "cutoff": t,
                               "false_hits_per_query": hit.height / nq}
                        if col in O_COLS:
                            sc = hit.select(seg_class(pl.col(f"{s}_seg_max")).alias("c"))["c"].value_counts()
                            d = dict(sc.iter_rows())
                            for lab in ("0", "(0,0.5)", ">=0.5", "missing"):
                                row[f"false_seg_{lab}_per_query"] = d.get(lab, 0) / nq
                            seg0 = hit.filter(pl.col(f"{s}_seg_max") == 0)
                            dc = dict(seg0.select(dom_class(pl.col(f"{s}_dominant_max")).alias("c"))["c"].value_counts().iter_rows())
                            for lab in ("[0,0.6)", "[0.6,0.8)", ">=0.8", "missing"):
                                row[f"false_seg0_dominant_{lab}_per_query"] = dc.get(lab, 0) / nq
                        if qs == "real":
                            for lvl in LEVELS:
                                tp = p.filter((pl.col("relation") == lvl) & (pl.col(col) <= t))
                                row[f"sens_{lvl}"] = tp.height / totals[lvl]
                                if col in O_COLS:
                                    row[f"{lvl}_hits_seg_pos"] = int((tp[f"{s}_seg_max"] > 0).sum())
                        rows.append(row)
    tab = pl.DataFrame(rows, infer_schema_length=None)
    tab.write_csv(out / "hits_lc.tsv", separator="\t")
    return tab


def threshold_sorted(v: np.ndarray, n_queries: int, burden: float, cap: float):
    """cal.threshold_for_burden on values already sorted, finite and <= cap: the largest
    cut-off t with count(v <= t) <= burden x n_queries. Reads only the smallest values, so it
    is fast on millions of pairs. Returns (t, status)."""
    allowed = burden * n_queries
    if v.size <= allowed:
        return cap, "censored"
    first_over = v[int(math.floor(allowed))]  # the (floor(allowed) + 1)-th smallest value
    i = int(np.searchsorted(v, first_over, side="left")) - 1
    if i < 0:
        return float(np.nextafter(v[0], -np.inf)), "unreachable"
    return float(v[i]), "ok"


class SortedScores:
    """One score column of one pair table, sorted by value, with what each pair is."""

    def __init__(self, df: pl.DataFrame, col: str, seg_col: str | None, q_group: dict):
        d = df.filter(pl.col(col).is_not_null() & pl.col(col).is_finite() & (pl.col(col) <= CAP)).sort(col)
        self.v = d[col].to_numpy()
        self.group = d["query"].replace_strict(q_group, return_dtype=pl.Int64).to_numpy()
        self.rel = d["relation"].to_numpy() if "relation" in d.columns else None
        self.seg = d[seg_col].fill_null(0.0).to_numpy() if seg_col else None
        self.query = d["query"]
        self.target = d["target"]

    def train(self, g: int) -> np.ndarray:
        return self.v[self.group != g]

    def within(self, g: int, t: float) -> np.ndarray:
        """Row indices of group g with value <= t."""
        end = int(np.searchsorted(self.v, t, side="right"))
        return np.nonzero(self.group[:end] == g)[0]


def matched_burden(base, domains, queries, totals, out):
    """Thresholds fit on 4 fold groups, tested on the 5th; retained pairs kept for the contrasts."""
    fold_of = dict(domains.select("domain_id", "scop_fold").iter_rows())
    groups = cal.fold_groups(sorted({fold_of[q] for q in queries}), k=5, seed=SEED)
    q_group = {q: groups[fold_of[q]] for q in queries}
    n_group = np.bincount([q_group[q] for q in queries], minlength=5)
    nq = len(queries)
    rows, kept = [], {}
    for setting in SETTINGS:
        for rule in RULES:
            fr, fs = files(base, rule, "real", setting), files(base, rule, "shuffled_seed1", setting)
            if not (complete(fr) and complete(fs)):
                continue
            real = cal.classify_pairs(load_pairs(fr), domains).filter(pl.col("relation") != "self")
            shuf = load_pairs(fs).filter(pl.col("query") != pl.col("target"))
            for col in O_COLS + M_COLS:
                s = col.split("_")[0]
                seg_col = f"{s}_seg_max" if col in O_COLS else None
                R = SortedScores(real, col, seg_col, q_group)
                S = SortedScores(shuf, col, seg_col, q_group)
                F = SortedScores(real.filter(pl.col("relation") == "different_fold"), col, None, q_group)
                for src, pool in (("shuffled", S), ("real_different_fold", F)):
                    trains = [pool.train(g) for g in range(5)]
                    for b in BURDENS:
                        tp = dict.fromkeys(LEVELS, 0)
                        fp = fp_lc = sh = sh_lc = 0
                        status, ts, rel_idx, sh_idx = [], [], [], []
                        for g in range(5):
                            t, st = threshold_sorted(trains[g], int(n_group.sum() - n_group[g]), b, CAP)
                            status.append(st)
                            ts.append(f"{t:.3g}")
                            ri = R.within(g, t)
                            rel = R.rel[ri]
                            for lvl in LEVELS:
                                tp[lvl] += int((rel == lvl).sum())
                            df_mask = rel == "different_fold"
                            fp += int(df_mask.sum())
                            si = S.within(g, t)
                            sh += si.size
                            if seg_col:
                                fp_lc += int((R.seg[ri][df_mask] > 0).sum())
                                sh_lc += int((S.seg[si] > 0).sum())
                            rel_idx.append(ri[np.isin(rel, ["family", "superfamily"])])
                            sh_idx.append(si)
                        ri = np.concatenate(rel_idx)
                        si = np.concatenate(sh_idx)
                        kept[(setting, rule, col, src, b)] = pl.concat([
                            pl.DataFrame({"query": R.query.gather(ri), "target": R.target.gather(ri),
                                          "chance": pl.Series([None] * ri.size, dtype=pl.Boolean)}),
                            pl.DataFrame({"query": S.query.gather(si), "target": S.target.gather(si),
                                          "chance": pl.Series([True] * si.size, dtype=pl.Boolean)}),
                        ])
                        rows.append({
                            "setting": setting, "rule": rule, "score_col": col, "burden_from": src, "target_burden": b,
                            "heldout_real_false_hits_per_query": fp / nq,
                            "heldout_real_false_hits_lc_per_query": fp_lc / nq if seg_col else None,
                            "heldout_shuffled_hits_per_query": sh / nq,
                            "heldout_shuffled_hits_lc_per_query": sh_lc / nq if seg_col else None,
                            **{f"sens_{lvl}": tp[lvl] / totals[lvl] for lvl in LEVELS},
                            **{f"n_{lvl}": tp[lvl] for lvl in LEVELS},
                            "fold_statuses": ",".join(status), "thresholds": ",".join(ts),
                        })
    pl.DataFrame(rows, infer_schema_length=None).write_csv(out / "matched_burden.tsv", separator="\t")
    return kept


def contrasts(base, domains, kept, out):
    """Relatives and chance matches within the cut-off under one rule and not region-length-scaled."""
    rows = []
    key = ["query", "target"]
    for setting in SETTINGS:
        for rule in [r for r in RULES if r != REF_RULE]:
            for col in O_COLS + M_COLS:
                # nominal E <= 1
                sets = {}
                for r in (rule, REF_RULE):
                    fr, fs = files(base, r, "real", setting), files(base, r, "shuffled_seed1", setting)
                    if not (complete(fr) and complete(fs)):
                        break
                    real = cal.classify_pairs(pl.read_parquet(fr["pairs.parquet"], columns=key + [col]), domains)
                    rel = real.filter(pl.col("relation").is_in(["family", "superfamily"]) & (pl.col(col) <= 1.0))
                    sh = pl.read_parquet(fs["pairs.parquet"], columns=key + [col]).filter(
                        (pl.col("query") != pl.col("target")) & (pl.col(col) <= 1.0))
                    fp = real.filter((pl.col("relation") == "different_fold") & (pl.col(col) <= 1.0))
                    sets[r] = {"relatives": rel.select(key), "chance": sh.select(key), "real_false": fp.select(key)}
                if len(sets) == 2:
                    for kind in ("relatives", "chance", "real_false"):
                        a, b = sets[rule][kind], sets[REF_RULE][kind]
                        rows.append({"setting": setting, "rule": rule, "score_col": col, "operating_point": "E<=1",
                                     "kind": kind, "n_rule": a.height, "n_rls": b.height,
                                     "only_rule": a.join(b, on=key, how="anti").height,
                                     "only_rls": b.join(a, on=key, how="anti").height})
                for src in ("shuffled", "real_different_fold"):
                    for bb in BURDENS:
                        ka, kb = kept.get((setting, rule, col, src, bb)), kept.get((setting, REF_RULE, col, src, bb))
                        if ka is None or kb is None:
                            continue
                        for kind, flt in (("relatives", pl.col("chance").is_null()), ("chance", pl.col("chance").is_not_null())):
                            a = ka.filter(flt).select(key)
                            b = kb.filter(flt).select(key)
                            rows.append({"setting": setting, "rule": rule, "score_col": col,
                                         "operating_point": f"burden {bb} ({src})", "kind": kind,
                                         "n_rule": a.height, "n_rls": b.height,
                                         "only_rule": a.join(b, on=key, how="anti").height,
                                         "only_rls": b.join(a, on=key, how="anti").height})
    pl.DataFrame(rows).write_csv(out / "relatives_gained_lost.tsv", separator="\t")


def examples(base, domains, fastas, target_fasta, out, per_kind=3):
    """Pairs within E <= 1 (step_o) under one rule and not region-length-scaled, or the reverse,
    with the largest change, and the residues of each rule's minimising region."""
    key = ["query", "target"]
    tseqs = rf.read_fasta(target_fasta)
    rows = []
    for setting in SETTINGS:
        for qs in QUERY_SETS:
            qseqs = rf.read_fasta(fastas[qs])
            ref_f = files(base, REF_RULE, qs, setting)
            if not complete(ref_f):
                continue
            ref = load_pairs(ref_f)
            for rule in ("region-scaled", "pair"):
                f = files(base, rule, qs, setting)
                if not complete(f):
                    continue
                other = load_pairs(f)
                j = other.join(ref, on=key, how="full", coalesce=True, suffix="_rls")
                j = j.filter(pl.col("query") != pl.col("target"))
                if qs == "real":
                    j = cal.classify_pairs(j, domains).filter(pl.col("relation").is_in(["family", "superfamily"]))
                else:
                    j = j.with_columns(pl.lit("chance").alias("relation"))
                a = pl.col("step_o").fill_null(CAP * 10)
                b = pl.col("step_o_rls").fill_null(CAP * 10)
                j = j.with_columns((a.log10() - b.log10()).alias("log10_rule_over_rls"))
                for direction, flt, order in (("within E<=1 under rls only", (b <= 1) & (a > 1), True),
                                              (f"within E<=1 under {rule} only", (a <= 1) & (b > 1), False)):
                    pick = (j.filter(flt).sort(["log10_rule_over_rls", "query", "target"], descending=[order, False, False],
                                              nulls_last=True).head(per_kind))  # ties broken by name
                    for r in pick.iter_rows(named=True):
                        row = {"query_set": qs, "setting": setting, "rule": rule, "direction": direction,
                               "relation": r["relation"], "query": r["query"], "target": r["target"],
                               "step_o_rule": r["step_o"], "step_o_rls": r["step_o_rls"],
                               "run_o_rule": r["run_o"], "run_o_rls": r["run_o_rls"],
                               "ka_o_rule": r["ka_o"], "ka_o_rls": r["ka_o_rls"]}
                        for suf, lab in (("", "rule"), ("_rls", "rls")):
                            for c in ("A", "region_run_length", "w", "B", "span", "region_pr_same", "seg_max", "dominant_max"):
                                row[f"step_{c}_{lab}"] = r.get(f"step_{c}{suf}")
                            qs0, qe0 = r.get(f"step_region_start{suf}"), r.get(f"step_region_end{suf}")
                            ts0, te0 = r.get(f"step_target_start{suf}"), r.get(f"step_target_end{suf}")
                            row[f"query_residues_{lab}"] = qseqs[r["query"]][qs0:qe0] if qs0 is not None else None
                            row[f"target_residues_{lab}"] = tseqs[r["target"]][ts0:te0] if ts0 is not None else None
                            row[f"query_coords_{lab}"] = f"{qs0}-{qe0}" if qs0 is not None else None
                            row[f"target_coords_{lab}"] = f"{ts0}-{te0}" if ts0 is not None else None
                        rows.append(row)
    pl.DataFrame(rows, infer_schema_length=None).write_csv(out / "examples.tsv", separator="\t")


def concentration(base, queries, labels_dir, out):
    seg = pl.read_parquet(Path(labels_dir) / "scope40_seg_by_sequence.parquet").filter(pl.col("set") == "shuffled")
    seg = seg.select(pl.col("domain_id").alias("query"), "seg_masked_fraction")
    nq = len(queries)
    top1 = int(round(0.01 * nq))
    rows, topq = [], []
    for setting in SETTINGS:
        for rule in RULES:
            f = files(base, rule, "shuffled_seed1", setting)
            if not complete(f):
                continue
            p = pl.read_parquet(f["pairs.parquet"], columns=["query", "target"] + O_COLS + M_COLS)
            h = cal.hits_per_query(p, queries, [0.0, 1.0], O_COLS + M_COLS, keep=pl.col("query") != pl.col("target"))
            for (col, x), g in h.group_by(["score_col", "cutoff_log10"]):
                v = np.sort(g["hits"].to_numpy())[::-1]
                H = int(v.sum())
                t = 10.0 ** x
                half = int(np.searchsorted(np.cumsum(v), H / 2) + 1) if H else 0
                top = g.sort(["hits", "query"], descending=[True, False]).head(top1).join(seg, on="query", how="left")
                rows.append({"setting": setting, "rule": rule, "score_col": col, "cutoff": t, "hits": H,
                             "expected": nq * t, "R": H / (nq * t),
                             "share_top10": float(v[:10].sum() / H) if H else None,
                             "share_top1pct": float(v[:top1].sum() / H) if H else None,
                             "R_without_top1pct": float(v[top1:].sum() / ((nq - top1) * t)),
                             "queries_for_half_of_hits": half,
                             "queries_with_any_hit": int((v > 0).sum()),
                             "top1pct_median_seg_fraction": top["seg_masked_fraction"].median(),
                             "all_median_seg_fraction": seg.filter(pl.col("query").is_in(queries))["seg_masked_fraction"].median()})
                if col in ("step_o", "run_o", "ka_o") and x == 0.0:
                    topq.append(g.sort(["hits", "query"], descending=[True, False]).head(10).join(seg, on="query", how="left")
                                .with_columns(pl.lit(setting).alias("setting"), pl.lit(rule).alias("rule")))
    pl.DataFrame(rows, infer_schema_length=None).sort(["setting", "rule", "score_col", "cutoff"]).write_csv(
        out / "concentration.tsv", separator="\t")
    if topq:
        # Ties broken by query name, and a fixed row order, so a rebuild writes the same file.
        (pl.concat(topq).sort(["setting", "rule", "score_col", "hits", "query"],
                              descending=[False, False, False, True, False])
         .write_csv(out / "concentration_top_queries.tsv", separator="\t"))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--searches", required=True, type=Path)
    ap.add_argument("--domains", required=True)
    ap.add_argument("--queries", required=True)
    ap.add_argument("--query-fastas", nargs=2, required=True, help="real=PATH shuffled_seed1=PATH")
    ap.add_argument("--target-fasta", required=True)
    ap.add_argument("--labels-dir", required=True)
    ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    fastas = dict(x.split("=", 1) for x in a.query_fastas)
    queries = Path(a.queries).read_text().split()
    domains = cal.load_domains(a.domains)
    totals = true_pair_totals(domains, queries)
    coverage(a.searches, a.out)
    shuffled_ratios(a.searches, queries, a.out)
    bins_tables(a.searches, a.out, len(queries))
    hits_lc(a.searches, domains, queries, totals, a.out)
    kept = matched_burden(a.searches, domains, queries, totals, a.out)
    contrasts(a.searches, domains, kept, a.out)
    examples(a.searches, domains, fastas, a.target_fasta, a.out)
    concentration(a.searches, queries, a.labels_dir, a.out)
    meta = {"n_queries": len(queries), "total_true_pairs": totals, "fold_groups": 5, "seed": SEED,
            "pair_cap": CAP, "reference_rule": REF_RULE, "settings": SETTINGS, "rules": RULES}
    (a.out / "composition_meta.json").write_text(json.dumps(meta, indent=1) + "\n")


if __name__ == "__main__":
    main()
