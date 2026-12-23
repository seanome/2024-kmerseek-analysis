#!/usr/bin/env python3
"""Figure 1d v7 tables from the release searches (reduce_regions.py outputs).

    analyze.py --searches $BASE/searches --domains scope_domains.tsv --queries queries_5713.txt \
        --manifest docs/figure1d-v7/settings_manifest.json --out results/

Writes (all TSV unless noted):
  coverage.tsv              per query set and setting: files present, rows, pairs, KA coverage
  shuffled_hits_by_query.parquet  per set (primary/robustness), seed, setting, score column,
                            cut-off and query: chance hits (self pair excluded and kept)
  ratios_by_setting.tsv     R per setting, score column and cut-off, seeds pooled
  ratios_median.tsv         median over settings with 95% fold-bootstrap intervals
  contrasts.tsv             paired contrasts of |R-1| between scores, with intervals
  within_band.tsv           settings with R in [0.5, 2] at E = 1 and 10
  ratios_by_seed.tsv        R per seed (spread between shuffles)
  real_proxy.tsv            real queries: different-fold hits per query / t
  sensitivity_fixed.tsv     real queries: family, superfamily, fold recovery at fixed cut-offs
  sensitivity_burden.tsv    held-out recovery at matched false-hit burden (5 fold groups)
  counterexamples_queries.tsv  the settings and queries farthest from nominal
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).parent))
import calibration as cal  # noqa: E402

CUTS = [x / 4 for x in range(-12, 5)]
TABLE_CUTS = [-3.0, -2.0, -1.0, 0.0, 1.0]
CONTRAST_CUTS = [-2.0, -1.0, 0.0, 1.0]
COLS = ["run_m", "step_m", "ka_m", "run_o", "step_o", "ka_o", "kachain_o", "mixed_o"]
MAIN = ["run_m", "step_m", "ka_m"]
SEED = 20261219
CAP = 1000.0


def read_pairs(base: Path, qs: str, setting: str, cols=COLS):
    p = base / qs / f"{setting}.pairs.parquet"
    s = base / qs / f"{setting}.summary.json"
    if not (p.exists() and s.exists()):
        return None, None
    return pl.read_parquet(p, columns=["query", "target"] + cols), json.loads(s.read_text())


def coverage_row(base, qs, setting, summary):
    q = pl.read_parquet(base / qs / f"{setting}.queries.parquet")
    tot = q.select(pl.all().exclude("query").sum()).row(0, named=True)
    fit = (base / qs / f"{setting}.fit.txt").read_text().strip() if (base / qs / f"{setting}.fit.txt").exists() else ""
    return {
        "query_set": qs, "setting": setting, "rows_read": summary["rows_read"],
        "queries_with_rows": summary["queries_with_rows"], "pairs_total": summary["pairs_total"],
        **{k: tot[k] for k in ("n_regions", "n_src_ka", "n_src_ka_chain", "n_src_run_step", "n_src_none",
                               "n_regions_run", "n_regions_ka", "n_regions_matched", "n_pairs", "n_pairs_run",
                               "n_pairs_ka", "n_pairs_matched", "n_pairs_kachain")},
        "frac_regions_matched": tot["n_regions_matched"] / max(tot["n_regions"], 1),
        "frac_pairs_matched": tot["n_pairs_matched"] / max(tot["n_pairs"], 1),
        "step_check_n_run_step": summary["step_check"]["n_run_step"],
        "step_check_n_bad": summary["step_check"]["n_bad"],
        "step_check_max_rel_diff": summary["step_check"]["max_rel_diff"],
        "mixed_check_n_ka_mismatch": summary["mixed_check"]["n_ka_mismatch"],
        "ka_fit_stored": "stored in the index" in fit,
        "ka_fit_line": fit[:200],
    }


def summarize_boot(R_point, R_boot, settings, cols, cuts, label):
    """Median over settings: point, 2.5% and 97.5% of the bootstrap medians."""
    med = np.median(R_point, axis=0)            # (score, cut)
    bmed = np.median(R_boot, axis=1)            # (B, score, cut)
    lo, hi = np.percentile(bmed, [2.5, 97.5], axis=0)
    rows = []
    for mi, c in enumerate(cols):
        for ci, x in enumerate(cuts):
            rows.append({"set": label, "score_col": c, "cutoff_log10": x, "cutoff": 10 ** x,
                         "median_R": med[mi, ci], "lo95": lo[mi, ci], "hi95": hi[mi, ci],
                         "min_R": R_point[:, mi, ci].min(), "max_R": R_point[:, mi, ci].max(),
                         "n_settings": len(settings)})
    return rows, bmed


def run_shuffled(base, sets, seeds, queries, domains, query_fold, out):
    """Hits per query for every (set, seed, setting); ratios and bootstrap per set."""
    n_q = len(queries)
    results = {}
    hit_frames = []
    for label, settings in sets.items():
        avail = []
        per_setting = {}
        for s in settings:
            frames = []
            for seed in seeds:
                qs = f"shuffled_seed{seed}"
                pairs, _ = read_pairs(base, qs, s)
                if pairs is None:
                    frames = None
                    break
                h_ex = cal.hits_per_query(pairs, queries, CUTS, COLS, keep=pl.col("query") != pl.col("target"))
                h_in = cal.hits_per_query(pairs, queries, CUTS, COLS)
                f = h_ex.rename({"hits": "hits_noself"}).join(
                    h_in.rename({"hits": "hits_withself"}), on=["query", "score_col", "cutoff_log10"])
                frames.append(f.with_columns(pl.lit(seed).alias("seed")))
            if frames is None:
                print(f"[{label}] {s}: missing seed output; setting left out of this set", file=sys.stderr)
                continue
            fr = pl.concat(frames).with_columns(pl.lit(s).alias("setting"), pl.lit(label).alias("set"))
            hit_frames.append(fr)
            per_setting[s] = fr.group_by(["query", "score_col", "cutoff_log10"]).agg(
                pl.col("hits_noself").sum().alias("hits"))
            avail.append(s)
        if not avail:
            continue
        folds, settings_o, F, n = cal.fold_arrays(per_setting, query_fold, COLS, CUTS)
        n = n * len(seeds)  # every query is searched once per seed
        R = cal.ratios_from_arrays(F, n, CUTS)                     # (S, M, C)
        Rb = cal.bootstrap(F, n, CUTS, draws=1000, seed=SEED)      # (B, S, M, C)
        results[label] = dict(settings=settings_o, R=R, Rb=Rb, F=F, n=n, folds=folds)
    if not hit_frames:
        raise SystemExit(f"STOP: no setting has every shuffled search in {base}")
    hits = pl.concat(hit_frames)
    hits.write_parquet(out / "shuffled_hits_by_query.parquet", compression="zstd")
    return results, hits, n_q


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--searches", required=True, type=Path)
    ap.add_argument("--domains", required=True)
    ap.add_argument("--queries", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    man = json.loads(Path(a.manifest).read_text())
    sets = {"primary": man["primary_settings"], "robustness": man["robustness_settings"]}
    queries = Path(a.queries).read_text().split()
    domains = cal.load_domains(a.domains)
    fold_of = dict(domains.select("domain_id", "scop_fold").iter_rows())
    query_fold = {q: fold_of[q] for q in queries}
    base = a.searches

    # ---- coverage --------------------------------------------------------------------------
    cov = []
    for qs in [f"shuffled_seed{s}" for s in a.seeds] + ["real"]:
        for label, settings in sets.items():
            for s in settings:
                sp = base / qs / f"{s}.summary.json"
                if sp.exists():
                    cov.append({"set": label, **coverage_row(base, qs, s, json.loads(sp.read_text()))})
                else:
                    cov.append({"set": label, "query_set": qs, "setting": s, "rows_read": None})
    pl.DataFrame(cov, infer_schema_length=None).write_csv(a.out / "coverage.tsv", separator="\t")

    # ---- shuffled ratios -------------------------------------------------------------------
    res, hits, n_q = run_shuffled(base, sets, a.seeds, queries, domains, query_fold, a.out)
    by_setting, med_rows, con_rows, band_rows = [], [], [], []
    for label, r in res.items():
        S = r["settings"]
        R, Rb = r["R"], r["Rb"]
        for si, s in enumerate(S):
            for mi, c in enumerate(COLS):
                for ci, x in enumerate(CUTS):
                    H = r["F"][:, si, mi, ci].sum()
                    exp = r["n"].sum() * 10 ** x
                    by_setting.append({"set": label, "setting": s, "score_col": c, "cutoff_log10": x,
                                       "hits": H, "expected": exp, "R": R[si, mi, ci], "sparse": int(exp < 20)})
        rows, bmed = summarize_boot(R, Rb, S, COLS, CUTS, label)
        for row in rows:
            row["expected_per_setting"] = r["n"].sum() * row["cutoff"]
            row["sparse"] = int(row["expected_per_setting"] < 20)
        med_rows += rows
        # paired contrasts of distance from 1, on the median over settings
        d = np.abs(np.median(R, axis=0) - 1)          # (M, C)
        db = np.abs(bmed - 1)                         # (B, M, C)
        for a_, b_ in (("step_m", "run_m"), ("ka_m", "run_m"), ("ka_m", "step_m"),
                       ("step_o", "run_o"), ("ka_o", "run_o"), ("ka_o", "step_o")):
            i, j = COLS.index(a_), COLS.index(b_)
            for x in CONTRAST_CUTS:
                ci = CUTS.index(x)
                diff_b = db[:, i, ci] - db[:, j, ci]
                lo, hi = np.percentile(diff_b, [2.5, 97.5])
                con_rows.append({"set": label, "contrast": f"|R-1| {a_} minus {b_}", "cutoff": 10 ** x,
                                 "estimate": d[i, ci] - d[j, ci], "lo95": lo, "hi95": hi,
                                 "frac_draws_below_0": float((diff_b < 0).mean())})
        for mi, c in enumerate(COLS):
            for x in (0.0, 1.0):
                ci = CUTS.index(x)
                v = R[:, mi, ci]
                band_rows.append({"set": label, "score_col": c, "cutoff": 10 ** x,
                                  "n_in_0.5_2": int(((v >= 0.5) & (v <= 2)).sum()), "n_settings": len(S),
                                  "n_above_2": int((v > 2).sum()), "n_below_0.5": int((v < 0.5).sum())})
    pl.DataFrame(by_setting).write_csv(a.out / "ratios_by_setting.tsv", separator="\t")
    pl.DataFrame(med_rows).write_csv(a.out / "ratios_median.tsv", separator="\t")
    pl.DataFrame(con_rows).write_csv(a.out / "contrasts.tsv", separator="\t")
    pl.DataFrame(band_rows).write_csv(a.out / "within_band.tsv", separator="\t")

    # per seed and with the self pair kept (sensitivity tables)
    seed_tab = (hits.group_by(["set", "setting", "seed", "score_col", "cutoff_log10"])
                .agg(pl.col("hits_noself").sum().alias("hits"), pl.col("hits_withself").sum().alias("hits_withself"))
                .with_columns((pl.col("hits") / (n_q * 10.0 ** pl.col("cutoff_log10"))).alias("R"),
                              (pl.col("hits_withself") / (n_q * 10.0 ** pl.col("cutoff_log10"))).alias("R_withself"))
                .sort(["set", "setting", "seed", "score_col", "cutoff_log10"]))
    seed_tab.write_csv(a.out / "ratios_by_seed.tsv", separator="\t")

    # counterexamples: queries with the most chance hits at E <= 1 (primary, seeds pooled)
    ce = (hits.filter((pl.col("set") == "primary") & (pl.col("cutoff_log10") == 0.0)
                      & pl.col("score_col").is_in(MAIN))
          .group_by(["score_col", "setting", "query"]).agg(pl.col("hits_noself").sum().alias("hits_3seeds"))
          # Ties at fifth place broken by setting and query name, so a rebuild picks the same five.
          .sort(["score_col", "hits_3seeds", "setting", "query"], descending=[False, True, False, False])
          .group_by("score_col", maintain_order=True).head(5))
    ce.write_csv(a.out / "counterexamples_queries.tsv", separator="\t")

    # ---- real queries ----------------------------------------------------------------------
    dom = domains
    sizes = {lvl: dom.group_by(f"scop_{lvl}").len() for lvl in ("family", "superfamily", "fold")}
    db = (dom.select("domain_id", "scop_family", "scop_superfamily", "scop_fold")
          .join(sizes["family"].rename({"len": "n_fam"}), on="scop_family")
          .join(sizes["superfamily"].rename({"len": "n_sf"}), on="scop_superfamily")
          .join(sizes["fold"].rename({"len": "n_fold"}), on="scop_fold")
          .select(pl.col("domain_id").alias("query"), (pl.col("n_fam") - 1).alias("db_family"),
                  (pl.col("n_sf") - pl.col("n_fam")).alias("db_superfamily"),
                  (pl.col("n_fold") - pl.col("n_sf")).alias("db_fold"))
          .filter(pl.col("query").is_in(queries)))
    total_tp = {lvl: int(db[f"db_{lvl}"].sum()) for lvl in ("family", "superfamily", "fold")}
    groups = cal.fold_groups(sorted(set(query_fold.values())), k=5, seed=SEED)
    q_group = {q: groups[query_fold[q]] for q in queries}
    db = db.with_columns(pl.col("query").replace_strict(q_group).alias("group"))
    proxy_rows, sens_rows, burden_rows = [], [], []
    for label, settings in sets.items():
        for s in settings:
            pairs, _ = read_pairs(base, "real", s)
            if pairs is None:
                continue
            pairs = cal.classify_pairs(pairs, dom).filter(pl.col("relation") != "self")
            pairs = pairs.with_columns(pl.col("query").replace_strict(q_group).alias("group"))
            fp = pairs.filter(pl.col("relation") == "different_fold")
            for c in COLS:
                v = fp[c]
                for x in CUTS:
                    t = 10 ** x
                    H = int((v <= t).sum())
                    proxy_rows.append({"set": label, "setting": s, "score_col": c, "cutoff_log10": x,
                                       "different_fold_hits": H, "R_proxy": H / (len(queries) * t)})
                for x in TABLE_CUTS:
                    t = 10 ** x
                    row = {"set": label, "setting": s, "score_col": c, "cutoff": t,
                           "false_hits_per_query": int((v <= t).sum()) / len(queries)}
                    for lvl in ("family", "superfamily", "fold"):
                        row[f"sens_{lvl}"] = int((pairs.filter(pl.col("relation") == lvl)[c] <= t).sum()) / total_tp[lvl]
                    sens_rows.append(row)
            # matched burden: real different-fold hits (PR 232 proxy) and shuffled chance hits
            shuf = {}
            for seed in a.seeds:
                sp, _ = read_pairs(base, f"shuffled_seed{seed}", s)
                if sp is not None:
                    shuf[seed] = sp.filter(pl.col("query") != pl.col("target")).with_columns(
                        pl.col("query").replace_strict(q_group).alias("group"))
            for c in COLS:
                for burden_src in ("real_different_fold", "shuffled"):
                    if burden_src == "shuffled" and len(shuf) != len(a.seeds):
                        continue
                    for b in (0.01, 0.1, 1.0):
                        agg = {"tp": {lvl: 0 for lvl in ("family", "superfamily", "fold")},
                               "fp": 0, "fp_shuf": 0, "status": []}
                        for g in range(5):
                            tr_q = int((db["group"] != g).sum())
                            if burden_src == "real_different_fold":
                                vals = fp.filter(pl.col("group") != g)[c].to_numpy()
                                t, _, st = cal.threshold_for_burden(vals, tr_q, b, CAP)
                            else:
                                vals = np.concatenate([shuf[sd].filter(pl.col("group") != g)[c].to_numpy()
                                                       for sd in a.seeds])
                                t, _, st = cal.threshold_for_burden(vals, tr_q * len(a.seeds), b, CAP)
                            agg["status"].append(st)
                            test = pairs.filter(pl.col("group") == g)
                            for lvl in agg["tp"]:
                                agg["tp"][lvl] += int((test.filter(pl.col("relation") == lvl)[c] <= t).sum())
                            agg["fp"] += int((fp.filter(pl.col("group") == g)[c] <= t).sum())
                            if len(shuf) == len(a.seeds):
                                agg["fp_shuf"] += sum(int((shuf[sd].filter(pl.col("group") == g)[c] <= t).sum())
                                                      for sd in a.seeds)
                        burden_rows.append({
                            "set": label, "setting": s, "score_col": c, "burden_from": burden_src,
                            "target_burden": b,
                            "heldout_real_false_hits_per_query": agg["fp"] / len(queries),
                            "heldout_shuffled_hits_per_query": agg["fp_shuf"] / (len(queries) * len(a.seeds)),
                            **{f"sens_{lvl}": agg["tp"][lvl] / total_tp[lvl] for lvl in agg["tp"]},
                            "fold_statuses": ",".join(agg["status"]),
                        })
    pl.DataFrame(proxy_rows).write_csv(a.out / "real_proxy.tsv", separator="\t")
    pl.DataFrame(sens_rows).write_csv(a.out / "sensitivity_fixed.tsv", separator="\t")
    pl.DataFrame(burden_rows).write_csv(a.out / "sensitivity_burden.tsv", separator="\t")
    meta = {"n_queries": len(queries), "seeds": a.seeds, "total_true_pairs": total_tp,
            "bootstrap": {"draws": 1000, "seed": SEED, "cluster": "SCOP fold of the query"},
            "fold_groups": 5, "pair_cap": CAP,
            "settings_used": {k: v["settings"] for k, v in res.items()},
            "n_folds": {k: len(v["folds"]) for k, v in res.items()}}
    (a.out / "analysis_meta.json").write_text(json.dumps(meta, indent=1) + "\n")
    missing = [f"{r['query_set']}/{r['setting']}" for r in cov if r["rows_read"] is None]
    if missing:
        raise SystemExit(f"STOP: tables written, but {len(missing)} of {len(cov)} searches are missing: "
                         + ", ".join(missing))


if __name__ == "__main__":
    main()
