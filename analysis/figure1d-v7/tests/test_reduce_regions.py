"""Tests for the Figure 1d streaming reducer and the calibration arithmetic.

Run: python -m pytest analysis/figure1d-v7/tests -q
"""

import io
import json
import math
import random
import sys
from argparse import Namespace
from pathlib import Path

import numpy as np
import polars as pl
import pytest

BIN = Path(__file__).resolve().parents[1] / "bin"
sys.path.insert(0, str(BIN))
import calibration as cal  # noqa: E402
import reduce_regions as rr  # noqa: E402

# The 52 release columns, in order (audit section 3, search.rs:736-822).
HEADER = (
    "query_name,query_md5,target_name,target_md5,containment,n_intersecting_hashes,ksize,scaled,"
    "moltype,remove_low_complexity,jaccard,max_containment,average_abund,median_abund,std_abund,"
    "containment_target_in_query,f_weighted_target_in_query,query_tfidf,coverage_score,"
    "mean_matched_kmer_freq,sum_matched_kmer_freq,query_expected_shared_kmers,query_enrichment,"
    "joint_kmer_freq,region_search_space,db_n_targets,db_n_kmers,run_n_queries,pr_same_from,"
    "region_start,region_end,region_subseq,target_start,target_end,target_subseq,moltype_seq,"
    "region_length,region_n_shared_kmers,region_expected_shared_kmers,region_enrichment,"
    "region_tfidf,region_mean_idf,region_n_mismatches,region_ka_bits,region_ka_evalue,"
    "region_n_chained,region_run_length,region_pr_same,region_run_evalue,region_run_evalue_midp,"
    "region_evalue,region_evalue_source"
).split(",")
assert len(HEADER) == 52


def row(q, t, run=None, p=0.5, ka=None, chained=1, start=0, tstart=0, L=16, length=20, mism=2,
        source=None, region_evalue="auto", k=15):
    """One CSV row. region_evalue/source follow choose_evalue unless given."""
    step = None if run is None or p is None else run * rr.step_factor(p)
    if source is None:
        if ka is not None:
            source = "ka_chain" if chained > 1 else "ka"
        elif step is not None:
            source = "run_step"
        else:
            source = ""
    if region_evalue == "auto":
        region_evalue = ka if ka is not None else step
    d = {h: "0" for h in HEADER}
    d.update(
        query_name=q, target_name=t, ksize=str(k), pr_same_from="region-length-scaled",
        region_start=str(start), region_end=str(start + length), target_start=str(tstart),
        target_end=str(tstart + length), region_subseq="A" * length, target_subseq="A" * length,
        moltype="protein", moltype_seq="hp", region_length=str(length), region_n_mismatches=str(mism),
        region_ka_evalue="" if ka is None else repr(ka), region_n_chained=str(chained),
        region_run_length=str(L), region_pr_same="" if p is None else repr(p),
        region_run_evalue="" if run is None else repr(run),
        region_evalue="" if region_evalue is None else repr(region_evalue),
        region_evalue_source=source,
    )
    return ",".join(d[h] for h in HEADER)


def csv_bytes(rows):
    return (",".join(HEADER) + "\n" + "\n".join(rows) + "\n").encode()


def reduce(rows, tmp_path, block_bytes=1 << 20, **kw):
    args = Namespace(out_prefix=str(tmp_path / "x"), pair_cap=kw.get("pair_cap", 1000.0),
                     sample_cap=10.0, sample_every=1000, block_bytes=block_bytes,
                     cutoffs_log10=rr.DEFAULT_CUTOFFS)
    rr.run(io.BytesIO(csv_bytes(rows)), args)
    out = {n: pl.read_parquet(tmp_path / f"x.{n}.parquet")
           for n in ("pairs", "queries", "region_counts", "regions_sample", "region_bins")}
    out["summary"] = json.loads((tmp_path / "x.summary.json").read_text())
    return out


# ---- step factor -------------------------------------------------------------------------

FIXTURES = [  # evalue.rs:1070-1111 at defb2b0, copied in audit section 4
    (0.5, 0.7213475204444817),
    (0.25, 0.5410106403333613),
    (1.0, 1.0),
    (1 - 1e-13, 1.0),
    (0.999999, 0.9999994999999166),
    (0.0607, 0.3352473829423904),
    (1e-20, 0.02171472409516259),
    (1e-300, 1 / 690.7755278982137),
]


@pytest.mark.parametrize("p,f", FIXTURES)
def test_step_factor_fixtures_scalar(p, f):
    assert rr.step_factor(p) == f


def test_step_factor_fixtures_vectorised():
    s = pl.DataFrame({"p": [p for p, _ in FIXTURES]}).select(rr.step_factor_expr(pl.col("p")))
    for got, (_, want) in zip(s.to_series().to_list(), FIXTURES):
        assert got == pytest.approx(want, rel=1e-15, abs=0)


def test_step_factor_boundaries():
    assert rr.step_factor(1.5) == 1.0          # p > 1: 1-p < 1e-12
    assert rr.step_factor(0.0) == 0.0          # Rust: 1 / inf
    assert math.isnan(rr.step_factor(-0.1))
    assert math.isnan(rr.step_factor(float("nan")))
    # just outside the 1e-12 cut-off the formula is used and stays close to 1
    p = 1 - 2e-12
    assert rr.step_factor(p) == pytest.approx(1.0, abs=2e-12) and rr.step_factor(p) != 1.0
    v = pl.DataFrame({"p": [1.5, 0.0, -0.1, None]}).select(rr.step_factor_expr(pl.col("p"))).to_series().to_list()
    assert v[0] == 1.0 and v[1] == 0.0 and math.isnan(v[2]) and v[3] is None


def test_step_fixture_evalues():
    # raw E 6.957855224609375 at p 0.5 -> 5.019031613883655; 10.391082763671875 at 0.25 -> 5.621686339731075
    assert 6.957855224609375 * rr.step_factor(0.5) == pytest.approx(5.019031613883655, rel=1e-15)
    assert 10.391082763671875 * rr.step_factor(0.25) == pytest.approx(5.621686339731075, rel=1e-15)


# ---- reducer -----------------------------------------------------------------------------

def test_minimising_region_switches(tmp_path):
    rows = [row("q1", "t1", run=0.1, ka=5.0, start=0), row("q1", "t1", run=3.0, ka=0.01, start=50)]
    out = reduce(rows, tmp_path)
    p = out["pairs"].row(0, named=True)
    assert p["run_m"] == 0.1 and p["ka_m"] == 0.01
    assert p["step_m"] == pytest.approx(0.1 * rr.step_factor(0.5))
    assert p["n_regions"] == 2 and p["n_matched"] == 2


def test_missing_ka_is_null_and_zero_is_counted(tmp_path):
    rows = [row("q1", "t1", run=0.5, ka=None), row("q1", "t2", run=0.5, ka=0.0)]
    out = reduce(rows, tmp_path)
    pairs = {r["target"]: r for r in out["pairs"].iter_rows(named=True)}
    assert pairs["t1"]["ka_o"] is None and pairs["t1"]["ka_m"] is None and pairs["t1"]["run_m"] is None
    assert pairs["t1"]["run_o"] == 0.5
    assert pairs["t2"]["ka_o"] == 0.0 and pairs["t2"]["ka_m"] == 0.0
    rc = out["region_counts"].filter((pl.col("score") == "ka") & (pl.col("set") == "o")
                                     & (pl.col("cutoff_log10") == -3.0))
    assert rc["n_regions"].sum() == 1  # the true zero, not the missing value
    q = out["queries"].row(0, named=True)
    assert q["n_regions_ka"] == 1 and q["n_pairs_ka"] == 1 and q["n_pairs"] == 2


def test_duplicate_rows_count_pair_once(tmp_path):
    r = row("q1", "t1", run=0.2, ka=0.3)
    out = reduce([r, r], tmp_path)
    assert out["pairs"].height == 1
    assert out["pairs"]["n_regions"][0] == 2
    hits = cal.hits_per_query(out["pairs"], ["q1"], [0.0], ["run_o"])
    assert hits["hits"].to_list() == [1]


def test_equality_at_cutoff_is_a_hit(tmp_path):
    out = reduce([row("q1", "t1", run=1.0, ka=0.1), row("q1", "t2", run=1.0000000000000002, ka=0.1)], tmp_path)
    h = cal.hits_per_query(out["pairs"], ["q1"], [0.0], ["run_o"])
    assert h["hits"].to_list() == [1]
    rc = out["region_counts"].filter((pl.col("score") == "run") & (pl.col("set") == "o")
                                     & (pl.col("cutoff_log10") == 0.0))
    assert rc["n_regions"].to_list() == [1]


def test_chain_ka_kept_apart(tmp_path):
    rows = [row("q1", "t1", run=0.01, ka=0.001, chained=2), row("q1", "t1", run=4.0, ka=2.0, start=80)]
    out = reduce(rows, tmp_path)
    p = out["pairs"].row(0, named=True)
    assert p["kachain_o"] == 0.001
    assert p["ka_o"] == 2.0 and p["ka_m"] == 2.0
    assert p["run_o"] == 0.01 and p["run_m"] == 4.0  # the chain is not a matched region
    assert out["summary"]["mixed_check"]["n_chain_label_mismatch"] == 0


def test_step_check_flags_a_wrong_region_evalue(tmp_path):
    good = reduce([row("q1", "t1", run=2.0, p=0.3)], tmp_path)
    assert good["summary"]["step_check"] == {"n_run_step": 1, "n_bad": 0, "max_rel_diff": 0.0, "n_no_step": 0}
    bad = reduce([row("q1", "t1", run=2.0, p=0.3, region_evalue=2.0)], tmp_path)
    assert bad["summary"]["step_check"]["n_bad"] == 1


def test_inf_and_empty_fields(tmp_path):
    rows = [row("q1", "t1", run=float("inf"), ka=None), row("q1", "t2", run=None, p=None, ka=None, source="")]
    out = reduce(rows, tmp_path, pair_cap=float("inf"))
    pairs = {r["target"]: r for r in out["pairs"].iter_rows(named=True)}
    assert pairs["t1"]["run_o"] == float("inf")
    assert "t2" not in pairs  # nothing scoreable: no value <= cap
    q = out["queries"].row(0, named=True)
    assert q["n_pairs"] == 2 and q["n_pairs_run"] == 1 and q["n_src_none"] == 1


def test_blocks_give_the_same_answer(tmp_path):
    rng = random.Random(7)
    rows = []
    for qi in range(40):
        for ti in range(rng.randint(0, 6)):
            for _ in range(rng.randint(1, 3)):
                ka = None if rng.random() < 0.3 else 10 ** rng.uniform(-4, 2)
                rows.append(row(f"q{qi:02d}", f"t{ti}", run=10 ** rng.uniform(-4, 3), p=rng.uniform(0.05, 0.9),
                                ka=ka, start=rng.randint(0, 99)))
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    one = reduce(rows, tmp_path / "a", block_bytes=1 << 24)
    many = reduce(rows, tmp_path / "b", block_bytes=700)
    key = ["query", "target"]
    assert one["pairs"].sort(key).equals(many["pairs"].sort(key))
    assert one["summary"]["rows_read"] == many["summary"]["rows_read"] == len(rows)
    a = one["region_counts"].sort(["query", "score", "set", "cutoff_log10"])
    b = many["region_counts"].sort(["query", "score", "set", "cutoff_log10"])
    assert a.equals(b)


def test_query_in_two_blocks_stops(tmp_path):
    rows = [row("q1", "t1", run=0.1), row("q2", "t1", run=0.1), row("q1", "t2", run=0.1)]
    with pytest.raises(SystemExit, match="two blocks"):
        reduce(rows, tmp_path, block_bytes=10)


def test_empty_stream(tmp_path):
    args = Namespace(out_prefix=str(tmp_path / "x"), pair_cap=1000.0, sample_cap=10.0, sample_every=1000,
                     block_bytes=1 << 20, cutoffs_log10=rr.DEFAULT_CUTOFFS)
    rr.run(io.BytesIO(b""), args)
    s = json.loads((tmp_path / "x.summary.json").read_text())
    assert s["rows_read"] == 0 and s["empty_stream"]
    assert pl.read_parquet(tmp_path / "x.pairs.parquet").height == 0


def test_direct_count_matches(tmp_path):
    """Independent pure-Python count of pairs with min E <= t, compared with the pipeline."""
    rng = random.Random(11)
    rows, raw = [], []
    for qi in range(30):
        for ti in range(rng.randint(0, 8)):
            for _ in range(rng.randint(1, 4)):
                run = 10 ** rng.uniform(-4, 2)
                p = rng.uniform(0.05, 0.95)
                ka = None if rng.random() < 0.4 else 10 ** rng.uniform(-4, 2)
                ch = 2 if rng.random() < 0.1 else 1
                rows.append(row(f"q{qi:02d}", f"t{ti}", run=run, p=p, ka=ka, chained=ch, start=rng.randint(0, 99)))
                raw.append((f"q{qi:02d}", f"t{ti}", run, run * (1 - p) / -math.log(p), ka if ch == 1 else None))
    out = reduce(rows, tmp_path, block_bytes=2000)
    queries = [f"q{i:02d}" for i in range(30)] + ["q_nohit"]
    for t in (0.01, 1.0, 10.0):
        for j, name in ((2, "run"), (3, "step"), (4, "ka")):
            best = {}
            best_m = {}
            for r in raw:
                k = (r[0], r[1])
                if r[j] is not None:
                    best[k] = min(best.get(k, math.inf), r[j])
                if all(x is not None for x in r[2:5]):
                    best_m[k] = min(best_m.get(k, math.inf), r[j])
            want_o = sum(v <= t for v in best.values())
            want_m = sum(v <= t for v in best_m.values())
            h = cal.hits_per_query(out["pairs"], queries, [math.log10(t)], [f"{name}_o", f"{name}_m"])
            got = dict(h.group_by("score_col").agg(pl.col("hits").sum()).iter_rows())
            assert got[f"{name}_o"] == want_o, (t, name)
            assert got[f"{name}_m"] == want_m, (t, name)


# ---- calibration -------------------------------------------------------------------------

DOMAINS = pl.DataFrame({
    "domain_id": ["a1", "a2", "a3", "b1", "c1"],
    "scop_class": ["a", "a", "a", "a", "b"],
    "scop_fold": ["a.1", "a.1", "a.1", "a.1", "b.1"],
    "scop_superfamily": ["a.1.1", "a.1.1", "a.1.2", "a.1.1", "b.1.1"],
    "scop_family": ["a.1.1.1", "a.1.1.2", "a.1.2.1", "a.1.1.1", "b.1.1.1"],
})


def test_classify_pairs():
    pairs = pl.DataFrame({"query": ["a1"] * 5, "target": ["a1", "b1", "a2", "a3", "c1"]})
    rel = cal.classify_pairs(pairs, DOMAINS)["relation"].to_list()
    assert rel == ["self", "family", "superfamily", "fold", "different_fold"]
    with pytest.raises(ValueError, match="no SCOP label"):
        cal.classify_pairs(pl.DataFrame({"query": ["a1"], "target": ["zz"]}), DOMAINS)


def test_self_exclusion_and_fixed_denominator():
    pairs = pl.DataFrame({"query": ["a1", "a1", "a2"], "target": ["a1", "c1", "c1"],
                          "run_o": [0.001, 0.5, 2.0]})
    queries = ["a1", "a2", "a3"]  # a3 has no hits and stays in N
    h_all = cal.hits_per_query(pairs, queries, [0.0], ["run_o"])
    h_ex = cal.hits_per_query(pairs, queries, [0.0], ["run_o"], keep=pl.col("query") != pl.col("target"))
    assert h_all["hits"].sum() == 2 and h_ex["hits"].sum() == 1
    assert h_ex.height == 3 and h_ex.filter(pl.col("query") == "a3")["hits"][0] == 0
    r = cal.ratio(h_ex, n_queries=3)
    assert r["R"][0] == pytest.approx(1 / 3)
    with pytest.raises(ValueError, match="not in the query list"):
        cal.hits_per_query(pairs, ["a1"], [0.0], ["run_o"])


def test_bootstrap_identity_weights_give_point_estimate():
    F = np.arange(2 * 3 * 1 * 2, dtype=float).reshape(2, 3, 1, 2)
    n = np.array([10.0, 20.0])
    cut = [0.0, 1.0]
    point = cal.ratios_from_arrays(F, n, cut)
    again = cal.ratios_from_arrays(F, n, cut, np.ones((1, 2)))[0]
    assert np.allclose(point, again)
    bs = cal.bootstrap(F, n, cut, draws=50, seed=1)
    assert bs.shape == (50, 3, 1, 2) and np.isfinite(bs).all()


def test_threshold_for_burden_respects_ties():
    v = np.array([0.1, 0.2, 0.2, 0.2, 0.5, 3.0])
    t, ach, st = cal.threshold_for_burden(v, n_queries=10, burden=0.3, cap=1000)
    assert (t, ach, st) == (0.1, 0.1, "ok")  # 0.2 would give 4 hits > 3 allowed
    t, ach, st = cal.threshold_for_burden(v, n_queries=10, burden=1.0, cap=1000)
    assert st == "censored" and t == 1000
    t, ach, st = cal.threshold_for_burden(np.array([0.0, 0.0]), n_queries=10, burden=0.1, cap=1000)
    assert st == "unreachable"


def test_fold_groups_fixed_seed():
    g1 = cal.fold_groups([f"f{i}" for i in range(20)])
    g2 = cal.fold_groups([f"f{i}" for i in range(20)])
    assert g1 == g2 and set(g1.values()) == {0, 1, 2, 3, 4}


def test_ratio_sums_hits_and_divides_by_queries_times_cutoff():
    h = pl.DataFrame({"query": ["a", "b", "a", "b"], "score_col": ["run_o"] * 4,
                      "cutoff_log10": [-1.0, -1.0, 1.0, 1.0], "hits": [1, 2, 30, 40]})
    r = cal.ratio(h, n_queries=5)
    assert r["H"].to_list() == [3, 70]
    assert r["expected"].to_list() == pytest.approx([0.5, 50])
    assert r["R"].to_list() == pytest.approx([6.0, 1.4])


def test_fold_arrays_put_hits_and_queries_in_their_fold():
    h = pl.DataFrame({"query": ["q1", "q2", "q3"], "score_col": ["run_o"] * 3,
                      "cutoff_log10": [0.0] * 3, "hits": [1, 2, 4]})
    folds, settings, F, n = cal.fold_arrays({"s": h}, {"q1": "a.1", "q2": "b.1", "q3": "b.1"}, ["run_o"], [0.0])
    assert folds == ["a.1", "b.1"] and settings == ["s"]
    assert F[:, 0, 0, 0].tolist() == [1, 6] and n.tolist() == [1, 2]


def test_ratio_divides_by_the_queries_of_the_folds_drawn():
    F = np.array([[[[1.0]]], [[[6.0]]]])  # fold 0: 1 hit, 10 queries; fold 1: 6 hits, 20 queries
    R = cal.ratios_from_arrays(F, np.array([10.0, 20.0]), [0.0], np.array([[2.0, 0.0], [0.0, 2.0]]))
    assert R[:, 0, 0, 0].tolist() == pytest.approx([2 / 20, 12 / 40])


def test_region_bins_and_sample(tmp_path):
    # k = 15. a: 16 of 20 positions agree, A/k = 1.07, E = 0.5. b: 55 of 70 agree, A/k = 3.67, E = 500.
    rows = [row("q1", "a", run=0.5, length=20, mism=4, L=15), row("q1", "b", run=500.0, length=70, mism=15, L=70)]
    out = reduce(rows, tmp_path)
    got = out["region_bins"].sort("n_run_le10", descending=True).select(
        "a_over_k", "l_over_k", "span", "n_regions", "n_run_le0.01", "n_run_le1", "n_run_le10").rows()
    assert got == [("[1,1.25)", "[1,1.25)", "[20,50)", 1, 0, 1, 1), ("[2,4)", ">=4", "[50,100)", 1, 0, 0, 0)]
    s = out["regions_sample"]
    assert s.filter(pl.col("low_e"))["target"].to_list() == ["a"]
    assert (s["low_e"] | s["sampled"]).all()


def test_mixed_check_and_mixed_minimum(tmp_path):
    rows = [row("q1", "t1", run=0.5, ka=2.0, region_evalue=3.0),           # not its KA E-value
            row("q1", "t1", run=0.5, ka=4.0, chained=2, source="ka", start=60)]  # a chain called a single region
    out = reduce(rows, tmp_path)
    m = out["summary"]["mixed_check"]
    assert m == {"n_ka_rows": 2, "n_ka_mismatch": 1, "n_chain_label_mismatch": 1}
    assert out["pairs"]["mixed_o"].to_list() == [3.0]


def test_last_line_without_a_newline_is_read(tmp_path):
    a = Namespace(out_prefix=str(tmp_path / "x"), pair_cap=1000.0, sample_cap=10.0, sample_every=1000,
                  block_bytes=1 << 20, cutoffs_log10=rr.DEFAULT_CUTOFFS)
    rr.run(io.BytesIO(csv_bytes([row("q1", "t1", run=0.1), row("q2", "t1", run=0.1)]).rstrip(b"\n")), a)
    assert json.loads((tmp_path / "x.summary.json").read_text())["rows_read"] == 2
