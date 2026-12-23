"""Tests for reduce_regions_lc.py and region_features.py (Figure 1d, region length and low complexity).

Run: python -m pytest analysis/figure1d-v7/tests -q
"""

import io
import json
import random
import sys
from argparse import Namespace
from pathlib import Path

import numpy as np
import polars as pl
import pytest

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "analysis" / "figure1d-v7" / "bin"))
sys.path.insert(0, str(ROOT / "scripts" / "figure1d-v7" / "lowcomplexity"))
import kmerseek_pr_same as kps  # noqa: E402
import reduce_regions as rr  # noqa: E402
import reduce_regions_lc as lc  # noqa: E402
import region_features as rf  # noqa: E402
from test_reduce_regions import HEADER  # noqa: E402

AA = "ACDEFGHIKLMNPQRSTVWY"


def random_seqs(rng, n, prefix, lo=40, hi=160):
    out = {}
    for i in range(n):
        s = "".join(rng.choice(AA) for _ in range(rng.randint(lo, hi)))
        if i == 0:  # a low-complexity stretch and an X
            s = s[:10] + "Q" * 25 + "X" + s[10:]
        out[f"{prefix}{i}"] = s
    return out


def write_inputs(tmp, qseqs, tseqs, qseg, tseg):
    for name, seqs in (("q.fa", qseqs), ("t.fa", tseqs)):
        (tmp / name).write_text("".join(f">{n} desc\n{s}\n" for n, s in seqs.items()))
    rows = []
    for kind, seqs, seg in (("shuffled", qseqs, qseg), ("real", tseqs, tseg)):
        for n in seqs:
            rows.append({"set": kind, "domain_id": n, "seg_intervals": ";".join(f"{s}-{e}" for s, e in seg.get(n, []))})
    (tmp / "labels").mkdir()
    pl.DataFrame(rows).write_parquet(tmp / "labels" / "scope40_seg_by_sequence.parquet")


def kmerseek_like_rows(rng, qseqs, tseqs, alphabet, rule, k=5):
    """Regions with region_pr_same from the pure-Python rebuild, as kmerseek writes it."""
    rows, truth = [], []
    for q in sorted(qseqs):  # grouped by query, as kmerseek writes
        qe = kps.class_sequence(qseqs[q], alphabet)
        for t in sorted(rng.sample(sorted(tseqs), 3)):
            te = kps.class_sequence(tseqs[t], alphabet)
            pc = kps.pair_classes(qe, te)
            for _ in range(rng.randint(1, 3)):
                length = rng.randint(k, min(len(qe), len(te), 60))
                qs = rng.randint(0, len(qe) - length)
                ts = rng.randint(0, len(te) - length)
                parts = kps.region_parts(qe, te, qs, qs + length, ts, pc)
                p = parts.pr_same(rule)
                run = 10 ** rng.uniform(-3, 3)
                ka = None if rng.random() < 0.3 else 10 ** rng.uniform(-3, 3)
                d = {h: "0" for h in HEADER}
                d.update(query_name=q, target_name=t, ksize=str(k), pr_same_from=rule, db_n_targets=str(len(tseqs)),
                         region_start=str(qs), region_end=str(qs + length), target_start=str(ts),
                         target_end=str(ts + length), region_subseq="", target_subseq="", moltype="protein",
                         moltype_seq=alphabet, region_length=str(length), region_n_mismatches=str(length - parts.n_agree),
                         region_ka_evalue="" if ka is None else repr(ka), region_n_chained="1",
                         region_run_length=str(kps.longest_agreeing_run(qe, te, qs, qs + length, ts, alphabet)),
                         region_pr_same=repr(p), region_run_evalue=repr(run),
                         region_evalue=repr(ka if ka is not None else run * rr.step_factor(p)),
                         region_evalue_source="ka" if ka is not None else "run_step")
                rows.append(",".join(d[h] for h in HEADER))
                truth.append((q, t, qs, ts, parts))
    return rows, truth


def args_for(tmp, alphabet, rule, block_bytes=1 << 20):
    return Namespace(out_prefix=str(tmp / "out" / "x"), input="-", pair_cap=1000.0, sample_cap=10.0, sample_every=1000,
                     block_bytes=block_bytes, cutoffs_log10=rr.DEFAULT_CUTOFFS, alphabet=alphabet, rule=rule,
                     query_fasta=str(tmp / "q.fa"), target_fasta=str(tmp / "t.fa"), query_set="shuffled",
                     labels_dir=str(tmp / "labels"))


@pytest.fixture
def setup(tmp_path):
    rng = random.Random(3)
    qseqs = random_seqs(rng, 12, "q")
    tseqs = random_seqs(rng, 15, "t")
    qseg = {"q0": [(10, 35)], "q3": [(0, 5), (20, 30)]}
    tseg = {"t1": [(0, 40)]}
    write_inputs(tmp_path, qseqs, tseqs, qseg, tseg)
    return tmp_path, rng, qseqs, tseqs, qseg, tseg


def csv(rows):
    return (",".join(HEADER) + "\n" + "\n".join(rows) + "\n").encode()


@pytest.mark.parametrize("alphabet", ["hp_lehninger2", "gbmr4", "protein20", "dayhoff6"])
@pytest.mark.parametrize("rule", list(rf.RULES))
def test_rebuild_matches_pure_python(setup, alphabet, rule):
    tmp, rng, qseqs, tseqs, _, tseg = setup
    rows, truth = kmerseek_like_rows(rng, qseqs, tseqs, alphabet, rule)
    lc.run(io.BytesIO(csv(rows)), args_for(tmp, alphabet, rule))
    s = json.loads((tmp / "out" / "x.lc_summary.json").read_text())
    assert s["p_check_passes"] and s["n_p_compared"] == len(rows)
    assert s["max_abs_diff_p"] <= 1e-15
    assert s["rule_matches"] and s["spot_check_passes"]
    # every region's A, w and B against the pure-Python rebuild
    qt = rf.SequenceTable(qseqs, alphabet)
    tt = rf.SequenceTable(tseqs, alphabet, {n: tseg.get(n, []) for n in tseqs})
    df = pl.DataFrame({"query_name": [t[0] for t in truth], "target_name": [t[1] for t in truth],
                       "region_start": [t[2] for t in truth], "region_end": [t[2] + 0 for t in truth],
                       "target_start": [t[3] for t in truth], "target_end": [t[3] for t in truth]})
    ends = [int(r.split(",")[HEADER.index("region_end")]) for r in rows]
    target_ends = [t[3] + e - t[2] for t, e in zip(truth, ends)]
    df = df.with_columns(pl.Series("region_end", ends), pl.Series("target_end", target_ends))
    f = rf.region_features(df, qt, tt)
    for (q, t, qs, ts, parts), te, r in zip(truth, target_ends, f.iter_rows(named=True)):
        assert r["seg_t"] == sum(max(0, min(te, e) - max(ts, s)) for s, e in tseg.get(t, [])) / (te - ts)
        assert r["A"] == parts.n_agree
        assert r["w"] == pytest.approx(parts.w, abs=1e-15)
        assert r["B"] == pytest.approx(parts.overlap, abs=1e-14)
        assert r[rf.rebuilt_p(rule)] == pytest.approx(parts.pr_same(rule), abs=1e-15)


def test_main_outputs_unchanged(setup):
    tmp, rng, qseqs, tseqs, _, _ = setup
    rows, _ = kmerseek_like_rows(rng, qseqs, tseqs, "gbmr4", "region")
    lc.run(io.BytesIO(csv(rows)), args_for(tmp, "gbmr4", "region"))
    a = Namespace(out_prefix=str(tmp / "plain" / "x"), pair_cap=1000.0, sample_cap=10.0, sample_every=1000,
                  block_bytes=1 << 20, cutoffs_log10=rr.DEFAULT_CUTOFFS)
    (tmp / "plain").mkdir()
    rr.run(io.BytesIO(csv(rows)), a)
    for name in ("pairs", "queries", "region_counts", "regions_sample"):
        x = pl.read_parquet(tmp / "out" / f"x.{name}.parquet")
        y = pl.read_parquet(tmp / "plain" / f"x.{name}.parquet")
        assert x.equals(y), name
    sx = json.loads((tmp / "out" / "x.summary.json").read_text())
    sy = json.loads((tmp / "plain" / "x.summary.json").read_text())
    sx.pop("seconds"), sy.pop("seconds")
    assert sx == sy
    assert rr.Reducer is not lc.LcReducer  # restored after the run


def test_blocks_give_same_lc_tables(setup):
    tmp, rng, qseqs, tseqs, _, _ = setup
    rows, _ = kmerseek_like_rows(rng, qseqs, tseqs, "hp_lehninger2", "region-length-scaled")
    out = {}
    for label, bb in (("one", 1 << 24), ("many", 900)):
        a = args_for(tmp, "hp_lehninger2", "region-length-scaled", block_bytes=bb)
        a.out_prefix = str(tmp / label / "x")
        (tmp / label).mkdir()
        lc.run(io.BytesIO(csv(rows)), a)
        out[label] = {n: pl.read_parquet(tmp / label / f"x.{n}.parquet") for n in ("lc_bins", "lc_pairs")}
    assert out["one"]["lc_bins"].equals(out["many"]["lc_bins"])
    k = ["query", "target"]
    assert out["one"]["lc_pairs"].sort(k).equals(out["many"]["lc_pairs"].sort(k))
    b = out["one"]["lc_bins"]
    assert b["n_regions"].sum() == len(rows)
    assert b["n_queries"].sum() >= len(qseqs)


def test_pairs_take_the_minimising_region(setup):
    tmp, rng, qseqs, tseqs, _, _ = setup
    rows, _ = kmerseek_like_rows(rng, qseqs, tseqs, "gbmr4", "pair")
    lc.run(io.BytesIO(csv(rows)), args_for(tmp, "gbmr4", "pair"))
    lp = pl.read_parquet(tmp / "out" / "x.lc_pairs.parquet")
    mp = pl.read_parquet(tmp / "out" / "x.pairs.parquet")
    j = lp.join(mp, on=["query", "target"], suffix="_main")
    assert j.height == lp.height == mp.height
    for s in ("run", "step", "ka"):
        a, b = j[f"{s}_o"], j[f"{s}_o_main"]
        assert ((a == b) | (a.is_null() & b.is_null())).all()


def test_seg_overlap(setup):
    tmp, _, qseqs, tseqs, qseg, tseg = setup
    qt = rf.SequenceTable(qseqs, "gbmr4", {n: qseg.get(n, []) for n in qseqs})
    tt = rf.SequenceTable(tseqs, "gbmr4", {n: tseg.get(n, []) for n in tseqs})
    df = pl.DataFrame({"query_name": ["q0", "q3", "q5"], "target_name": ["t1", "t2", "t1"],
                       "region_start": [0, 0, 0], "region_end": [20, 31, 10],
                       "target_start": [30, 0, 50], "target_end": [50, 10, 60]})
    f = rf.region_features(df, qt, tt)
    assert f["seg_q"].to_list() == pytest.approx([10 / 20, 15 / 31, 0.0])
    assert f["seg_t"].to_list() == pytest.approx([10 / 20, 0.0, 0.0])
    assert f["seg_max"].to_list() == pytest.approx([0.5, 15 / 31, 0.0])
    labels = pl.DataFrame({"s": f["seg_max"]}).select(lc.seg_bin(pl.col("s")).alias("s"))["s"].to_list()
    assert labels == [">=0.5", "(0,0.5)", "0"]
    # same answer as bins.more_masked_side
    assert bins_more_masked(qseg["q0"], 0, 20, tseg["t1"], 30, 50) == 0.5


def bins_more_masked(*a):
    import bins
    return bins.more_masked_side(*a)


def test_bins_match_scalar_definitions():
    import bins
    vals = [0.5, 1.0, 1.24, 1.25, 1.99, 2.0, 3.99, 4.0, 9.0, None]
    got = pl.DataFrame({"x": vals}, schema={"x": pl.Float64}).select(
        lc._bin(pl.col("x"), bins.LENGTH_EDGES, bins.LENGTH_LABELS).alias("x"))["x"].to_list()
    assert got == [bins._bin(v, bins.LENGTH_EDGES, bins.LENGTH_LABELS) for v in vals]
    w = [0.0, 0.049, 0.05, 0.1, 0.25, 0.5, 0.91, float("nan")]
    got = pl.DataFrame({"x": w}).select(lc._bin(pl.col("x"), bins.W_EDGES, bins.W_LABELS).alias("x"))["x"].to_list()
    assert got == [bins.w_bin(v) for v in w]


def test_region_outside_sequence_is_missing(setup):
    tmp, _, qseqs, tseqs, _, _ = setup
    qt, tt = rf.SequenceTable(qseqs, "gbmr4"), rf.SequenceTable(tseqs, "gbmr4")
    n = len(qseqs["q1"])
    df = pl.DataFrame({"query_name": ["q1"], "target_name": ["t1"], "region_start": [n - 5],
                       "region_end": [n + 5], "target_start": [0], "target_end": [10]})
    f = rf.region_features(df, qt, tt).row(0, named=True)
    assert f["A"] is None and f["w"] is None and f["p_region"] is None
    assert f["p_pair"] is not None


def test_defaults_follow_reduce_regions():
    mine = lc.parse_args(["--out-prefix", "x", "--alphabet", "a", "--rule", "pair", "--query-fasta", "q",
                          "--target-fasta", "t", "--query-set", "real", "--labels-dir", "d"])
    theirs = rr.parse_args(["--out-prefix", "x"])
    for k, v in vars(theirs).items():
        assert getattr(mine, k) == v, k


def test_unknown_name_raises(setup):
    tmp, _, qseqs, tseqs, _, _ = setup
    qt, tt = rf.SequenceTable(qseqs, "gbmr4"), rf.SequenceTable(tseqs, "gbmr4")
    df = pl.DataFrame({"query_name": ["nope"], "target_name": ["t1"], "region_start": [0], "region_end": [5],
                       "target_start": [0], "target_end": [5]})
    with pytest.raises(ValueError, match="not in the FASTA"):
        rf.region_features(df, qt, tt)


def test_chunking_gives_same_counts(setup, monkeypatch):
    tmp, rng, qseqs, tseqs, _, _ = setup
    rows, truth = kmerseek_like_rows(rng, qseqs, tseqs, "dayhoff6", "region")
    df = pl.DataFrame({"query_name": [t[0] for t in truth], "target_name": [t[1] for t in truth],
                       "region_start": [t[2] for t in truth],
                       "region_end": [int(r.split(",")[HEADER.index("region_end")]) for r in rows],
                       "target_start": [t[3] for t in truth],
                       "target_end": [int(r.split(",")[HEADER.index("target_end")]) for r in rows]})
    qt, tt = rf.SequenceTable(qseqs, "dayhoff6"), rf.SequenceTable(tseqs, "dayhoff6")
    big = rf.region_features(df, qt, tt)
    monkeypatch.setattr(rf, "MAX_POSITIONS", 7)
    small = rf.region_features(df, qt, tt)
    assert big.equals(small)
    assert np.array_equal(big["A"].to_numpy(), np.array([t[4].n_agree for t in truth]))


def test_region_class_makeup(setup):
    import math
    from collections import Counter
    tmp, rng, qseqs, tseqs, _, _ = setup
    alphabet = "hp_lehninger2"
    rows, truth = kmerseek_like_rows(rng, qseqs, tseqs, alphabet, "region")
    ends = [int(r.split(",")[HEADER.index("region_end")]) for r in rows]
    df = pl.DataFrame({"query_name": [t[0] for t in truth], "target_name": [t[1] for t in truth],
                       "region_start": [t[2] for t in truth], "region_end": ends,
                       "target_start": [t[3] for t in truth],
                       "target_end": [t[3] + e - t[2] for t, e in zip(truth, ends)]})
    f = rf.region_features(df, rf.SequenceTable(qseqs, alphabet), rf.SequenceTable(tseqs, alphabet))
    for (q, t, qs, ts, _), e, r in zip(truth, ends, f.iter_rows(named=True)):
        for side, seq, s0 in (("q", qseqs[q], qs), ("t", tseqs[t], ts)):
            enc = kps.class_sequence(seq, alphabet)[s0:s0 + (e - qs)]
            c = Counter(enc)
            assert r[f"dominant_{side}"] == pytest.approx(max(c.values()) / len(enc))
            ent = -sum(v / len(enc) * math.log2(v / len(enc)) for v in c.values())
            assert r[f"entropy_{side}"] == pytest.approx(ent, abs=1e-12)
        assert r["dominant_max"] == max(r["dominant_q"], r["dominant_t"])


def test_threshold_sorted_matches_calibration():
    import calibration as cal
    from analyze_composition import threshold_sorted
    rng = np.random.default_rng(5)
    for _ in range(300):
        n = int(rng.integers(0, 60))
        v = np.round(rng.exponential(2.0, n), 1)  # rounded, so ties are common
        nq = int(rng.integers(1, 40))
        b = float(rng.choice([0.01, 0.1, 0.5, 1.0, 2.0]))
        t_ref, _, st_ref = cal.threshold_for_burden(v, nq, b, 1000.0)
        t, st = threshold_sorted(np.sort(v[v <= 1000.0]), nq, b, 1000.0)
        assert (t, st) == (t_ref, st_ref)


@pytest.mark.parametrize("query_set, self_rows_counted", [("shuffled", False), ("real", True)])
def test_a_shuffled_query_against_its_own_source_is_left_out_of_the_bins(setup, query_set, self_rows_counted):
    tmp, rng, qseqs, tseqs, _, _ = setup
    # Give one target the name and sequence of query q1, as SCOPe40 has for every query.
    tseqs = {"q1": qseqs["q1"], **tseqs}
    (tmp / "t.fa").write_text("".join(f">{n}\n{s}\n" for n, s in tseqs.items()))
    labels = tmp / "labels" / "scope40_seg_by_sequence.parquet"
    rows_ = [{"set": k, "domain_id": n, "seg_intervals": ""} for k in ("real", "shuffled") for n in {**qseqs, **tseqs}]
    pl.DataFrame(rows_).write_parquet(labels)
    rows, truth = kmerseek_like_rows(rng, {"q1": qseqs["q1"]}, {k: tseqs[k] for k in ("q1", "t1", "t2")}, "gbmr4", "pair")
    n_self = sum(q == t for q, t, *_ in truth)
    assert 0 < n_self < len(rows)
    a = args_for(tmp, "gbmr4", "pair")
    a.query_set = query_set
    lc.run(io.BytesIO(csv(rows)), a)
    n = pl.read_parquet(tmp / "out" / "x.lc_bins.parquet")["n_regions"].sum()
    assert n == len(rows) - (0 if self_rows_counted else n_self)


@pytest.mark.parametrize("asked, passes", [("pair", True), ("region", False)])
def test_main_fails_when_the_rule_is_not_the_one_asked_for(setup, asked, passes):
    tmp, rng, qseqs, tseqs, _, _ = setup
    rows, _ = kmerseek_like_rows(rng, qseqs, tseqs, "gbmr4", "pair")
    (tmp / "in.csv").write_bytes(csv(rows))
    a = args_for(tmp, "gbmr4", asked)
    argv = ["--input", str(tmp / "in.csv"), "--out-prefix", a.out_prefix, "--alphabet", "gbmr4", "--rule", asked,
            "--query-fasta", str(a.query_fasta), "--target-fasta", str(a.target_fasta),
            "--query-set", a.query_set, "--labels-dir", str(a.labels_dir)]
    if passes:
        lc.main(argv)
    else:
        with pytest.raises(SystemExit, match="rule_matches"):
            lc.main(argv)


def test_main_fails_when_no_probability_was_compared(setup):
    tmp, rng, qseqs, tseqs, _, _ = setup
    rows, _ = kmerseek_like_rows(rng, qseqs, tseqs, "gbmr4", "pair")
    i = HEADER.index("region_pr_same")
    blank = [",".join("" if j == i else v for j, v in enumerate(r.split(","))) for r in rows]
    (tmp / "in.csv").write_bytes(csv(blank))
    a = args_for(tmp, "gbmr4", "pair")
    argv = ["--input", str(tmp / "in.csv"), "--out-prefix", a.out_prefix, "--alphabet", "gbmr4", "--rule", "pair",
            "--query-fasta", str(a.query_fasta), "--target-fasta", str(a.target_fasta),
            "--query-set", a.query_set, "--labels-dir", str(a.labels_dir)]
    with pytest.raises(SystemExit, match="p_check_passes"):
        lc.main(argv)


def test_overlapping_segmasker_intervals_count_each_residue_once():
    from sequence_complexity import sequence_rows

    row = sequence_rows("d1", "A" * 20, [(2, 8), (5, 12), (15, 16)], "real", None)
    assert row["seg_masked_residues"] == 11  # 2 to 11, and 15
    assert row["seg_masked_fraction"] == 11 / 20


def test_analyze_names_missing_searches_and_writes_sparse_as_1_or_0(setup, monkeypatch):
    import analyze

    tmp, rng, qseqs, _, _, _ = setup
    tseqs = random_seqs(rng, 15, "q")  # targets named like the queries, as in SCOPe40
    base = tmp / "searches"
    for qs in ("shuffled_seed1", "real"):
        rows, _ = kmerseek_like_rows(rng, qseqs, tseqs, "gbmr4", "pair")
        (base / qs).mkdir(parents=True)
        a = args_for(tmp, "gbmr4", "pair")
        a.out_prefix = str(base / qs / "gbmr4.k13.c_max")
        rr.run(io.BytesIO(csv(rows)), a)
    names = sorted(tseqs)
    pl.DataFrame({
        "domain_id": names,
        "scop_class": ["a"] * 15,
        "scop_family": [f"a.{i % 2}.{i % 4}.{i % 8}" for i in range(15)],
        "scop_superfamily": [f"a.{i % 2}.{i % 4}" for i in range(15)],
        "scop_fold": [f"a.{i % 2}" for i in range(15)],
    }).write_csv(tmp / "domains.tsv", separator="\t")
    (tmp / "queries.txt").write_text("\n".join(sorted(qseqs)) + "\n")
    out = tmp / "tables"

    def run(settings):
        manifest = {"primary_settings": settings, "robustness_settings": []}
        (tmp / "manifest.json").write_text(json.dumps(manifest))
        monkeypatch.setattr(sys, "argv", [
            "analyze.py", "--searches", str(base), "--domains", str(tmp / "domains.tsv"),
            "--queries", str(tmp / "queries.txt"), "--manifest", str(tmp / "manifest.json"),
            "--seeds", "1", "--out", str(out)])
        analyze.main()

    with pytest.raises(SystemExit, match="no setting has every shuffled search"):
        run(["gbmr7.k11.c_max"])
    run(["gbmr4.k13.c_max"])
    for name in ("ratios_by_setting", "ratios_median"):
        text = pl.read_csv(out / f"{name}.tsv", separator="\t", infer_schema=False)
        assert set(text["sparse"]) <= {"1", "0"}
    with pytest.raises(SystemExit, match="2 of 4 searches are missing: shuffled_seed1/gbmr7"):
        run(["gbmr4.k13.c_max", "gbmr7.k11.c_max"])
