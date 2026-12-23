"""Figure 1d v7: the rebuild of kmerseek 0.6.0's Pr(same), A, alpha, B, w, L and E-values
(scripts/figure1d-v7/lowcomplexity/kmerseek_pr_same.py) and the region bins (bins.py).

The pinned numbers come from kmerseek v0.6.0's own Rust tests (src/rust/search.rs,
`region_scaled_calls_the_dspp_low_complexity_decoy_by_its_run_evalue`,
`eln_fmn2_exact_run_under_each_region_rule`; src/rust/evalue.rs:1070-1111), on notebook
344's decoys and the two human targets, copied into data/figure1d-v7/lowcomplexity/regression.

/Users/olga/anaconda3/envs/2025-kmerseek-analysis/bin/python3 -m pytest tests/test_figure1d_v7_pr_same.py
"""

import math
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
HERE = REPO / "scripts" / "figure1d-v7" / "lowcomplexity"
sys.path.insert(0, str(HERE))

import bins  # noqa: E402
import kmerseek_pr_same as kp  # noqa: E402
from regression_table import read_fasta  # noqa: E402
from sequence_complexity import class_stats, read_segmasker_intervals  # noqa: E402

DATA = REPO / "data" / "figure1d-v7" / "lowcomplexity" / "regression"
HUMAN_RESIDUES, HUMAN_PROTEINS = 11_395_293, 20_600  # search.rs NB344_HUMAN_*


@pytest.fixture(scope="module")
def encoded():
    seqs = read_fasta(DATA / "decoys.fa") | read_fasta(DATA / "targets_tbc1d10b_fmn2.fa")
    return {name.split("|")[-1]: kp.class_sequence(s, "hp_lehninger2") for name, s in seqs.items()}


# --- step factor and run E-value: evalue.rs:1070-1111 fixtures --------------------------


@pytest.mark.parametrize(
    "p, factor",
    [
        (0.5, 0.7213475204444817),
        (0.25, 0.5410106403333613),
        (1.0, 1.0),
        (1 - 1e-13, 1.0),
        (0.999999, 0.9999994999999166),
        (0.0607, 0.3352473829423904),
        (1e-20, 0.02171472409516259),
        (1e-300, 1 / 690.7755278982137),
    ],
)
def test_step_factor_matches_rust_fixtures(p, factor):
    assert kp.run_step_factor(p) == pytest.approx(factor, rel=1e-15)


def test_step_factor_edges_match_a_rust_release_build():
    assert kp.run_step_factor(0.0) == 0.0
    assert kp.run_step_factor(1.5) == 1.0
    assert math.isnan(kp.run_step_factor(-0.1))
    assert math.isnan(kp.run_step_factor(float("nan")))  # NaN < 1e-12 is false, so NaN / NaN


@pytest.mark.parametrize("p, L, raw, adjusted", [(0.5, 16, 6.957855224609375, 5.019031613883655),
                                                 (0.25, 8, 10.391082763671875, 5.621686339731075)])
def test_run_evalue_and_step_adjusted_match_rust_fixtures(p, L, raw, adjusted):
    e = kp.run_evalue(p, L, 300, 3000, 10)
    assert e == pytest.approx(raw, rel=1e-15)
    assert e * kp.run_step_factor(p) == pytest.approx(adjusted, rel=1e-15)


# --- Pr(same) rules on the real notebook 344 regions ------------------------------------


def test_dspp_region_parts(encoded):
    q, t = encoded["Q9NZW4__dipeptide_r2"], encoded["TB10B_HUMAN"]
    parts = kp.region_parts(q, t, 1057, 1117, 715, kp.pair_classes(q, t))
    # 60 positions, all agreeing; both proteins hold h and p, so alpha = 2 x 2.
    assert (parts.n_agree, parts.alpha, parts.w) == (60, 4.0, 4 / 64)
    assert parts.overlap == pytest.approx(0.832, abs=5e-4)  # README: "overlap by 0.832"
    assert parts.pr_same_pair == pytest.approx(0.477, abs=5e-4)  # notebook 344
    assert parts.pr_same_region_scaled == pytest.approx(0.5946443836869596, abs=1e-12)
    assert parts.overlap**parts.w == pytest.approx(0.989, abs=5e-4)  # search.rs:591
    # length-scaled is region times overlap^w, and sits between scaled and region.
    assert parts.pr_same_length_scaled == pytest.approx(parts.pr_same_region * parts.overlap ** (4 / 64), rel=1e-15)
    assert parts.pr_same_region_scaled < parts.pr_same_length_scaled < parts.pr_same_region
    e = kp.run_evalue(parts.pr_same_region_scaled, 60, len(q), HUMAN_RESIDUES, HUMAN_PROTEINS)
    assert e == pytest.approx(1.7259507283101446e-4, rel=1e-9)
    ka = kp.ka_evalue(parts.pr_same_region_scaled, 60, 0, 2.0, 0.0008, 0.738, len(q), HUMAN_RESIDUES)
    assert ka == pytest.approx(1070.7477556862211, rel=1e-9)


def test_elastin_exact_run_under_each_rule(encoded):
    q, t = encoded["P15502__dipeptide_r2"], encoded["FMN2_HUMAN"]
    parts = kp.region_parts(q, t, 44, 104, 1118, kp.pair_classes(q, t))
    assert kp.longest_agreeing_run(q, t, 44, 104, 1118, "hp_lehninger2") == 60
    assert q[44:104].count("h") == 59 and q[44:104].count("p") == 1
    assert parts.pr_same("region") == pytest.approx(0.7764515430454585, abs=1e-12)
    assert parts.pr_same("region-scaled") == pytest.approx(0.6878699013880513, abs=1e-12)
    assert parts.pr_same("region-length-scaled") == pytest.approx(0.7705952970898058, abs=1e-12)
    for rule, e_run, e_step in [("region", 517.9878507024121, 457.6512037419843),
                                ("region-scaled", 0.5024853931426377, 0.4191861189886032),
                                ("region-length-scaled", 337.3800777617938, 297.0029449770891)]:
        p = parts.pr_same(rule)
        e = kp.run_evalue(p, 60, 786, HUMAN_RESIDUES, HUMAN_PROTEINS)
        assert e == pytest.approx(e_run, rel=1e-9), rule
        assert e * kp.run_step_factor(p) == pytest.approx(e_step, rel=1e-9), rule


def test_elastin_extended_region_scaled(encoded):
    q, t = encoded["P15502__dipeptide_r2"], encoded["FMN2_HUMAN"]
    parts = kp.region_parts(q, t, 45, 452, 869, kp.pair_classes(q, t))
    assert parts.pr_same("region-scaled") == pytest.approx(0.7136159417481317, abs=1e-12)
    # p above 2/3 at mismatch penalty 2: no lambda, so no Karlin-Altschul E-value.
    assert kp.ka_evalue(parts.pr_same("region-scaled"), 407, 49, 2.0, 0.0008, 0.738, 786, HUMAN_RESIDUES) is None


# --- encoding rules ------------------------------------------------------------------


def test_alpha_counts_classes_present_in_both_and_unknown_letters():
    q = kp.class_sequence("AAAAKKKKXX", "hp_lehninger2")
    assert q == "hhhhppppXX"  # X is kept as itself under sourmash's HP encoder
    t1 = kp.class_sequence("AAAAKKKK", "hp_lehninger2")
    t2 = kp.class_sequence("AAAAKKKX", "hp_lehninger2")
    assert kp.pair_classes(q, t1).n_classes == 2
    assert kp.pair_classes(q, t2).n_classes == 3  # X in both: a third class, alpha 6
    assert kp.region_parts(q, t2, 0, 8, 0, kp.pair_classes(q, t2)).alpha == 6.0
    # One class only in the query: not counted.
    assert kp.pair_classes(q, kp.class_sequence("AAAA", "hp_lehninger2")).n_classes == 1


def test_overlap_is_one_for_equal_compositions_and_length_scaled_equals_region_scaled_at_zero_agreement():
    q = kp.class_sequence("AKAKAKAK", "hp_lehninger2")
    pair = kp.pair_classes(q, q)
    assert pair.overlap == pytest.approx(1.0)
    t = kp.class_sequence("KAKAKAKA", "hp_lehninger2")  # every position disagrees
    parts = kp.region_parts(q, t, 0, 8, 0, kp.pair_classes(q, t))
    assert parts.n_agree == 0 and parts.w == 1.0
    assert parts.pr_same_length_scaled == pytest.approx(parts.pr_same_region_scaled, rel=1e-15)
    assert parts.pr_same_region_scaled == pytest.approx(parts.pr_same_pair, rel=1e-12)


def test_ambiguous_letters_by_alphabet():
    # B is D or N, Z is E or Q, J is I or L. One class each under HP and dayhoff6; under
    # sdm12 D and N are apart (B kept), E (KER) and Q (TSQ) are apart (Z kept), I and L not.
    assert kp.class_sequence("BZJ", "hp_lehninger2") == "pph"
    assert kp.class_sequence("BZJ", "dayhoff6") == "cce"
    assert kp.class_sequence("BZJ", "sdm12") == "BZl"
    # B agrees with D or N for L, but not for A (byte-identical symbols only).
    assert kp.residues_agree("B", "d", "sdm12") and kp.residues_agree("n", "B", "sdm12")
    assert not kp.residues_agree("B", "a", "sdm12")
    q, t = kp.class_sequence("BBBB", "sdm12"), kp.class_sequence("DDDD", "sdm12")
    assert kp.longest_agreeing_run(q, t, 0, 4, 0, "sdm12") == 4
    assert kp.region_parts(q, t, 0, 4, 0, kp.pair_classes(q, q)).n_agree == 0


def test_resolve_cases_stop_and_noncanonical():
    assert kp.class_sequence("acu", "protein20") == "ACU"  # protein20: U kept
    assert kp.class_sequence("acu", "hp_lehninger2") == "hpp"  # U read as C
    assert kp.class_sequence("AC*KK", "hp_lehninger2") == "hp*"  # cut after the stop
    with pytest.raises(ValueError):
        kp.resolve("AC1", "protein20")


def test_tables_cover_every_alphabet_and_follow_the_first_residue_rule():
    assert set(kp.ALPHABETS) >= {kp.alphabet_of_setting(s) for s in [
        "aro_hyd_arg_chg_pol5.k8.c_min_x1.1", "hp_pbotc_1st_ed_hpc3.k15.c2", "wwmj5.k7.c_max", "protein20.k4.c_max"]}
    assert kp.TABLES["sdm12"]["I"] == "l" and kp.TABLES["gbmr4"]["W"] == "y"
    assert kp.ksize_of_setting("hp_lehninger2.k15.c2") == 15


def test_tables_match_kmerseek_v060_source():
    """Each cluster list in alphabets.rs at v0.6.0 equals ours. Skipped without the repo."""
    kmerseek = REPO.parent / "kmerseek"
    try:
        src = subprocess.run(["git", "-C", str(kmerseek), "show", "v0.6.0:src/rust/alphabets.rs"],
                             capture_output=True, text=True, check=True).stdout
    except (FileNotFoundError, subprocess.CalledProcessError):
        pytest.skip("kmerseek repo with tag v0.6.0 not found")
    import re

    flat = " ".join(src.split())
    for name, clusters in kp._CLUSTERS.items():
        const = name.upper() + "_CLUSTERS"
        match = re.search(rf"const {const}: &\[&str\] = &\[([^\]]*)\]", flat)
        assert match, const
        assert re.findall(r'"([A-Z]+)"', match.group(1)) == clusters, name
    # Each two- and three-class alphabet against its own table in alphabets.rs, in class order,
    # so a partition given to the wrong alphabet fails.
    static = {"hp_lehninger2": "LEHNINGER_HP", "hp_thomas_dill2": "THOMAS_DILL_HP",
              "hp_kyte_doolittle2": "KYTE_DOOLITTLE_HP", "hp_thomas_dill_no_c2": "THOMAS_DILL_NO_C_HP",
              "hp_lehninger_c_nonpolar2": "LEHNINGER_C_NONPOLAR_HP",
              "hp_lehninger_hpc3": "LEHNINGER_HPC", "hp_pbotc_1st_ed2": "PBOTC_1ST_ED_HP",
              "hp_pbotc_1st_ed_hpc3": "PBOTC_1ST_ED_HPC", "cys2": "CYS2"}
    assert set(static) == set(kp._HP)
    for name, pairs in kp._HP.items():
        match = re.search(rf"static {static[name]}: LazyLock<HashMap<u8, u8>> = "
                          r"LazyLock::new\(\|\| build_\w+\(([^)]*)\)\)", flat)
        assert match, name
        assert re.findall(r'b"([A-Z]+)"', match.group(1)) == [r for _, r in pairs], name


def test_karlin_altschul_lambda_solves_its_equation():
    for u in [0.1, 0.3, 0.5, 0.6]:
        lam = kp.karlin_altschul_lambda(u, 2.0)
        assert u * math.exp(lam) + (1 - u) * math.exp(-2 * lam) == pytest.approx(1.0, abs=1e-12)
    assert kp.karlin_altschul_lambda(2 / 3 + 1e-9, 2.0) == 0.0


# --- bins ------------------------------------------------------------------------------


@pytest.mark.parametrize("count, label", [(14, "<1"), (15, "[1,1.25)"), (18, "[1,1.25)"), (19, "[1.25,2)"),
                                          (30, "[2,4)"), (59, "[2,4)"), (60, ">=4"), (None, "missing")])
def test_length_bins_at_k15(count, label):
    assert bins.length_bin(count, 15) == label


def test_w_span_and_overlap_bins():
    assert [bins.w_bin(x) for x in [0.0, 0.0625, 0.21, 0.25, 0.91, 1.0, float("nan")]] == [
        "[0,0.05)", "[0.05,0.1)", "[0.1,0.25)", "[0.25,0.5)", "[0.5,1]", "[0.5,1]", "missing"]
    assert [bins.span_bin(x) for x in [19, 30, 60, 239, 240]] == ["<30", "[30,60)", "[60,120)", "[120,240)", ">=240"]
    assert [bins.overlap_bin(x) for x in [0, 0.01, 0.4999, 0.5, 1.0, None]] == [
        "0", "(0,0.5)", "(0,0.5)", ">=0.5", ">=0.5", "missing"]


def test_masked_overlap_takes_the_more_masked_side():
    q, t = [(10, 20)], [(0, 100)]
    assert bins.masked_overlap(q, 0, 40) == 0.25
    assert bins.masked_overlap(q, 15, 18) == 1.0
    assert bins.masked_overlap([], 0, 40) == 0.0
    assert bins.masked_overlap(q, 5, 5) is None
    assert bins.more_masked_side(q, 0, 40, t, 50, 90) == 1.0
    assert bins.more_masked_side(q, 0, 40, [], 50, 90) == 0.25


# --- sequence complexity glue ------------------------------------------------------------


def test_class_stats_counts_runs_entropy_and_dominant_class():
    s = class_stats("hhhpphhhh")
    assert s["longest_run"] == 4 and s["longest_run_class"] == "h"
    assert s["dominant_class"] == "h" and s["dominant_class_fraction"] == pytest.approx(7 / 9)
    assert s["entropy_bits"] == pytest.approx(-(7 / 9 * math.log2(7 / 9) + 2 / 9 * math.log2(2 / 9)))
    assert class_stats("pppp")["entropy_bits"] == 0.0


def test_segmasker_intervals_are_made_half_open(tmp_path):
    f = tmp_path / "seg.txt"
    f.write_text(">d1abca_ a.1.1.1\n10 - 25\n40 - 40\n>d2xyzb_\n")
    assert read_segmasker_intervals(f) == {"d1abca_": [(10, 26), (40, 41)], "d2xyzb_": []}
