"""The three tests that decide which SCOPe40 domains can be benchmark queries."""
import sys
from pathlib import Path

import pytest

pd = pytest.importorskip("pandas")
pytest.importorskip("matplotlib")
pytest.importorskip("seaborn")

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import scope40_benchmark_queries as sq  # noqa: E402

# One domain per combination of (family, superfamily, fold) tests passed.
TOY = [
    ("yes_yes_yes", "a.1.1.1", (1, 1, 1)), ("same_family", "a.1.1.1", (1, 1, 1)),
    ("no_yes_yes", "a.1.1.2", (0, 2, 1)), ("no_no_yes", "a.1.2.1", (0, 0, 3)),
    ("yes_no_yes", "a.2.1.1", (1, 0, 1)), ("x1", "a.2.1.1", (1, 0, 1)), ("x2", "a.2.2.1", (0, 0, 2)),
    ("yes_yes_no", "a.3.1.1", (1, 1, 0)), ("x3", "a.3.1.1", (1, 1, 0)), ("no_yes_no", "a.3.1.2", (0, 2, 0)),
    ("yes_no_no", "a.4.1.1", (1, 0, 0)), ("x4", "a.4.1.1", (1, 0, 0)), ("no_no_no", "a.5.1.1", (0, 0, 0)),
]


@pytest.fixture
def toy():
    return sq.add_tests(pd.DataFrame([t[:2] for t in TOY], columns=["domain_id", "scop_id"]))


def test_domains_to_find_at_each_level(toy):
    got = toy[["n_family", "n_superfamily", "n_fold"]].itertuples(index=False, name=None)
    assert dict(zip(toy.domain_id, got)) == {name: n for name, _, n in TOY}


def test_a_query_passes_all_three_tests(toy):
    assert set(toy.domain_id[toy.is_query]) == {"yes_yes_yes", "same_family"}
    assert len(sq.patterns(toy)) == 8


@pytest.fixture(scope="module")
def real():
    return sq.add_tests(pd.read_csv(sq.DOMAINS, sep="\t")), sq.read_scores()


def test_rule_gives_the_query_lists_of_the_score_files(real):
    d, scores = real
    sq.check_rule(d, scores)
    assert (len(d), d.is_query.sum(), len(scores["foldseek"])) == (15177, 5737, 5713)


def test_a_wrong_rule_is_refused(real):
    d, scores = real
    d = d.assign(is_query=d.has_family & d.has_superfamily)
    with pytest.raises(ValueError, match="11,636"):
        sq.check_rule(d, scores)


@pytest.mark.parametrize("name", sq.SCORE_FILES)
def test_a_wrong_score_file_is_refused(real, name):
    d, scores = real
    with pytest.raises(ValueError, match=f"{name}.rocx, which has.*10 are missing"):
        sq.check_rule(d, {**scores, name: scores[name].iloc[10:]})
    with pytest.raises(ValueError, match="twice"):
        sq.check_rule(d, {**scores, name: pd.concat([scores[name], scores[name].iloc[:1]])})


def test_committed_tables_are_what_the_script_makes(real, tmp_path):
    d, scores = real
    rocx = set(scores["foldseek"].NAME)
    made = {"counts": sq.count_table(d, rocx), "by_class": sq.class_table(d), "missing_from_rocx": sq.missing_from_rocx(d, rocx)}
    for name, table in made.items():
        table.to_csv(tmp_path / name, sep="\t", index=False)
        committed = sq.ROOT / f"tables/scope40_benchmark_queries_{name}.tsv"
        assert (tmp_path / name).read_text() == committed.read_text()


def test_misfits_counts_wrong_blank_and_impossible_scores():
    sizes = pd.DataFrame({"FAMCNT": [25] * 4, "SFAMCNT": [57] * 4, "FOLDCNT": [62] * 4})  # myoglobin: 24, 32, 5
    r = pd.DataFrame({"FAM": [0.5] * 4, "SFAM": [0.909091, 0.9375, None, 1.0], "FOLD": [0.0, 0.833333, 0.8, 1.0]})
    assert sq.misfits(r, sizes, extra=1)["SFAM"] == 3  # 30/33 fits; 30/32, a blank and 1 do not
    assert sq.misfits(r, sizes, extra=1)["FOLD"] == 2  # 0/6 and 5/6 fit; 4/5 and 1 do not
    assert sq.misfits(r, sizes, extra=0)["FAM"] == 0
