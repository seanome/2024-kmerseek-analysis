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


def test_rule_gives_the_query_lists_of_the_score_files():
    d, scores = sq.add_tests(pd.read_csv(sq.DOMAINS, sep="\t")), sq.read_scores()
    sq.check_rule(d, scores)
    assert (len(d), d.is_query.sum(), len(scores["foldseek"])) == (15177, 5737, 5713)


def test_a_wrong_rule_is_refused():
    d, scores = sq.add_tests(pd.read_csv(sq.DOMAINS, sep="\t")), sq.read_scores()
    d["is_query"] = d.has_family & d.has_superfamily
    with pytest.raises(ValueError, match="11,636"):
        sq.check_rule(d, scores)
