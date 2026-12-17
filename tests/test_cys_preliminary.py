import sys
from pathlib import Path
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from summarize_cys_rc1_preliminary import aggregate, hit_summary


def test_duplicates_unfitted_and_toxin_labels():
    hits = pl.DataFrame(
        {
            "query_id": ["q1", "q1", "q1", "q2", "q3"],
            "target": ["T", "T", "N", "T", "N"],
            "evalue": [0.5, 0.5, 0.01, float("inf"), float("nan")],
        }
    ).lazy()
    rows = {r["query_id"]: r for r in aggregate(hits, {"T"}).to_dicts()}
    assert rows["q1"]["toxin_e"] == 0.5
    assert rows["q1"]["other_e"] == 0.01
    assert rows["q1"]["n_regions"] == 3
    assert rows["q2"]["toxin_e"] is None and rows["q2"]["n_finite"] == 0
    assert rows["q3"]["best_e"] is None


def test_phmmer_uses_full_sequence_evalue(tmp_path):
    p = tmp_path / "sample.tbl"
    p.write_text("# comment\nsp|T|TOX - q1 - 0.5 20 0 99 1 0 description\n")
    assert hit_summary(p, {"T"}, True)["toxin_e"].to_list() == [0.5]
    p.write_text("")
    assert hit_summary(p, {"T"}).height == 0
