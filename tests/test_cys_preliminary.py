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


def test_batched_summary_matches_lazy_and_duplicate_query_merges(tmp_path):
    from summarize_cys_rc1_preliminary import merge_counts

    path = tmp_path / "input.csv"
    path.write_text(
        "query_name,target_name,region_evalue\nq1,sp|T|toxin,0.5\nq1,sp|N|other,0.01\nq2,sp|T|toxin,inf\n"
    )
    eager = hit_summary(path, {"T"})
    batch = hit_summary(path, {"T"}, batched=True)
    assert eager.sort("query_id").equals(batch.sort("query_id"))
    merged = merge_counts([batch, batch])
    assert merged.sort("query_id")["n_regions"].to_list() == [4, 2]
    assert merged.sort("query_id")["toxin_e"].to_list() == [0.5, None]


def test_batched_summary_keeps_best_value_across_chunks(tmp_path):
    path = tmp_path / "many.csv"
    with path.open("w") as f:
        f.write("query_name,target_name,region_evalue\n")
        for _ in range(200_000):
            f.write("q1,sp|T|toxin,100\n")
        f.write("q1,sp|T|toxin,0.001\nq2,sp|T|toxin,inf\n")
    result = hit_summary(path, {"T"}, batched=True).sort("query_id")
    assert result["n_regions"].to_list() == [200_001, 1]
    assert result["toxin_e"].to_list() == [0.001, None]
    assert result["n_finite"].to_list() == [200_001, 0]
