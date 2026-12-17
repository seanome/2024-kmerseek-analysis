"""Check pair identity, complete searches and scored outputs after a pilot pair."""
import csv
import json
from pathlib import Path
import sys
import polars as pl

launch, query, target = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
assert query != target
traces = sorted(launch.glob("*.trace.txt"), key=lambda p: p.stat().st_mtime)
assert traces, "No Nextflow trace"
rows = list(csv.DictReader(traces[-1].open(), delimiter="\t"))
assert rows and all(r["status"] in ("COMPLETED", "CACHED") for r in rows), "Incomplete/failed tasks"
result = launch / "results"
regions = list((result / "kmerseek").glob(f"{query}_vs_{target}.*.regions.parquet"))
assert len(regions) == 2, f"Expected two search arms, found {len(regions)}"
metrics = pl.read_parquet(result / "all_domain_metrics.parquet")
assert metrics.height > 0
assert set(metrics["query_species"]) == {query}
assert set(metrics["species"]) == {target}
assert metrics["variant"].n_unique() == 2
assert metrics["species_mya"].null_count() == metrics.height, "Human divergence age leaked into cross-species metrics"
summary = json.loads((result / "truth/truth_summary.json").read_text())
assert summary["query_species"] == query
assert f"{query}_truth" in summary
assert target in summary
(launch / "validation.json").write_text(json.dumps(dict(query=query,target=target,
    search_arms=2,metric_rows=metrics.height,passed=True), indent=2) + "\n")
print("PASS", query, "->", target, metrics.height, "metric rows")
