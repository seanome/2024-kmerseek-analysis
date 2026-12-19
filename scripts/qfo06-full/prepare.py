"""Validate full QFO inputs and record measured history before every launch."""

import argparse, csv, hashlib, json, os, re
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument("--output", type=Path, required=True)
p.add_argument("--target", required=True)
a = p.parse_args()
scratch = Path(os.environ["SCRATCH"])
hp = [
    "hp_kyte_doolittle2",
    "hp_lehninger2",
    "hp_lehninger_c_nonpolar2",
    "hp_pbotc_1st_ed2",
    "hp_thomas_dill2",
    "hp_thomas_dill_no_c2",
]
settings = (
    [f"protein20:{k}" for k in range(5, 11)]
    + [f"dayhoff6:{k}" for k in range(9, 22, 2)]
    + [f"{h}:{k}" for h in hp for k in [19, 21, 23, 25, 27, 29, 30, 31, 33, 35, 40]]
)
assert len(settings) == 79 and len(set(settings)) == 79
query = (
    scratch
    / "2024-kmerseek-analysis/nextflow-runs/qfo-pfam-region-benchmark/data/qfo/Eukaryota/UP000005640_9606.fasta"
)
assert sum(line.startswith(">") for line in query.open()) == 20600
traces = []
rows = []
for repo in ["2024-kmerseek-analysis-midi05", "2024-kmerseek-analysis-midi06"]:
    for f in sorted(
        (scratch / repo / "nextflow-runs/qfo-pfam-region-benchmark").glob(
            "run-midi-plus*/*.trace.txt"
        )
    ):
        rr = list(csv.DictReader(f.open(), delimiter="\t"))
        rows.extend(rr)
        traces.append(
            {
                "path": str(f),
                "sha256": hashlib.sha256(f.read_bytes()).hexdigest(),
                "tasks": len(rr),
            }
        )
assert len(rows) > 3000, "Historical traces are missing"
failed = [r for r in rows if r["status"] not in ["COMPLETED", "CACHED"]]
assert not failed, "Review failed historical tasks before launch"


def seconds(s):
    return sum(
        float(n) * {"ms": 0.001, "s": 1, "m": 60, "h": 3600, "d": 86400}[u]
        for n, u in re.findall(r"([\d.]+)(ms|[smhd])", s)
    )


search = [r for r in rows if r["process"] == "kmerseekSearch"]
max_search = max(seconds(r["realtime"]) for r in search) * 20600 / 998 * 1.5
assert (
    max_search < 12 * 3600
), "Measured search time exceeds the configured first request"
a.output.mkdir(parents=True, exist_ok=True)
(a.output / "settings.txt").write_text(",".join(settings) + "\n")
(a.output / "launch-manifest.json").write_text(
    json.dumps(
        {
            "target": a.target,
            "queries": 20600,
            "query_sha256": hashlib.sha256(query.read_bytes()).hexdigest(),
            "settings": settings,
            "image": "docker.io/olgabot/kmerseek:0.6.0-rc1-py",
            "mode": "extend",
            "history": traces,
            "historical_failed_tasks": len(failed),
            "predicted_longest_search_hours_with_50pct_margin": max_search / 3600,
            "batch": {"cpus": 32, "memory_gb": 256, "hours": 48},
            "limitations": "Full-proteome runtime extrapolated from 998 queries. Search memory remains target-dominated; retain existing model up to 128 GB. Whole-proteome peak memory has not been measured.",
        },
        indent=2,
    )
    + "\n"
)
print(
    "PREFLIGHT PASS",
    a.target,
    20600,
    len(settings),
    round(max_search / 3600, 2),
    "hours longest predicted search",
)
