"""Recheck live full-proteome traces before submitting the three-pair pilot."""
import csv
import json
import re
from pathlib import Path
import argparse


def seconds(value):
    return sum(float(n) * {"ms": .001, "s": 1, "m": 60, "h": 3600, "d": 86400}[u]
        for n, u in re.findall(r"([\d.]+)(ms|[smhd])", value))


def gb(value):
    n, unit = value.split()
    return float(n) * {"B": 1/1024**3, "KB": 1/1024**2, "MB": 1/1024, "GB": 1, "TB": 1024}[unit]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--history", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    rows = []
    evidence = []
    for f in sorted(a.history.glob("*/*.trace.txt")):
        rr = list(csv.DictReader(f.open(), delimiter="\t"))
        evidence.append(str(f))
        rows.extend(rr)
    selected = [r for r in rows if r["process"] in ("kmerseekIndex", "kmerseekSearch")
        and any(s in r["name"] for s in ("protein20_k7_", "dayhoff6_k11_"))]
    if not selected or any(r["status"] not in ("COMPLETED", "CACHED") for r in selected):
        raise SystemExit("Missing or failed selected-setting history; inspect before launch")
    complete = [r for r in selected if r["status"] == "COMPLETED"]
    if {r["process"] for r in complete} != {"kmerseekIndex", "kmerseekSearch"}:
        raise SystemExit("Need completed index and search measurements")
    # Human and mouse have similar proteome sizes; allow 2x size and 1.5x time margin.
    if max(seconds(r["realtime"]) for r in complete) * 3 > 7200:
        raise SystemExit("Measured time exceeds two-hour first ask")
    if max(gb(r["memory"]) for r in complete) > 40:
        raise SystemExit("Successful historical memory ask exceeds 40 GB")
    a.out.mkdir(parents=True, exist_ok=True)
    report = dict(history=evidence, completed_selected_tasks=len(complete),
        maximum_prior_ask_gb=max(gb(r["memory"]) for r in complete),
        maximum_peak_gb=max(gb(r["peak_rss"]) for r in complete if r["peak_rss"] != "-"),
        maximum_seconds=max(seconds(r["realtime"]) for r in complete),
        index_search_ask=dict(memory_gb=40, hours=2),
        scoring_ask=dict(memory_gb=96, hours=3), batch=dict(cpus=16,memory_gb=128,hours=4),
        limitations="Non-human scoring has no direct measurement; retains the production 96 GB scoring ceiling. No full-matrix launch is authorized by this resource check.")
    (a.out / "resources.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
