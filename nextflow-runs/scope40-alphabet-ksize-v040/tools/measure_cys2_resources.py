#!/usr/bin/env python3
"""Refresh explicit first asks using only masked cys2 SCOPe40 traces."""

import argparse
import csv
import math
import re
from pathlib import Path

from measure_resources import gb, hours

FIELDS = (
    "process",
    "alphabet",
    "ksize",
    "memory_gb",
    "time_h",
    "remove_low_complexity",
    "source",
)
PROCESSES = ("kmerseekIndex", "searchAndScore")


def read_asks(path, ksizes):
    asks = {}
    with open(path) as handle:
        for row in csv.DictReader(
            (line for line in handle if not line.startswith("#")), delimiter="\t"
        ):
            key = (row["process"], int(row["ksize"]))
            if key in asks:
                raise ValueError(f"duplicate first ask: {key}")
            if row["alphabet"] != "cys2" or row["remove_low_complexity"] != "true":
                raise ValueError("first asks must describe masked cys2")
            if row["process"] not in PROCESSES or not row["source"].strip():
                raise ValueError(f"missing process or source: {key}")
            for field in ("memory_gb", "time_h"):
                row[field] = float(row[field])
                if not math.isfinite(row[field]) or row[field] <= 0:
                    raise ValueError(f"invalid {field} for {key}")
            asks[key] = row
    expected = {(process, k) for process in PROCESSES for k in ksizes}
    if missing := expected - asks.keys():
        raise ValueError(f"supply documented first asks for: {sorted(missing)}")
    return {key: asks[key] for key in sorted(expected)}


def refresh(asks, traces):
    records = []
    completed_asks = {}
    for path in traces:
        with open(path) as handle:
            for row in csv.DictReader(handle, delimiter="\t"):
                match = re.fullmatch(
                    r"cys2\.k(\d+)\.nolowcomplexity(?:\.(exact|c2))?",
                    row.get("tag", ""),
                )
                if not match or (key := (row["process"], int(match[1]))) not in asks:
                    continue
                records.append((path, row, key))
                if row["status"] in ("COMPLETED", "CACHED"):
                    # One setting's success cannot clear another setting's failure.
                    completed = completed_asks.setdefault(
                        (row["process"], row["tag"]), [0, 0]
                    )
                    completed[0] = max(completed[0], gb(row.get("memory", "")) or 0)
                    completed[1] = max(completed[1], hours(row.get("time", "")) or 0)
    for path, row, key in records:
        ask = asks[key]
        memory, duration = None, None
        if row["status"] in ("COMPLETED", "CACHED"):
            peak = gb(row.get("peak_rss", ""))
            runtime = hours(row.get("realtime", ""))
            memory = 1.5 * peak if peak else None
            duration = 1.5 * runtime if runtime else None
        elif row["status"] == "FAILED":
            completed_memory, completed_time = completed_asks.get(
                (row["process"], row["tag"]), [0, 0]
            )
            if row["exit"] in ("137", "135"):
                if not (killed_ask := gb(row.get("memory", ""))):
                    raise ValueError(
                        f"missing killed memory ask in {path}: {row['tag']}"
                    )
                memory = (
                    completed_memory
                    if completed_memory > killed_ask
                    else 2 * killed_ask
                )
            elif row["exit"] in ("140", "-", "", "2147483647") and (
                hours(row.get("realtime", "")) or 0
            ) >= 0.9 * (hours(row.get("time", "")) or math.inf):
                killed_time = hours(row["time"])
                duration = (
                    completed_time if completed_time > killed_time else 2 * killed_time
                )
            else:
                raise ValueError(
                    f"inspect .command.err before relaunch: {path} {row['tag']} exit {row['exit']}"
                )
        if memory or duration:
            ask["memory_gb"] = max(ask["memory_gb"], memory or 0)
            ask["time_h"] = max(ask["time_h"], duration or 0)
            source = f"{path}:{row['tag']}:{row['status']}"
            if source not in ask["source"]:
                ask["source"] += "; " + source
    for key, row in asks.items():
        if row["memory_gb"] > 500 or row["time_h"] > 48:
            raise ValueError(
                f"first ask exceeds 500 GB / 48 h ceiling: {key}; change the experiment"
            )
    return asks


def find_traces(required_roots, optional_roots):
    traces = set()
    for root in required_roots:
        found = list(root.glob("*/scope40_v040.*.trace.txt"))
        if not found:
            raise ValueError(
                f"no trace files in explicit --trace-runs {root}; check the path"
            )
        traces.update(path.resolve() for path in found)
    for root in optional_roots:
        traces.update(
            path.resolve() for path in root.glob("*/scope40_v040.*.trace.txt")
        )
    return sorted(traces)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--asks", required=True, type=Path)
    parser.add_argument("--ksizes", required=True)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--trace-runs", action="append", default=[], type=Path)
    parser.add_argument("--optional-trace-runs", action="append", default=[], type=Path)
    args = parser.parse_args()
    ksizes = {int(k) for k in args.ksizes.split(",")}
    if not ksizes or not ksizes <= {12, 16, 20, 24, 28}:
        parser.error("cys2 k-sizes must be selected from 12,16,20,24,28")
    try:
        traces = find_traces(args.trace_runs, args.optional_trace_runs)
        asks = refresh(read_asks(args.asks, ksizes), traces)
    except (ValueError, KeyError, OSError) as exc:
        parser.error(str(exc))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.out.with_suffix(".tmp")
    with temporary.open("w") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=FIELDS, delimiter="\t", lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(asks.values())
    temporary.replace(args.out)
    for row in asks.values():
        print(
            f"{row['process']} cys2 k{row['ksize']}: {row['memory_gb']:g} GB / {row['time_h']:g} h; {row['source']}"
        )


if __name__ == "__main__":
    main()
