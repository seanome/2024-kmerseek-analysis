#!/usr/bin/env python3
"""Rebuild the SCOPe40 0.5/0.6 comparison from committed aggregate inputs."""

import csv
import gzip
import json
import sys
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "notebooks"))
import pubfig as pf

DATA = ROOT / "docs/scope40-06-comparison"
LEVELS = ["family", "superfamily", "fold"]
KEY = ["alphabet", "ksize", "setting", "score", "level"]
COLORS = {"0.5.0": "#999999", "0.6.0-rc1": "#0072B2", "Foldseek": "#009E73"}


def read(name):
    with gzip.open(DATA / name, "rt") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def write(name, rows):
    with (DATA / name).open("w") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), delimiter="\t")
        w.writeheader()
        w.writerows(rows)


def main():
    rows = read("settings.tsv.gz")
    by = {
        v: {tuple(r[k] for k in KEY): r for r in rows if r["version"] == v}
        for v in ["0.5.0", "0.6.0-rc1"]
    }
    assert all(len(v) == 5088 for v in by.values())
    assert by["0.5.0"].keys() == by["0.6.0-rc1"].keys()
    assert all(int(r["n_queries_ref"]) == 5713 for r in rows)
    assert all(
        0 <= float(r["auc_ref_db"]) <= float(r["auc_ref_db_optimistic"]) <= 1
        for r in rows
    )
    # Every search uses the same score in both versions: exact Jaccard, extended E-value.
    matched = []
    for k, old in by["0.5.0"].items():
        new = by["0.6.0-rc1"][k]
        a, b = float(old["auc_ref_db"]), float(new["auc_ref_db"])
        matched.append(
            {**{c: old[c] for c in KEY}, "v050": a, "v060": b, "change": b - a}
        )
    write("matched_settings.tsv", matched)
    fold = read("foldseek_per_query.tsv.gz")
    assert len(fold) == 5713 * 3
    comparator = {}
    for lev in LEVELS:
        vals = sorted(
            [float(r["sensitivity"]) for r in fold if r["level"] == lev], reverse=True
        )
        # Same trapezoidal integration as scope_kmerseek_utils.sensitivity_stats.
        auc = np.trapezoid(vals, np.arange(5713) / 5713)
        independent = (sum(vals) - (vals[0] + vals[-1]) / 2) / 5713
        assert abs(auc - independent) < 1e-12
        comparator[lev] = float(auc)
    # Choose each alphabet's setting by family score, then carry it across all levels.
    best = []
    for version, values in by.items():
        for alpha in sorted({r["alphabet"] for r in rows}):
            candidates = [
                r
                for r in values.values()
                if r["alphabet"] == alpha and r["level"] == "family"
            ]
            choice = max(
                candidates,
                key=lambda r: (float(r["auc_ref_db"]), -int(r["ksize"]), r["setting"]),
            )
            for lev in LEVELS:
                key = tuple(choice[k] if k != "level" else lev for k in KEY)
                best.append(values[key])
    write("best_by_alphabet.tsv", best)
    summary = []
    for version in by:
        choice = max(
            [r for r in best if r["version"] == version and r["level"] == "family"],
            key=lambda r: float(r["auc_ref_db"]),
        )
        for lev in LEVELS:
            key = tuple(choice[k] if k != "level" else lev for k in KEY)
            r = by[version][key]
            summary.append(
                dict(
                    tool="kmerseek " + version,
                    alphabet=r["alphabet"],
                    ksize=r["ksize"],
                    setting=r["setting"],
                    score=r["score"],
                    level=lev,
                    auc=float(r["auc_ref_db"]),
                )
            )
    summary += [
        dict(
            tool="Foldseek (published search)",
            alphabet="",
            ksize="",
            setting="",
            score="published ranking",
            level=l,
            auc=comparator[l],
        )
        for l in LEVELS
    ]
    write("summary.tsv", summary)
    stats = {
        l: {
            "settings": len(a := [r for r in matched if r["level"] == l]),
            "improved": sum(r["change"] > 1e-8 for r in a),
            "worse": sum(r["change"] < -1e-8 for r in a),
            "unchanged": sum(abs(r["change"]) <= 1e-8 for r in a),
            "median_change": float(np.median([r["change"] for r in a])),
        }
        for l in LEVELS
    }
    (DATA / "checks.json").write_text(json.dumps(stats, indent=2) + "\n")
    pf.use_style()
    fig, axs = pf.figure(183, 70, ncols=3, sharey=True)
    for ax, lev, letter in zip(axs, LEVELS, "abc"):
        for i, version in enumerate(["0.5.0", "0.6.0-rc1", "Foldseek"]):
            row = [
                r
                for r in summary
                if r["level"] == lev
                and (
                    r["tool"] == "kmerseek " + version
                    if version != "Foldseek"
                    else r["tool"].startswith("Foldseek")
                )
            ][0]
            v = row["auc"]
            ax.scatter(
                v,
                2 - i,
                color=COLORS[version],
                label=(
                    "kmerseek " + version
                    if version != "Foldseek"
                    else "Foldseek (published)"
                ),
                s=20,
            )
            ax.annotate(
                f"{v:.5f}" if v < 0.001 else f"{v:.3f}",
                (v, 2 - i),
                xytext=(5, 5),
                textcoords="offset points",
            )
        ax.set_yticks([2, 1, 0], ["kmerseek 0.5.0", "kmerseek 0.6.0-rc1", "Foldseek"])
        ax.set_ylim(-0.5, 2.5)
        ax.set_xlim(-0.025, 1.05)
        assert all(
            0 <= r["auc"] < ax.get_xlim()[1] for r in summary if r["level"] == lev
        )
        ax.set_xlabel(lev.capitalize() + " sensitivity AUC\nHigher is better")
        pf.panel_label(ax, letter)
    pf.shared_legend(fig, ncol=3)
    # clear-figures: legend before marks, same meaning per colour, axis denominators in caption.
    pf.save(fig, DATA / "scope40_versions_foldseek", formats=("pdf", "svg", "png"))
    plt.close(fig)
    order = sorted(
        {r["alphabet"] for r in best},
        key=lambda a: next(
            float(r["auc_ref_db"])
            for r in best
            if r["alphabet"] == a
            and r["level"] == "fold"
            and r["version"] == "0.6.0-rc1"
        ),
        reverse=True,
    )
    fig, axs = pf.figure(183, 165, ncols=3, sharey=True)
    for ax, lev, letter in zip(axs, ["fold", "superfamily", "family"], "abc"):
        for vi, version in enumerate(["0.5.0", "0.6.0-rc1"]):
            points = [
                next(
                    r
                    for r in best
                    if r["alphabet"] == alpha
                    and r["version"] == version
                    and r["level"] == lev
                )
                for alpha in order
            ]
            ax.scatter(
                [float(r["auc_ref_db"]) for r in points],
                np.arange(len(order)) + (vi - 0.5) * 0.18,
                s=10,
                color=COLORS[version],
                label="kmerseek " + version,
            )
        ax.set_yticks(range(len(order)), order)
        ax.set_ylim(len(order) - 0.4, -0.6)
        ax.grid(axis="y", color="#e6e6e6", linewidth=0.3)
        ax.set_axisbelow(True)
        ax.set_xlim(left=0)
        ax.set_xlabel(lev.capitalize() + " sensitivity AUC\nHigher is better")
        pf.panel_label(ax, letter)
    pf.shared_legend(fig, ncol=2)
    pf.save(fig, DATA / "scope40_versions_by_alphabet", formats=("pdf", "svg", "png"))
    plt.close(fig)
    for svg in DATA.glob("scope40_versions_*.svg"):
        svg.write_text(
            "\n".join(line.rstrip() for line in svg.read_text().splitlines()) + "\n"
        )
    print(json.dumps({"summary": summary, "checks": stats}, indent=2))


if __name__ == "__main__":
    main()
